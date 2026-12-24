"""Export ONNX fp16 des modèles RIFE de mvo-rife-trt (TensorRT for RTX).

Architectures IFNet v4.6, v4.15 et v4.15-lite reprises de vs-rife (MIT, HolyWu ; Practical-RIFE, hzwer, MIT).
Interface identique aux modèles ncnn de muxiveo-rife : in0, in1 (RGB [0,1], fp16, NCHW), in2 (carte de
temps, fp16) → out0 (RGB fp16). Dimensions dynamiques (multiples du padding de muxiveo-rife).
Variante « -uhd » : échelles du flux doublées (équivalent de muxiveo-rife --uhd / Practical-RIFE scale=0.5).
Familles v4.15 (encodeur de caractéristiques) : aussi « <modèle>-head.onnx » (in0 → f0, caractéristiques d'une image)
et « <modèle>[-uhd]-body.onnx » (in0, in1, f0, f1, in2 → out0), pour que le plugin calcule l'encodeur une seule fois
par image ; leur composition est vérifiée identique au modèle complet à l'export.

Modèles à fin séparée (« output: flow » dans models.json, ex. rife-v4.15-mvo2), dans <dossier de sortie>/flow : out0 a
cinq canaux, flux (4, pixels) puis logits du masque ; muxiveo-rife calcule les deux déformations finales et le mélange.
« <modèle>-extreme » : cascade des mouvements extrêmes (deux échelles, poids propres), sans variante ni séparation.

Graphes écrits pour coûter moins, à calcul égal : images réduites avant d'être assemblées, image et caractéristiques
déformées ensemble, déformation limitée aux pixels que lit la réduction qui suit, canaux inutiles jamais produits.

Usage : python export_onnx.py <dossier des poids> <dossier de sortie>
Les poids (models.json) sont vérifiés par SHA-256 avant usage.
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import onnx
import onnx.numpy_helper
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent


def conv(cin, cout, k=3, s=1, p=1, d=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, p, dilation=d, bias=True), nn.LeakyReLU(0.2, True))


class Head(nn.Module):
    def __init__(self, c=32, out=8):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, c, 3, 2, 1)
        self.cnn1 = nn.Conv2d(c, c, 3, 1, 1)
        self.cnn2 = nn.Conv2d(c, c, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(c, out, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        x = x.clamp(0.0, 1.0)
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class ResConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)))
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    def __init__(self, cin, c, outc=6):
        super().__init__()
        self.conv0 = nn.Sequential(conv(cin, c // 2, 3, 2, 1), conv(c // 2, c, 3, 2, 1))
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * outc, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x, scale: float):
        """Entrées déjà réduites ; flux (pixels), masque et cartes restantes agrandis à la définition des images."""
        out = self.lastconv(self.convblock(self.conv0(x)))
        if scale != 1:
            out = F.interpolate(out, scale_factor=scale, mode="bilinear")
        flow = out[:, :4] if scale == 1 else out[:, :4] * scale
        return (flow, out[:, 4:5], out[:, 5:]) if out.shape[1] > 5 else (flow, out[:, 4:5])


def read_offsets(s: float):
    """Pixels lus par la réduction bilinéaire paire dans chaque maille de s."""
    k = int(s)
    return k // 2 - 1, k // 2


def mean4(parts):
    """Moyenne de quatre tenseurs, arrondie une seule fois (somme en fp32)."""
    p, q, r, t = [v.float() for v in parts]
    return ((p + q + r + t) * 0.25).to(parts[0].dtype)


def down(x, s: float):
    """Réduction bilinéaire par s : à partir de 4, moyenne des quatre pixels lus par pas, jamais un « Resize ».
    TensorRT for RTX 1.6.1 ne calcule l'entrée d'un « Resize » qu'aux points lus, même si une autre opération la lit
    entière (entrée du réseau, calcul par pixel) : image ou flux faux, sans erreur. Défaut absent en dessous de 4."""
    if s == 1:
        return x
    if s < 4:
        return F.interpolate(x, scale_factor=1.0 / s, mode="bilinear")
    k = int(s)
    return mean4([x[:, :, oy::k, ox::k] for oy in read_offsets(s) for ox in read_offsets(s)])


def down_time(t, s: float):
    """Carte de temps, constante, réduite par s."""
    return t if s == 1 else t[:, :, ::int(s), ::int(s)]


def warp(x, flow, s: float = 1):
    """Déformation arrière par flux en pixels (bilinéaire, bord répliqué), grille au type de x, puis réduction par s :
    à partir de 4, seuls sont déformés les quatre pixels que lit la réduction bilinéaire, rangés en hauteur."""
    b, _, h, w = x.shape
    gx = torch.linspace(-1.0, 1.0, w, dtype=x.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
    gy = torch.linspace(-1.0, 1.0, h, dtype=x.dtype).view(1, 1, h, 1).expand(b, 1, h, w)

    def grid(part):
        fx, fy = part(flow[:, 0:1]) / ((w - 1.0) / 2.0), part(flow[:, 1:2]) / ((h - 1.0) / 2.0)
        return torch.cat([part(gx) + fx, part(gy) + fy], 1)

    def sample(g):
        return F.grid_sample(x, g.permute(0, 2, 3, 1).to(x.dtype), mode="bilinear", padding_mode="border",
                             align_corners=True)

    if s < 4:
        return down(sample(grid(lambda v: v)), s)
    k = int(s)
    grids = [grid(lambda v, oy=oy, ox=ox: v[:, :, oy::k, ox::k]) for oy in read_offsets(s) for ox in read_offsets(s)]
    return mean4(sample(torch.cat(grids, 2)).chunk(4, 2))


def compact(blocks, per_image: int) -> None:
    """Poids des étages d'un IFNet adaptés à `refine` : entrées des étages suivants groupées par image (image puis
    caractéristiques, `per_image` canaux) et sorties limitées au flux et au masque (cinq cartes sur six)."""
    f = per_image - 3
    order = [0, 1, 2, *range(6, 6 + f), 3, 4, 5, *range(6 + f, 6 + 2 * f), *range(6 + 2 * f, 12 + 2 * f)]
    for i, block in enumerate(blocks):
        first, last = block.conv0[0][0], block.lastconv[0]
        if i:
            first.weight.data = first.weight.data[:, order].contiguous()
        last.weight.data = last.weight.data[:, :20].contiguous()
        last.bias.data = last.bias.data[:20].contiguous()
        last.out_channels = 20


def refine(blocks, scales, x0, x1, t, flow=None, mask=None, add_mask: bool = False):
    """Étages d'un IFNet « compact » : x0, x1 = image et caractéristiques de chaque côté. Rend le flux (pixels) et les
    logits du masque ; sans flux de départ, le premier étage part des images non déformées."""
    for block, s in zip(blocks, scales):
        if flow is None:
            parts = [down(v, s) for v in (x0[:, :3], x1[:, :3], x0[:, 3:], x1[:, 3:]) if v.shape[1]]
            flow, mask = block(torch.cat((*parts, down_time(t, s)), 1), s)
            continue
        small = flow if s == 1 else down(flow, s) / s
        x = (warp(x0, flow[:, :2], s), warp(x1, flow[:, 2:4], s), down_time(t, s), down(mask, s), small)
        fd, m = block(torch.cat(x, 1), s)
        flow, mask = flow + fd, mask + m if add_mask else m
    return flow, mask


def blend(img0, img1, flow, mask):
    """Images déformées par le flux final, mélangées par le masque."""
    mask = torch.sigmoid(mask)
    return warp(img0, flow[:, :2]) * mask + warp(img1, flow[:, 2:4]) * (1 - mask)


class Net415(nn.Module):
    """IFNet v4.15 (encodeur de caractéristiques, masque remplacé à chaque étape) ; « lite » : canaux réduits."""

    def __init__(self, scales, lite=False):
        super().__init__()
        f = 8 if lite else 16                      # caractéristiques des deux images
        c = (128, 96, 64, 48) if lite else (192, 128, 96, 64)
        self.block0 = IFBlock(7 + f, c[0])
        self.block1 = IFBlock(8 + 4 + f, c[1])
        self.block2 = IFBlock(8 + 4 + f, c[2])
        self.block3 = IFBlock(8 + 4 + f, c[3])
        self.encode = Head(16, 4) if lite else Head()
        self.scales = scales
        self.per_image = 3 + f // 2
        self.flow_only = False                     # fin séparée : flux et logits du masque, sans image

    def blocks(self):
        return [self.block0, self.block1, self.block2, self.block3]

    def compact(self):
        compact(self.blocks(), self.per_image)

    def body(self, in0, in1, f0, f1, in2):
        """Tout le réseau, caractéristiques fournies."""
        img0, img1 = in0.clamp(0.0, 1.0), in1.clamp(0.0, 1.0)
        flow, mask = refine(self.blocks(), self.scales, torch.cat((img0, f0), 1), torch.cat((img1, f1), 1), in2)
        return torch.cat((flow, mask), 1) if self.flow_only else blend(img0, img1, flow, mask)

    def forward(self, in0, in1, in2):
        return self.body(in0, in1, self.encode(in0.clamp(0.0, 1.0)), self.encode(in1.clamp(0.0, 1.0)), in2)


class Cascade415(nn.Module):
    """Deux IFNet v4.15 en cascade : réseau entier (« q ») sur les images réduites de moitié, puis étages 1 à 3 (« h »)
    sur les images reçues, à partir de son flux et de son masque agrandis. Sortie : flux et logits du masque."""

    def __init__(self, scales):
        super().__init__()
        self.q, self.h = Net415(scales), Net415(scales)
        self.q.flow_only = True
        self.scales = scales
        self.flow_only = True

    def compact(self):
        self.q.compact()
        self.h.compact()

    def forward(self, in0, in1, in2):
        coarse = F.interpolate(self.q(down(in0, 2), down(in1, 2), down_time(in2, 2)), scale_factor=2.0, mode="bilinear")
        img0, img1, n = in0.clamp(0.0, 1.0), in1.clamp(0.0, 1.0), self.h
        flow, mask = refine(n.blocks()[1:], self.scales[1:], torch.cat((img0, n.encode(img0)), 1),
                            torch.cat((img1, n.encode(img1)), 1), in2, coarse[:, :4] * 2.0, coarse[:, 4:5])
        return torch.cat((flow, mask), 1)


class Net46(nn.Module):
    """IFNet v4.6 (sans encodeur, masque cumulé d'une étape à l'autre)."""

    def __init__(self, scales):
        super().__init__()
        self.block0 = IFBlock(7, 192)
        self.block1 = IFBlock(8 + 4, 128)
        self.block2 = IFBlock(8 + 4, 96)
        self.block3 = IFBlock(8 + 4, 64)
        self.scales = scales

    def blocks(self):
        return [self.block0, self.block1, self.block2, self.block3]

    def compact(self):
        compact(self.blocks(), 3)

    def forward(self, in0, in1, in2):
        img0, img1 = in0.clamp(0.0, 1.0), in1.clamp(0.0, 1.0)
        return blend(img0, img1, *refine(self.blocks(), self.scales, img0, img1, in2, add_mask=True))


class Net425(nn.Module):
    """IFNet v4.25 : cinq étages (échelles 16 à 1), caractéristiques transmises d'un étage à l'autre ;
    « heavy » : canaux doublés."""

    def __init__(self, scales, heavy=False):
        super().__init__()
        k = 2 if heavy else 1
        c = (192 * k, 128 * k, 96 * k, 64 * k, 32 * k)
        self.block0 = IFBlock(7 + 8, c[0], outc=13)
        self.block1 = IFBlock(8 + 4 + 8 + 8, c[1], outc=13)
        self.block2 = IFBlock(8 + 4 + 8 + 8, c[2], outc=13)
        self.block3 = IFBlock(8 + 4 + 8 + 8, c[3], outc=13)
        self.block4 = IFBlock(8 + 4 + 8 + 8, c[4], outc=13)
        self.encode = Head(16, 4)
        self.scales = scales

    def forward(self, in0, in1, in2):
        img0, img1, t = in0.clamp(0.0, 1.0), in1.clamp(0.0, 1.0), in2
        f0, f1 = self.encode(img0), self.encode(img1)
        blocks = [self.block0, self.block1, self.block2, self.block3, self.block4]
        wi0, wi1, flow, mask, feat = img0, img1, None, None, None
        for i in range(5):
            if flow is None:
                flow, mask, feat = blocks[i](down(torch.cat((img0, img1, f0, f1, t), 1), self.scales[i]), self.scales[i])
            else:
                wf0, wf1 = warp(f0, flow[:, :2]), warp(f1, flow[:, 2:4])
                x = down(torch.cat((wi0, wi1, wf0, wf1, t, mask, feat), 1), self.scales[i])
                fd, mask, feat = blocks[i](torch.cat((x, down(flow, self.scales[i]) / self.scales[i]), 1), self.scales[i])
                flow = flow + fd
            wi0, wi1 = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
        mask = torch.sigmoid(mask)
        return wi0 * mask + wi1 * (1 - mask)


ARCHS = {
    "rife-v4.6": Net46,
    "rife-v4.15": Net415,
    "rife-v4.15-mvo1": Net415,              # RIFE v4.15 affiné par Muxiveo (même architecture)
    "rife-v4.15-mvo2": Net415,              # mvo1 réappris pour une fin bicubique (fin séparée)
    "rife-v4.15-mvo2-extreme": Cascade415,  # mouvements extrêmes
    "rife-v4.15-lite": lambda scales: Net415(scales, lite=True),
    "rife-v4.25": Net425,
    "rife-v4.25-heavy": lambda scales: Net425(scales, heavy=True),
}
# Échelles des flux par étage (mode normal) ; « -uhd » : échelles doublées.
SCALES = {"rife-v4.25": [16.0, 8.0, 4.0, 2.0, 1.0], "rife-v4.25-heavy": [16.0, 8.0, 4.0, 2.0, 1.0]}


class Body415(nn.Module):
    """Corps d'IFNet v4.15 : caractéristiques f0, f1 fournies (Net415.forward après l'encodeur)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, in0, in1, f0, f1, in2):
        return self.net.body(in0, in1, f0, f1, in2)


class Head415(nn.Module):
    """Encodeur d'IFNet v4.15 seul : caractéristiques d'une image (bornée à [0, 1] comme dans Net415.forward)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, in0):
        return self.net.encode(in0.clamp(0.0, 1.0))


def fetch_weights(name: str, info: dict, weights_dir: Path) -> Path:
    path = weights_dir / Path(info["url"]).name
    if not path.is_file():
        weights_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(info["url"], timeout=120) as resp:  # nosec B310 — URL GitHub épinglée
            path.write_bytes(resp.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != info["sha256"]:
        raise SystemExit(f"{name} : SHA-256 inattendu ({digest})")
    return path


def load_net(name: str, weights: Path, scales, flow_only: bool = False):
    net = ARCHS[name](scales).eval()
    ckpt = torch.load(weights, map_location="cpu")
    state = {k.replace("module.", ""): v for k, v in ckpt.items() if "teacher" not in k and "caltime" not in k}
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing:
        raise SystemExit(f"{name} : poids manquants {missing}")
    if flow_only:
        net.flow_only = True
    if hasattr(net, "compact"):
        net.compact()
    return net


def check_reductions(path: Path) -> None:
    """Refuse et efface un graphe qui réduit de 4 ou plus par « Resize » : TensorRT for RTX 1.6.1 le calcule faux (voir `down`)."""
    graph = onnx.load(str(path)).graph
    values = {i.name: i for i in graph.initializer}
    values.update((n.output[0], n.attribute[0].t) for n in graph.node if n.op_type == "Constant")
    for node in graph.node:
        if node.op_type != "Resize":
            continue
        scales = values.get(node.input[2]) if len(node.input) > 2 else None
        if scales is None or min(onnx.numpy_helper.to_array(scales), default=0.0) <= 0.25:
            path.unlink()
            raise SystemExit(f"{path.name} : réduction « Resize » de 4 ou plus, ou d'échelle inconnue ({node.name})")


def export_split(name: str, weights: Path, uhd: bool, out_dir: Path, with_head: bool,
                 flow_only: bool = False) -> None:
    """Encodeur et corps séparés (familles v4.15) ; composition vérifiée identique au modèle complet (fp32)."""
    scales = SCALES.get(name, [8.0, 4.0, 2.0, 1.0])
    if uhd:
        scales = [2 * s for s in scales]
    net = load_net(name, weights, scales, flow_only)
    head, body = Head415(net), Body415(net)
    g = torch.Generator().manual_seed(0)
    a, b = torch.rand(1, 3, 128, 192, generator=g), torch.rand(1, 3, 128, 192, generator=g)
    t = torch.full((1, 1, 128, 192), 0.4)
    with torch.no_grad():
        ref, split = net(a, b, t), body(a, b, head(a), head(b), t)
    if not torch.equal(ref, split):
        raise SystemExit(f"{name} : encodeur + corps différent du modèle complet ({(ref - split).abs().max():.3g})")
    head, body = head.half(), body.half()
    size = 256
    x = torch.rand(1, 3, size, size).half()
    if with_head:
        path = out_dir / f"{name}-head.onnx"
        torch.onnx.export(head, (x,), str(path), input_names=["in0"], output_names=["f0"], opset_version=17, dynamo=False,
                          dynamic_axes={n: {2: "h", 3: "w"} for n in ("in0", "f0")})
        print(f"{path.name} : {path.stat().st_size / 1e6:.1f} Mo", flush=True)
    f = head(x)
    args = (x, torch.rand(1, 3, size, size).half(), f, f.clone(), torch.full((1, 1, size, size), 0.5).half())
    path = out_dir / f"{name}{'-uhd' if uhd else ''}-body.onnx"
    torch.onnx.export(body, args, str(path), input_names=["in0", "in1", "f0", "f1", "in2"], output_names=["out0"],
                      opset_version=17, dynamo=False,
                      dynamic_axes={n: {2: "h", 3: "w"} for n in ("in0", "in1", "f0", "f1", "in2", "out0")})
    check_reductions(path)
    print(f"{path.name} : {path.stat().st_size / 1e6:.1f} Mo", flush=True)


def export(name: str, weights: Path, uhd: bool, out_path: Path, flow_only: bool = False) -> None:
    scales = SCALES.get(name, [8.0, 4.0, 2.0, 1.0])
    if uhd:
        scales = [2 * s for s in scales]
    net = load_net(name, weights, scales, flow_only).half()
    size = 256
    args = (torch.rand(1, 3, size, size).half(), torch.rand(1, 3, size, size).half(), torch.full((1, 1, size, size), 0.5).half())
    torch.onnx.export(net, args, str(out_path), input_names=["in0", "in1", "in2"], output_names=["out0"],
                      opset_version=17, dynamo=False,
                      dynamic_axes={n: {2: "h", 3: "w"} for n in ("in0", "in1", "in2", "out0")})
    check_reductions(out_path)
    print(f"{out_path.name} : {out_path.stat().st_size / 1e6:.1f} Mo", flush=True)


def main() -> None:
    weights_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
    for name, info in manifest["weights"].items():
        weights = fetch_weights(name, info, weights_dir)
        flow_only = info.get("output") == "flow"
        target = out_dir / "flow" if flow_only else out_dir
        target.mkdir(exist_ok=True)
        for variant in info.get("variants", manifest["variants"]):
            export(name, weights, variant == "-uhd", target / f"{name}{variant}.onnx", flow_only)
            if ARCHS[name] is Net415 or name == "rife-v4.15-lite":
                export_split(name, weights, variant == "-uhd", target, with_head=variant == "", flow_only=flow_only)


if __name__ == "__main__":
    main()
