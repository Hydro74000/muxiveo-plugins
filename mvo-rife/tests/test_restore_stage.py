"""Restauration (R2) de bout en bout dans le binaire : nombre de trames, déterminisme, ordre des niveaux, tramage 8 bits,
cumul avec l'interpolation.

Exige le binaire (``MUXIVEO_RIFE_BIN`` ou PATH), un GPU Vulkan et les graphes de restauration (``MUXIVEO_RESTORE_MODELS`` :
dossier contenant r2_flow.ncnn.* et r2_body.ncnn.*) ; ignorés sinon.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

RIFE_BIN = os.environ.get("MUXIVEO_RIFE_BIN") or shutil.which("muxiveo-rife") or ""
MODELS = os.environ.get("MUXIVEO_RESTORE_MODELS", "")
W, H, N = 320, 192, 30


def _ready() -> bool:
    if not RIFE_BIN or not Path(RIFE_BIN).is_file() or not MODELS or not (Path(MODELS) / "r2_body.ncnn.param").is_file():
        return False
    gpus = subprocess.run([RIFE_BIN, "--list-gpus"], capture_output=True, text=True, timeout=60)
    return gpus.returncode == 0 and bool(json.loads(gpus.stdout or "{}").get("gpus"))


pytestmark = pytest.mark.skipif(not _ready(), reason="binaire, GPU Vulkan et graphes de restauration requis")


def _source() -> bytes:
    """Dégradé lent qui défile + grain gaussien indépendant par image (10 bits, 4:2:0, plage limitée)."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:H, 0:W]
    out = [b"YUV4MPEG2 W%d H%d F24:1 Ip A1:1 C420p10 XYSCSS=420P10\n" % (W, H)]
    for t in range(N):
        base = 200 + 500 * (xx + 2 * t) / W + 60 * np.sin(yy / 17.0)
        y = np.clip(np.rint(base + rng.normal(0, 6, base.shape)), 64, 940).astype("<u2")
        c = np.full((H // 2, W // 2), 512, "<u2")
        out.append(b"FRAME\n" + y.tobytes() + c.tobytes() + c.tobytes())
    return b"".join(out)


def _run(src: bytes, *args: str) -> tuple[list[np.ndarray], str]:
    r = subprocess.run([RIFE_BIN, "--matrix", "bt709", "--chroma-loc", "left", "--restore-model", MODELS, *args],
                       input=src, capture_output=True, timeout=600)
    assert r.returncode == 0, r.stderr.decode()[-500:]
    data = r.stdout
    frames, i = [], data.index(b"\n") + 1
    size = (W * H + 2 * (W // 2) * (H // 2)) * 2
    while i < len(data):
        j = data.index(b"\n", i) + 1
        frames.append(np.frombuffer(data[j:j + size], "<u2").astype(np.int32))
        i = j + size
    return frames, r.stderr.decode()


def _grain(frames: list[np.ndarray], src: list[np.ndarray]) -> float:
    """Écart type du résidu image − moyenne temporelle de la source (grain restant), sur la luma."""
    mean = np.mean([f[: W * H] for f in src], 0)
    return float(np.mean([np.std(f[: W * H] - mean) for f in frames]))


def test_restore_alone_levels_and_determinism():
    src_bytes = _source()
    leger, log = _run(src_bytes, "--factor", "1", "--restore", "leger")
    fort, _ = _run(src_bytes, "--factor", "1", "--restore", "fort")
    fort2, _ = _run(src_bytes, "--factor", "1", "--restore", "fort")
    assert len(leger) == len(fort) == N
    assert all(np.array_equal(a, b) for a, b in zip(fort, fort2))  # déterministe, tramage compris
    raw = []
    data = src_bytes
    i = data.index(b"\n") + 1
    size = (W * H + 2 * (W // 2) * (H // 2)) * 2
    while i < len(data):
        j = data.index(b"\n", i) + 1
        raw.append(np.frombuffer(data[j:j + size], "<u2").astype(np.int32))
        i = j + size
    g_src, g_leger, g_fort = _grain(raw, raw), _grain(leger, raw), _grain(fort, raw)
    assert g_fort < g_leger <= g_src * 1.01  # Fort retire davantage de grain que Léger
    assert "restauration :" in log and "plan(s)" in log


def test_restore_dither_8bit_and_interpolation():
    src_bytes = _source()
    out8, _ = _run(src_bytes, "--factor", "1", "--restore", "auto", "--restore-dither", "8")
    assert all(np.all(f % 4 == 0) for f in out8)  # codes 8 bits exacts (× 4)
    alone, _ = _run(src_bytes, "--factor", "1", "--restore", "auto")
    both, log = _run(src_bytes, "--factor", "2", "--restore", "auto")
    assert len(both) == 2 * N
    assert all(np.array_equal(both[2 * i], alone[i]) for i in range(N))  # trames d'origine = trames restaurées
    assert "done in=%d out=%d" % (N, 2 * N) in log


def test_single_dither_when_the_output_is_reduced():
    """--output-depth 8 : réduction et bruit à l'écriture seulement, jamais avant l'interpolation."""
    src_bytes = _source()
    refused = subprocess.run([RIFE_BIN, "--factor", "2", "--restore", "auto", "--restore-dither", "8", "--output-depth", "8"],
                             input=src_bytes, capture_output=True, timeout=300, check=False)
    assert refused.returncode != 0 and "--output-depth 8" in refused.stderr.decode()
    accepted = subprocess.run([RIFE_BIN, "--factor", "1", "--restore", "auto", "--restore-model", MODELS, "--output-depth", "8"],
                              input=src_bytes, capture_output=True, timeout=300, check=False)
    assert accepted.returncode == 0 and "tramage non" in accepted.stderr.decode()


TRT_PLUGIN = os.environ.get("MUXIVEO_RIFE_TRT_PLUGIN", "")


@pytest.mark.skipif(not TRT_PLUGIN or not (Path(MODELS) / "r2_body.onnx").is_file(),
                    reason="plugin TensorRT (MUXIVEO_RIFE_TRT_PLUGIN) et graphes ONNX de restauration requis")
def test_restore_tensorrt_matches_vulkan(tmp_path):
    src_bytes = _source()
    vk, _ = _run(src_bytes, "--factor", "1", "--restore", "auto", "--restore-dither", "off", "--backend", "vulkan")
    trt, log = _run(src_bytes, "--factor", "1", "--restore", "auto", "--restore-dither", "off", "--trt-plugin", TRT_PLUGIN,
                    "--trt-cache", str(tmp_path), "--backend", "tensorrt")
    assert "TensorRT" in log and len(trt) == N
    y = np.stack([f[: W * H] for f in trt]).astype(np.float64) - np.stack([f[: W * H] for f in vk])
    assert 10 * np.log10(1023 ** 2 / max(np.mean(y ** 2), 1e-9)) > 60  # mêmes graphes : écarts d'arrondi fp16 seulement


@pytest.mark.skipif(not TRT_PLUGIN or not (Path(MODELS) / "r2_body.onnx").is_file(),
                    reason="plugin TensorRT (MUXIVEO_RIFE_TRT_PLUGIN) et graphes ONNX de restauration requis")
def test_restore_tensorrt_aligns_wide_images_like_vulkan(tmp_path):
    """Image large : positions du flux optique au-delà de la colonne 512, fausses de 0,25 px en demi-précision."""
    w, h, n = 2560, 320, 14
    rng = np.random.default_rng(5)
    scene = np.kron(rng.uniform(150, 700, (h // 8 + 1, w // 8 + 16)), np.ones((8, 8)))
    for axis in (0, 1):
        scene = sum(np.roll(scene, k, axis) for k in range(-3, 4)) / 7
    src = [b"YUV4MPEG2 W%d H%d F24:1 Ip A1:1 C420p10 XYSCSS=420P10\n" % (w, h)]
    for t in range(n):
        y = scene[:h, 3 * t:w + 3 * t] + rng.normal(0, 6, (h, w))
        src.append(b"FRAME\n" + np.clip(np.rint(y), 64, 940).astype("<u2").tobytes() + np.full(w * h // 2, 512, "<u2").tobytes())
    lumas, dosages = [], []
    for extra in (("--backend", "vulkan"), ("--trt-plugin", TRT_PLUGIN, "--trt-cache", str(tmp_path), "--backend", "tensorrt")):
        r = subprocess.run([RIFE_BIN, "--matrix", "bt709", "--chroma-loc", "left", "--restore-model", MODELS, "--factor", "1",
                            "--restore", "moyen", "--restore-dither", "off", *extra], input=b"".join(src), capture_output=True,
                           timeout=600)
        assert r.returncode == 0, r.stderr.decode()[-500:]
        body = np.frombuffer(r.stdout[r.stdout.index(b"\n") + 1:], np.uint8).reshape(n, -1)[:, 6:6 + 2 * w * h]
        lumas.append(np.frombuffer(body.tobytes(), "<u2").astype(np.float64))
        dosages.append(float(r.stderr.decode().split("rapport ")[1].split()[0]))
    assert abs(dosages[0] - dosages[1]) < 0.02 * dosages[0]
    assert 10 * np.log10(1023 ** 2 / np.mean((lumas[0] - lumas[1]) ** 2)) > 68


def _two_shots() -> bytes:
    """Deux plans : le dégradé granuleux, puis le même nettement plus clair et inversé (coupe à l'image N // 2)."""
    src = _source()
    i = src.index(b"\n") + 1
    size = (W * H + 2 * (W // 2) * (H // 2)) * 2
    out = [src[:i]]
    for t in range(N):
        j = i + t * (size + 6)
        frame = np.frombuffer(src[j + 6:j + 6 + size], "<u2").copy()
        if t >= N // 2:
            frame[: W * H] = np.clip(1004 - frame[: W * H] + 150, 64, 940)
        out.append(b"FRAME\n" + frame.tobytes())
    return b"".join(out)


def test_frame_statistics_follow_restoration_cuts(tmp_path):
    src = _two_shots()
    for factor, cut in (("1", N // 2), ("2", N)):
        stats = tmp_path / f"s{factor}.jsonl"
        frames, log = _run(src, "--factor", factor, "--restore", "auto", "--transfer", "pq", "--frame-statistics", str(stats))
        lines = [json.loads(line) for line in stats.read_text().splitlines()]
        records = [line for line in lines if "frame" in line]
        assert len(records) == len(frames) == N * int(factor)
        assert [r["frame"] for r in records if r["scene_start"]] == [0, cut]
        assert [(s["scene_first"], s["frames"]) for s in lines if "scene_first" in s] == [(0, cut), (cut, len(frames) - cut)]
        assert "2 plan(s)" in log


def test_source_statistics_precede_restoration(tmp_path):
    src = _source()
    restored, source, plain = tmp_path / "r.jsonl", tmp_path / "s.jsonl", tmp_path / "p.jsonl"
    _run(src, "--factor", "1", "--restore", "fort", "--transfer", "pq", "--frame-statistics", str(restored),
         "--source-statistics", str(source))
    subprocess.run([RIFE_BIN, "--factor", "1", "--matrix", "bt709", "--chroma-loc", "left", "--transfer", "pq", "--quiet",
                    "--frame-statistics", str(plain)], input=src, capture_output=True, check=True, timeout=120)
    frames = lambda path: [json.loads(line) for line in path.read_text().splitlines() if '"frame"' in line]  # noqa: E731
    assert [f["max_nits"] for f in frames(source)] == [f["max_nits"] for f in frames(plain)]
    assert max(max(f["max_nits"]) for f in frames(restored)) < max(max(f["max_nits"]) for f in frames(source))


def _detailed(grain: float) -> bytes:
    """Damier fin qui défile (détail stable d'une image à l'autre) + grain gaussien indépendant (10 bits, 4:2:0)."""
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:H, 0:W]
    out = [b"YUV4MPEG2 W%d H%d F24:1 Ip A1:1 C420p10 XYSCSS=420P10\n" % (W, H)]
    for t in range(N):
        base = 400 + 120 * (((xx + t) // 3 + yy // 3) % 2) + 80 * np.sin(yy / 11.0)
        y = np.clip(np.rint(base + rng.normal(0, grain, base.shape)), 64, 940).astype("<u2")
        c = np.full((H // 2, W // 2), 512, "<u2")
        out.append(b"FRAME\n" + y.tobytes() + c.tobytes() + c.tobytes())
    return b"".join(out)


def _hf(y: np.ndarray) -> float:
    """Énergie moyenne du passe-haut 3 × 3 (y − flou 1-2-1) de la luma."""
    img = y[: W * H].reshape(H, W).astype(np.float64)
    p = np.pad(img, 1, mode="edge")
    k = np.array([1.0, 2.0, 1.0]) / 4.0
    b = sum(k[i] * p[i:i + H, 1:-1] for i in range(3))
    b = sum(k[i] * np.pad(b, ((0, 0), (1, 1)), mode="edge")[:, i:i + W] for i in range(3))
    return float(np.mean(np.abs(img - b)))


def test_restore_sharpen_luma_only_and_bounded():
    src = _detailed(8.0)
    plain, _ = _run(src, "--factor", "1", "--restore", "fort")
    zero, _ = _run(src, "--factor", "1", "--restore", "fort", "--restore-sharpen", "0")
    sharp, log = _run(src, "--factor", "1", "--restore", "fort", "--restore-sharpen", "1")
    assert "contre-accentuage" in log and len(sharp) == N
    assert all(np.array_equal(a, b) for a, b in zip(plain, zero))  # force 0 = sans contre-accentuage
    assert all(np.array_equal(a[W * H:], b[W * H:]) for a, b in zip(plain, sharp))  # chroma intacte
    assert any(not np.array_equal(a[: W * H], b[: W * H]) for a, b in zip(plain, sharp))
    assert np.mean([_hf(f) for f in sharp]) > np.mean([_hf(f) for f in plain])  # détail rendu
    sharp2, _ = _run(src, "--factor", "1", "--restore", "fort", "--restore-sharpen", "1")
    assert all(np.array_equal(a, b) for a, b in zip(sharp, sharp2))  # déterministe


def test_restore_sharpen_needs_removed_detail():
    # source sans grain : sur les images que le dosage rend telles quelles (part réinjectée 1), le contre-accentuage n'a
    # rien à rendre, même sur les arêtes du damier où la référence temporelle s'écarte de l'image
    src = _grain_then_clean(0.0, 0)
    plain, _ = _run(src, "--factor", "1", "--restore", "auto", "--restore-dither", "off")
    sharp, _ = _run(src, "--factor", "1", "--restore", "auto", "--restore-dither", "off", "--restore-sharpen", "2")
    raw = []
    i = src.index(b"\n") + 1
    size = (W * H + 2 * (W // 2) * (H // 2)) * 2
    while i < len(src):
        j = src.index(b"\n", i) + 1
        raw.append(np.frombuffer(src[j:j + size], "<u2").astype(np.int32))
        i = j + size
    untouched = [t for t in range(N) if np.array_equal(plain[t], raw[t])]
    assert untouched  # images rendues telles quelles
    # part réinjectée un peu inférieure à 1 : image égale à la source à l'arrondi près, un code d'écart sur quelques pixels
    change = [np.abs(sharp[t] - plain[t]) for t in untouched]
    assert all(d.max() <= 1 and np.mean(d > 0) < 0.005 for d in change)
    assert any(d.max() == 0 for d in change)

def _grain_then_clean(grain: float, clean: int) -> bytes:
    """Un seul plan : dégradé et damier qui défilent, grain gaussien puis `clean` dernières images sans grain (fin de plan
    propre)."""
    rng = np.random.default_rng(9)
    yy, xx = np.mgrid[0:H, 0:W]
    out = [b"YUV4MPEG2 W%d H%d F24:1 Ip A1:1 C420p10 XYSCSS=420P10\n" % (W, H)]
    for t in range(N):
        # moitié gauche : dégradé lent (aplats où se mesure le grain) ; moitié droite : damier fin (détail)
        base = np.where(xx < W // 2, 200 + 500 * (xx + 2 * t) / W + 60 * np.sin(yy / 17.0),
                        400 + 120 * (((xx + t) // 3 + yy // 3) % 2))
        sigma = grain if t < N - clean else 0.0
        y = np.clip(np.rint(base + rng.normal(0, sigma, base.shape)), 64, 940).astype("<u2")
        c = np.full((H // 2, W // 2), 512, "<u2")
        out.append(b"FRAME\n" + y.tobytes() + c.tobytes() + c.tobytes())
    return b"".join(out)


def test_restore_never_goes_beyond_the_source():
    # égalisation par image : une image au résidu bien plus faible que le plan recevait plus que l'écart source − sortie
    # (part × égalisation jusqu'à 6,8 sur un film réel : points saturés). Plafonnée à 1, chaque pixel reste entre l'image
    # débruitée et la source : à même sortie du réseau, un niveau plus léger ne s'écarte jamais plus de la source qu'un
    # niveau plus fort (écart = (1 − part) × |source − sortie|, part croissante avec le niveau)
    src = _grain_then_clean(3.0, 8)
    leger, _ = _run(src, "--factor", "1", "--restore", "leger", "--restore-dither", "off")
    fort, _ = _run(src, "--factor", "1", "--restore", "fort", "--restore-dither", "off")
    raw = []
    i = src.index(b"\n") + 1
    size = (W * H + 2 * (W // 2) * (H // 2)) * 2
    while i < len(src):
        j = src.index(b"\n", i) + 1
        raw.append(np.frombuffer(src[j:j + size], "<u2").astype(np.int32))
        i = j + size
    for a, b, r in zip(leger, fort, raw):
        assert np.all(np.abs(a - r) <= np.abs(b - r) + 1)  # arrondis


def test_upstream_cut_is_obeyed_by_restoration_and_interpolation(tmp_path):
    """Début de plan annoncé au milieu d'un défilement continu : aucune voisine prise de l'autre côté, aucune image mêlée."""
    head, *frames = _source().split(b"FRAME\n")
    data = lambda marked: head + b"".join((b"FRAME XMVOCUT\n" if marked and i == 15 else b"FRAME\n") + f for i, f in enumerate(frames))  # noqa: E731
    args = ("--factor", "2", "--restore", "fort", "--scene-marks")
    plain, marked = _run(data(False), *args)[0], _run(data(True), *args)[0]
    assert len(plain) == len(marked) == 2 * N
    assert np.array_equal(marked[29], marked[28]) and not np.array_equal(plain[29], plain[28])
    # seuil nul : marque transmise à sa place, jamais obéie, ni par les images ni par les statistiques
    scenes, outputs = [], []
    for name, source in (("sans", data(False)), ("avec", data(True))):
        stats = tmp_path / f"{name}.jsonl"
        out = subprocess.run([RIFE_BIN, "--matrix", "bt2020nc", "--chroma-loc", "left", "--restore-model", MODELS, *args, "--scene-threshold", "0",
                              "--transfer", "pq", "--frame-statistics", str(stats)], input=source, capture_output=True, timeout=600)
        assert out.returncode == 0, out.stderr.decode()[-500:]
        outputs.append(out.stdout.replace(b"FRAME XMVOCUT\n", b"FRAME\n"))
        scenes.append(stats.read_text())
    size = (W * H * 3 // 2) * 2
    header = out.stdout.index(b"\n") + 1
    assert out.stdout.index(b"FRAME XMVOCUT\n", header + 100) == header + 14 + size + 29 * (6 + size)
    assert outputs[0] == outputs[1] and scenes[0] == scenes[1]
    # plan coupé en deux : la première moitié ne dépend plus de la seconde
    alone = _run(head + b"".join(b"FRAME\n" + f for f in frames[:15]), *args)[0]
    assert np.array_equal(marked[28], alone[28]) and not np.array_equal(plain[28], alone[28])


def _woven(order: list[int], grain: float) -> tuple[bytes, list[np.ndarray], list[np.ndarray]]:
    """Tissu fin (période 5 px, ± 3 codes, moitié gauche) qui défile de 1 px par image, sous un grain indépendant."""
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    weave = [3 * np.sin(2 * np.pi * (xx + t) / 5) * np.sin(2 * np.pi * yy / 5) * ((xx + t) < W // 2) for t in range(N)]
    clean = [400 + 80 * np.sin((xx + t) / 60.0) + weave[t] for t in range(N)]
    noisy = [np.clip(np.rint(c + rng.normal(0, grain, c.shape)), 64, 940).astype("<u2") for c in clean]
    c = np.full((H // 2, W // 2), 512, "<u2").tobytes()
    head = b"YUV4MPEG2 W%d H%d F24:1 Ip A1:1 C420p10 XYSCSS=420P10\n" % (W, H)
    return head + b"".join(b"FRAME\n" + noisy[t].tobytes() + c + c for t in order), [clean[t] for t in order], [weave[t] for t in order]


@pytest.mark.parametrize("order", [list(range(N)), [t - (t % 5 == 4) for t in range(N)]], ids=["normales", "doublees"])
def test_fine_weave_comes_back_without_grain(order):
    """Trame fine effacée par le réseau rendue d'après les voisines, sans retour du grain, même si une image est doublée."""
    src, clean, weave = _woven(order, 5.0)
    fabric, plain = (slice(24, -24), slice(16, W // 2 - 48)), (slice(24, -24), slice(W // 2 + 16, W - 16))
    kept, left = {}, {}
    for check in ("off", "on"):
        out, _ = _run(src, "--factor", "1", "--restore", "total", "--restore-check", check)
        y = [out[t][: W * H].reshape(H, W) for t in range(N)]
        middle = range(8, N - 8)
        kept[check] = np.mean([(y[t][fabric] * weave[t][fabric]).sum() / (weave[t][fabric] ** 2).sum() for t in middle])
        left[check] = np.mean([np.std((y[t] - clean[t])[plain]) for t in middle])
    assert kept["on"] > kept["off"] + 0.1
    assert left["on"] < left["off"] + 0.1


def test_letterbox_bars_and_bounds_follow_the_source():
    """Bandes noires recopiées, luma jamais hors des valeurs de la source alentour (12 px)."""
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    frames, src = [], [b"YUV4MPEG2 W%d H%d F24:1 Ip A1:1 C420p10 XYSCSS=420P10\n" % (W, H)]
    for t in range(N):
        y = 700 + 60 * np.sin((xx + 2 * t) / 40) + rng.normal(0, 6, xx.shape)
        y[:32] = y[-32:] = 64
        frames.append(np.rint(y).astype("<u2"))
        src.append(b"FRAME\n" + frames[-1].tobytes() + np.full(2 * (H // 2) * (W // 2), 512, "<u2").tobytes())
    out, _ = _run(b"".join(src), "--factor", "1", "--restore", "total", "--restore-dither", "off")
    for t in range(8, N - 8):
        y = out[t][: W * H].reshape(H, W)
        assert (y[:28] == 64).all() and (y[-28:] == 64).all()
        assert y[36:-36].max() <= frames[t].max() + 1 and y[36:-36].min() >= frames[t][32:-32].min() - 1
        assert abs(y[32:36].mean() - frames[t][32:36].mean()) < 2.0


@pytest.mark.parametrize("dither, black, white", [("off", 64, 940), ("auto", 64, 940), ("8", 64, 940)])
def test_compensation_never_leaves_the_nominal_range(dither, black, white):
    """Traits noirs et blancs purs sous le grain : ni la compensation ni le tramage ne sortent de 64–940."""
    rng = np.random.default_rng(6)
    yy, xx = np.mgrid[0:H, 0:W]
    src = [b"YUV4MPEG2 W%d H%d F24:1 Ip A1:1 C420p10 XYSCSS=420P10\n" % (W, H)]
    for _ in range(N):
        y = np.where(xx % 24 < 3, 64, np.where(yy % 24 < 3, 940, 420)) + rng.normal(0, 14, xx.shape)
        src.append(b"FRAME\n" + np.rint(y).clip(64, 940).astype("<u2").tobytes() + np.full(2 * (H // 2) * (W // 2), 512, "<u2").tobytes())
    out, _ = _run(b"".join(src), "--factor", "1", "--restore", "total", "--restore-dither", dither, "--restore-sharpen", "2")
    luma = np.stack([f[: W * H] for f in out])
    assert luma.min() >= black and luma.max() <= white
