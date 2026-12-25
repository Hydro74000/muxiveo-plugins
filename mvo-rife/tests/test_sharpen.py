"""Netteté (``--sharpen``) et réduction unique à l'écriture (``--output-depth 8``, ``--work-depth 16``), face à l'oracle ``sharpen_oracle``.

GPU Vulkan (ou llvmpipe) requis. Binaire : ``MUXIVEO_RIFE_BIN`` ou ``muxiveo-rife`` dans le PATH ; ignorés sinon.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

try:
    import sharpen_oracle as oracle
except ModuleNotFoundError as missing:   # scipy : seuls les tests confrontés à l'oracle en dépendent
    if missing.name != "scipy":
        raise
    oracle = None
needs_oracle = pytest.mark.skipif(oracle is None, reason="scipy requis par l'oracle")

RIFE_BIN = os.environ.get("MUXIVEO_RIFE_BIN") or shutil.which("muxiveo-rife") or ""


def _supported() -> bool:
    if not RIFE_BIN or not Path(RIFE_BIN).is_file():
        return False
    caps = subprocess.run([RIFE_BIN, "--capabilities"], capture_output=True, text=True, timeout=60)
    if "sharpen" not in json.loads(caps.stdout or "{}").get("options", []):
        return False
    gpus = subprocess.run([RIFE_BIN, "--list-gpus"], capture_output=True, text=True, timeout=60)
    return gpus.returncode == 0 and bool(json.loads(gpus.stdout or "{}").get("gpus"))


pytestmark = pytest.mark.skipif(not _supported(), reason="muxiveo-rife avec --sharpen et GPU Vulkan requis")
Planes = tuple[np.ndarray, np.ndarray, np.ndarray]


def _y4m(frames: list[Planes], depth: int) -> bytes:
    h, w = frames[0][0].shape
    dtype = "<u2" if depth > 8 else "u1"
    out = [f"YUV4MPEG2 W{w} H{h} F24:1 Ip A1:1 {'C420p%d XYSCSS=420P%d' % (depth, depth) if depth > 8 else 'C420mpeg2'}\n".encode()]
    for planes in frames:
        out.append(b"FRAME\n" + b"".join(p.astype(dtype).tobytes() for p in planes))
    return b"".join(out)


def _frames(data: bytes, w: int, h: int, depth: int) -> tuple[bytes, list[Planes]]:
    head, _, rest = data.partition(b"\n")
    dtype, size = ("<u2", 2) if depth > 8 else ("u1", 1)
    cw, ch = (w + 1) // 2, (h + 1) // 2
    n, c = w * h, cw * ch
    step = 6 + (n + 2 * c) * size
    assert len(rest) % step == 0
    out = []
    for i in range(0, len(rest), step):
        a = np.frombuffer(rest[i + 6:i + step], dtype)
        out.append((a[:n].reshape(h, w), a[n:n + c].reshape(ch, cw), a[n + c:].reshape(ch, cw)))
    return head, out


def _run(frames: list[Planes], depth: int, *args: str, code: int = 0) -> subprocess.CompletedProcess:
    r = subprocess.run([RIFE_BIN, "--matrix", "bt2020nc", "--quiet", *args], input=_y4m(frames, depth), capture_output=True,
                       timeout=300)
    assert r.returncode == code, r.stderr.decode()
    return r


def _pattern(w: int, h: int, depth: int, full: bool, seed: int = 0, shift: float = 0.0) -> Planes:
    """Contours doux de plusieurs orientations, grain léger, aplats, zones proches du noir et du blanc, chroma vive."""
    rng = np.random.default_rng(seed)
    top = (1 << depth) - 1
    lo, hi = (0, top) if full else (64 * top // 1023, 940 * top // 1023)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    x = x + shift
    v = 0.5 + 0.28 * np.tanh(3 * np.sin(x / 9)) * (y < h / 2) + 0.28 * np.tanh(3 * np.sin((x + 2 * y) / 13)) * (y >= h / 2)
    v += np.where((x // 96 + y // 96) % 3 == 0, 0.25, 0.0) - np.where((x // 96 + y // 96) % 3 == 1, 0.2, 0.0)
    v += rng.normal(0, 0.004, v.shape)
    luma = np.clip(np.rint(lo + np.clip(v, 0, 1) * (hi - lo)), lo, hi).astype(np.int64)
    cy, cx = np.mgrid[0:(h + 1) // 2, 0:(w + 1) // 2]
    mid, amp = (top + 1) // 2, (top + 1) * 3 // 8
    u = np.clip(np.rint(mid + amp * np.sin(cx / 17) * np.cos(cy / 23)), 0, top).astype(np.int64)
    c = np.clip(np.rint(mid + amp * np.cos(cx / 29 + cy / 19)), 0, top).astype(np.int64)
    return luma, u, c


@needs_oracle
@pytest.mark.parametrize("w,h,depth,full,siting,k", [
    (640, 360, 10, False, "topleft", 1.0),
    (640, 360, 10, False, "left", 3.0),
    (322, 1102, 10, True, "center", 2.0),   # trois bandes, largeur non multiple de 4
    (322, 1102, 8, False, "left", 2.0),
    (640, 360, 8, True, "topleft", 1.5),
    (322, 514, 10, False, "left", 2.0),       # dernière bande d'une seule ligne de cellules
    (321, 215, 10, False, "left", 2.0),       # dimensions impaires
    (1282, 270, 10, False, "topleft", 1.0),   # histogramme d'un pixel sur quatre, hauteur non multiple de 4
])
def test_matches_the_oracle(w, h, depth, full, siting, k):
    y, u, v = _pattern(w, h, depth, full)
    r = _run([(y, u, v)], depth, "--factor", "1", "--sharpen", str(k), "--range", "full" if full else "limited",
             "--chroma-loc", siting)
    _, [(q, qu, qv)] = _frames(r.stdout, w, h, depth)
    assert (qu == u).all() and (qv == v).all()
    fmt = oracle.Fmt(w, h, depth=depth, full_range=full, siting=siting)
    prepared = oracle.prepare(fmt, y, u, v)
    expected = oracle.apply(prepared, k, depth)
    delta = np.abs(q.astype(np.int64) - expected)
    assert (expected != y).mean() > 0.05                    # le filtre agit sur cette mire
    assert np.percentile(delta, 99.9) <= 1 and delta.max() <= 2, (delta.max(), (delta > 0).mean())
    # bornage 3×3 et garde HDR, pixel par pixel
    assert ((q >= prepared.lo) & (q <= prepared.hi)).all()
    raised = q.astype(np.int64) > y
    assert raised.any() and (prepared.m(q.astype(np.int64))[raised] <= prepared.bound[raised] + 2).all()


def test_first_frame_is_deterministic():
    """Petites trames : le premier histogramme lisait la trame avant la fin de son transfert."""
    frame = _pattern(320, 180, 10, False)
    outs = {_run([frame], 10, "--factor", "1", "--sharpen", "1").stdout for _ in range(8)}
    assert len(outs) == 1


def test_flat_and_tiny_frames_are_unchanged():
    for w, h in ((64, 64), (2, 2), (16, 2), (2, 16), (64, 1), (1, 64), (1280, 3)):
        flat = (np.full((h, w), 500), np.full(((h + 1) // 2, (w + 1) // 2), 512),
                np.full(((h + 1) // 2, (w + 1) // 2), 600))
        r = _run([flat], 10, "--factor", "1", "--sharpen", "4")
        _, [out] = _frames(r.stdout, w, h, 10)
        assert all((a == b).all() for a, b in zip(out, flat))


def _clip(n: int = 6, w: int = 320, h: int = 192) -> list[Planes]:
    """Mouvement, paire figée (rangs 2 et 3) et coupe (rang 4)."""
    frames = [_pattern(w, h, 10, False, seed=i, shift=3.0 * i) for i in range(n)]
    frames[3] = frames[2]
    y, u, v = _pattern(w, h, 10, False, seed=99, shift=300)
    frames[4] = (1004 - y, v, u)
    frames[5] = (1004 - _pattern(w, h, 10, False, seed=98, shift=303)[0], v, u)
    return frames


@needs_oracle
def test_every_emitted_frame_is_sharpened_and_nothing_else_changes():
    w, h = 320, 192
    clip = _clip()
    common = ("--factor", "5/2", "--range", "limited", "--chroma-loc", "topleft", "--scene-marks")
    plain = _run(clip, 10, *common).stdout
    sharp = _run(clip, 10, *common, "--sharpen", "2").stdout
    assert plain.count(b"FRAME XMVOCUT\n") == sharp.count(b"FRAME XMVOCUT\n")
    strip = lambda d: d.replace(b"FRAME XMVOCUT\n", b"FRAME\n")  # noqa: E731
    (ha, a), (hb, b) = _frames(strip(plain), w, h, 10), _frames(strip(sharp), w, h, 10)
    assert ha == hb and len(a) == len(b) == 15
    fmt = oracle.Fmt(w, h)
    for (y, u, v), (q, qu, qv) in zip(a, b):   # témoin = sortie sans l'option : interpolation inchangée
        assert (qu == u).all() and (qv == v).all()
        delta = np.abs(q.astype(np.int64) - oracle.apply(oracle.prepare(fmt, y, u, v), 2.0))
        assert np.percentile(delta, 99.9) <= 1 and delta.max() <= 2
    assert _run(clip, 10, *common, "--sharpen", "2").stdout == sharp


def _blurred(w: int, h: int, i: int, still: bool = False) -> Planes:
    """Texture fine en mouvement d'un pixel et demi par image, sur la moitié droite seulement si `still`."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    moved = x + np.where((x > w / 2) | (not still), 1.5 * i, 0.0)
    luma = np.rint(500 + 180 * np.sin(moved / 2.1 + y / 9) + 90 * np.sin(moved / 11)).astype(np.int64)
    c = np.full(((h + 1) // 2, (w + 1) // 2), 512)
    return luma, c, c


@needs_oracle
@pytest.mark.parametrize("w,h,factor,still", [
    (640, 368, "2", False), (322, 214, "5/2", False), (640, 368, "2", True), (322, 514, "2", False), (321, 215, "2", False)])
def test_adaptive_strength_matches_the_oracle(w, h, factor, still):
    """Images d'origine à la force de base ; images interpolées à la force qui rend leur détail, fond fixe à la base."""
    base, top, n = 0.25, 2.0, 4
    clip = [_blurred(w, h, i, still) for i in range(n)]
    common = ("--factor", factor, "--range", "limited", "--chroma-loc", "topleft", "--scene-threshold", "0")
    _, plain = _frames(_run(clip, 10, *common).stdout, w, h, 10)
    sharp = _run(clip, 10, *common, "--sharpen", str(base), "--sharpen-max", str(top)).stdout
    assert _run(clip, 10, *common, "--sharpen", str(base), "--sharpen-max", str(top)).stdout == sharp
    _, out = _frames(sharp, w, h, 10)
    _, fixed = _frames(_run(clip, 10, *common, "--sharpen", str(base)).stdout, w, h, 10)
    assert len(plain) == len(out) == len(fixed) == {"2": 8, "5/2": 10}[factor]
    fmt, step, raised = oracle.Fmt(w, h), {"2": 0.5, "5/2": 0.4}[factor], 0.0
    for j, ((y, u, v), (q, qu, qv)) in enumerate(zip(plain, out)):
        i, t = divmod(round(j * step, 6), 1)
        i = int(i)
        assert (qu == u).all() and (qv == v).all()
        if t == 0 or i + 1 >= n:
            assert (q == fixed[j][0]).all()
            continue
        k = oracle.force_map(fmt, clip[i][0], clip[i + 1][0], y, t, base, top)
        raised = max(raised, float(k.max()))
        delta = np.abs(q.astype(np.int64) - oracle.apply(oracle.prepare(fmt, y, u, v), k))
        assert np.percentile(delta, 99.9) <= 1 and delta.max() <= 2, (j, delta.max(), (delta > 0).mean())
        if still:
            assert (q[:, :w // 2 - 32] == fixed[j][0][:, :w // 2 - 32]).all()
    assert raised > (1.2 if still else 2) * base     # le mouvement a bien ramolli l'image interpolée


def _grid(depth10: np.ndarray, full_luma: bool) -> np.ndarray:
    c = np.minimum(depth10 >> 2, 255)
    return depth10 == (4 * c + (c >> 6 if full_luma else 0))


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("siting,token", [("left", b"C420mpeg2"), ("center", b"C420jpeg"), ("topleft", b"C420paldv")])
@pytest.mark.parametrize("work", [(), ("--work-depth", "16")])
def test_output_depth_8_on_flat_codes(full, siting, token, work):
    """Une colonne de 16 px par code : codes issus d'une montée 8 → 10 bits rendus exactement, moyenne des autres =
    espérance de l'arrondi tramé après saturation."""
    w, h, n = 1024 * 4, 128, 8
    y = np.tile(np.repeat(np.arange(1024), 4), (h, 1))
    c = np.tile(np.repeat(np.arange(1024), 2), (h // 2, 1))
    r = _run([(y, c, c)] * n, 10, "--factor", "1", "--output-depth", "8", "--range", "full" if full else "limited",
             "--chroma-loc", siting, *work)
    head, out = _frames(r.stdout, w, h, 8)
    assert token in head.split() and b"C420p10" not in head
    codes = np.arange(1024)
    u = (np.arange(4096) + 0.5) / 4096
    noise = np.sort(np.concatenate([np.sqrt(2 * u[u < 0.5]) - 1, 1 - np.sqrt(2 * (1 - u[u >= 0.5]))]))  # loi triangulaire
    for plane, block in ((0, 4), (1, 2), (2, 2)):
        got = np.stack([f[plane] for f in out]).astype(np.float64)
        per_code = got.reshape(n, got.shape[1], 1024, block)
        stretched = full and plane == 0
        x = codes * 255 / 1023 if stretched else codes / 4
        lo, hi = np.full(1024, 0 if full else 1), np.full(1024, 255 if full else 254)
        if plane == 0 and not full:     # luma : noir et blanc nominaux jamais franchis par le tramage
            lo[codes >= 64], hi[codes <= 940] = 16, 235
        expected = np.clip(np.rint(x[:, None] + noise[None, :]), lo[:, None], hi[:, None]).mean(1)
        exact = _grid(codes, stretched)
        assert (per_code[:, :, exact] == (codes[exact] >> 2)[None, None, :, None]).all()
        assert np.abs(per_code.mean((0, 1, 3)) - expected)[~exact].max() < (0.06 if plane == 0 else 0.12)
        assert np.abs((per_code.mean((0, 1, 3)) - expected)[~exact].mean()) < 0.005
        reachable = np.clip(x, lo, hi)      # codes réservés exclus de la sortie en plage limitée (0 et 255)
        assert np.abs(per_code - reachable[None, None, :, None])[:, :, ~exact].max() < 1.5 + 1e-6


def test_output_depth_8_is_the_last_step():
    """Une seule réduction : mêmes trames 10 bits que sans l'option, réduites après tous les traitements."""
    w, h = 320, 192
    common = ("--factor", "2", "--sharpen", "2", "--range", "limited", "--chroma-loc", "topleft")
    _, ten = _frames(_run(_clip(), 10, *common).stdout, w, h, 10)
    _, eight = _frames(_run(_clip(), 10, *common, "--output-depth", "8").stdout, w, h, 8)
    assert len(ten) == len(eight)
    off_grid = 0.0
    for a, b in zip(ten, eight):
        for p, q in zip(a, b):
            exact = _grid(p.astype(np.int64), False)
            assert np.abs(q - np.clip(p / 4, 1, 254))[~exact].max() < 1.5 + 1e-6
            assert (q[exact] == p[exact] >> 2).all()
            off_grid = max(off_grid, float((~exact).mean()))
    assert off_grid > 0.5


@needs_oracle
def test_statistics_describe_the_picture_written_in_8_bits(tmp_path):
    w, h = 320, 192
    stats = tmp_path / "s.jsonl"
    data = _run(_clip(), 10, "--factor", "2", "--sharpen", "2", "--range", "limited", "--chroma-loc", "topleft", "--output-depth", "8",
                "--transfer", "pq", "--frame-statistics", str(stats)).stdout
    _, eight = _frames(data, w, h, 8)
    frames = [json.loads(line) for line in stats.read_text().splitlines() if '"frame"' in line]
    fmt = oracle.Fmt(w, h, depth=8)
    peak = max(oracle.MaxRGB(fmt, eight[0][1], eight[0][2])(eight[0][0].astype(np.int64)).max(), 0)
    m1, m2 = 2610 / 16384, 2523 / 4096 * 128
    c1, c2, c3 = 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32
    p = (peak / 65535) ** (1 / m2)
    assert max(frames[0]["max_nits"]) == pytest.approx(10000 * (max(p - c1, 0) / (c2 - c3 * p)) ** (1 / m1), rel=2e-3)


@pytest.mark.parametrize("full", [False, True])
def test_work_depth_16_keeps_untouched_codes(full):
    """Trames recopiées : les 1 024 codes traversent la montée en 16 bits et la réduction à l'identique."""
    y = np.tile(np.repeat(np.arange(1024), 2), (64, 1))
    c = np.tile(np.arange(1024), (32, 1))
    frames = [(y, c, c[:, ::-1])] * 2
    common = ("--factor", "2", "--range", "full" if full else "limited")
    assert _run(frames, 10, *common, "--work-depth", "16").stdout == _run(frames, 10, *common).stdout


@pytest.mark.parametrize("stages", [("--factor", "1", "--sharpen", "2"), ("--factor", "5/2", "--sharpen", "2")])
def test_work_depth_16_rounds_once(stages):
    """Même image que la chaîne alimentée en 16 bits, arrondie une seule fois : ±½ code de bruit, moyenne juste."""
    w, h = 320, 192
    common = (*stages, "--range", "limited", "--chroma-loc", "topleft")
    clip = _clip()
    _, deep = _frames(_run([tuple(p.astype(np.int64) << 6 for p in f) for f in clip], 16, *common).stdout, w, h, 16)
    head, ten = _frames(_run(clip, 10, *common, "--work-depth", "16").stdout, w, h, 10)
    assert b"C420p10" in head and len(deep) == len(ten)
    errors, off_grid = [], 0.0
    for a, b in zip(deep, ten):
        for p, q in zip(a, b):
            x = p / 64
            assert (q == x)[p % 64 == 0].all()
            inside = (x > 5) & (x < 1018)
            errors.append((q - x)[inside].ravel())
            off_grid = max(off_grid, float((p % 64 != 0).mean()))
    error = np.concatenate(errors)
    assert off_grid > 0.3
    assert np.abs(error).max() <= 1.0
    assert abs(error.mean()) < 0.003


def test_refused_combinations():
    frame = _pattern(64, 64, 8, False)
    assert b"10 bits 4:2:0" in _run([frame], 8, "--factor", "1", "--output-depth", "8", code=1).stderr
    assert _run([frame], 8, "--factor", "1", "--output-depth", "10", code=1).stderr
    assert _run([frame], 8, "--factor", "1", "--sharpen", "5", code=1).stderr
    for wrong in (("--sharpen-max", "1"), ("--sharpen", "1", "--sharpen-max", "0.5"), ("--sharpen", "1", "--sharpen-max", "5")):
        assert b"--sharpen" in _run([frame], 8, "--factor", "1", *wrong, code=1).stderr
    assert b"10 bits 4:2:0" in _run([frame], 8, "--factor", "1", "--work-depth", "16", code=1).stderr
    assert _run([frame], 8, "--factor", "1", "--work-depth", "12", code=1).stderr
    ten = _pattern(64, 64, 10, False)
    assert b"--output-depth 8" in _run([ten], 10, "--factor", "1", "--restore", "moyen", "--restore-dither", "8",
                                       "--work-depth", "16", code=1).stderr


def _relief_scene(w: int = 640, h: int = 368, depth: int = 10) -> Planes:
    """Gauche : ondulation large (24 px) sur texture fine ; droite : dégradé lisse ; bande noire en haut."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    textured = 380 + 25 * np.sin(x / 4) * np.sin(y / 4) + 14 * np.sin(x / 1.6 + y / 2)
    luma = np.where(x < w // 2, textured, 300 + 150 * y / h)
    luma[:32] = 64
    c = np.full(((h + 1) // 2, (w + 1) // 2), 512 << (depth - 10))
    return np.rint(luma).astype(np.int64) << (depth - 10), c, c


def test_relief_deepens_textures_and_spares_smooth_areas():
    w, h = 640, 368
    y, u, v = _relief_scene()
    args = ("--factor", "1", "--transfer", "pq", "--sharpen", "1")
    _, [(plain, _, _)] = _frames(_run([(y, u, v)], 10, *args).stdout, w, h, 10)
    first = _run([(y, u, v)], 10, *args, "--relief", "0.6").stdout
    _, [(relief, ru, rv)] = _frames(first, w, h, 10)
    assert (ru == u).all() and (rv == v).all() and _run([(y, u, v)], 10, *args, "--relief", "0.6").stdout == first
    left, right = (slice(64, h - 32), slice(32, w // 2 - 32)), (slice(64, h - 32), slice(w // 2 + 48, w - 32))
    assert relief[left].std() > 1.02 * plain[left].std()
    assert np.abs(relief[right].astype(int) - y[right]).max() <= 1
    assert (relief[:28] == 64).all() and relief.min() >= 64 and relief.max() <= 940


def test_relief_right_edge_repeats_the_last_pixel():
    """Largeur hors multiple de 4 : même rendu que l'image prolongée par sa dernière colonne."""
    w, h = 322, 64
    y, u, v = _pattern(w, h, 10, False)
    y = y.copy()
    y[:, -1] = y[:, -2]
    u, v = np.full_like(u, 512), np.full_like(v, 512)
    wide = np.concatenate([y, y[:, -1:], y[:, -1:]], 1)
    grey = np.full((h // 2, (w + 2) // 2), 512, u.dtype)
    args = ("--factor", "1", "--sharpen", "1", "--relief", "2")
    _, [(a, _, _)] = _frames(_run([(y, u, v)], 10, *args).stdout, w, h, 10)
    _, [(b, _, _)] = _frames(_run([(wide, grey, grey)], 10, *args).stdout, w + 2, h, 10)
    assert np.abs(a.astype(int) - b[:, :w])[:, :-2].max() <= 1


@pytest.mark.parametrize("w,h", [(2, 2), (16, 2), (64, 1), (1, 64), (33, 17), (322, 1102)])
def test_relief_accepts_every_size(w, h):
    y, u, v = _pattern(w, h, 10, False)
    _, [(q, qu, qv)] = _frames(_run([(y, u, v)], 10, "--factor", "1", "--sharpen", "1", "--relief", "2").stdout, w, h, 10)
    assert (qu == u).all() and (qv == v).all() and q.min() >= 64 and q.max() <= 940
