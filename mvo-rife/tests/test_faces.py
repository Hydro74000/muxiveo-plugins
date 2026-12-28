"""Visages reconstruits (--faces) de bout en bout : rien ne change sans visage, luma seule, coupes, arrêt, repli.

Exige le binaire (``MUXIVEO_RIFE_BIN``) avec ses dossiers ``restore-models`` et ``face-models``, et un GPU Vulkan.
Les visages sont dessinés puis rendus flous : le moteur, qui laisse intacts les visages dessinés, est copié avec un
classeur qui répond toujours « filmé » (sauf dans les tests de ce classeur). ``MUXIVEO_RIFE_TRT_PLUGIN`` ajoute les
contrôles du plugin TensorRT.

Sans carte graphique (llvmpipe des machines de CI), une image demande plusieurs secondes : clips courts et contrôles
essentiels seulement (``needs_card`` écarte les autres), le fichier entier étant à passer sur une carte avant publication.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

RIFE_BIN = os.environ.get("MUXIVEO_RIFE_BIN") or shutil.which("muxiveo-rife") or ""
TRT_PLUGIN = os.environ.get("MUXIVEO_RIFE_TRT_PLUGIN", "")
W, H = 640, 480


@lru_cache(None)
def _gpus() -> list[dict]:
    r = subprocess.run([RIFE_BIN, "--list-gpus"], capture_output=True, text=True, timeout=60, check=False)
    return json.loads(r.stdout or "{}").get("gpus", []) if r.returncode == 0 else []


def _ready() -> bool:
    if not RIFE_BIN or not Path(RIFE_BIN).is_file():
        return False
    caps = json.loads(subprocess.run([RIFE_BIN, "--capabilities"], capture_output=True, text=True, timeout=60).stdout or "{}")
    if not caps.get("faces", {}).get("models") or not caps.get("restore", {}).get("models"):
        return False
    return bool(_gpus())


READY = _ready()
SOFTWARE = READY and all(g["type"] == "cpu" for g in _gpus())
N = 6 if SOFTWARE else 24
pytestmark = pytest.mark.skipif(not READY, reason="binaire, GPU Vulkan, graphes de restauration et des visages requis")
needs_card = pytest.mark.skipif(SOFTWARE, reason="rendu sur processeur : contrôle à faire sur une carte graphique")


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    r = int(3 * sigma + 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode="edge"), k, "valid"), axis, a)
    return a


@lru_cache(None)
def _face(size: int = 220, sigma: float = 2.2) -> tuple[np.ndarray, np.ndarray]:
    """Visage de face dessiné (luma 0–1 et masque), flou."""
    v, u = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    inside = (u / 0.68) ** 2 + (v / 0.92) ** 2 < 1
    y = 0.62 - 0.22 * u ** 2 - 0.10 * v ** 2
    ell = lambda cu, cv, a, b: ((u - cu) / a) ** 2 + ((v - cv) / b) ** 2 < 1  # noqa: E731
    y[ell(0, -0.95, 0.85, 0.42)] = 0.12
    for s in (-1, 1):
        y[ell(s * 0.29, -0.13, 0.17, 0.11)] -= 0.10
        y[ell(s * 0.29, -0.31, 0.17, 0.035)] = 0.18
        y[ell(s * 0.29, -0.13, 0.125, 0.06)] = 0.80
        y[ell(s * 0.29, -0.13, 0.055, 0.06)] = 0.08
        y[ell(s * 0.075, 0.22, 0.045, 0.028)] = 0.24
    y[ell(0.02, 0.05, 0.05, 0.20)] += 0.06
    y[ell(0, 0.47, 0.25, 0.075)] = 0.36
    y[ell(0, 0.465, 0.21, 0.012)] = 0.15
    return _blur(np.where(inside, y, 0.35), sigma), _blur(inside.astype(float), sigma)


def _clip(faces: bool = True, n: int = N, cut: int = -1, depth: int = 10, full: bool = False,
          chroma: tuple[int, int] = (512, 512), size: int = 220) -> bytes:
    """Fond en dégradé, visage qui glisse d'un pixel par image ; cut : première image d'un plan sans visage."""
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:H, 0:W]
    tag = {8: b"C420mpeg2", 10: b"C420p10 XYSCSS=420P10"}[depth]
    out = [b"YUV4MPEG2 W%d H%d F24:1 Ip A1:1 %s\n" % (W, H, tag)]
    y0, span = (0, 1023) if full else (64, 876)
    face, mask = _face(size, 2.2 if size == 220 else 1.6)
    for t in range(n):
        y = 0.30 + 0.12 * xx / W + 0.05 * yy / H
        if 0 <= cut <= t:
            y = 0.75 - y
        elif faces:
            box = (slice(120, 120 + size), slice(180 + t, 180 + size + t))
            y[box] = y[box] * (1 - mask) + face * mask
        code = y0 + span * y + rng.normal(0, 3, y.shape)
        kind = "<u2" if depth > 8 else "u1"
        scale = 1 if depth > 8 else 4
        u, v = (np.full((H // 2, W // 2), c // scale, kind).tobytes() for c in chroma)
        out.append(b"FRAME\n" + np.clip(np.rint(code / scale), 0, 1023 // scale).astype(kind).tobytes() + u + v)
    return b"".join(out)


# réseau sans poids : l'entrée × 0 − 5, donc « filmé »
FILMED = """7767517
3 3
Input in 0 1 in0
BinaryOp zero 1 1 in0 z 0=2 1=1 2=0.0
BinaryOp less 1 1 z out0 0=0 1=1 2=-5.0
"""


def _installation(folder: Path, *without: str, filmed: bool = True) -> str:
    """Copie du moteur, modèles en liens, fichiers nommés absents de face-models."""
    source = Path(RIFE_BIN).resolve().parent
    binary = Path(shutil.copy2(Path(RIFE_BIN).resolve(), folder))
    link = shutil.copytree if os.name == "nt" else (lambda a, b: b.symlink_to(a))
    for name in ("restore-models", "rife-models", "models.json", "presets.json", "libMoltenVK.dylib"):
        if (source / name).exists():
            (shutil.copy2 if os.name == "nt" and (source / name).is_file() else link)(source / name, folder / name)
    models = folder / "face-models"
    models.mkdir()
    for file in (source / "face-models").iterdir():
        if file.name in without or file.is_dir():
            continue
        if filmed and file.name.startswith("face-kind."):
            (models / file.name).write_text(FILMED if file.suffix == ".param" else "", encoding="ascii")
        elif os.name == "nt":
            shutil.copy2(file, models / file.name)
        else:
            (models / file.name).symlink_to(file)
    return str(binary)


@lru_cache(None)
def _engine() -> str:
    folder = tempfile.TemporaryDirectory(prefix="mvo-visages-")
    atexit.register(folder.cleanup)
    return _installation(Path(folder.name))


def _run(src: bytes, *args: str, binary: str = "", matrix: str = "bt709", env: dict[str, str] | None = None,
         backend: tuple[str, ...] = ("--backend", "vulkan")) -> tuple[bytes, str]:
    r = subprocess.run([binary or _engine(), "--matrix", matrix, "--chroma-loc", "left", "--restore", "total", *args, *backend], input=src,
                       capture_output=True, timeout=600, env={**os.environ, **(env or {})}, check=False)
    log = r.stderr.decode("utf-8", "replace")
    assert r.returncode == 0, log[-800:]
    return r.stdout, log


def _frames(data: bytes) -> list[np.ndarray]:
    head = data[:data.index(b"\n")]
    kind = "<u2" if b"p10" in head or b"p16" in head else "u1"
    size, i, out = W * H * 3 // 2 * np.dtype(kind).itemsize, len(head) + 1, []
    while i < len(data):
        i = data.index(b"\n", i) + 1
        out.append(np.frombuffer(data[i:i + size], kind).astype(np.int32))
        i += size
    return out


def _count(log: str) -> tuple[int, int]:
    found = re.search(r"visages : (\d+) suivi\(s\), (\d+) image\(s\)", log)
    assert found, log[-800:]
    return int(found[1]), int(found[2])


def test_faces_need_the_denoiser():
    r = subprocess.run([RIFE_BIN, "--factor", "2", "--faces"], input=b"", capture_output=True, timeout=60, check=False)
    assert r.returncode != 0 and "--restore" in r.stderr.decode()


@pytest.mark.parametrize("extra", [
    ("--factor", "1"), pytest.param(("--factor", "2"), marks=needs_card),
    pytest.param(("--factor", "1", "--sharpen", "1", "--relief", "0.6", "--work-depth", "16"), marks=needs_card)])
def test_without_face_the_output_is_identical(extra):
    src = _clip(faces=False)
    plain, _ = _run(src, *extra)
    asked, log = _run(src, *extra, "--faces")
    assert asked == plain and _count(log) == (0, 0)


def test_blurred_face_is_rebuilt_in_luma_only_and_repeatably():
    src = _clip()
    plain, _ = _run(src, "--factor", "1")
    asked, log = _run(src, "--factor", "1", "--faces")
    again, _ = _run(src, "--factor", "1", "--faces")
    tracks, touched = _count(log)
    assert tracks == 1 and touched >= N - 2 and asked == again
    for t, (a, b) in enumerate(zip(_frames(plain), _frames(asked), strict=True)):
        assert np.array_equal(a[W * H:], b[W * H:])
        far = np.ones((H, W), bool)
        far[80:380, 140 + t:440 + t] = False
        assert np.array_equal(a[:W * H].reshape(H, W)[far], b[:W * H].reshape(H, W)[far])


@needs_card
def test_added_detail_is_steady_and_follows_the_face():
    """Le détail ajouté est le même dessin d'une image à l'autre, déplacé avec le visage, et sa force ne varie pas."""
    src = _clip(n=40)
    plain, asked = (_frames(_run(src, "--factor", "1", *f)[0]) for f in ((), ("--faces",)))
    added = [(b - a)[:W * H].reshape(H, W)[120:340, 180 + t:400 + t].astype(float) for t, (a, b) in enumerate(zip(plain, asked, strict=True))]
    force = np.array([a.std() for a in added])
    assert force.min() > 0 and force.std() / force.mean() < 0.05
    for apart, least in ((1, 0.97), (12, 0.88)):
        same = [(a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()) for a, b in zip(added, added[apart:], strict=False)]
        assert min(same) > least


@needs_card
def test_drawn_face_is_left_alone():
    """Classeur livré : un visage dessiné n'est pas reconstruit, le film ressort identique."""
    src = _clip()
    plain, _ = _run(src, "--factor", "1", binary=RIFE_BIN)
    asked, log = _run(src, "--factor", "1", "--faces", binary=RIFE_BIN)
    assert asked == plain and _count(log) == (1, 0) and "dessiné" in log and "réseau non chargé" in log


@needs_card
def test_nothing_crosses_a_cut():
    src = _clip(cut=11)
    plain, asked = (_frames(_run(src, "--factor", "1", *f)[0]) for f in ((), ("--faces",)))
    changed = [not np.array_equal(a, b) for a, b in zip(plain, asked, strict=True)]
    assert any(changed[:11]) and not any(changed[11:])


@needs_card
@pytest.mark.parametrize("n", [1, 2, 4, 6, 15, 17])
def test_short_streams_keep_every_image(n):
    out, _ = _run(_clip(n=n), "--factor", "1", "--faces")
    assert len(_frames(out)) == n


@needs_card
@pytest.mark.parametrize(("depth", "full", "transfer", "matrix"), [
    (8, False, "sdr", "bt709"), (10, True, "sdr", "bt709"), (10, False, "pq", "bt2020nc"), (10, False, "hlg", "bt2020nc")])
def test_formats(depth, full, transfer, matrix):
    args = ("--factor", "1", "--transfer", transfer, "--range", "full" if full else "limited")
    src = _clip(depth=depth, full=full, chroma=(470, 560))
    plain, asked = (_frames(_run(src, *args, *f, matrix=matrix)[0]) for f in ((), ("--faces",)))
    assert len(asked) == N and any(not np.array_equal(a, b) for a, b in zip(plain, asked, strict=True))
    for a, b in zip(plain, asked, strict=True):
        assert np.array_equal(a[W * H:], b[W * H:])
        assert np.abs(b - a)[:W * H].max() < (1 << depth) * 0.4
        # pic borné en R'G'B' : deux codes 8 bits de luma au plus, la chroma bruitée variant d'un code
        assert b[:W * H].max() <= a[:W * H].max() + 2 * (1 << depth) // 256


@needs_card
def test_small_face_is_rebuilt():
    src = _clip(size=130)
    _, log = _run(src, "--factor", "1", "--faces")
    assert _count(log)[0] == 1 and _count(log)[1] >= N - 2


@needs_card
def test_interpolation_keeps_the_rebuilt_images():
    src = _clip()
    alone = _frames(_run(src, "--factor", "1", "--faces")[0])
    both = _frames(_run(src, "--factor", "2", "--faces")[0])
    assert len(both) == 2 * N and all(np.array_equal(both[2 * i], alone[i]) for i in range(N))


@needs_card
def test_closed_output_stops_the_engine():
    p = subprocess.Popen([_engine(), "--matrix", "bt709", "--restore", "total", "--factor", "1", "--faces", "--backend", "vulkan"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert p.stdin and p.stdout
    p.stdout.close()
    try:
        p.stdin.write(_clip(n=60))
        p.stdin.close()
    except BrokenPipeError:
        pass
    p.wait(timeout=120)


@pytest.mark.parametrize("missing", [
    "codebook.bin", *(pytest.param(f, marks=needs_card) for f in ("yunet.ncnn.bin", "face-decoder.ncnn.bin", "face-kind.ncnn.bin"))])
def test_missing_network_leaves_the_film_untouched(tmp_path, missing):
    src = _clip()
    out, log = _run(src, "--factor", "1", "--faces", binary=_installation(tmp_path, missing))
    assert "warning: visages" in log and out == _run(src, "--factor", "1")[0]


@needs_card
def test_damaged_network_leaves_the_film_untouched(tmp_path):
    binary = _installation(tmp_path, "codebook.bin")
    (tmp_path / "face-models" / "codebook.bin").write_bytes(b"abc")
    src = _clip()
    out, log = _run(src, "--factor", "1", "--faces", binary=binary)
    assert "warning: visages" in log and out == _run(src, "--factor", "1")[0]


needs_trt = pytest.mark.skipif(not TRT_PLUGIN or os.name == "nt", reason="plugin TensorRT (MUXIVEO_RIFE_TRT_PLUGIN) requis")


def _trt(cache: Path, plugin: str | Path = TRT_PLUGIN) -> tuple[str, ...]:
    return ("--trt-plugin", str(plugin), "--trt-cache", str(cache), "--backend", "auto")


@pytest.fixture(scope="module")
def trt_cache(tmp_path_factory) -> Path:
    given = os.environ.get("MUXIVEO_RIFE_TRT_CACHE")
    return Path(given) if given else tmp_path_factory.mktemp("trt")


@needs_trt
def test_tensorrt_matches_vulkan(trt_cache):
    src = _clip()
    plain, vulkan = (_frames(_run(src, "--factor", "1", *f)[0]) for f in ((), ("--faces",)))
    base = _frames(_run(src, "--factor", "1", backend=_trt(trt_cache))[0])
    out, log = _run(src, "--factor", "1", "--faces", backend=_trt(trt_cache))
    assert re.search(r"info: visages .*TensorRT", log), log[-800:]
    added = [np.stack(a).astype(float) - np.stack(b) for a, b in ((vulkan, plain), (_frames(out), base))]
    assert np.sqrt(np.mean((added[0] - added[1]) ** 2)) < 0.25 * np.sqrt(np.mean(added[0] ** 2))


@needs_trt
def test_damaged_graph_in_the_cache_is_rebuilt(trt_cache):
    def graph() -> Path:
        return max(trt_cache.rglob("face-*.onnx"), key=lambda f: f.stat().st_atime_ns)

    first, _ = _run(_clip(n=6), "--factor", "1", "--faces", backend=_trt(trt_cache))
    good = graph().read_bytes()
    try:
        graph().write_bytes(good[:1000] + b"\0" * 64 + good[1064:])
        again, log = _run(_clip(n=6), "--factor", "1", "--faces", backend=_trt(trt_cache))
        assert graph().read_bytes() == good and again == first and "indisponible" not in log
    finally:
        graph().write_bytes(good)


@needs_trt
def test_damaged_recipe_falls_back_to_vulkan(tmp_path):
    binary = _installation(tmp_path, "face-graph.bin")
    recipe = bytearray((Path(RIFE_BIN).resolve().parent / "face-models" / "face-graph.bin").read_bytes())
    recipe[len(recipe) // 2] ^= 0xFF
    (tmp_path / "face-models" / "face-graph.bin").write_bytes(recipe)
    out, log = _run(_clip(), "--factor", "1", "--faces", binary=binary, backend=_trt(tmp_path / "cache"))
    assert "TensorRT indisponible" in log and _count(log)[1] > 0 and len(_frames(out)) == N
    assert not list((tmp_path / "cache").glob("face-*"))


@needs_trt
def test_tensorrt_failure_midway_goes_on_in_vulkan(tmp_path, trt_cache):
    compiler = shutil.which("c++") or shutil.which("g++")
    if not compiler:
        pytest.skip("compilateur C++ requis")
    subprocess.run([compiler, "-std=c++17", "-shared", "-fPIC", str(Path(__file__).with_name("trt_failing_plugin.cpp")),
                    "-o", str(tmp_path / "libmvo_rife_trt.so"), "-ldl"], check=True)
    env = {"MVO_TEST_FAIL_GRAPH_AT": "3", "MVO_TEST_PLUGIN": str(Path(TRT_PLUGIN) / "libmvo_rife_trt.so")}
    out, log = _run(_clip(), "--factor", "1", "--faces", backend=_trt(trt_cache, tmp_path), env=env)
    assert "visages : échec de TensorRT (panne simulée), suite du film en Vulkan" in log, log[-800:]
    assert len(_frames(out)) == N and _count(log)[1] >= N - 2
