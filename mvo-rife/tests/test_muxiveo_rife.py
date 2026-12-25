"""Tests fonctionnels du binaire natif ``muxiveo-rife`` (mvo-rife).

Exécutés sur un vrai périphérique Vulkan (llvmpipe/lavapipe accepté en CI).
Binaire : ``MUXIVEO_RIFE_BIN`` ou ``muxiveo-rife`` dans le PATH ; ignorés sinon.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest


def _rife_bin() -> str | None:
    candidate = os.environ.get("MUXIVEO_RIFE_BIN") or shutil.which("muxiveo-rife")
    return candidate if candidate and Path(candidate).is_file() else None


RIFE_BIN = _rife_bin() or ""


def _gpus() -> tuple[list[dict], int]:
    """GPU listés par --list-gpus et indice de celui que le moteur choisit seul (« default »)."""
    if not RIFE_BIN:
        return [], 0
    out = subprocess.run([RIFE_BIN, "--list-gpus"], capture_output=True, text=True, timeout=120, check=False)
    try:
        data = json.loads(out.stdout or "{}")
        return list(data.get("gpus") or []), int(data.get("default", 0))
    except ValueError:
        return [], 0


GPUS, DEFAULT_GPU = _gpus()

pytestmark = pytest.mark.skipif(
    not RIFE_BIN or not GPUS or shutil.which("ffmpeg") is None,
    reason="muxiveo-rife, un périphérique Vulkan et ffmpeg requis",
)


# ---------------------------------------------------------------------------
# y4m minimal
# ---------------------------------------------------------------------------

@dataclass
class Y4m:
    header: dict[str, str]
    frames: list[bytes]

    @property
    def fps(self) -> str:
        return self.header["F"]


def parse_y4m(data: bytes) -> Y4m:
    end = data.index(b"\n")
    tokens = data[:end].decode().split()
    assert tokens[0] == "YUV4MPEG2"
    header = {tok[0]: tok[1:] for tok in tokens[1:]}
    width, height = int(header["W"]), int(header["H"])
    cs = header.get("C", "420jpeg")
    depth = int(cs.split("p", 1)[1]) if "p" in cs[3:4] and cs[4:5].isdigit() else 8
    bps = 2 if depth > 8 else 1
    sub = {"420": (2, 2), "422": (2, 1), "444": (1, 1)}[cs[:3]]
    cw, ch = -(-width // sub[0]), -(-height // sub[1])
    size = (width * height + 2 * cw * ch) * bps
    frames: list[bytes] = []
    pos = end + 1
    while pos < len(data):
        line_end = data.index(b"\n", pos)
        assert data[pos:line_end].startswith(b"FRAME")
        pos = line_end + 1
        frames.append(data[pos:pos + size])
        pos += size
    return Y4m(header, frames)


def make_y4m(lavfi: str, *, frames: int, pix_fmt: str = "yuv420p", extra: list[str] | None = None) -> bytes:
    cmd = [
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", lavfi, "-frames:v", str(frames),
        *(extra or []), "-pix_fmt", pix_fmt, "-f", "yuv4mpegpipe", "-strict", "-1", "-",
    ]
    return subprocess.run(cmd, capture_output=True, check=True).stdout


def run_rife(data: bytes, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [RIFE_BIN, "--quiet", "-g", str(_test_gpu()), *args],
        input=data, capture_output=True, timeout=600, check=False,
    )


def _test_gpu() -> int:
    """GPU des tests : ``MUXIVEO_RIFE_GPU`` sinon le périphérique par défaut."""
    return int(os.environ.get("MUXIVEO_RIFE_GPU", "-1"))


def _tested_gpu() -> dict:
    """GPU utilisé par les tests : MUXIVEO_RIFE_GPU, sinon celui que le moteur choisit seul (dédié avant intégré)."""
    index = _test_gpu() if _test_gpu() >= 0 else DEFAULT_GPU
    return next((g for g in GPUS if g["index"] == index), GPUS[0])


def _psnr(a: bytes, b: bytes, depth: int) -> float:
    dtype = np.uint16 if depth > 8 else np.uint8
    x = np.frombuffer(a, dtype=dtype).astype(np.float64)
    y = np.frombuffer(b, dtype=dtype).astype(np.float64)
    mse = float(np.mean((x - y) ** 2))
    peak = float((1 << depth) - 1)
    return 99.0 if mse == 0 else 10 * np.log10(peak * peak / mse)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_version_and_gpu_listing() -> None:
    out = subprocess.run([RIFE_BIN, "--version"], capture_output=True, text=True, check=True)
    assert out.stdout.startswith("muxiveo-rife ")
    assert all({"index", "name", "type"} <= set(gpu) for gpu in GPUS)


def test_overlong_y4m_header_is_rejected() -> None:
    """Un en-tête excessif est refusé avant la lecture des trames."""
    header = b"YUV4MPEG2 W160 H96 F25:1 Ip C420jpeg X" + b"a" * 4096 + b"\n"
    result = run_rife(header, "--factor", "2")
    assert result.returncode == 2
    assert b"en-t\xc3\xaate illisible" in result.stderr
    assert result.stdout == b""


@pytest.mark.parametrize("io_mode", ["files", "stdin", "stdout", "pipe"])
def test_distinct_files_and_pipes_preserve_direct_stream(tmp_path: Path, io_mode: str) -> None:
    """La protection des fichiers préserve les quatre modes E/S directs."""
    data = make_y4m("testsrc2=size=160x96:rate=25", frames=2)
    source = tmp_path / "entrée.y4m"
    output = tmp_path / "sortie.y4m"
    source.write_bytes(data)
    stdin = io_mode in {"stdin", "pipe"}
    stdout = io_mode in {"stdout", "pipe"}
    result = subprocess.run(
        [RIFE_BIN, "-i", "-" if stdin else str(source),
         "-o", "-" if stdout else str(output), "--factor", "1"],
        input=data if stdin else None,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    actual = parse_y4m(result.stdout if stdout else output.read_bytes())
    expected = parse_y4m(data)
    assert actual.fps == expected.fps
    assert actual.frames == expected.frames
    assert source.read_bytes() == data


@pytest.mark.parametrize("pix_fmt", ["yuv420p", "yuv420p10le"])
def test_factor_two_keeps_originals_bit_exact(pix_fmt: str) -> None:
    data = make_y4m("testsrc2=size=160x96:rate=25", frames=8, pix_fmt=pix_fmt)
    src = parse_y4m(data)
    proc = run_rife(data, "--factor", "2", "--matrix", "bt709")
    assert proc.returncode == 0, proc.stderr.decode()
    out = parse_y4m(proc.stdout)
    assert out.fps == "50:1"
    assert len(out.frames) == 2 * len(src.frames)
    assert out.frames[0::2] == src.frames
    # dernière trame : duplication de la dernière source (pas de trame suivante)
    assert out.frames[-1] == src.frames[-1]
    # trames générées distinctes des sources (mouvement réel)
    assert out.frames[1] not in (src.frames[0], src.frames[1])
    assert b"done in=8 out=16" in proc.stderr


def test_factor_three_and_target_fps() -> None:
    data = make_y4m("testsrc2=size=128x64:rate=24000/1001", frames=5)
    proc = run_rife(data, "--factor", "3", "--matrix", "bt709")
    assert proc.returncode == 0, proc.stderr.decode()
    out = parse_y4m(proc.stdout)
    assert out.fps == "72000:1001"
    assert len(out.frames) == 15

    proc = run_rife(data, "--fps", "60000/1001", "--matrix", "bt709")
    assert proc.returncode == 0, proc.stderr.decode()
    out = parse_y4m(proc.stdout)
    assert out.fps == "60000:1001"
    assert len(out.frames) == 13  # ceil(5 × 2,5)


@pytest.mark.parametrize(
    ("pix_fmt", "min_psnr"),
    [("yuv420p", 60.0), ("yuv420p10le", 60.0), ("yuv444p16le", 70.0)],
)
def test_conversion_roundtrip_is_near_lossless(pix_fmt: str, min_psnr: float) -> None:
    data = make_y4m("testsrc2=size=160x96:rate=25", frames=2, pix_fmt=pix_fmt)
    src = parse_y4m(data)
    # testsrc2 est converti en YUV par swscale avec la matrice BT.601
    proc = run_rife(data, "--debug-roundtrip", "--matrix", "bt601")
    assert proc.returncode == 0, proc.stderr.decode()
    out = parse_y4m(proc.stdout)
    depth = 16 if "16" in pix_fmt else (10 if "10" in pix_fmt else 8)
    for a, b in zip(src.frames, out.frames):
        assert _psnr(a, b, depth) >= min_psnr


def test_scene_cut_duplicates_previous_frame() -> None:
    first = make_y4m("testsrc2=size=128x64:rate=25", frames=3)
    second = make_y4m("smptebars=size=128x64:rate=25", frames=3)
    data = first + second[second.index(b"\n") + 1:]
    src = parse_y4m(data)
    proc = run_rife(data, "--matrix", "bt709")
    assert proc.returncode == 0, proc.stderr.decode()
    out = parse_y4m(proc.stdout)
    assert out.frames[5] == src.frames[2]  # trame entre la coupe : duplication
    assert b"scenes=1" in proc.stderr


def _dark_pan(seed: int, *, frames: int, gain: tuple[float, ...] = ()) -> list[bytes]:
    """Décor sombre aléatoire (luma 16 à 60 environ) en panoramique de 2 px par trame."""
    rng = np.random.default_rng(seed)
    big = np.kron(rng.uniform(0, 44, (24, 40)), np.ones((16, 16)))
    for axis in (0, 1):
        big = sum(np.roll(big, k, axis) for k in range(-4, 5)) / 9
    images = []
    for i in range(frames):
        luma = 16 + big[32:304, 32 + 2 * i:512 + 2 * i] * (gain[i] if gain else 1.0)
        images.append(np.clip(luma, 0, 255).round().astype(np.uint8).tobytes() + bytes([128]) * (240 * 136 * 2))
    return images


def _y4m_of(images: list[bytes]) -> bytes:
    return b"YUV4MPEG2 W480 H272 F24:1 Ip A1:1 C420jpeg\n" + b"".join(b"FRAME\n" + i for i in images)


def test_scene_cut_between_dark_shots() -> None:
    """Deux plans sombres de même luminosité : l'écart de luma reste loin du seuil, la coupe est vue par la structure."""
    first, second = _dark_pan(1, frames=5), _dark_pan(2, frames=5)
    proc = _run_verbose(_y4m_of(first + second), "--matrix", "bt709")
    assert proc.returncode == 0, proc.stderr.decode()
    assert b"scenes=1" in proc.stderr
    size, body = 480 * 272, proc.stdout[proc.stdout.index(b"\n") + 1:]
    middle = body[9 * (size * 3 // 2 + 6) + 6:][:size]
    assert middle == first[-1][:size]  # image entre les deux plans : la dernière du premier, jamais un mélange


def test_scene_cut_after_an_unsteady_shot() -> None:
    """Premier plan agité (images sans rapport entre elles), second calme : la coupe se décide avec l'image suivante."""
    first = [_dark_pan(1, frames=1)[0], *(_blend(_dark_pan(1, frames=1)[0], _dark_pan(10 + i, frames=1)[0]) for i in range(4))]
    second = _dark_pan(2, frames=5)
    cuts = []
    for tail in (5, 1):  # suivie de son plan, puis sur la dernière trame du flux : rien ne la confirme
        proc = _run_verbose(_y4m_of(first + second[:tail]), "--matrix", "bt709", "--scene-marks")
        assert proc.returncode == 0, proc.stderr.decode()
        frames, marks = _marked_frames(proc.stdout)
        assert len(frames) == 2 * (5 + tail)
        cuts.append((frames[9] == first[-1], 10 in marks))
    assert cuts == [(True, True), (False, False)]


def test_first_pair_is_judged_with_the_next_one() -> None:
    """Flux qui commence en pleine action : aucune coupe à la première paire ; vraie coupe dès la deuxième image : vue."""
    still = _dark_pan(1, frames=1)[0]
    unsteady = [still, *(_blend(still, _dark_pan(10 + i, frames=1)[0]) for i in range(4))]
    for images, marks in ((unsteady, []), (unsteady[:2], []), ([still, *_dark_pan(2, frames=4)], [2])):
        proc = _run_verbose(_y4m_of(images), "--matrix", "bt709", "--scene-marks")
        assert _marked_frames(proc.stdout)[1] == marks, proc.stderr.decode()


def _marked_frames(data: bytes) -> tuple[list[bytes], list[int]]:
    """Trames 480 × 272 4:2:0 8 bits et rangs de celles que le moteur marque comme début de plan."""
    size, at, frames, marks = 480 * 272 * 3 // 2, data.index(b"\n") + 1, [], []
    while at < len(data):
        end = data.index(b"\n", at) + 1
        if data[at:end] == b"FRAME XMVOCUT\n":
            marks.append(len(frames))
        frames.append(data[end:end + size])
        at = end + size
    return frames, marks


def test_cuts_are_passed_on_and_obeyed() -> None:
    """--scene-marks : coupe vue par la structure transmise en aval ; coupe annoncée jamais traversée."""
    first, second = _dark_pan(1, frames=5), _dark_pan(2, frames=5)
    proc = _run_verbose(_y4m_of(first + second), "--matrix", "bt709", "--scene-marks")
    assert proc.returncode == 0 and _marked_frames(proc.stdout)[1] == [10], proc.stderr.decode()
    pan = _dark_pan(1, frames=6)
    marked = _y4m_of(pan[:3]) + _y4m_of(pan[3:])[len(_y4m_of([])):].replace(b"FRAME\n", b"FRAME XMVOCUT\n", 1)
    proc = _run_verbose(marked, "--matrix", "bt709", "--scene-marks")
    frames, marks = _marked_frames(proc.stdout)
    assert marks == [6] and frames[5] == pan[2] and frames[3] != pan[1]


def _bars(vertical: bool, low: int, high: int) -> bytes:
    luma = np.where((np.indices((272, 480))[1 if vertical else 0] // 8) % 2, high, low)
    return luma.astype(np.uint8).tobytes() + bytes([128]) * (240 * 136 * 2)


def test_flat_pictures_decide_a_cut_only_against_a_textured_one() -> None:
    flat = _bars(False, 32, 32)
    for images, cuts in (([_bars(False, 16, 48)] * 3 + [flat] * 3, [6]),      # vers un aplat
                         ([flat] * 3 + [_bars(False, 16, 48)] * 3, [6])):     # depuis un aplat
        proc = _run_verbose(_y4m_of(images), "--matrix", "bt709", "--scene-marks")
        assert _marked_frames(proc.stdout)[1] == cuts, proc.stderr.decode()
    # retour douteux des bandes horizontales, puis aplat : l'aplat ne confirme rien
    images = [_bars(False, 16, 48), _bars(True, 16, 48), _bars(False, 24, 40), flat]
    proc = _run_verbose(_y4m_of(images), "--matrix", "bt709", "--scene-marks")
    assert 4 not in _marked_frames(proc.stdout)[1], proc.stderr.decode()


def test_highest_threshold_leaves_structure_out() -> None:
    proc = _run_verbose(_y4m_of(_dark_pan(1, frames=5) + _dark_pan(2, frames=5)), "--matrix", "bt709", "--scene-threshold", "100")
    assert proc.returncode == 0 and b"scenes=0" in proc.stderr


def test_range_is_announced_as_used() -> None:
    data = make_y4m("testsrc2=size=96x64:rate=25", frames=2, pix_fmt="yuv420p10le")
    head, body = data.split(b"\n", 1)
    head = re.sub(rb" XCOLORRANGE=\w+", b"", head)
    full, limited, eight = ("--range", "full"), ("--range", "limited"), ("--output-depth", "8")
    for received, args, expected in ((["FULL"], (), "FULL"), (["FULL"], limited, "LIMITED"), (["FULL"], (*limited, *eight), "LIMITED"),
                                     (["LIMITED", "FULL"], (), None), ([], (), ""), ([], full, "FULL"), ([], (*full, *eight), "FULL")):
        tokens = b"".join(b" XCOLORRANGE=" + token.encode() for token in received)
        proc = run_rife(head + tokens + b"\n" + body, "--factor", "1", "--matrix", "bt709", *args)
        assert proc.returncode == 0, proc.stderr.decode()
        found = re.findall(rb"XCOLORRANGE=(\w+)", proc.stdout.split(b"\n", 1)[0])
        assert len(found) == (expected != "") and (not expected or found == [expected.encode()]), (received, args, found)


def _blend(a: bytes, b: bytes) -> bytes:
    """Décor a, en partie recouvert du décor b : ressemblance réduite sans être nulle."""
    x, y = np.frombuffer(a, np.uint8).astype(np.float64), np.frombuffer(b, np.uint8)
    return np.round(0.5 * x + 0.5 * y).astype(np.uint8).tobytes()


def test_flash_and_motion_are_not_scene_cuts() -> None:
    """Un éclairage qui change d'un coup sur un décor en mouvement garde sa structure : interpolé, pas coupé."""
    images = _dark_pan(1, frames=10, gain=(1, 1, 1, 1, 1.8, 1.8, 1, 1, 1, 1))
    proc = _run_verbose(_y4m_of(images), "--matrix", "bt709")
    assert proc.returncode == 0, proc.stderr.decode()
    assert b"scenes=0" in proc.stderr


def test_static_pairs_are_duplicated() -> None:
    data = make_y4m("color=c=gray:size=96x64:rate=25", frames=4)
    src = parse_y4m(data)
    proc = run_rife(data, "--matrix", "bt709")
    assert proc.returncode == 0, proc.stderr.decode()
    out = parse_y4m(proc.stdout)
    assert all(frame == src.frames[0] for frame in out.frames)
    assert b"interpolated=0" in proc.stderr


def test_interlaced_input_is_rejected() -> None:
    data = make_y4m("testsrc2=size=96x64:rate=25", frames=2)
    data = data.replace(b" Ip ", b" It ", 1)
    proc = run_rife(data, "--matrix", "bt709")
    assert proc.returncode == 2
    assert b"entrelac" in proc.stderr


def test_unknown_model_fails_with_gpu_exit_code() -> None:
    data = make_y4m("testsrc2=size=96x64:rate=25", frames=2)
    proc = run_rife(data, "--model", "rife-inexistant", "--matrix", "bt709")
    assert proc.returncode == 3


@pytest.mark.parametrize("model", ["rife-v4.6", "rife-v4.15-lite"])
def test_uhd_mode_keeps_originals_and_changes_interpolation(model: str) -> None:
    data = make_y4m("testsrc2=size=160x96:rate=25", frames=4, pix_fmt="yuv420p10le")
    src = parse_y4m(data)
    normal = run_rife(data, "--model", model, "--factor", "2", "--matrix", "bt709")
    uhd = run_rife(data, "--model", model, "--uhd", "--factor", "2", "--matrix", "bt709")
    assert normal.returncode == 0, normal.stderr.decode()
    assert uhd.returncode == 0, uhd.stderr.decode()
    out = parse_y4m(uhd.stdout)
    assert len(out.frames) == 2 * len(src.frames)
    assert out.frames[0::2] == src.frames
    # graphe réécrit (échelles x2) : trames générées différentes du mode normal
    assert out.frames[1] != parse_y4m(normal.stdout).frames[1]


def test_uhd_mode_rejects_unrecognized_graph(tmp_path: Path) -> None:
    model = tmp_path / "rife-sans-interp"
    model.mkdir()
    (model / "flownet.param").write_text("7767517\n1 1\nInput in0 0 1 in0\n")
    (model / "flownet.bin").write_bytes(b"")
    data = make_y4m("testsrc2=size=96x64:rate=25", frames=2)
    proc = run_rife(data, "--model", str(model), "--uhd", "--matrix", "bt709")
    assert proc.returncode == 3
    assert "mode UHD" in proc.stderr.decode()


@pytest.mark.parametrize("tta", ["2", "4", "8"])
def test_tta_keeps_originals_and_averages_variants(tta: str) -> None:
    data = make_y4m("testsrc2=size=160x96:rate=25", frames=4, pix_fmt="yuv420p10le")
    src = parse_y4m(data)
    plain = run_rife(data, "--factor", "2", "--matrix", "bt709")
    averaged = run_rife(data, "--tta", tta, "--factor", "2", "--matrix", "bt709")
    assert plain.returncode == 0, plain.stderr.decode()
    assert averaged.returncode == 0, averaged.stderr.decode()
    out = parse_y4m(averaged.stdout)
    assert len(out.frames) == 2 * len(src.frames)
    assert out.frames[0::2] == src.frames
    # moyenne de variantes : trame générée différente de l'inférence simple, mais proche
    plain_frame = parse_y4m(plain.stdout).frames[1]
    assert out.frames[1] != plain_frame
    assert _psnr(out.frames[1], plain_frame, 10) > 25.0


def test_tta_rejects_unsupported_count() -> None:
    data = make_y4m("testsrc2=size=96x64:rate=25", frames=2)
    proc = run_rife(data, "--tta", "3", "--matrix", "bt709")
    assert proc.returncode == 1
    assert b"--tta" in proc.stderr


# ---------------------------------------------------------------------------
# Moteur hybride (RIFE + compensation de mouvement par blocs), 1.3.0+
# ---------------------------------------------------------------------------

def _rife_version() -> tuple[int, ...]:
    if not RIFE_BIN:
        return ()
    out = subprocess.run([RIFE_BIN, "--version"], capture_output=True, text=True, timeout=15, check=False).stdout
    parts = (out.split() + ["", ""])[1].split(".")
    return tuple(int(p) for p in parts if p.isdigit())


needs_hybrid = pytest.mark.skipif(_rife_version() < (1, 3, 0), reason="moteur hybride : muxiveo-rife ≥ 1.3.0")


@needs_hybrid
def test_gpu_listing_reports_nvof_availability() -> None:
    assert all(isinstance(gpu.get("nvof"), bool) and gpu.get("nvof_status") for gpu in GPUS)


@needs_hybrid
@pytest.mark.parametrize("pix_fmt", ["yuv420p", "yuv420p10le"])
def test_hybrid_factor_two_keeps_originals_bit_exact(pix_fmt: str) -> None:
    data = make_y4m("testsrc2=size=160x96:rate=25", frames=8, pix_fmt=pix_fmt)
    src = parse_y4m(data)
    proc = run_rife(data, "--engine", "hybrid", "--factor", "2", "--matrix", "bt709")
    assert proc.returncode == 0, proc.stderr.decode()
    out = parse_y4m(proc.stdout)
    assert out.fps == "50:1"
    assert out.frames[0::2] == src.frames
    assert out.frames[1] not in (src.frames[0], src.frames[1])
    assert b"done in=8 out=16" in proc.stderr
    depth = 10 if "10" in pix_fmt else 8
    plain = parse_y4m(run_rife(data, "--factor", "2", "--matrix", "bt709").stdout)
    # même scène que RIFE seul, sans être la même image
    assert _psnr(out.frames[1], plain.frames[1], depth) > 20.0


@needs_hybrid
def test_hybrid_target_fps_and_factor_four() -> None:
    data = make_y4m("testsrc2=size=128x64:rate=24000/1001", frames=5)
    proc = run_rife(data, "--engine", "hybrid", "--fps", "60000/1001", "--matrix", "bt709")
    assert proc.returncode == 0, proc.stderr.decode()
    out = parse_y4m(proc.stdout)
    assert out.fps == "60000:1001"
    assert len(out.frames) == 13  # ceil(5 × 2,5)
    proc = run_rife(data, "--engine", "hybrid", "--factor", "4", "--matrix", "bt709")
    assert proc.returncode == 0, proc.stderr.decode()
    out = parse_y4m(proc.stdout)
    assert len(out.frames) == 20
    assert out.frames[0::4] == parse_y4m(data).frames


@needs_hybrid
def test_hybrid_pairs_do_not_share_state() -> None:
    """Chaque paire est interpolée indépendamment, même après une paire figée sautée."""
    base = parse_y4m(make_y4m("testsrc2=size=160x96:rate=25", frames=5))
    header = make_y4m("testsrc2=size=160x96:rate=25", frames=1).split(b"\n", 1)[0] + b"\n"

    def stream(frames: list[bytes]) -> bytes:
        return header + b"".join(b"FRAME\n" + f for f in frames)

    frames = [base.frames[0], base.frames[1], base.frames[1], base.frames[2], base.frames[3], base.frames[4]]
    args = ("--engine", "hybrid", "--nvof", "off", "--factor", "2", "--matrix", "bt709")
    full = run_rife(stream(frames), *args)
    assert full.returncode == 0, full.stderr.decode()
    out = parse_y4m(full.stdout)
    assert b"static=1" in full.stderr
    for k in (0, 2, 3, 4):
        pair = run_rife(stream(frames[k:k + 2]), *args)
        assert pair.returncode == 0, pair.stderr.decode()
        assert out.frames[2 * k + 1] == parse_y4m(pair.stdout).frames[1], f"paire {k}"


@needs_hybrid
def test_hybrid_keeps_scene_cut_and_static_duplication() -> None:
    first = make_y4m("testsrc2=size=128x64:rate=25", frames=3)
    second = make_y4m("smptebars=size=128x64:rate=25", frames=3)
    data = first + second[second.index(b"\n") + 1:]
    src = parse_y4m(data)
    proc = run_rife(data, "--engine", "hybrid", "--matrix", "bt709")
    assert proc.returncode == 0, proc.stderr.decode()
    assert parse_y4m(proc.stdout).frames[5] == src.frames[2]
    assert b"scenes=1" in proc.stderr

    still = make_y4m("color=c=gray:size=96x64:rate=25", frames=4)
    proc = run_rife(still, "--engine", "hybrid", "--matrix", "bt709")
    assert proc.returncode == 0, proc.stderr.decode()
    assert b"interpolated=0" in proc.stderr


@needs_hybrid
@pytest.mark.parametrize("extra", [["--tta", "2"], ["--uhd"], ["--model", "rife-v4.15-lite"]])
def test_hybrid_combines_with_rife_options(extra: list[str]) -> None:
    data = make_y4m("testsrc2=size=160x96:rate=25", frames=4, pix_fmt="yuv420p10le")
    src = parse_y4m(data)
    proc = run_rife(data, "--engine", "hybrid", *extra, "--factor", "2", "--matrix", "bt709")
    assert proc.returncode == 0, proc.stderr.decode()
    out = parse_y4m(proc.stdout)
    assert out.frames[0::2] == src.frames


@needs_hybrid
def test_hybrid_reports_optical_flow_status() -> None:
    data = make_y4m("testsrc2=size=96x64:rate=25", frames=3)
    gpu = _tested_gpu()
    for nvof, expected in (("off", "désactivé"), ("auto", "actif" if gpu.get("nvof") else "indisponible")):
        proc = subprocess.run(
            [RIFE_BIN, "-g", str(_test_gpu()), "--engine", "hybrid", "--nvof", nvof, "--matrix", "bt709"],
            input=data, capture_output=True, timeout=120, check=False,
        )
        assert proc.returncode == 0, proc.stderr.decode()
        assert f"moteur hybrid | flux optique NVIDIA : {expected}" in proc.stderr.decode()


@needs_hybrid
def test_hybrid_exits_cleanly_with_unconsumed_nvof_job() -> None:
    """Flux NVOF lancé en avance pour une paire finale figée (jamais consommé) : sortie propre.

    Ses tampons étaient rendus à un pool déjà détruit (double free, SIGABRT après « done », 1.15.0).
    """
    if not _tested_gpu().get("nvof"):
        pytest.skip("flux optique NVIDIA indisponible")
    base = parse_y4m(make_y4m("testsrc2=size=640x360:rate=24", frames=4, pix_fmt="yuv420p10le"))
    header = make_y4m("testsrc2=size=640x360:rate=24", frames=1, pix_fmt="yuv420p10le").split(b"\n", 1)[0] + b"\n"
    frames = base.frames + [base.frames[-1]] * 3
    data = header + b"".join(b"FRAME\n" + f for f in frames)
    proc = subprocess.run(
        [RIFE_BIN, "-g", str(_test_gpu()), "--engine", "hybrid", "--nvof", "auto", "--factor", "5/2", "--matrix", "bt2020nc"],
        input=data, capture_output=True, timeout=600, check=False,
    )
    err = proc.stderr.decode()
    assert proc.returncode == 0, err
    # flux NVIDIA réellement calculé (pas de repli silencieux) : la paire finale figée a reçu un calcul anticipé
    assert "flux optique NVIDIA : actif" in err and "flux optique NVIDIA désactivé" not in err
    selected = re.search(r"sélecteur : (\d+) image\(s\) avec le candidat flux NVIDIA", err)
    assert selected and int(selected.group(1)) > 0, err
    assert "static=3" in err
    assert len(parse_y4m(proc.stdout).frames) == 18  # ceil(7 × 2,5)


@needs_hybrid
@pytest.mark.parametrize("engine", ["rife", "hybrid", "mc"])
@pytest.mark.parametrize("size", ["1742x676", "1750x660"])
def test_frame_size_not_multiple_of_16_bytes(engine: str, size: str) -> None:
    # trame de taille non multiple de 16 octets : ncnn copie la taille alignée (débordement corrigé en 1.5.0)
    data = make_y4m(f"testsrc2=size={size}:rate=24", frames=4, pix_fmt="yuv420p10le")
    src = parse_y4m(data)
    proc = run_rife(data, "--engine", engine, "--factor", "2", "--matrix", "bt709")
    assert proc.returncode == 0, proc.stderr.decode()
    assert parse_y4m(proc.stdout).frames[0::2] == src.frames


@needs_hybrid
@pytest.mark.parametrize("args", [["--engine", "magic"], ["--nvof", "on"]])
def test_hybrid_rejects_unknown_option_values(args: list[str]) -> None:
    data = make_y4m("testsrc2=size=96x64:rate=25", frames=2)
    proc = run_rife(data, *args, "--matrix", "bt709")
    assert proc.returncode == 1
    assert args[0].encode() in proc.stderr


# ---------------------------------------------------------------------------
# Grands mouvements du moteur hybride (RIFE à flux demi-résolution), 1.5.0+
# ---------------------------------------------------------------------------

needs_large_motion = pytest.mark.skipif(_rife_version() < (1, 5, 0), reason="grands mouvements : muxiveo-rife ≥ 1.5.0")


def _panning(step: int) -> bytes:
    """Panoramique horizontal de ``step`` px par image (mire recadrée)."""
    return make_y4m(f"testsrc2=size=640x192:rate=25,crop=320:192:n*{step}:0", frames=6)


def _run_verbose(data: bytes, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([RIFE_BIN, "-g", str(_test_gpu()), *args], input=data, capture_output=True,
                          timeout=600, check=False)


@needs_large_motion
def test_large_motion_pass_replaces_hybrid_on_fast_pan() -> None:
    data = _panning(48)
    src = parse_y4m(data)
    common = ("--engine", "hybrid", "--nvof", "off", "--scene-threshold", "0", "--factor", "2", "--matrix", "bt709")
    on = _run_verbose(data, *common)
    off = _run_verbose(data, *common, "--large-motion", "off")
    assert on.returncode == 0, on.stderr.decode()
    assert off.returncode == 0, off.stderr.decode()
    assert "grands mouvements : RIFE flux demi-résolution au-delà de 16 px" in on.stderr.decode()
    assert "grands mouvements : 5 paire(s) sur 5" in on.stderr.decode()
    assert "grands mouvements : désactivé" in off.stderr.decode()
    out_on, out_off = parse_y4m(on.stdout), parse_y4m(off.stdout)
    assert out_on.frames[0::2] == src.frames
    assert out_on.frames[1::2] != out_off.frames[1::2]


@needs_large_motion
def test_large_motion_pass_skipped_below_threshold() -> None:
    data = _panning(2)
    common = ("--engine", "hybrid", "--nvof", "off", "--scene-threshold", "0", "--factor", "2", "--matrix", "bt709")
    on = _run_verbose(data, *common, "--large-motion", "64")
    off = _run_verbose(data, *common, "--large-motion", "off")
    assert on.returncode == 0, on.stderr.decode()
    assert "grands mouvements : 0 paire(s) sur 5" in on.stderr.decode()
    # aucune paire au-delà du seuil : image identique à l'hybride seul (padding x2 sans effet sur 320x192)
    assert parse_y4m(on.stdout).frames == parse_y4m(off.stdout).frames


@needs_large_motion
def test_large_motion_option_values() -> None:
    data = make_y4m("testsrc2=size=96x64:rate=25", frames=2)
    bad = run_rife(data, "--engine", "hybrid", "--large-motion", "fast", "--matrix", "bt709")
    assert bad.returncode == 1 and b"--large-motion" in bad.stderr
    custom = _run_verbose(data, "--engine", "hybrid", "--large-motion", "24", "--matrix", "bt709")
    assert custom.returncode == 0, custom.stderr.decode()
    assert "au-delà de 24 px" in custom.stderr.decode()
    uhd = _run_verbose(data, "--engine", "hybrid", "--uhd", "--matrix", "bt709")
    assert uhd.returncode == 0, uhd.stderr.decode()
    assert "grands mouvements : flux demi-résolution partout (--uhd)" in uhd.stderr.decode()


# ---------------------------------------------------------------------------
# Sélecteur appris par blocs et mode Ultra, 1.6.0+
# ---------------------------------------------------------------------------

needs_selector = pytest.mark.skipif(_rife_version() < (1, 6, 0), reason="sélecteur appris : muxiveo-rife ≥ 1.6.0")
_SEL = ("--engine", "hybrid", "--scene-threshold", "0", "--matrix", "bt709")


@needs_selector
@pytest.mark.parametrize(("step", "extreme"), [(2, 0), (48, 5)])
def test_fast_mode_reads_whole_images_on_extreme_motion(step: int, extreme: int) -> None:
    """mvo2, mode rapide : images entières au-delà d'un 48e de la largeur, rendu inchangé en deçà."""
    if not (Path(RIFE_BIN).resolve().parent / "rife-models" / "rife-v4.15-mvo2" / "flownet.param").is_file():
        pytest.skip("modèle rife-v4.15-mvo2 absent")
    data = _panning(step)
    common = ("--model", "rife-v4.15-mvo2", "--engine", "hybrid", "--uhd", "--nvof", "off", "--scene-threshold", "0",
              "--backend", "vulkan", "--factor", "2", "--matrix", "bt709")
    on = _run_verbose(data, *common)
    off = _run_verbose(data, *common, "--large-motion", "off")
    assert on.returncode == 0 and off.returncode == 0, on.stderr.decode() + off.stderr.decode()
    assert f"grands mouvements : {extreme} paire(s) sur 5" in on.stderr.decode()
    assert (on.stdout == off.stdout) is (extreme == 0)


@needs_selector
@pytest.mark.parametrize("extra", [[], ["--ultra"], ["--nvof", "off"], ["--ultra", "--nvof", "off"]])
@pytest.mark.parametrize("pix_fmt", ["yuv420p", "yuv420p10le"])
def test_selector_keeps_originals_bit_exact(extra: list[str], pix_fmt: str) -> None:
    data = _panning(6) if pix_fmt == "yuv420p" else make_y4m(
        "testsrc2=size=640x192:rate=25,crop=320:192:n*6:0", frames=6, pix_fmt=pix_fmt)
    src = parse_y4m(data)
    proc = run_rife(data, *_SEL, *extra, "--factor", "2")
    assert proc.returncode == 0, proc.stderr.decode()
    out = parse_y4m(proc.stdout)
    assert out.frames[0::2] == src.frames
    assert all(f not in src.frames for f in out.frames[1:-1:2])  # dernière image : duplication de fin de flux
    fps = run_rife(data, *_SEL, *extra, "--fps", "60/1")
    assert fps.returncode == 0, fps.stderr.decode()
    assert len(parse_y4m(fps.stdout).frames) == 15  # ceil(6 × 2,4)


@needs_selector
def test_selector_reports_weights_and_changes_interpolation() -> None:
    data = _panning(6)
    learned = _run_verbose(data, *_SEL, "--nvof", "off", "--model", "rife-v4.15")
    rule = _run_verbose(data, *_SEL, "--nvof", "off", "--model", "rife-v4.15", "--selector", "off")
    ultra = _run_verbose(data, *_SEL, "--nvof", "off", "--model", "rife-v4.15", "--ultra")
    for proc in (learned, rule, ultra):
        assert proc.returncode == 0, proc.stderr.decode()
    assert "sélecteur : appris (v4.15)" in learned.stderr.decode()
    assert "sélecteur : règle fixe" in rule.stderr.decode()
    assert "sélecteur : appris (v4.15, Ultra)" in ultra.stderr.decode()
    frames = [parse_y4m(p.stdout).frames[1::2] for p in (learned, rule, ultra)]
    assert frames[0] != frames[1] and frames[0] != frames[2]
    # même scène : écarts limités aux zones où les candidats divergent
    assert all(_psnr(a, b, 8) > 25.0 for a, b in zip(frames[0], frames[2]))
    v46 = _run_verbose(data, *_SEL, "--nvof", "off", "--model", "rife-v4.6")
    assert v46.returncode == 0, v46.stderr.decode()
    assert "sélecteur : appris (v4.6)" in v46.stderr.decode()


@needs_selector
def test_selector_uses_fine_tuned_model_weights() -> None:
    models = Path(RIFE_BIN).resolve().parent / "rife-models"
    if not (models / "rife-v4.15-mvo1" / "flownet.param").is_file():
        pytest.skip("modèle rife-v4.15-mvo1 absent")
    data = _panning(6)
    src = parse_y4m(data)
    proc = _run_verbose(data, *_SEL, "--nvof", "off", "--model", "rife-v4.15-mvo1", "--factor", "2")
    assert proc.returncode == 0, proc.stderr.decode()
    assert "sélecteur : appris (v4.15 MVO)" in proc.stderr.decode()
    assert parse_y4m(proc.stdout).frames[0::2] == src.frames


@needs_selector
@pytest.mark.parametrize(("family", "mode"), [("v415mvo2", ()), ("v415mvo2uhd", ("--uhd",))])
def test_selector_network_only_drives_its_model(tmp_path: Path, family: str, mode: tuple[str, ...]) -> None:
    """Section « network » : corrige les scores de rife-v4.15-mvo2 à l'échelle de flux de son réseau, jamais ceux d'un
    autre modèle ; sans réseau, le mode rapide garde la règle fixe."""
    exe_models = Path(RIFE_BIN).resolve().parent / "rife-models"
    if any(not (exe_models / m / "flownet.param").is_file() for m in ("rife-v4.15-mvo1", "rife-v4.15-mvo2")):
        pytest.skip("modèles rife-v4.15-mvo1 et rife-v4.15-mvo2 requis")
    base = (exe_models / "selector.txt").read_text(encoding="utf-8").split("\nnetwork ")[0]
    base = base.replace("muxiveo-rife-selector 1", "muxiveo-rife-selector 2", 1) + "\n"
    zeros = lambda n: " ".join(["0"] * n)  # noqa: E731
    plain, only_r1 = tmp_path / "base.txt", tmp_path / "r1.txt"
    plain.write_text(base, encoding="utf-8")
    only_r1.write_text(base + f"network {family} 102 4\nmu {zeros(102)}\nsd {' '.join(['1'] * 102)}\nlayer {zeros(412)}\n"
                       f"layer {zeros(20)}\nlayer {zeros(20)} 80 0 0 0 0\n", encoding="utf-8")
    # texture sans motif répétitif (la priorité à la compensation de mouvement n'y intervient pas), pas sous le 48e de la
    # largeur : au-delà, le mode rapide lit les images entières
    data = make_y4m("color=gray:size=1216x192:rate=25,noise=alls=100:all_seed=7,gblur=sigma=1,"
                    "crop=896:192:n*14:0", frames=6)

    def run(model: str, *extra: str) -> tuple[list[bytes], str]:
        proc = _run_verbose(data, "--factor", "2", "--nvof", "off", "--scene-threshold", "0", "--model", model, *mode,
                            *extra)
        assert proc.returncode == 0, proc.stderr.decode()
        return parse_y4m(proc.stdout).frames, proc.stderr.decode()

    hybrid = ("--engine", "hybrid", "--selector-weights")
    assert run("rife-v4.15-mvo1", *hybrid, str(plain))[0] == run("rife-v4.15-mvo1", *hybrid, str(only_r1))[0]
    learned, log = run("rife-v4.15-mvo2", *hybrid, str(only_r1))
    assert "sélecteur : appris (v4.15 MVO2)" in log
    rife, _ = run("rife-v4.15-mvo2", "--engine", "rife")
    linear, log = run("rife-v4.15-mvo2", *hybrid, str(plain))
    assert ("règle fixe" in log) is bool(mode)
    assert linear[1::2] != learned[1::2]
    # --uhd : la compensation reste imposée aux blocs qu'elle explique bien et où RIFE s'en écarte
    floor = 38.0 if mode else 55.0
    assert all(_psnr(a, b, 8) > floor for a, b in zip(learned[1::2], rife[1::2]))
    if not mode:
        # grands mouvements, second réseau seul retenu : le rendu du mode rapide, sur images réduites
        only_r05 = tmp_path / "r05.txt"
        only_r05.write_text(only_r1.read_text(encoding="utf-8").replace("80 0 0 0 0", "0 80 0 0 0"), encoding="utf-8")
        second, log = run("rife-v4.15-mvo2", *hybrid, str(only_r05), "--large-motion", "1")
        assert "grands mouvements : 5 paire(s) sur 5" in log
        fast, _ = run("rife-v4.15-mvo2", "--engine", "rife", "--uhd")
        assert np.mean([_psnr(a, b, 8) for a, b in zip(second[1::2], fast[1::2])]) > 45.0
        assert second[1::2] != learned[1::2]


@needs_selector
@pytest.mark.parametrize("mode", [(), ("--uhd",)])
def test_mvo2_selector_repairs_periodic_pattern(mode: tuple[str, ...]) -> None:
    """Mire figée qui défile de 16 px par image : l'hybride de mvo2 bat RIFE seul face à l'image exacte."""
    if not (Path(RIFE_BIN).resolve().parent / "rife-models" / "rife-v4.15-mvo2" / "flownet.param").is_file():
        pytest.skip("modèle rife-v4.15-mvo2 absent")

    def pan(step: int, frames: int) -> bytes:
        width = 800 if mode else 320  # --uhd : pas sous le 48e de la largeur (images entières au-delà)
        return make_y4m(f"testsrc2=size={width + 320}x192:rate=25,trim=end_frame=1,loop=loop=-1:size=1,"
                        f"setpts=N/25/TB,crop={width}:192:n*{step}:0", frames=frames)

    truth = parse_y4m(pan(8, 10)).frames[3::2]
    result: dict[str, list[float]] = {}
    for engine in ("rife", "hybrid"):
        proc = _run_verbose(pan(16, 6), "--engine", engine, "--nvof", "off", "--model", "rife-v4.15-mvo2", "--factor", "2", *mode)
        assert proc.returncode == 0, proc.stderr.decode()
        result[engine] = [_psnr(a, b, 8) for a, b in zip(parse_y4m(proc.stdout).frames[3::2], truth)]
    assert all(h > r for h, r in zip(result["hybrid"], result["rife"]))
    assert sum(result["hybrid"]) / len(truth) > sum(result["rife"]) / len(truth) + 3.0


def _gray_clip(pictures: list[np.ndarray]) -> bytes:
    height, width = pictures[0].shape
    return b"YUV4MPEG2 W%d H%d F25:1 Ip A1:1 C420\n" % (width, height) + b"".join(
        b"FRAME\n" + np.clip(np.rint(x), 16, 235).astype(np.uint8).tobytes() + b"\x80" * (width * height // 2) for x in pictures)


def _luma(raw: bytes, width: int, height: int) -> np.ndarray:
    return np.frombuffer(raw, np.uint8)[:width * height].reshape(height, width).astype(float)


def _texture(height: int, width: int, seed: int) -> np.ndarray:
    """Texture fine à bande limitée : une déformation bilinéaire d'un demi-pixel l'adoucit, une bicubique bien moins."""
    noise = np.random.default_rng(seed).normal(0, 1, (height, width))
    kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16
    for axis in (0, 1):
        noise = np.apply_along_axis(lambda row: np.convolve(row, kernel, "same"), axis, noise)
    return noise / noise.std() * 25 + 120


def _detail(image: np.ndarray) -> float:
    return float(np.abs(np.diff(image[64:-64, 64:-64], axis=1)).mean())


def _needs(*models: str) -> None:
    if any(not (Path(RIFE_BIN).resolve().parent / "rife-models" / m / "flownet.param").is_file() for m in models):
        pytest.skip("modèles requis : " + ", ".join(models))


@needs_hybrid
def test_motion_candidate_is_as_sharp_as_the_network() -> None:
    """Déplacement de 5 px, donc d'un demi-pixel à mi-chemin : la compensation de mouvement garde le détail avec un
    modèle à déformation bicubique ; les autres modèles gardent leur rendu."""
    _needs("rife-v4.15-mvo1", "rife-v4.15-mvo2")
    wall = _texture(320, 704, 5)
    data = _gray_clip([wall[:, 5 * n:5 * n + 640] for n in range(4)])
    kept = {}
    for model in ("rife-v4.15-mvo1", "rife-v4.15-mvo2"):
        proc = _run_verbose(data, "--engine", "mc", "--nvof", "off", "--scene-threshold", "0", "--model", model,
                            "--factor", "2")
        assert proc.returncode == 0, proc.stderr.decode()
        kept[model] = min(_detail(_luma(raw, 640, 320)) for raw in parse_y4m(proc.stdout).frames[1:6:2]) / _detail(wall)
    assert kept["rife-v4.15-mvo2"] > 0.9
    assert kept["rife-v4.15-mvo2"] > kept["rife-v4.15-mvo1"] + 0.08


@needs_selector
@pytest.mark.parametrize(("width", "step", "inside", "edge"), [(1200, 24, 1.0, 1.7), (960, 30, 5.0, 6.0)])
def test_fast_mode_keeps_mullions_at_the_frame_edge(width: int, step: int, inside: float, edge: float) -> None:
    """Façade à montants fins qui défile jusqu'au bord du cadre : --uhd y rend le motif comme à l'intérieur ; sur un
    mouvement extrême (un 32e de la largeur), les images entières gardent la façade, que les images réduites perdent."""
    _needs("rife-v4.15-mvo2")
    height, frames = 512, 8
    y, x = np.mgrid[:height + frames * step, :width]
    wall = np.where((x % 40 < 6) | (y % 56 < 6), 70.0, 170.0) + _texture(*x.shape, 3) * 0.2 - 24
    data = _gray_clip([wall[n * step:n * step + height] for n in range(frames)])
    proc = _run_verbose(data, "--engine", "hybrid", "--uhd", "--nvof", "off", "--scene-threshold", "0",
                        "--model", "rife-v4.15-mvo2", "--factor", "2")
    assert proc.returncode == 0, proc.stderr.decode()
    rim, middle = [], []
    for n, raw in enumerate(parse_y4m(proc.stdout).frames[1:2 * (frames - 1):2]):
        offset = n * step + step // 2
        error = np.abs(_luma(raw, width, height) - wall[offset:offset + height])[:, 96:-96]
        rim += [error[:32].mean(), error[-32:].mean()]
        middle.append(error[96:-96].mean())
    assert np.mean(middle) < inside, middle
    # médiane : une traverse qui vient d'entrer dans le cadre n'existe que dans une source
    assert np.median(rim) < edge, rim


def test_fast_mode_of_a_separate_ending_keeps_full_resolution_detail() -> None:
    """--uhd, fin séparée : le flux vient d'images réduites de moitié, jamais les pixels de l'image créée."""
    _needs("rife-v4.15-mvo2")
    wall = _texture(384, 704, 11)
    data = _gray_clip([wall[:, 4 * n:4 * n + 640] for n in range(4)])
    proc = _run_verbose(data, "--uhd", "--scene-threshold", "0", "--model", "rife-v4.15-mvo2", "--factor", "2")
    assert proc.returncode == 0, proc.stderr.decode()
    for n, raw in enumerate(parse_y4m(proc.stdout).frames[1:6:2]):
        image, truth = _luma(raw, 640, 384), wall[:, 4 * n + 2:4 * n + 642]
        assert _detail(image) > 0.95 * _detail(truth)
        assert np.abs(image - truth)[64:-64, 64:-64].mean() < 2.0


@needs_selector
@pytest.mark.parametrize("mode", [(), ("--uhd",)])
def test_mvo2_selector_keeps_slats_sharp(mode: tuple[str, ...]) -> None:
    """Lames de 20 px défilant de 28 px par image dans un décor texturé : jamais de moyenne grise de deux candidats
    décalés (contours des lames de chaque image créée ≥ 95 % de ceux de la source)."""
    if not (Path(RIFE_BIN).resolve().parent / "rife-models" / "rife-v4.15-mvo2" / "flownet.param").is_file():
        pytest.skip("modèle rife-v4.15-mvo2 absent")
    width, height, frames, step = 960, 512, 6, 28
    wall = np.random.default_rng(3).normal(0, 1, (height + 64, width + 400))
    for axis in (0, 1):
        for _ in range(2):
            wall = np.apply_along_axis(lambda row: np.convolve(row, np.ones(9) / 9, "same"), axis, wall)
    wall = (wall / wall.std() * 18 + 110)[32:32 + height]
    top, bottom, left, right = 150, 360, 330, 850
    wall[top:bottom, left:right] = np.where(np.arange(left, right) % 20 < 10, 60.0, 180.0)

    def picture(offset: int):
        return np.clip(wall[:, offset:offset + width], 16, 235).astype(np.uint8)

    data = b"YUV4MPEG2 W%d H%d F25:1 Ip A1:1 C420\n" % (width, height) + b"".join(
        b"FRAME\n" + picture(n * step).tobytes() + b"\x80" * (width * height // 2) for n in range(frames))
    proc = _run_verbose(data, "--engine", "hybrid", "--nvof", "off", "--model", "rife-v4.15-mvo2", "--factor", "2", *mode)
    assert proc.returncode == 0, proc.stderr.decode()

    def edges(image, offset: int) -> int:
        rows = slice(top + 20, bottom - 20)
        columns = slice(max(left - offset + 40, 20), right - offset - 40)
        return int(np.abs(np.diff(image[rows, columns].astype(int), axis=1)).sum())

    for n, raw in enumerate(parse_y4m(proc.stdout).frames[1:2 * (frames - 1):2]):
        offset = n * step + step // 2
        made = np.frombuffer(raw, np.uint8, count=width * height).reshape(height, width)
        assert edges(made, offset) >= 0.95 * edges(picture(offset), offset), n


@needs_selector
@pytest.mark.parametrize("nvof", ["off", "auto"])
def test_quality_cached_sources_preserve_common_timesteps(nvof: str) -> None:
    """Les caches par paire ne modifient ni t=0,5, ni les sources après d'autres temps."""
    models = Path(RIFE_BIN).resolve().parent / "rife-models"
    if not (models / "rife-v4.15-mvo1" / "flownet.param").is_file():
        pytest.skip("modèle rife-v4.15-mvo1 absent")
    # Panoramique assez rapide pour exercer également le réseau à flux demi-résolution.
    data = _panning(48)
    args = (*_SEL, "--model", "rife-v4.15-mvo1", "--nvof", nvof)
    twice = run_rife(data, *args, "--factor", "2")
    four = run_rife(data, *args, "--factor", "4")
    assert twice.returncode == four.returncode == 0, (twice.stderr + four.stderr).decode()
    out2, out4 = parse_y4m(twice.stdout), parse_y4m(four.stdout)
    assert out4.frames[0::4] == parse_y4m(data).frames
    assert out4.frames[2::4] == out2.frames[1::2]


@needs_selector
def test_quality_multiple_timesteps_do_not_share_previous_pair() -> None:
    """Texture et écart A/B doivent être recalculés même sans NVOF à la paire suivante."""
    models = Path(RIFE_BIN).resolve().parent / "rife-models"
    if not (models / "rife-v4.15-mvo1" / "flownet.param").is_file():
        pytest.skip("modèle rife-v4.15-mvo1 absent")
    data = make_y4m("testsrc2=size=668x404:rate=24,crop=334:202:n*8:0", frames=5, pix_fmt="yuv420p10le")
    src = parse_y4m(data)
    header = data.split(b"\n", 1)[0] + b"\n"
    args = (*_SEL, "--model", "rife-v4.15-mvo1", "--nvof", "off", "--factor", "4")
    full = run_rife(data, *args)
    assert full.returncode == 0, full.stderr.decode()
    out = parse_y4m(full.stdout)
    for k in (0, 2, 3):
        pair = run_rife(header + b"".join(b"FRAME\n" + f for f in src.frames[k:k + 2]), *args)
        assert pair.returncode == 0, pair.stderr.decode()
        assert out.frames[4*k+1:4*k+4] == parse_y4m(pair.stdout).frames[1:4], f"paire {k}"


@needs_selector
@pytest.mark.parametrize(("source_rate", "target"), [("24000:1001", "60000/1001"), ("24:1", "60/1")])
@pytest.mark.parametrize("nvof", ["off", "auto"])
@pytest.mark.parametrize("backend", ["vulkan", "tensorrt"])
def test_quality_two_and_half_uses_correct_pair_and_timestep(source_rate: str, target: str,
                                                            nvof: str, backend: str) -> None:
    """À ×2,5, les temps 0,4/0,8 puis 0,2/0,6 restent propres à chaque paire."""
    models = Path(RIFE_BIN).resolve().parent / "rife-models"
    if not (models / "rife-v4.15-mvo1" / "flownet.param").is_file():
        pytest.skip("modèle rife-v4.15-mvo1 absent")
    gpu = _test_gpu()
    extra: tuple[str, ...] = ()
    if backend == "tensorrt":
        if not TRT_PLUGIN or not any(g.get("trt_compatible") for g in GPUS):
            pytest.skip("plugin TensorRT et GPU NVIDIA compatible requis")
        gpu = _trt_gpu()
        extra = ("--trt-plugin", TRT_PLUGIN)
    data = _panning(48).replace(b" F25:1 ", f" F{source_rate} ".encode(), 1)
    common = (RIFE_BIN, "--quiet", "-g", str(gpu), *_SEL, "--model", "rife-v4.15-mvo1",
              "--nvof", nvof, "--backend", backend, *extra)
    def invoke(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run([*common, *args], input=data, capture_output=True, timeout=600, check=False)
    five, fractional = invoke("--factor", "5"), invoke("--fps", target)
    assert five.returncode == fractional.returncode == 0, (five.stderr + fractional.stderr).decode()
    out5, out25 = parse_y4m(five.stdout), parse_y4m(fractional.stdout)
    assert out25.frames == out5.frames[0::2]


@needs_selector
@pytest.mark.parametrize("extra", [[], ["--uhd"], ["--fp32"], ["--tta", "2"], ["--tta", "4"], ["--tta", "8"], ["--ultra"]])
def test_optional_head_cache_preserves_quality_at_two_and_half(extra: list[str]) -> None:
    """Le cache optionnel garde les mêmes sorties avec plusieurs t et plusieurs paires."""
    models = Path(RIFE_BIN).resolve().parent / "rife-models"
    if not (models / "rife-v4.15-mvo1" / "flownet.param").is_file():
        pytest.skip("modèle rife-v4.15-mvo1 absent")
    data = _panning(48).replace(b" F25:1 ", b" F24000:1001 ", 1)
    args = (*_SEL, "--model", "rife-v4.15-mvo1", "--backend", "vulkan", "--nvof", "off",
            "--fps", "60000/1001", *extra)
    plain, cached = run_rife(data, *args), _run_verbose(data, *args, "--feature-cache")
    assert plain.returncode == cached.returncode == 0, (plain.stderr + cached.stderr).decode()
    assert parse_y4m(plain.stdout).frames == parse_y4m(cached.stdout).frames
    assert "cache des têtes ncnn :" in cached.stderr.decode()


@needs_selector
def test_optional_head_cache_falls_back_when_reserve_cannot_be_kept() -> None:
    """Une réserve supérieure au budget interdit le cache, sans empêcher l'interpolation."""
    data = _panning(6)
    args = (*_SEL, "--model", "rife-v4.15", "--backend", "vulkan", "--nvof", "off", "--fps", "60/1")
    plain = run_rife(data, *args)
    cached = _run_verbose(data, *args, "--feature-cache", "--feature-cache-reserve", "2147483647")
    assert plain.returncode == cached.returncode == 0, (plain.stderr + cached.stderr).decode()
    assert parse_y4m(plain.stdout).frames == parse_y4m(cached.stdout).frames
    assert "cache des têtes ncnn : 0 réutilisation(s)" in cached.stderr.decode()
    bad = run_rife(data, *args, "--feature-cache-reserve", "0")
    assert bad.returncode == 1 and b"--feature-cache-reserve" in bad.stderr


@pytest.mark.parametrize("model", ["rife-v4.6", "rife-v4.15", "rife-v4.15-lite"])
@pytest.mark.parametrize("extra", [[], ["--uhd"], ["--tta", "8"]])
def test_optional_head_cache_preserves_other_rife_models(model: str, extra: list[str]) -> None:
    """RIFE seul : graphe compatible mis en cache, autres graphes recalculés sans changement."""
    models = Path(RIFE_BIN).resolve().parent / "rife-models"
    if not (models / model / "flownet.param").is_file():
        pytest.skip(f"modèle {model} absent")
    data = _panning(6).replace(b" F25:1 ", b" F24000:1001 ", 1)
    args = ("--model", model, "--backend", "vulkan", "--scene-threshold", "0", "--fps", "60000/1001", *extra)
    plain, cached = run_rife(data, *args), run_rife(data, *args, "--feature-cache")
    assert plain.returncode == cached.returncode == 0, (plain.stderr + cached.stderr).decode()
    assert parse_y4m(plain.stdout).frames == parse_y4m(cached.stdout).frames


@pytest.mark.parametrize("rate", [("--factor", "2"), ("--fps", "60000/1001")])
def test_identical_heads_are_reused_between_source_pairs(rate: tuple[str, str]) -> None:
    """B devient A : la tête commune se réutilise aussi en ×2, sans changer les images."""
    models = Path(RIFE_BIN).resolve().parent / "rife-models"
    if not (models / "rife-v4.15-mvo1" / "flownet.param").is_file():
        pytest.skip("modèle rife-v4.15-mvo1 absent")
    data = _panning(6).replace(b" F25:1 ", b" F24000:1001 ", 1)
    args = ("--model", "rife-v4.15-mvo1", "--backend", "vulkan", "--scene-threshold", "0", *rate)
    plain = run_rife(data, *args)
    cached = _run_verbose(data, *args, "--feature-cache")
    assert plain.returncode == cached.returncode == 0, (plain.stderr + cached.stderr).decode()
    assert parse_y4m(plain.stdout).frames == parse_y4m(cached.stdout).frames
    if "cache des têtes ncnn : 0 réutilisation(s)" in cached.stderr.decode():
        pytest.skip("réserve VRAM non disponible sur ce périphérique")
    assert "partage(s) entre branches" in cached.stderr.decode()


def test_different_native_head_weights_disable_cross_sharing(tmp_path: Path) -> None:
    """Une seule tête modifiée interdit le partage tout en gardant l'interpolation native."""
    import struct

    source = Path(RIFE_BIN).resolve().parent / "rife-models" / "rife-v4.15-mvo1"
    if not (source / "flownet.param").is_file():
        pytest.skip("modèle rife-v4.15-mvo1 absent")
    graph = (source / "flownet.param").read_text()
    weights = bytearray((source / "flownet.bin").read_bytes())
    offset = 0
    modified = False
    for line in graph.splitlines()[2:]:
        tokens = line.split()
        inputs, outputs = int(tokens[2]), int(tokens[3])
        params = dict(token.split("=", 1) for token in tokens[4 + inputs + outputs:])
        if tokens[0] == "MemoryData":
            count = int(params.get("0", 0))
            for key in ("1", "11", "2"):
                count *= max(1, int(params.get(key, 0)))
            assert params.get("21", "1") == "1"
            offset += count * 4
        elif tokens[0] in {"Convolution", "Deconvolution"}:
            count = int(params["6"])
            tag = struct.unpack_from("<I", weights, offset)[0]
            if tag not in (0, 0x01306B47):
                pytest.skip("format des poids de la fixture non pris en charge")
            item_size, fmt = (2, "<e") if tag else (4, "<f")
            offset += 4
            if tokens[1] == "Conv_29":
                value = struct.unpack_from(fmt, weights, offset)[0]
                struct.pack_into(fmt, weights, offset, value + .25)
                modified = True
                break
            offset += (count * item_size + 3) // 4 * 4
            if params.get("5", "0") == "1":
                offset += int(params["0"]) * 4
    assert modified, "la fixture doit modifier la première convolution de la seconde tête"
    (tmp_path / "flownet.param").write_text(graph)
    (tmp_path / "flownet.bin").write_bytes(weights)
    data = _panning(6).replace(b" F25:1 ", b" F24000:1001 ", 1)
    args = ("--model", str(tmp_path), "--backend", "vulkan", "--scene-threshold", "0", "--fps", "60000/1001")
    plain = run_rife(data, *args)
    cached = _run_verbose(data, *args, "--feature-cache")
    assert plain.returncode == cached.returncode == 0, (plain.stderr + cached.stderr).decode()
    assert parse_y4m(plain.stdout).frames == parse_y4m(cached.stdout).frames
    assert "partage(s) entre branches" not in cached.stderr.decode()


@pytest.mark.parametrize("model", ["rife-v4.6", "rife-v4.15-mvo1"])
@pytest.mark.parametrize("precision", [[], ["--fp32"]])
@pytest.mark.parametrize("rate", [("--factor", "2"), ("--fps", "60000/1001")])
def test_residual_fusion_preserves_full_native_model(
    tmp_path: Path, model: str, precision: list[str], rate: tuple[str, str],
) -> None:
    """Les vrais blocs résiduels exercent les canaux et valeurs absents du graphe RGB minimal."""
    source = Path(RIFE_BIN).resolve().parent / "rife-models" / model
    if not (source / "flownet.param").is_file():
        pytest.skip(f"modèle {model} absent")
    lines = (source / "flownet.param").read_text().splitlines()
    separated = lines[:2]
    count = 0
    for index, line in enumerate(lines[2:], start=2):
        if line.split()[0] == "ReLU" and lines[index - 1].split()[0] == "BinaryOp":
            tokens = line.split()
            copied = f"native_residual_blob_{count}"
            separated.append(f"Split native_residual_layer_{count} 1 1 {tokens[4]} {copied}")
            tokens[4] = copied
            line = " ".join(tokens)
            count += 1
        separated.append(line)
    assert count == 32, "la fixture doit conserver les 32 additions/activations natives"
    layers, blobs = map(int, lines[1].split())
    separated[1] = f"{layers + count} {blobs + count}"
    folder = tmp_path / model
    folder.mkdir()
    (folder / "flownet.param").write_text("\n".join(separated) + "\n")
    shutil.copyfile(source / "flownet.bin", folder / "flownet.bin")
    data = make_y4m("testsrc2=size=334x202:rate=24000/1001", frames=5, pix_fmt="yuv420p10le")
    outputs = []
    for path in [model, str(folder)]:
        result = run_rife(data, "--model", path, "--backend", "vulkan", "--scene-threshold", "0",
                          "--feature-cache", *rate, *precision)
        assert result.returncode == 0, result.stderr.decode()
        outputs.append(parse_y4m(result.stdout).frames)
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("broadcast", [False, True])
@pytest.mark.parametrize("slope", ["0", "0.2", "-0.1", "1.5"])
@pytest.mark.parametrize("precision", [[], ["--fp32"]])
def test_fused_addition_preserves_native_intermediate_rounding(
    tmp_path: Path, slope: str, precision: list[str], broadcast: bool,
) -> None:
    """Un Split empêche la fusion dans le témoin et conserve ses deux opérations natives."""
    # Décaler le signal pour exercer aussi les valeurs négatives et les pentes.
    second = "in2" if broadcast else "in1"
    prefix = ("Input a 0 1 in0\nInput b 0 1 in1\nInput t 0 1 in2\n"
              "BinaryOp offset 1 1 in0 shifted 0=1 1=1 2=0.75\n"
              f"BinaryOp addition 2 1 shifted {second} sum\n")
    outputs = []
    data = make_y4m("testsrc2=size=334x202:rate=24", frames=3, pix_fmt="yuv420p10le")
    for separated in [True, False]:
        folder = tmp_path / ("separated" if separated else "fused")
        folder.mkdir()
        if separated:
            graph = "7767517\n7 7\n" + prefix + f"Split identity 1 1 sum copy\nReLU activation 1 1 copy out0 0={slope}\n"
        else:
            graph = "7767517\n6 6\n" + prefix + f"ReLU activation 1 1 sum out0 0={slope}\n"
        (folder / "flownet.param").write_text(graph)
        (folder / "flownet.bin").write_bytes(b"")
        result = run_rife(data, "--model", str(folder), "--backend", "vulkan", "--scene-threshold", "0",
                          "--fps", "60", *precision)
        assert result.returncode == 0, result.stderr.decode()
        outputs.append(parse_y4m(result.stdout).frames)
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("extra", [[], ["--uhd"], ["--tta", "2"], ["--tta", "8"], ["--fp32"]])
def test_every_pass_gives_its_time_to_the_final_blend(tmp_path: Path, extra: list[str]) -> None:
    """Flux et masque nuls, deux aplats : moyenne au milieu, penchant vers l'image proche aux quarts, bords compris."""
    (tmp_path / "flownet.bin").write_bytes(b"")
    (tmp_path / "flownet.param").write_text("""7767517
9 12
Input a 0 1 in0
Input b 0 1 in1
Input t 0 1 in2
Split sa 1 2 in0 a0 a1
Split st 1 2 in2 t0 t1
Concat c 2 1 a1 t0 four 0=0
BinaryOp zf 1 1 four flow 0=2 1=1 2=0.0
BinaryOp zm 1 1 t1 mask 0=2 1=1 2=0.0
mvo.WarpBlend blend 4 1 a0 in1 flow mask out0 0=1
""")
    width, height, high, low = 100, 60, 800, 200
    plane = lambda y: np.concatenate([np.full(width * height, y, "<u2"), np.full(width * height // 2, 512, "<u2")]).tobytes()  # noqa: E731
    head = f"YUV4MPEG2 W{width} H{height} F24:1 Ip A1:1 C420p10 XYSCSS=420P10\n".encode()
    data = head + b"".join(b"FRAME\n" + plane(y) for y in (high, low))
    proc = run_rife(data, "--model", str(tmp_path), "--backend", "vulkan", "--engine", "rife", "--scene-threshold", "0",
                    "--factor", "4", *extra)
    assert proc.returncode == 0, proc.stderr.decode()
    near = 1 / (1 + math.exp(-1.5))
    frames = parse_y4m(proc.stdout).frames
    assert len(frames) == 8
    for frame, share in zip(frames[1:4], (near, .5, 1 - near)):
        luma = np.frombuffer(frame, "<u2", width * height).astype(int)
        assert np.abs(luma - (share * high + (1 - share) * low)).max() <= 2


@needs_selector
@pytest.mark.parametrize("size", ["96x64", "334x202", "720x480", "1742x676"])
def test_selector_any_size_without_seams(size: str) -> None:
    # bloc proportionnel à la largeur (8 px en SD … 64 px en 8K) : tailles non multiples du bloc acceptées
    data = make_y4m(f"testsrc2=size={size}:rate=24", frames=3, pix_fmt="yuv420p10le")
    src = parse_y4m(data)
    for extra in ([], ["--ultra"]):
        proc = run_rife(data, *_SEL, *extra, "--factor", "2")
        assert proc.returncode == 0, proc.stderr.decode()
        assert parse_y4m(proc.stdout).frames[0::2] == src.frames
    # aplat : tous les candidats concordent, la pondération par blocs ne crée aucune couture
    flat = make_y4m(f"color=c=0x406080:size={size}:rate=24,noise=alls=1:allf=t", frames=3)
    proc = run_rife(flat, *_SEL, "--ultra", "--factor", "2")
    assert proc.returncode == 0, proc.stderr.decode()
    mid = np.frombuffer(parse_y4m(proc.stdout).frames[1], dtype=np.uint8)
    w, h = (int(v) for v in size.split("x"))
    luma = mid[: w * h].reshape(h, w).astype(np.int16)
    assert int(np.abs(np.diff(luma, axis=1)).max()) <= 8 and int(np.abs(np.diff(luma, axis=0)).max()) <= 8


@needs_selector
def test_ultra_pairs_do_not_share_state() -> None:
    src = parse_y4m(_panning(6))
    header = _panning(6).split(b"\n", 1)[0] + b"\n"
    args = (*_SEL, "--ultra", "--nvof", "off", "--factor", "2")
    full = parse_y4m(run_rife(header + b"".join(b"FRAME\n" + f for f in src.frames), *args).stdout)
    for k in (0, 3):
        pair = run_rife(header + b"".join(b"FRAME\n" + f for f in src.frames[k:k + 2]), *args)
        assert pair.returncode == 0, pair.stderr.decode()
        assert full.frames[2 * k + 1] == parse_y4m(pair.stdout).frames[1], f"paire {k}"


@needs_selector
@pytest.mark.parametrize(
    "args", [["--ultra"], ["--ultra", "--engine", "hybrid", "--uhd"], ["--ultra", "--engine", "hybrid", "--tta", "2"],
             ["--ultra", "--engine", "hybrid", "--selector", "off"], ["--engine", "hybrid", "--selector", "on"]])
def test_ultra_and_selector_option_values(args: list[str]) -> None:
    proc = run_rife(make_y4m("testsrc2=size=96x64:rate=25", frames=2), *args, "--matrix", "bt709")
    assert proc.returncode == 1
    assert b"--ultra" in proc.stderr or b"--selector" in proc.stderr


@needs_selector
def test_selector_uses_nvidia_flow_candidate_when_available() -> None:
    gpu = _tested_gpu()
    if not gpu.get("nvof"):
        pytest.skip("flux optique NVIDIA indisponible sur ce GPU")
    data = _panning(6)
    src = parse_y4m(data)
    for extra in ([], ["--ultra"]):
        proc = _run_verbose(data, *_SEL, *extra, "--factor", "2")
        assert proc.returncode == 0, proc.stderr.decode()
        assert "sélecteur : 5 image(s) avec le candidat flux NVIDIA" in proc.stderr.decode()
        assert parse_y4m(proc.stdout).frames[0::2] == src.frames
    off = _run_verbose(data, *_SEL, "--nvof", "off", "--factor", "2")
    assert "sélecteur : 0 image(s) avec le candidat flux NVIDIA" in off.stderr.decode()


# ---------------------------------------------------------------------------
# Plugin TensorRT facultatif (mvo-rife-trt), 1.4.0+
# ---------------------------------------------------------------------------

needs_trt_support = pytest.mark.skipif(_rife_version() < (1, 4, 0), reason="plugin TensorRT : muxiveo-rife ≥ 1.4.0")
TRT_PLUGIN = os.environ.get("MUXIVEO_RIFE_TRT_PLUGIN", "")
needs_trt_plugin = pytest.mark.skipif(
    not TRT_PLUGIN or not any(g.get("trt_compatible") for g in GPUS),
    reason="plugin TensorRT (MUXIVEO_RIFE_TRT_PLUGIN) et GPU NVIDIA compatible requis",
)


@needs_trt_support
def test_gpu_listing_reports_tensorrt_compatibility() -> None:
    for gpu in GPUS:
        assert isinstance(gpu.get("trt_compatible"), bool) and gpu.get("trt_status")
        if "NVIDIA" not in gpu["name"]:
            assert gpu["trt_compatible"] is False


@needs_trt_support
def test_missing_trt_plugin_falls_back_to_vulkan(tmp_path: Path) -> None:
    data = make_y4m("testsrc2=size=96x64:rate=25", frames=3)
    proc = subprocess.run(
        [RIFE_BIN, "-g", str(_test_gpu()), "--trt-plugin", str(tmp_path / "absent"), "--matrix", "bt709"],
        input=data, capture_output=True, timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode()
    assert "inférence RIFE : Vulkan (TensorRT indisponible" in proc.stderr.decode()
    assert len(parse_y4m(proc.stdout).frames) == 6


@needs_trt_support
def test_tensorrt_backend_without_plugin_is_refused() -> None:
    data = make_y4m("testsrc2=size=96x64:rate=25", frames=2)
    proc = run_rife(data, "--backend", "tensorrt", "--matrix", "bt709")
    assert proc.returncode == 3
    assert b"TensorRT" in proc.stderr


@needs_trt_support
@needs_trt_plugin
@pytest.mark.parametrize("extra", [[], ["--engine", "hybrid"], ["--uhd"], ["--tta", "2"],
                                  ["--tta", "4"], ["--tta", "8"], ["--engine", "hybrid", "--ultra"]])
def test_tensorrt_inference_keeps_originals_and_matches_vulkan(tmp_path: Path, extra: list[str]) -> None:
    data = make_y4m("testsrc2=size=160x96:rate=25", frames=6, pix_fmt="yuv420p10le")
    src = parse_y4m(data)
    common = ["--factor", "2", "--matrix", "bt709", "--trt-plugin", TRT_PLUGIN, "--trt-cache", str(tmp_path), *extra]
    trt = subprocess.run([RIFE_BIN, "-g", str(_trt_gpu()), "--backend", "tensorrt", *common],
                         input=data, capture_output=True, timeout=600, check=False)
    vk = subprocess.run([RIFE_BIN, "-g", str(_trt_gpu()), "--backend", "vulkan", *common],
                        input=data, capture_output=True, timeout=600, check=False)
    assert trt.returncode == 0, trt.stderr.decode()
    assert vk.returncode == 0, vk.stderr.decode()
    assert "inférence RIFE : TensorRT" in trt.stderr.decode()
    out = parse_y4m(trt.stdout)
    assert len(out.frames) == 2 * len(src.frames)
    assert out.frames[0::2] == src.frames
    # même modèle, deux implémentations (ncnn TNTwise / ONNX des poids officiels, fp16) : images proches.
    # Sur une mire 160x96 en fort mouvement, les bords (traitement légèrement différent) pèsent lourd :
    # 32 à 36 dB ici, écart < 0,1 dB sur les bancs 4K réels.
    assert _psnr(out.frames[1], parse_y4m(vk.stdout).frames[1], 10) > 28.0


def _trt_gpu() -> int:
    """Premier GPU compatible TensorRT."""
    return next(g["index"] for g in GPUS if g.get("trt_compatible"))


@needs_trt_support
@needs_trt_plugin
@pytest.mark.parametrize("extra", [[], ["--engine", "hybrid"], ["--uhd"], ["--tta", "2"]])
def test_tensorrt_cached_inputs_preserve_common_timesteps(extra: list[str]) -> None:
    """Changer t réutilise les entrées, puis une nouvelle paire ou un TTA les remplace."""
    data = _panning(48)
    common = ("--model", "rife-v4.15-mvo1", "--backend", "tensorrt", "--trt-plugin", TRT_PLUGIN,
              "--scene-threshold", "0", "--matrix", "bt709", "--nvof", "off", *extra)
    def run_factor(factor: str) -> subprocess.CompletedProcess:
        return subprocess.run([RIFE_BIN, "--quiet", "-g", str(_trt_gpu()), *common, "--factor", factor],
                              input=data, capture_output=True, timeout=600, check=False)
    twice, four = run_factor("2"), run_factor("4")
    assert twice.returncode == four.returncode == 0, (twice.stderr + four.stderr).decode()
    out2, out4 = parse_y4m(twice.stdout), parse_y4m(four.stdout)
    assert out4.frames[0::4] == parse_y4m(data).frames
    assert out4.frames[2::4] == out2.frames[1::2]
