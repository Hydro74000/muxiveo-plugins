"""Politique de décodage : garantie G0 / G1 / G1+, échec nommé, pannes injectées, budgets de fils et de mémoire.

Les pannes (MVO_FEL_TEST_FAULT) s'exercent aussi sans Vulkan Video : le décodage CPU d'un contexte qui
n'impose pas G0 est alors traité comme un décodage GPU.
"""
from __future__ import annotations

import ctypes as c
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from smoke import PROGRESS, WRITE, load

FIXTURES = Path(__file__).parent / "fixtures"
RAW, CLIP = FIXTURES / "synthetic-fel.hevc", FIXTURES / "synthetic-fel-shifted-irap.mkv"
ERROR, INPUT_ERROR, DECODE_FAILED = 1, 4, 6


def prepare(path: Path):
    lib = load(path)
    for name in ("mvo_fel_set_timestamps", "mvo_fel_set_decoder", "mvo_fel_set_decode_guarantee", "mvo_fel_set_measure"):
        getattr(lib, name).argtypes = [c.c_void_p, c.c_char_p]
    lib.mvo_fel_set_precision.argtypes = [c.c_void_p, c.c_char_p]
    lib.mvo_fel_set_decode_failure_status.argtypes = [c.c_void_p, c.c_int]
    lib.mvo_fel_set_frame_statistics.argtypes = [c.c_void_p, c.c_char_p]
    lib.mvo_fel_last_status.argtypes = [c.c_void_p]
    lib.mvo_fel_statistics.argtypes = [c.c_void_p]
    lib.mvo_fel_statistics.restype = c.c_char_p
    lib.mvo_fel_capture_frame_size.argtypes = [c.c_void_p]
    lib.mvo_fel_capture_frame_size.restype = c.c_size_t
    lib.mvo_fel_capture_pair.argtypes = [c.c_void_p, c.c_int64, c.c_int, c.c_void_p, c.c_size_t]
    return lib


@contextmanager
def environment(**values: str):
    previous = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in previous.items():
            os.environ.pop(name) if value is None else os.environ.update({name: value})


@contextmanager
def context(lib, path: Path = RAW, *, threads: int = 4, device: str = "auto", level: str | None = None,
            named: bool = False):
    handle = lib.mvo_fel_create(str(path.resolve()).encode(), 0, threads, 24000, 1001)
    assert handle
    try:
        assert lib.mvo_fel_set_device(handle, device.encode()) == 0
        # Seule précision comparable au bit près : en « fast », le pilote peut compiler le shader autrement
        # tant que son cache est vide (écarts d'un code).
        assert lib.mvo_fel_set_precision(handle, b"exact") == 0
        assert level is None or lib.mvo_fel_set_decode_guarantee(handle, level.encode()) == 0
        assert not named or lib.mvo_fel_set_decode_failure_status(handle, 1) == 0
        yield handle
    finally:
        lib.mvo_fel_destroy(handle)


def report(lib, handle) -> dict:
    return json.loads(lib.mvo_fel_statistics(handle))


def produce(lib, handle) -> tuple[int, bytes]:
    data = bytearray()

    def write(_opaque, pointer, size):
        data.extend(c.string_at(pointer, size))
        return 0

    return lib.mvo_fel_run(handle, WRITE(write), PROGRESS(lambda *_: None), None), bytes(data)


def capture(lib, handle, start_us: int, count: int = 2) -> tuple[int, bytes]:
    size = lib.mvo_fel_capture_frame_size(handle)
    if not size:
        return lib.mvo_fel_last_status(handle), b""
    buffer = c.create_string_buffer(2 * count * size)
    return lib.mvo_fel_capture_pair(handle, start_us, count, buffer, len(buffer)), buffer.raw


def settings(lib) -> None:
    capabilities = json.loads(lib.mvo_fel_capabilities())
    assert capabilities["decode_guarantees"] == ["g0", "g1", "g1+"] and capabilities["decode_failure_status"] == 6
    with context(lib) as handle:
        for value in capabilities["decoders"]:
            assert lib.mvo_fel_set_decoder(handle, value.encode()) == 0
        assert lib.mvo_fel_set_decoder(handle, b"nvdec") == lib.mvo_fel_set_decoder(handle, None) == -1
        assert lib.mvo_fel_set_decode_guarantee(handle, b"g2") == -1
        assert lib.mvo_fel_set_decoder(handle, b"cpu") == 0
        assert "decoder" not in report(lib, handle)
        assert produce(lib, handle)[0] == 0 == lib.mvo_fel_last_status(handle)
        assert lib.mvo_fel_set_decoder(handle, b"auto") == lib.mvo_fel_set_decode_guarantee(handle, b"g0") == -1
        assert lib.mvo_fel_set_decode_failure_status(handle, 1) == -1
        assert (report(lib, handle)["decoder"], report(lib, handle)["decode_level"]) == ("cpu", "g0")
        assert lib.mvo_fel_run(handle, c.cast(None, WRITE), PROGRESS(lambda *_: None), None) == ERROR
        assert lib.mvo_fel_last_status(handle) == ERROR


def reference(lib, threads: int = 4) -> bytes:
    with context(lib, threads=threads, level="g0") as handle:
        result, data = produce(lib, handle)
        assert result == 0, lib.mvo_fel_error(handle)
        seen = report(lib, handle)
        assert seen["frames"] == 12 and seen["decoder"] == "cpu" and seen["decode_level"] == "g0"
        return data


def budgets(lib, expected: bytes) -> None:
    """Étages successifs (1 ou 2 fils) ou parallèles : mêmes octets, avec ou sans rendu GPU."""
    for threads in (1, 2, 3, 12, 16):
        assert reference(lib, threads) == expected, threads
        with context(lib, threads=threads) as handle:
            assert produce(lib, handle) == (0, expected), threads
    with context(lib, threads=1) as handle:
        progress = PROGRESS(lambda *_: lib.mvo_fel_cancel(handle))
        assert lib.mvo_fel_run(handle, WRITE(lambda *_: 0), progress, None) == 3
    with context(lib, threads=1) as handle:
        assert lib.mvo_fel_run(handle, WRITE(lambda *_: 1), PROGRESS(lambda *_: None), None) == 2


def failures(lib, expected: bytes) -> None:
    rendered = "gpu" if gpu(lib) else "cpu"
    faults = ["decode:0", "decode:5", "flush"] + (["device:3"] if rendered == "gpu" else [])
    for fault in faults:
        for threads in (1, 4):
            with environment(MVO_FEL_TEST_FAULT=fault):
                with context(lib, threads=threads) as handle:  # appelant antérieur : erreur générique
                    assert produce(lib, handle)[0] == ERROR == lib.mvo_fel_last_status(handle), fault
                with context(lib, threads=threads, named=True) as handle:
                    assert produce(lib, handle)[0] == DECODE_FAILED == lib.mvo_fel_last_status(handle), fault
                    seen = report(lib, handle)
                    assert seen["device_lost"] == fault.startswith("device"), (fault, seen)
                    assert seen["decode_level"] == "g1", seen
                # Relance : G0, quelle que soit la façon de l'obtenir.
                with context(lib, threads=threads, named=True, level="g0") as handle:
                    assert produce(lib, handle) == (0, expected), fault
                with context(lib, threads=threads) as handle:
                    assert lib.mvo_fel_set_decoder(handle, b"cpu") == 0
                    assert produce(lib, handle) == (0, expected), fault
                with environment(MVO_FEL_DECODE="cpu"), context(lib, threads=threads) as handle:
                    assert lib.mvo_fel_set_decoder(handle, json.loads(lib.mvo_fel_capabilities())["decoders"][-1].encode()) == 0
                    assert produce(lib, handle) == (0, expected), fault
    # L'aval et la source gardent leur statut.
    with environment(MVO_FEL_TEST_FAULT="decode:99"):
        with context(lib, named=True) as handle:
            assert lib.mvo_fel_run(handle, WRITE(lambda *_: 1), PROGRESS(lambda *_: None), None) == 2
        with context(lib, FIXTURES / "absent.mkv", named=True) as handle:
            assert produce(lib, handle)[0] == INPUT_ERROR


def gpu(lib) -> bool:
    with context(lib) as handle:
        assert produce(lib, handle)[0] == 0
        return lib.mvo_fel_backend(handle).decode().startswith("vulkan")


def memory(lib, expected: bytes) -> None:
    """Mémoire vidéo insuffisante : décodage CPU, motif donné, même sortie."""
    with environment(MVO_FEL_TEST_FAULT="memory"), context(lib) as handle:
        assert produce(lib, handle) == (0, expected)
        backend = lib.mvo_fel_backend(handle).decode()
        if backend.startswith("vulkan") and "Vulkan Video indisponible" not in backend:
            assert "mémoire vidéo libre insuffisante" in backend, backend


def measured(lib, folder: Path) -> None:
    """Mesure interrompue puis relancée en G0 : statistiques du décodage CPU, à l'octet près."""
    def run(path: Path, level: str | None) -> int:
        with context(lib, CLIP, level=level, named=True) as handle:
            assert lib.mvo_fel_set_frame_statistics(handle, str(path).encode()) == 0
            assert lib.mvo_fel_set_measure(handle, b"base") == 0
            return lib.mvo_fel_run(handle, c.cast(None, WRITE), PROGRESS(lambda *_: None), None)

    first, second = folder / "g0.jsonl", folder / "again.jsonl"
    assert run(first, "g0") == 0
    with environment(MVO_FEL_TEST_FAULT="decode:4"):
        assert run(second, None) == DECODE_FAILED
        assert run(second, "g0") == 0
    assert first.read_bytes() == second.read_bytes()


def captures(lib, clip: Path, starts: tuple[int, ...]) -> None:
    def session(level: str, expected: list[str], fault: str = "") -> list[bytes]:
        with environment(MVO_FEL_TEST_FAULT=fault) if fault else environment(), \
                context(lib, clip, level=level, named=True, threads=threads) as handle:
            assert lib.mvo_fel_set_output(handle, b"yuv420p10le", b"left", b"none") == 0
            images = []
            for start, wanted in zip(starts, expected):
                result, data = capture(lib, handle, start)
                assert result == 0, (level, fault, lib.mvo_fel_error(handle))
                assert not wanted or report(lib, handle)["decode_level"] == wanted, (level, fault, report(lib, handle))
                images.append(data)
            return images

    count = len(starts)
    for threads in (1, 4):
        wanted = session("g0", ["g0"] * count)
        assert session("g1", [""] * count) == wanted
        assert session("g1+", [""] * count) == wanted
        assert session("g1+", ["g1+"] * count, "decode:99999") == wanted
        # Écart à la 2e demande : résultat du CPU livré, décodage CPU jusqu'à la fermeture.
        assert session("g1+", ["g1+"] + ["g0"] * (count - 1), "diverge:1") == wanted
        assert session("g1+", ["g0"] * count, "decode:1") == wanted
        with environment(MVO_FEL_TEST_FAULT="decode:0"), context(lib, clip, level="g1", named=True) as handle:
            assert lib.mvo_fel_set_output(handle, b"yuv420p10le", b"left", b"none") == 0
            assert capture(lib, handle, 0)[0] == DECODE_FAILED == lib.mvo_fel_last_status(handle)
        # Position hors du flux : erreur de la demande, jamais un échec du décodeur en G1+.
        with environment(MVO_FEL_TEST_FAULT="decode:99999"), context(lib, clip, level="g1+", named=True) as handle:
            assert lib.mvo_fel_set_output(handle, b"yuv420p10le", b"left", b"none") == 0
            assert capture(lib, handle, 36_000_000_000)[0] == ERROR
            assert capture(lib, handle, starts[0]) == (0, wanted[0])
    # Horodatages relatifs, départ entre deux images : la référence compte depuis la même image.
    with environment(MVO_FEL_TEST_FAULT="decode:99999"), context(lib, clip, level="g1+", named=True) as handle:
        assert lib.mvo_fel_set_timestamps(handle, b"zero") == 0
        assert lib.mvo_fel_set_output(handle, b"yuv420p10le", b"left", b"none") == 0
        for start in (starts[1] + 7_000, starts[-1] + 3_000):
            assert capture(lib, handle, start)[0] == 0
            assert report(lib, handle)["decode_level"] == "g1+", report(lib, handle)
    with context(lib, clip.with_name("absent.mkv"), named=True) as handle:
        assert lib.mvo_fel_set_output(handle, b"yuv420p10le", b"left", b"none") == 0
        assert capture(lib, handle, 0) == (INPUT_ERROR, b"")


def main() -> None:
    lib = prepare(Path(sys.argv[1]))
    settings(lib)
    expected = reference(lib)
    budgets(lib, expected)
    failures(lib, expected)
    memory(lib, expected)
    captures(lib, CLIP, (0, 400_000, 200_000))
    if real := os.environ.get("MVO_FEL_TEST_CLIP"):
        captures(lib, Path(real), (0, 1_200_000, 500_000))
    with tempfile.TemporaryDirectory(prefix="fel-policy-") as folder:
        measured(lib, Path(folder))
    print("Garanties G0/G1/G1+, échec nommé et relance, budgets de fils et de mémoire vidéo : OK")


if __name__ == "__main__":
    main()
