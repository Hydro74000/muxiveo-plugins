"""Archive de mvo-ocr : bibliothèque, données (fetch_models.py), licences, notices et manifeste vérifiés."""
from __future__ import annotations

import argparse
import ctypes
import fnmatch
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBRARIES = {"linux-x86_64": "libmvo_ocr.so", "windows-x86_64": "mvo_ocr.dll", "macos-arm64": "libmvo_ocr.dylib"}
LINUX_SYSTEM = {"libc.so.6", "libm.so.6", "libmvec.so.1", "libgcc_s.so.1", "libpthread.so.0", "libdl.so.2",
                "ld-linux-x86-64.so.2"}
WINDOWS_SYSTEM = {"kernel32.dll", "msvcrt.dll", "ucrtbase.dll", "bcrypt.dll", "ntdll.dll", "advapi32.dll",
                  "user32.dll", "shell32.dll", "ws2_32.dll"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_linux(binary: Path, max_glibc: str | None) -> None:
    """Dépendances système seules ; glibc au plus `max_glibc`."""
    dynamic = subprocess.run(["readelf", "-d", str(binary)], capture_output=True, text=True, check=True).stdout
    foreign = set(re.findall(r"Shared library: \[([^\]]+)\]", dynamic)) - LINUX_SYSTEM
    if foreign:
        raise RuntimeError(f"Dépendances non embarquées dans {binary.name} : {sorted(foreign)}")
    if max_glibc:
        info = subprocess.run(["readelf", "--version-info", str(binary)], capture_output=True, text=True,
                              check=True).stdout
        versions = [tuple(map(int, v.split("."))) for v in re.findall(r"\bGLIBC_(\d+(?:\.\d+)+)\b", info)]
        if not versions or max(versions) > tuple(map(int, max_glibc.split("."))):
            raise RuntimeError(f"{binary.name} exige une glibc au-delà de {max_glibc}")


def check_windows(binary: Path) -> None:
    dump = subprocess.run(["objdump", "-p", str(binary)], capture_output=True, text=True, check=True).stdout
    names = {name.lower() for name in re.findall(r"DLL Name: (\S+)", dump)}
    foreign = {n for n in names if n not in WINDOWS_SYSTEM and not n.startswith("api-ms-win-")}
    if foreign:
        raise RuntimeError(f"Dépendances non embarquées dans {binary.name} : {sorted(foreign)}")


def check_macos(binary: Path) -> None:
    listing = subprocess.run(["otool", "-L", str(binary)], capture_output=True, text=True, check=True).stdout
    foreign = [line.strip().split(" ")[0] for line in listing.splitlines()[1:]
               if line.strip() and not line.strip().startswith(("/usr/lib/", "/System/", "@rpath/libmvo_ocr"))]
    if foreign:
        raise RuntimeError(f"Dépendances non embarquées dans {binary.name} : {foreign}")


def capabilities(library: Path, data: Path) -> dict:
    """ABI, version et routes de la bibliothèque livrée, chargée avec ses données."""
    lib = ctypes.CDLL(str(library.resolve()))
    lib.mvo_ocr_abi_version.restype = ctypes.c_uint32
    lib.mvo_ocr_capabilities.restype = ctypes.c_char_p
    lib.mvo_ocr_open.restype = ctypes.c_void_p
    lib.mvo_ocr_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
    for name in ("mvo_ocr_routes", "mvo_ocr_error"):
        getattr(lib, name).restype = ctypes.c_char_p
        getattr(lib, name).argtypes = [ctypes.c_void_p]
    lib.mvo_ocr_close.argtypes = [ctypes.c_void_p]
    if lib.mvo_ocr_abi_version() != 1:
        raise RuntimeError("ABI de la bibliothèque incompatible")
    caps = json.loads(lib.mvo_ocr_capabilities())
    engine = lib.mvo_ocr_open(str(data).encode(), 1)
    try:
        error = lib.mvo_ocr_error(engine).decode()
        if error:
            raise RuntimeError(f"Données du paquet refusées : {error}")
        routes = json.loads(lib.mvo_ocr_routes(engine))
    finally:
        lib.mvo_ocr_close(engine)
    declared = json.loads((ROOT / "routes.json").read_text(encoding="utf-8"))["languages"]
    if routes != declared:
        raise RuntimeError(f"Routes sans modèle : {sorted(set(declared) - set(routes))}")
    return caps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("platform", choices=LIBRARIES)
    parser.add_argument("library", type=Path)
    parser.add_argument("data", type=Path, help="Sortie de scripts/fetch_models.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-glibc", help="Version maximale de la glibc exigée (paquet Linux publié)")
    args = parser.parse_args()
    if args.library.name != LIBRARIES[args.platform]:
        parser.error(f"bibliothèque attendue : {LIBRARIES[args.platform]}")
    {"linux-x86_64": lambda: check_linux(args.library, args.max_glibc),
     "windows-x86_64": lambda: check_windows(args.library),
     "macos-arm64": lambda: check_macos(args.library)}[args.platform]()
    caps = capabilities(args.library, args.data)
    version = caps["version"]
    name = f"mvo-ocr-{version}-{args.platform}"
    stage = args.output / name
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    shutil.copy2(args.library, stage / args.library.name)
    shutil.copy2(args.data / "routes.json", stage / "routes.json")
    shutil.copytree(args.data / "models", stage / "models")
    shutil.copytree(args.data / "tessdata", stage / "tessdata")
    shutil.copytree(ROOT / "LICENSES", stage / "LICENSES")
    shutil.copy2(ROOT / "NOTICES.md", stage / "NOTICES.md")
    shipped = [p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()]
    licenses = [c for c in json.loads((ROOT / "licenses.json").read_text(encoding="utf-8"))["components"]
                if any(fnmatch.fnmatchcase(name, glob) for name in shipped for glob in c["files"])]
    manifest = {"name": "mvo-ocr", "version": version, "abi": 1, "platform": args.platform,
                "library": args.library.name, "capabilities": caps, "notices": "NOTICES.md",
                "licenses": sorted({c["license"] for c in licenses}),
                "dependencies": json.loads((ROOT / "dependencies.json").read_text(encoding="utf-8")),
                "files": {p.relative_to(stage).as_posix(): digest(p) for p in sorted(stage.rglob("*")) if p.is_file()}}
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    check = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_notices.py"), str(stage)])
    if check.returncode:
        raise RuntimeError("Licences ou notices incomplètes dans le paquet")
    if args.platform.startswith("windows"):
        with zipfile.ZipFile(args.output / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    archive.write(path, Path(name) / path.relative_to(stage))
    else:
        with tarfile.open(args.output / f"{name}.tar.gz", "w:gz") as archive:
            archive.add(stage, arcname=name)


if __name__ == "__main__":
    main()
