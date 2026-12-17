"""Construit en statique les dépendances épinglées de mvo-ocr (ncnn, Leptonica, Tesseract) dans BUILD/prefix.

Sources vérifiées par SHA-256 (dependencies.json), aucune bibliothèque d'image ni réseau : Leptonica sans
png / jpeg / tiff / webp / gif / openjpeg / zlib, Tesseract sans libarchive, libcurl, ICU ni outils d'apprentissage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fetch(name: str, spec: dict, cache: Path) -> Path:
    """Archive téléchargée une fois, vérifiée, extraite sans lien ni chemin hors du cache."""
    archive = cache / f"{name}-{spec['revision']}.tar.gz"
    if not archive.exists():
        staging = archive.with_suffix(".part")
        with urllib.request.urlopen(spec["url"], timeout=300) as source, staging.open("wb") as target:
            shutil.copyfileobj(source, target)
        staging.replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != spec["sha256"]:
        raise RuntimeError(f"Somme SHA-256 incorrecte : {archive}")
    with tarfile.open(archive) as tar:
        top = tar.getnames()[0].split("/")[0]
        destination = cache / top
        if not destination.exists():
            for member in tar.getmembers():
                path = (cache / member.name).resolve()
                if not path.is_relative_to(cache.resolve()) or member.issym() or member.islnk():
                    raise RuntimeError(f"Entrée d'archive refusée : {member.name}")
            tar.extractall(cache)
    return destination


def cmake(source: Path, build: Path, prefix: Path, options: list[str], jobs: int) -> None:
    configure = ["cmake", "-S", str(source), "-B", str(build), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                 f"-DCMAKE_INSTALL_PREFIX={prefix}", "-DCMAKE_INSTALL_LIBDIR=lib", f"-DCMAKE_PREFIX_PATH={prefix}",
                 "-DCMAKE_POSITION_INDEPENDENT_CODE=ON", "-DBUILD_SHARED_LIBS=OFF", *options]
    for argv in (configure, ["cmake", "--build", str(build), "-j", str(jobs)], ["cmake", "--install", str(build)]):
        print(" ".join(argv), flush=True)
        subprocess.run(argv, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    build = args.build.resolve()
    cache = build / "sources"
    prefix = build / "prefix"
    cache.mkdir(parents=True, exist_ok=True)
    deps = json.loads((ROOT / "dependencies.json").read_text(encoding="utf-8"))["sources"]
    off = "-D{}=OFF".format
    leptonica = fetch("leptonica", deps["leptonica"], cache)
    cmake(leptonica, build / "leptonica", prefix,
          [off("SW_BUILD"), off("BUILD_PROG"), off("SYM_LINK"), off("ENABLE_ZLIB"), off("ENABLE_PNG"),
           off("ENABLE_GIF"), off("ENABLE_JPEG"), off("ENABLE_TIFF"), off("ENABLE_WEBP"), off("ENABLE_OPENJPEG")],
          args.jobs)
    tesseract = fetch("tesseract", deps["tesseract"], cache)
    cmake(tesseract, build / "tesseract", prefix,
          [off("BUILD_TRAINING_TOOLS"), off("BUILD_TESTS"), off("OPENMP_BUILD"), off("ENABLE_NATIVE"),
           off("INSTALL_CONFIGS"), off("ENABLE_CCACHE"), off("ENABLE_PRECOMPILED_HEADERS"), off("SW_BUILD"),
           "-DGRAPHICS_DISABLED=ON", "-DDISABLED_LEGACY_ENGINE=ON", "-DDISABLE_TIFF=ON", "-DDISABLE_ARCHIVE=ON",
           "-DDISABLE_CURL=ON"],
          args.jobs)
    ncnn = fetch("ncnn", deps["ncnn"], cache)
    cmake(ncnn, build / "ncnn", prefix,
          [off("NCNN_OPENMP"), off("NCNN_VULKAN"), off("NCNN_SHARED_LIB"), off("NCNN_BUILD_TOOLS"),
           off("NCNN_BUILD_EXAMPLES"), off("NCNN_BUILD_BENCHMARK"), off("NCNN_BUILD_TESTS"), off("NCNN_PYTHON"),
           off("NCNN_C_API"), off("NCNN_PIXEL"), off("NCNN_PIXEL_ROTATE"), off("NCNN_PIXEL_AFFINE"),
           off("NCNN_PIXEL_DRAWING"), off("NCNN_INT8"), "-DNCNN_INSTALL_SDK=ON"],
          args.jobs)


if __name__ == "__main__":
    main()
