"""Données de mvo-ocr dans OUT : modèles PP-OCR convertis en ncnn (pnnx, poids fp16), dictionnaires, tessdata.

Chaque fichier d'origine (Hugging Face, tessdata_best) et chaque fichier produit est vérifié par sa SHA-256
(dependencies.json) ; --record affiche les sommes produites au lieu de les vérifier (nouvelle révision).
Outils : pnnx et PyYAML. Conversion : pnnx <onnx> fp16=1 inputshape=[1,3,48,320]f32
inputshape2=[1,3,48,640]f32 (largeur dynamique).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, sha256: str, target: Path) -> Path:
    if not target.exists() or digest(target) != sha256:
        staging = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(url, timeout=300) as source, staging.open("wb") as stream:
            shutil.copyfileobj(source, stream)
        if digest(staging) != sha256:
            staging.unlink()
            raise RuntimeError(f"Somme SHA-256 incorrecte : {url}")
        staging.replace(target)
    return target


def dictionary(yml: Path) -> list[str]:
    """Jetons de `PostProcess.character_dict`, lus comme PaddleOCR (PyYAML, `str`), espace ajoutée en dernier
    sauf `use_space_char: false`."""
    import yaml

    post = yaml.safe_load(yml.read_text(encoding="utf-8"))["PostProcess"]
    tokens = [str(c) for c in post["character_dict"]]
    if post.get("use_space_char", True):
        tokens.append(" ")
    if not tokens or any(not t or "\n" in t or "\r" in t for t in tokens):
        raise RuntimeError(f"Dictionnaire illisible : {yml}")
    return tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--pnnx", default="pnnx")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    deps = json.loads((ROOT / "dependencies.json").read_text(encoding="utf-8"))
    out, cache = args.out.resolve(), args.cache.resolve()
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "tessdata").mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    produced: dict[str, dict[str, str]] = {}
    for model, spec in deps["models"].items():
        base = f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}"
        onnx = download(f"{base}/inference.onnx", spec["onnx_sha256"], cache / f"{model}.onnx")
        yml = download(f"{base}/inference.yml", spec["yml_sha256"], cache / f"{model}.yml")
        work = cache / f"{model}-pnnx"
        work.mkdir(exist_ok=True)
        local = work / f"{model.replace('-', '_')}.onnx"  # pnnx remplace « - » dans ses sorties
        shutil.copy2(onnx, local)
        subprocess.run([args.pnnx, local.name, "fp16=1", "inputshape=[1,3,48,320]f32", "inputshape2=[1,3,48,640]f32"],
                       cwd=work, check=True, stdout=subprocess.DEVNULL)
        for suffix in ("ncnn.param", "ncnn.bin"):
            shutil.copy2(work / f"{local.stem}.{suffix}", out / "models" / f"{model}.{suffix}")
        (out / "models" / f"{model}.dict.txt").write_text("\n".join(dictionary(yml)) + "\n", encoding="utf-8",
                                                           newline="\n")
        produced[model] = {suffix: digest(out / "models" / f"{model}.{suffix}")
                           for suffix in ("ncnn.param", "ncnn.bin", "dict.txt")}
    tessdata = deps["tessdata"]
    for language, sha256 in tessdata["files"].items():
        url = f"https://raw.githubusercontent.com/{tessdata['repository']}/{tessdata['revision']}/{language}.traineddata"
        source = download(url, sha256, cache / f"{language}.traineddata")
        shutil.copy2(source, out / "tessdata" / source.name)
    shutil.copy2(ROOT / "routes.json", out / "routes.json")
    if args.record:
        print(json.dumps(produced, indent=2))
        return
    for model, sums in produced.items():
        if sums != deps["models"][model]["converted_sha256"]:
            raise RuntimeError(f"Conversion de {model} différente de dependencies.json : {sums}")


if __name__ == "__main__":
    main()
