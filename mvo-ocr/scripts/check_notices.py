"""Conformité des licences de mvo-ocr.

--sources : chaque composant de licenses.json a ses textes dans LICENSES/ et figure dans NOTICES.md ; chaque
source, modèle et révision de dependencies.json y est cité. <dossier> : en plus, chaque fichier du paquet est
couvert par au moins un composant (sinon échec), ses textes de licence et NOTICES.md sont livrés, et les modèles et
tessdata sont exactement ceux épinglés (SHA-256 de dependencies.json, ni fichier en trop ni manquant).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWN = {"manifest.json", "NOTICES.md"}


def check_sources() -> list[str]:
    errors = []
    components = json.loads((ROOT / "licenses.json").read_text(encoding="utf-8"))["components"]
    deps = json.loads((ROOT / "dependencies.json").read_text(encoding="utf-8"))
    notices = (ROOT / "NOTICES.md").read_text(encoding="utf-8")
    for component in components:
        if component["name"] not in notices:
            errors.append(f"NOTICES.md ne cite pas « {component['name']} »")
        for text in component["texts"]:
            if not (ROOT / "LICENSES" / text).is_file():
                errors.append(f"texte de licence absent : LICENSES/{text}")
    for name, spec in deps["sources"].items():
        if spec["revision"] not in notices or not any(c.get("source") == name for c in components):
            errors.append(f"source « {name} » sans notice ou sans composant")
    for name, spec in deps["models"].items():
        if spec["repository"] not in notices or spec["revision"] not in notices or f"{name}.*" not in notices:
            errors.append(f"modèle « {name} » absent de NOTICES.md (dépôt, révision ou fichiers)")
    tessdata = deps["tessdata"]
    if tessdata["revision"] not in notices or any(f"`{lang}`" not in notices and f"/{lang}" not in notices
                                                  and f" {lang}" not in notices for lang in tessdata["files"]):
        errors.append("tessdata_best absent de NOTICES.md (révision ou langue)")
    return errors


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pinned_data(deps: dict) -> dict[str, str]:
    """Fichiers de données attendus (modèles convertis, tessdata) et leur SHA-256 épinglée."""
    expected = {f"models/{name}.{suffix}": sha256 for name, spec in deps["models"].items()
                for suffix, sha256 in spec["converted_sha256"].items()}
    expected.update({f"tessdata/{language}.traineddata": sha256
                     for language, sha256 in deps["tessdata"]["files"].items()})
    return expected


def check_package(package: Path) -> list[str]:
    errors = []
    expected = pinned_data(json.loads((ROOT / "dependencies.json").read_text(encoding="utf-8")))
    shipped = {p.relative_to(package).as_posix(): p for p in package.rglob("*") if p.is_file()
               and p.relative_to(package).parts[0] in ("models", "tessdata")}
    for name in sorted(set(shipped) - set(expected)):
        errors.append(f"fichier de données non épinglé dans dependencies.json : {name}")
    for name in sorted(set(expected) - set(shipped)):
        errors.append(f"fichier de données épinglé absent du paquet : {name}")
    for name in sorted(set(expected) & set(shipped)):
        if _digest(shipped[name]) != expected[name]:
            errors.append(f"SHA-256 différente de dependencies.json : {name}")
    components = json.loads((ROOT / "licenses.json").read_text(encoding="utf-8"))["components"]
    if not (package / "NOTICES.md").is_file():
        errors.append("NOTICES.md absent du paquet")
    for path in sorted(p for p in package.rglob("*") if p.is_file()):
        relative = path.relative_to(package).as_posix()
        if relative in OWN or relative.startswith("LICENSES/"):
            continue
        covering = [c for c in components if any(fnmatch.fnmatchcase(relative, g) for g in c["files"])]
        if not covering:
            errors.append(f"fichier livré sans licence ni notice : {relative}")
        for component in covering:
            for text in component["texts"]:
                if not (package / "LICENSES" / text).is_file():
                    errors.append(f"{relative} : texte LICENSES/{text} absent du paquet")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("package", type=Path, nargs="?")
    parser.add_argument("--sources", action="store_true")
    args = parser.parse_args()
    errors = check_sources()
    if args.package:
        errors += check_package(args.package)
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        sys.exit(1)
    print("licences : conformes")


if __name__ == "__main__":
    main()
