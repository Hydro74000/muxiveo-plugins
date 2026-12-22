"""Adapte un graphe RIFE v4.15 : fin (deux déformations bilinéaires et leur mélange) remplacée par mvo.WarpBlend,
images bornées à [0, 1] à l'entrée du réseau (mvo.Clamp), la fin lisant les images d'origine.

Usage : python warpblend_param.py <flownet.param d'entrée> <flownet.param de sortie> [bicubic|bilinear]
Les entrées et la fin attendues sont reconnues ligne à ligne ; toute autre forme est refusée. Poids inchangés : aucune couche
remplacée n'en porte.
"""
import sys
from pathlib import Path

# Fin exacte du graphe v4.15 : type, entrées, sorties, paramètres.
TAIL = [
    ("Split", ["558"], ["558_splitncnn_0", "558_splitncnn_1"], []),
    ("Crop", ["558_splitncnn_1"], ["563"], ["-23309=1,0", "-23310=1,2", "-23311=1,0"]),
    ("rife.Warp", ["in0_splitncnn_0", "563"], ["564"], ["0=6"]),
    ("Crop", ["558_splitncnn_0"], ["569"], ["-23309=1,2", "-23310=1,4", "-23311=1,0"]),
    ("rife.Warp", ["in1_splitncnn_0", "569"], ["570"], ["0=6"]),
    ("Sigmoid", ["557"], ["571"], []),
    ("Split", ["571"], ["571_splitncnn_0", "571_splitncnn_1"], []),
    ("BinaryOp", ["564", "571_splitncnn_1"], ["572"], ["0=2"]),
    ("BinaryOp", ["571_splitncnn_0"], ["574"], ["0=7", "1=1", "2=1.000000e+00"]),
    ("BinaryOp", ["570", "574"], ["575"], ["0=2"]),
    ("BinaryOp", ["572", "575"], ["out0"], []),
]
# Entrées : la sortie 0 du Split sert à la fin du réseau, les six autres au réseau lui-même.
SPLITS = [("Split", [f"in{i}"], [f"in{i}_splitncnn_{k}" for k in range(7)], []) for i in range(2)]
INTERPOLATIONS = {"bilinear": 0, "bicubic": 1}


def parse(line: str) -> tuple[str, list[str], list[str], list[str]]:
    token = line.split()
    inputs, outputs = int(token[2]), int(token[3])
    return token[0], token[4:4 + inputs], token[4 + inputs:4 + inputs + outputs], token[4 + inputs + outputs:]


def rewrite(text: str, interpolation: str = "bicubic") -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 2 + len(TAIL) or lines[0].strip() != "7767517":
        raise ValueError("graphe ncnn non reconnu")
    layers = [parse(line) for line in lines[2:]]
    declared = [int(v) for v in lines[1].split()]
    if declared != [len(layers), sum(len(layer[2]) for layer in layers)]:
        raise ValueError("comptes de couches ou de blobs incohérents")
    if layers[-len(TAIL):] != TAIL:
        raise ValueError("fin de graphe différente de celle de RIFE v4.15")
    kept = []
    bounded = 0
    for line, layer in zip(lines[2:-len(TAIL)], layers):
        if layer not in SPLITS:
            kept.append(line)
            continue
        name, outputs = layer[1][0], layer[2]
        kept += [f"Split                    splitncnn_{name}_raw        1 2 {name} {outputs[0]} {name}_raw",
                 f"mvo.Clamp                clamp_{name}                1 1 {name}_raw {name}_unit",
                 f"Split                    splitncnn_{name}_unit       1 6 {name}_unit {' '.join(outputs[1:])}"]
        bounded += 1
    if bounded != len(SPLITS):
        raise ValueError("entrées différentes de celles de RIFE v4.15")
    fused = ("mvo.WarpBlend            warpblend_out            4 1 in0_splitncnn_0 in1_splitncnn_0 558 557 out0 "
             f"0={INTERPOLATIONS[interpolation]}")
    kept.append(fused)
    blobs = sum(len(parse(line)[2]) for line in kept)
    return "\n".join([lines[0], f"{len(kept)} {blobs}", *kept]) + "\n"


def main() -> None:
    if len(sys.argv) not in (3, 4) or (len(sys.argv) == 4 and sys.argv[3] not in INTERPOLATIONS):
        raise SystemExit(__doc__)
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    result = rewrite(source.read_text(encoding="utf-8"), *sys.argv[3:])
    target.write_bytes(result.encode("utf-8"))
    print(f"{target} : {result.splitlines()[1]} (couches, blobs)")


if __name__ == "__main__":
    main()
