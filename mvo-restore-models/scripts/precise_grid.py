"""Positions d'échantillonnage des graphes de flux ONNX calculées en float32 (mêmes poids, reste en float16).

L'export fp16 calculait la grille de `GridSample` en demi-précision : pas de 0,5 px au-delà de la colonne 512, donc des flux
faux d'une fraction de pixel en TensorRT (débruitage mal recalé, grain du plan mal mesuré). Vulkan n'est pas concerné.

Usage : python precise_grid.py r2_flow.onnx sortie.onnx
"""
from __future__ import annotations

import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ARITHMETIC = {"Add", "Sub", "Mul", "Div", "Unsqueeze", "Concat"}


def precise_grid(model: onnx.ModelProto) -> int:
    """Convertit la grille de chaque GridSample ; rend le nombre de GridSample traités."""
    graph = model.graph
    producer = {o: n for n in graph.node for o in n.output}
    before: dict[int, list[onnx.NodeProto]] = {}  # nœuds à insérer devant un nœud (id)
    done: dict[str, str] = {}
    count = 0
    typed = onnx.shape_inference.infer_shapes(model).graph
    types = {v.name: v.type.tensor_type.elem_type for v in (*typed.value_info, *typed.input, *typed.output)}

    def add(anchor: onnx.NodeProto, node: onnx.NodeProto) -> str:
        before.setdefault(id(anchor), []).append(node)
        return node.output[0]

    def as_float(name: str, user: onnx.NodeProto) -> str:
        """Même valeur en float32, en remontant l'arithmétique de la grille jusqu'aux flux et aux dimensions."""
        if name in done:
            return done[name]
        node = producer.get(name)
        out = f"{name}_f32"
        if node is not None and node.op_type == "Constant":
            value = numpy_helper.to_array(node.attribute[0].t)
            if value.dtype != np.float16:
                return name  # axes, formes
            add(user, helper.make_node("Constant", [], [out], value=numpy_helper.from_array(value.astype(np.float32), out)))
        elif node is not None and node.op_type == "Cast" and types.get(node.input[0]) == TensorProto.FLOAT:
            return node.input[0]  # position ou échelle déjà calculée en float32
        elif node is not None and node.op_type == "Cast" and types.get(node.input[0]) != TensorProto.FLOAT16:
            add(user, helper.make_node("Cast", [node.input[0]], [out], to=TensorProto.FLOAT))  # positions entières
        elif node is not None and node.op_type in ARITHMETIC:
            inputs = [as_float(i, node) for i in node.input]
            clone = helper.make_node(node.op_type, inputs, [out])
            clone.attribute.extend(node.attribute)
            add(node, clone)
        else:
            add(user, helper.make_node("Cast", [name], [out], to=TensorProto.FLOAT))
        done[name] = out
        return out

    for node in list(graph.node):
        if node.op_type != "GridSample":
            continue
        count += 1
        grid = as_float(node.input[1], node)
        image = add(node, helper.make_node("Cast", [node.input[0]], [f"{node.output[0]}_in_f32"], to=TensorProto.FLOAT))
        result, half = f"{node.output[0]}_f32", node.output[0]
        node.input[0], node.input[1], node.output[0] = image, grid, result
        before[id(node)].append(None)  # le GridSample lui-même
        before[id(node)].append(helper.make_node("Cast", [result], [half], to=TensorProto.FLOAT16))
    ordered = []
    for node in graph.node:
        added = before.get(id(node), [])
        if None in added:
            cut = added.index(None)
            ordered += [*added[:cut], node, *added[cut + 1:]]
        else:
            ordered += [*added, node]
    # nœuds de l'ancienne grille sans lecteur
    wanted = {o.name for o in graph.output}
    kept = []
    for node in reversed(ordered):
        if any(o in wanted for o in node.output):
            wanted.update(node.input)
            kept.append(node)
    del graph.node[:]
    graph.node.extend(reversed(kept))
    onnx.checker.check_model(model, full_check=True)
    return count


def main() -> int:
    model = onnx.load(sys.argv[1])
    count = precise_grid(model)
    onnx.save(model, sys.argv[2])
    print(f"{sys.argv[2]} : {count} échantillonnages en positions float32")
    return 0 if count else 1


if __name__ == "__main__":
    raise SystemExit(main())
