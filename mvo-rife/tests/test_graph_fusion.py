"""La fusion conserve les consommateurs, paramètres et poids du graphe."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

import test_warp_blend

SOURCE = Path(__file__).resolve().parents[1] / 'src'
GRAPH = '''7767517
5 5
Input a 0 1 in0
Input b 0 1 in1
Input t 0 1 in2
BinaryOp addition 2 1 in0 in1 sum
ReLU activation 1 1 sum out0 0=0.2
'''


@pytest.fixture(scope='module')
def fuse(tmp_path_factory):
    compiler = shutil.which('c++') or shutil.which('g++')
    if not compiler:
        pytest.skip('Compilateur C++ requis pour vérifier la transformation du graphe')
    folder = tmp_path_factory.mktemp('fusion')
    driver = folder / 'probe.cpp'
    driver.write_text('''#include "graph_fusion.h"
#include <iostream>
#include <iterator>
int main() {
    const std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    std::string output;
    const int count = fuse_residual_activations(input, output);
    std::cout << count << "\\n" << output;
}
''')
    binary = folder / 'probe'
    subprocess.run([compiler, '-std=c++17', '-O2', '-I' + str(SOURCE), str(driver),
                    str(SOURCE / 'graph_fusion.cpp'), '-o', str(binary)],
                   check=True, capture_output=True, timeout=90)

    def invoke(graph):
        result = subprocess.run([str(binary)], input=graph, text=True, capture_output=True,
                                check=True, timeout=10)
        count, output = result.stdout.split('\n', 1)
        return int(count), output

    return invoke


def test_fuses_addition_without_changing_its_inputs_or_final_output(fuse):
    count, output = fuse(GRAPH)
    assert count == 1
    assert output.splitlines()[1] == '4 4'
    assert output.splitlines()[-1] == 'rife.AddRelu addition 2 1 in0 in1 out0 0=0.2'
    assert fuse(output) == (0, output)


@pytest.mark.parametrize('params', ['', '0=0', '0=0 1=0', '2=3.5 1=0 0=0'])
def test_explicit_and_implicit_addition_parameters(fuse, params):
    assert fuse(GRAPH.replace('in0 in1 sum\n', 'in0 in1 sum ' + params + '\n'))[0] == 1


@pytest.mark.parametrize('old,new', [
    ('in0 in1 sum\n', 'in0 in1 sum 0=2\n'),
    ('in0 in1 sum\n', 'in0 in1 sum 1=1\n'),
    ('in0 in1 sum\n', 'in0 in1 sum 42=1\n'),
    ('0=0.2', '0=nan'),
    ('0=0.2', '0=0.2 1=1'),
    ('0=0.2', '0=0.2suffix'),
    ('5 5', '4 5'),
    ('5 5', '5 6'),
    ('Input b', 'Input a'),
    ('in0 in1 sum', 'in0 missing sum'),
    ('in0 in1 sum', 'in0 in1 in0'),
    ('ReLU activation', 'Sigmoid activation'),
])
def test_unsupported_patterns_leave_graph_unchanged(fuse, old, new):
    graph = GRAPH.replace(old, new)
    assert fuse(graph) == (0, graph)


def test_shared_sum_cannot_be_removed(fuse):
    graph = GRAPH.replace('5 5', '6 6') + 'BinaryOp consumer 2 1 sum out0 tail\n'
    assert fuse(graph) == (0, graph)


def test_weighted_layers_and_bytes_order_are_preserved(fuse):
    graph = GRAPH.replace('5 5', '6 6') + 'Convolution weighted 1 1 out0 final 0=8 1=3 5=1 6=216\n'
    count, output = fuse(graph)
    assert count == 1
    assert output.splitlines()[-1] == graph.splitlines()[-1]


@pytest.mark.parametrize('graph', ['7767517\n3 3\nInput a 0 1 in0\nInput b 0 1 in1\nrife.AddRelu somme 2 1 in0 in1 out0 0=0.2\n',
                                   '7767517\n4 4\nInput a 0 1 in0\nInput b 0 1 in1\nBinaryOp somme 2 1 in0 in1 s 0=0\nReLU seuil 1 1 s out0 0=0.2\n'])
@pytest.mark.parametrize('precision', ['fp16', 'fp32'])
def test_4k_tensors_go_past_the_group_limit_of_one_axis(tmp_path, graph, precision):
    """Tenseur du réseau en 4K : plus de 65 535 groupes, limite de llvmpipe, d'Intel et d'AMD sur un axe."""
    if not test_warp_blend.RUNNER:
        pytest.skip('MUXIVEO_GRAPH_RUNNER absent (cible CMake graph_runner)')
    rng = np.random.default_rng(3)
    a, b = (rng.integers(-1024, 1024, (64, 544, 960)).astype('<f4') / 256 for _ in range(2))
    out = test_warp_blend.run(tmp_path, graph, {'in0': a, 'in1': b}, 'vulkan', precision)
    assert out is not None
    total = a + b
    assert np.abs(out - np.where(total < 0, 0.2 * total, total)).max() < 2e-3
