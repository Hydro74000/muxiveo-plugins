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
int main(int argc, char**) {
    const std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    std::string output;
    const int count = argc > 1 ? reorder_copies(input, output) : fuse_residual_activations(input, output);
    std::cout << count << "\\n" << output;
}
''')
    binary = folder / 'probe'
    subprocess.run([compiler, '-std=c++17', '-O2', '-I' + str(SOURCE), str(driver),
                    str(SOURCE / 'graph_fusion.cpp'), '-o', str(binary)],
                   check=True, capture_output=True, timeout=90)

    def invoke(graph, *mode):
        result = subprocess.run([str(binary), *mode], input=graph, text=True, capture_output=True,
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


# Formes du réseau : assemblage réduit, assemblage réassemblé, agrandissement découpé, découpes en double, facteur par canal.
COPIES = '''7767517
22 34
Input a 0 1 in0
Input b 0 1 in1
Split sa 1 2 in0 in0_0 in0_1
Split sb 1 2 in1 in1_0 in1_1
Concat c0 2 1 in0_0 in1_0 joint 0=0
Interp r0 1 1 joint petit 0=2 1=5.000000e-01 2=5.000000e-01
Interp r1 1 1 petit pareil 0=2
Split sp 1 3 pareil p0 p1 p2
Crop k0 1 1 p0 x0 -23309=1,0 -23310=1,4 -23311=1,0
Crop k1 1 1 p1 x1 -23309=1,0 -23310=1,4 -23311=1,0
BinaryOp plus 2 1 x0 x1 xs 0=0
Interp g0 1 1 p2 grand 0=2 1=2.000000e+00 2=2.000000e+00
Split sg 1 2 grand g_0 g_1
Crop k2 1 1 g_0 haut -23309=1,0 -23310=1,4 -23311=1,0
Crop k3 1 1 g_1 bas -23309=1,4 -23310=1,8 -23311=1,0
Concat c1 2 1 haut bas entier 0=0
Concat c2 2 1 entier in0_1 tout 0=0
Interp r2 1 1 xs xg 0=2 1=2.000000e+00 2=2.000000e+00
Concat c3 2 1 tout xg fin 0=0
Concat c4 2 1 fin in1_1 out0 0=0
Input inutile 0 1 in2
Split perdu 1 2 in2 z0 z1
'''


def _counts(graph):
    kinds = [line.split()[0] for line in graph.splitlines()[2:]]
    return {kind: kinds.count(kind) for kind in ('Concat', 'Interp', 'Crop')}


def _exact(graph):
    lines = graph.splitlines()[2:]
    return '7767517\n%d %d\n' % (len(lines), sum(int(line.split()[3]) for line in lines)) + '\n'.join(lines) + '\n'


@pytest.mark.parametrize('device,precision', [('cpu', 'fp32'), ('vulkan', 'fp32'), ('vulkan', 'fp16')])
def test_reordered_copies_give_the_same_tensor(fuse, tmp_path, device, precision):
    if not test_warp_blend.RUNNER:
        pytest.skip('MUXIVEO_GRAPH_RUNNER absent (cible CMake graph_runner)')
    graph = _exact(COPIES)
    count, output = fuse(graph, 'copies')
    assert count > 0 and fuse(output, 'copies') == (0, output)
    before, after = _counts(graph), _counts(output)
    assert after['Concat'] < before['Concat'] and after['Crop'] < before['Crop']
    rng = np.random.default_rng(5)
    tensors = {name: rng.integers(-512, 512, (4, 64, 96)).astype('<f4') / 256 for name in ('in0', 'in1', 'in2')}
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    x = test_warp_blend.run(tmp_path / 'a', graph, tensors, device, precision, shape=(20, 64, 96))
    y = test_warp_blend.run(tmp_path / 'b', output, tensors, device, precision, shape=(20, 64, 96))
    assert x is not None and y is not None and x.shape == y.shape
    assert np.abs(x - y).max() < (1e-5 if precision == 'fp32' else 4e-3)


@pytest.mark.parametrize('old,new', [
    ('joint 0=0', 'joint 0=1'),                     # assemblage sur un autre axe
    ('joint petit 0=2 ', 'joint petit 0=2 3=32 '),  # taille de sortie imposée
    ('joint petit 0=2 ', 'joint petit 0=3 ')])      # autre noyau
def test_other_resizes_stay_after_the_concat(fuse, old, new):
    graph = _exact(COPIES)
    assert ' r0_0 ' in fuse(graph, 'copies')[1]
    assert graph.count(old) == 1 and ' r0_0 ' not in fuse(graph.replace(old, new), 'copies')[1]


def test_generated_names_never_meet_existing_ones(fuse):
    graph = _exact(COPIES.replace(' haut', ' h').replace(' xg', ' h_low').replace(' g0 ', ' r0_0 '))
    lines = [line.split() for line in fuse(graph, 'copies')[1].splitlines()[2:]]
    made = [blob for line in lines for blob in line[4 + int(line[2]):4 + int(line[2]) + int(line[3])]]
    assert len(made) == len(set(made)) and len({line[1] for line in lines}) == len(lines)
    assert 'h_low' in made


@pytest.mark.parametrize('name', ['out0', '154', '166'])
def test_tensors_read_by_name_are_kept(fuse, name):
    graph = _exact(COPIES.replace(' out0 ', ' sortie ').replace(' z0 ', f' {name} '))
    assert fuse(graph, 'copies') == (0, graph)


def test_malformed_graph_is_left_alone(fuse):
    graph = _exact(COPIES).replace('Concat c0', 'Interp r0')
    assert fuse(graph, 'copies') == (0, graph)


GAIN = '''7767517
6 6
Input a 0 1 in0
Input b 0 1 in1
Input g 0 1 gain
BinaryOp facteur 2 1 in0 gain p 0=2
BinaryOp somme 2 1 p in1 s 0=0
ReLU seuil 1 1 s out0 0=0.2
'''


def test_channel_gain_joins_the_addition(fuse):
    graph = GAIN.replace('Input g 0 1 gain', 'MemoryData g 0 1 gain 0=1 1=1 2=64')
    count, output = fuse(graph)
    assert count == 1 and output.splitlines()[-1] == 'rife.AddRelu somme 3 1 in0 in1 gain out0 0=0.2'
    # entrée quelconque, forme inconnue ou produit lu ailleurs : multiplication gardée
    for other in (GAIN, graph.replace('2=64', '2=64 11=2'), graph.replace('6 6', '7 7') + 'BinaryOp autre 2 1 p in1 fin 0=0\n'):
        assert 'BinaryOp facteur' in fuse(other)[1]


@pytest.mark.parametrize('precision', ['fp16', 'fp32'])
@pytest.mark.parametrize('channels', [64, 96])
def test_channel_gain_keeps_every_bit(tmp_path, precision, channels):
    if not test_warp_blend.RUNNER:
        pytest.skip('MUXIVEO_GRAPH_RUNNER absent (cible CMake graph_runner)')
    rng = np.random.default_rng(7)
    tensors = {name: rng.normal(0, 3, (channels, 34, 50)).astype('<f4') for name in ('in0', 'in1')}
    tensors['gain'] = rng.normal(0, 1, (channels, 1, 1)).astype('<f4')
    fused = '7767517\n4 4\nInput a 0 1 in0\nInput b 0 1 in1\nInput g 0 1 gain\nrife.AddRelu somme 3 1 in0 in1 gain out0 0=0.2\n'
    results = []
    for name, graph in (('a', GAIN), ('b', fused)):
        (tmp_path / name).mkdir()
        results.append(test_warp_blend.run(tmp_path / name, graph, tensors, 'vulkan', precision))
    assert results[0] is not None and np.array_equal(*results)
