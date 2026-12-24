"""mvo.WarpBlend (et mvo.Clamp) rendent l'image de l'apprentissage (grid_sample) en Vulkan et sur processeur."""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

RUNNER = os.environ.get('MUXIVEO_GRAPH_RUNNER')
# GPU virtualisé des machines macOS hébergées : inutilisable, comme pour le moteur.
CPU_ONLY = bool(os.environ.get('MUXIVEO_GRAPH_RUNNER_CPU_ONLY'))
pytestmark = pytest.mark.skipif(not RUNNER, reason='MUXIVEO_GRAPH_RUNNER absent (cible CMake graph_runner)')

INPUTS = '''Input a 0 1 in0
Input b 0 1 in1
Input f 0 1 flow
Input m 0 1 mask
'''
BICUBIC = '7767517\n5 5\n' + INPUTS + 'mvo.WarpBlend blend 4 1 in0 in1 flow mask out0 0=1\n'
BILINEAR = BICUBIC.replace('0=1\n', '0=0\n')
# Fin des réseaux livrés, avant fusion.
LEGACY = '7767517\n15 18\n' + INPUTS + '''Split s0 1 2 flow f0 f1
Crop c0 1 1 f0 g0 -23309=1,0 -23310=1,2 -23311=1,0
rife.Warp w0 2 1 in0 g0 h0 0=6
Crop c1 1 1 f1 g1 -23309=1,2 -23310=1,4 -23311=1,0
rife.Warp w1 2 1 in1 g1 h1 0=6
Sigmoid sig 1 1 mask s
Split s1 1 2 s sa sb
BinaryOp mul0 2 1 h0 sa k0 0=2
BinaryOp sub 1 1 sb sc 0=7 1=1 2=1.0
BinaryOp mul1 2 1 h1 sc k1 0=2
BinaryOp add 2 1 k0 k1 out0
'''


def run(tmp: Path, param: str, tensors: dict, device: str, precision: str, packing: str = 'pack', shape=None):
    if device == 'vulkan' and CPU_ONLY:
        pytest.skip('Vulkan écarté sur cette machine')
    (tmp / 'g.param').write_text(param)
    (tmp / 'g.bin').write_bytes(b'')
    args = []
    for name, data in tensors.items():
        data.astype('<f4').tofile(tmp / name)
        c, h, w = data.shape
        args.append(f'{name},{w},{h},{c},{tmp / name}')
    proc = subprocess.run([RUNNER, str(tmp / 'g.param'), str(tmp / 'g.bin'), device, precision, packing, '0',
                           *args, '=', f'out0,{tmp / "out"}'], capture_output=True, timeout=120)
    if proc.returncode == 77:
        pytest.skip('aucun GPU Vulkan')
    if proc.returncode:
        return None
    return np.fromfile(tmp / 'out', dtype='<f4').reshape(shape or tensors['in0'].shape)


def cubic(t):
    a = -.75
    near = lambda x: ((a + 2) * x - (a + 3)) * x * x + 1  # noqa: E731
    far = lambda x: ((a * x - 5 * a) * x + 8 * a) * x - 4 * a  # noqa: E731
    return np.stack([far(t + 1), near(t), near(1 - t), far(2 - t)])


def expected(tensors, bicubic=True):
    """Référence indépendante en double précision : formule publiée de PyTorch, prises bornées une à une."""
    flow, mask = tensors['flow'].astype(np.float64), tensors['mask'][0].astype(np.float64)
    h, w = mask.shape
    yy, xx = np.mgrid[:h, :w]
    sides, low, high = [], np.zeros_like(tensors['in0']), np.ones_like(tensors['in0'])
    for s, name in enumerate(('in0', 'in1')):
        image = tensors[name].astype(np.float64)
        px, py = xx + flow[2 * s], yy + flow[2 * s + 1]
        x0, y0 = np.floor(px), np.floor(py)
        if bicubic:
            wx, wy, first = cubic(px - x0), cubic(py - y0), -1
        else:
            wx, wy, first = np.stack([1 - px + x0, px - x0]), np.stack([1 - py + y0, py - y0]), 0
        total = np.zeros_like(image)
        for j in range(len(wy)):
            for i in range(len(wx)):
                cx = np.clip(x0 + first + i, 0, w - 1).astype(int)
                cy = np.clip(y0 + first + j, 0, h - 1).astype(int)
                total += wy[j] * wx[i] * image[:, cy, cx]
                if first + i in (0, 1) and first + j in (0, 1):
                    low, high = np.minimum(low, image[:, cy, cx]), np.maximum(high, image[:, cy, cx])
        sides.append(total)
    m = 1 / (1 + np.exp(-mask))
    return np.clip(sides[0] * m + sides[1] * (1 - m), low, high)


def scene(kind: str, w: int, h: int):
    rng = np.random.default_rng(7)
    low, high = (-.15, 1.2) if kind == 'hors-plage' else (0, 1)
    size = {'nul': 0, 'fin': 1.5, 'hors-plage': 3, 'sortie': 90}[kind]
    # Valeurs exactes en FP16 : l'écart mesuré est celui du calcul, pas celui des entrées.
    half = lambda a: a.astype('<f2').astype('<f4')  # noqa: E731
    return {'in0': half(rng.uniform(low, high, (3, h, w))), 'in1': half(rng.uniform(low, high, (3, h, w))),
            'flow': half(rng.uniform(-size, size, (4, h, w))), 'mask': half(rng.uniform(-8, 8, (1, h, w)))}


@pytest.mark.parametrize('size', [(64, 32), (37, 23), (3, 5)])
@pytest.mark.parametrize('kind', ['nul', 'fin', 'hors-plage', 'sortie'])
@pytest.mark.parametrize('device,precision,packing', [
    ('cpu', 'fp32', 'pack'), ('vulkan', 'fp32', 'pack'), ('vulkan', 'fp32', 'nopack'),
    ('vulkan', 'fp16', 'pack'), ('vulkan', 'fp16', 'nopack')])
@pytest.mark.parametrize('graph', ['bicubique', 'bilineaire'])
def test_matches_training_sampler(tmp_path, size, kind, device, precision, packing, graph):
    tensors = scene(kind, *size)
    out = run(tmp_path, BICUBIC if graph == 'bicubique' else BILINEAR, tensors, device, precision, packing)
    assert out is not None
    reference = expected(tensors, graph == 'bicubique')
    # FP16 : demi-pas de stockage de chaque valeur (2^-12 sous 1, 2^-11 au-delà), plus le calcul.
    step = np.where(np.abs(reference) < .999, 2. ** -12, 2. ** -11) if precision == 'fp16' else 0
    assert (np.abs(out - reference) - step).max() < 2e-5


@pytest.mark.parametrize('device', ['cpu', 'vulkan'])
def test_source_peaks_survive_but_kernel_overshoot_does_not(tmp_path, device):
    """Sur-blanc de la source gardé tel quel ; marche 0 → 1 : aucun dépassement."""
    tensors = scene('nul', 32, 32)
    for name in ('in0', 'in1'):
        tensors[name][:] = 0
        tensors[name][:, :, 16:] = 1
        tensors[name][:, 20:] = 1.09
    tensors['flow'][:] = .5
    out = run(tmp_path, BICUBIC, tensors, device, 'fp32')
    assert out.min() == 0 and out[:, :16].max() == 1
    assert np.allclose(out[:, 23:], 1.09, atol=1e-6)


@pytest.mark.parametrize('device,precision', [('cpu', 'fp32'), ('vulkan', 'fp32'), ('vulkan', 'fp16')])
def test_flow_and_mask_in_one_tensor_give_the_same_image(tmp_path, device, precision):
    """Forme rendue par TensorRT : cinq canaux planaires, flux puis masque."""
    tensors = scene('fin', 37, 23)
    joined = {k: tensors[k] for k in ('in0', 'in1')} | {'flowmask': np.concatenate([tensors['flow'], tensors['mask']])}
    graph = ('7767517\n4 4\nInput a 0 1 in0\nInput b 0 1 in1\nInput f 0 1 flowmask\n'
             'mvo.WarpBlend blend 3 1 in0 in1 flowmask out0 0=1\n')
    assert np.array_equal(run(tmp_path, graph, joined, device, precision), run(tmp_path, BICUBIC, tensors, device, precision))


@pytest.mark.parametrize('joined', [False, True])
def test_half_size_flow_is_the_upsampled_flow(tmp_path, joined):
    """Réseau exécuté sur des images réduites : flux doublé et masque, agrandis en bilinéaire (centres de pixels)."""
    w, h = 64, 32
    tensors = scene('fin', w, h)
    half = {'flow': tensors['flow'][:, ::2, ::2] / 2, 'mask': tensors['mask'][:, ::2, ::2]}

    def grow(x):
        for axis, n in ((1, h), (2, w)):
            at = np.clip((np.arange(n) + .5) / 2 - .5, 0, n // 2 - 1)
            low = np.minimum(at.astype(int), n // 2 - 1)
            t = (at - low).reshape([-1 if k == axis else 1 for k in range(3)]).astype('f4')
            x = np.take(x, low, axis) * (1 - t) + np.take(x, np.minimum(low + 1, n // 2 - 1), axis) * t
        return x

    full = tensors | {'flow': grow(half['flow']) * 2, 'mask': grow(half['mask'])}
    graph, given = BICUBIC, tensors | half
    if joined:
        given = {k: tensors[k] for k in ('in0', 'in1')} | {'flowmask': np.concatenate([half['flow'], half['mask']])}
        graph = ('7767517\n4 4\nInput a 0 1 in0\nInput b 0 1 in1\nInput f 0 1 flowmask\n'
                 'mvo.WarpBlend blend 3 1 in0 in1 flowmask out0 0=1\n')
    out = run(tmp_path, graph, given, 'vulkan', 'fp32')
    assert np.abs(out - run(tmp_path, BICUBIC, full, 'vulkan', 'fp32')).max() < 2e-4
    assert run(tmp_path, graph, given, 'cpu', 'fp32') is None   # jamais de lecture hors du flux


@pytest.mark.parametrize('device,precision', [('cpu', 'fp32'), ('vulkan', 'fp32'), ('vulkan', 'fp16')])
def test_network_input_is_bounded(tmp_path, device, precision):
    tensors = {'in0': scene('hors-plage', 37, 23)['in0']}
    out = run(tmp_path, '7767517\n2 2\nInput a 0 1 in0\nmvo.Clamp c 1 1 in0 out0\n', tensors, device, precision)
    assert np.array_equal(out, np.clip(tensors['in0'], 0, 1))


@pytest.mark.parametrize('device', ['cpu', 'vulkan'])
def test_whole_pixel_translation_is_exact(tmp_path, device):
    tensors = scene('nul', 48, 32)
    tensors['flow'][:] = np.array([3, -2, 3, -2], dtype='<f4')[:, None, None]
    tensors['mask'][:] = 40  # image 0 seule
    out = run(tmp_path, BICUBIC, tensors, device, 'fp32')
    assert np.array_equal(out[:, 2:, :-3], tensors['in0'][:, :-2, 3:])


@pytest.mark.parametrize('precision,tolerance', [('fp32', 2e-5), ('fp16', 1.2e-3)])
@pytest.mark.parametrize('kind', ['nul', 'fin'])
def test_bilinear_form_replaces_the_shipped_ending(tmp_path, precision, tolerance, kind):
    # Deux canaux et un canal : écritures FP16 intermédiaires supprimées par la fusion, d'où la tolérance.
    # Bords écartés : la déformation livrée y extrapole avec un poids pris sur l'indice borné.
    tensors = scene(kind, 64, 32)
    legacy = run(tmp_path, LEGACY, tensors, 'vulkan', precision)
    fused = run(tmp_path, BILINEAR, tensors, 'vulkan', precision)
    assert np.abs(legacy - fused)[:, 2:-2, 2:-2].max() < tolerance


@pytest.mark.parametrize('graph', [BICUBIC.replace(' 0=1', ''), BICUBIC.replace('0=1', '0=2')])
def test_unknown_interpolation_is_refused(tmp_path, graph):
    assert run(tmp_path, graph, scene('nul', 32, 32), 'cpu', 'fp32') is None


def test_wrong_shapes_are_refused(tmp_path):
    tensors = scene('nul', 32, 32)
    tensors['flow'] = tensors['flow'][:3]
    assert run(tmp_path, BICUBIC, tensors, 'cpu', 'fp32') is None
