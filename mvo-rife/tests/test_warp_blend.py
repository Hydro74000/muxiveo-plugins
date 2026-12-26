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


def run(tmp: Path, param: str, tensors: dict, device: str, precision: str, packing: str = 'pack', shape=None,
        time=None, refused: bool = False):
    """Sortie du graphe ; `refused` : None si le graphe est refusé, échec du test s'il ne l'est pas."""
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
                           *args, '=', f'out0,{tmp / "out"}'], capture_output=True, timeout=120,
                          env={k: v for k, v in os.environ.items() if k != 'MUXIVEO_BLEND_TIME'}
                          | ({} if time is None else {'MUXIVEO_BLEND_TIME': str(time)}))
    if proc.returncode == 77:
        pytest.skip('aucun GPU Vulkan')
    if proc.returncode == 78:
        pytest.skip('stockage FP16 absent de ce GPU')
    if refused:
        assert proc.returncode in (2, 3, 4), proc.returncode
        return None
    assert proc.returncode == 0, proc.stderr.decode()
    return np.fromfile(tmp / 'out', dtype='<f4').reshape(shape or tensors['in0'].shape)


def cubic(t):
    a = -.75
    near = lambda x: ((a + 2) * x - (a + 3)) * x * x + 1  # noqa: E731
    far = lambda x: ((a * x - 5 * a) * x + 8 * a) * x - 4 * a  # noqa: E731
    return np.stack([far(t + 1), near(t), near(1 - t), far(2 - t)])


def contradiction(tensors, sides, mask, visible=None):
    """Part de chaque pixel où les deux images déformées se contredisent, d'après 24 voisins et le pixel lui-même."""
    flow, (h, w) = tensors['flow'].astype(np.float64), mask.shape
    left, right, top, bottom = visible or (0, w - 1, 0, h - 1)
    yy, xx = np.mgrid[:h, :w]
    around = [(s * a, t * b) for a, b in ((2, 2), (5, 2), (2, 5), (6, 6)) for s in (1, -1) for t in (1, -1)]
    around += [(d * r, 0) for d in (1, -1) for r in (3, 8)] + [(0, d * r) for d in (1, -1) for r in (3, 8)]
    # pixel lui-même : noyau de la déformation, prises bornées à l'image visible
    taps = [[side] for side in (sides if visible is None else warped(tensors, True, visible)[0])]
    for dx, dy in around:
        for s, name in enumerate(('in0', 'in1')):
            image = tensors[name].astype(np.float64)
            px = np.clip(xx + flow[2 * s] + dx, left, right)
            py = np.clip(yy + flow[2 * s + 1] + dy, top, bottom)
            x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
            x1, y1, tx, ty = np.minimum(x0 + 1, right), np.minimum(y0 + 1, bottom), px - x0, py - y0
            taps[s].append((image[:, y0, x0] * (1 - tx) + image[:, y0, x1] * tx) * (1 - ty)
                           + (image[:, y1, x0] * (1 - tx) + image[:, y1, x1] * tx) * ty)
    a, b = (np.stack(t) for t in taps)
    ramp = lambda x, low, high: (lambda t: t * t * (3 - 2 * t))(np.clip((x - low) / (high - low), 0, 1))  # noqa: E731
    m = 1 / (1 + np.exp(-mask))
    relief = (a.var(0) + b.var(0)).sum(0) / 2
    return (ramp(np.abs(a[0] - b[0]).max(0), .08, .2) * 4 * m * (1 - m)
            * ramp(((a - b) ** 2).mean(0).sum(0) / (relief + 1e-5), .96, 2.24))


def warped(tensors, bicubic=True, visible=None):
    """Images déformées et bornes de la sortie. Double précision : formule publiée de PyTorch, prises bornées une à une."""
    flow = tensors['flow'].astype(np.float64)
    h, w = flow.shape[1:]
    left, right, top, bottom = visible or (0, w - 1, 0, h - 1)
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
                cx = np.clip(x0 + first + i, left, right).astype(int)
                cy = np.clip(y0 + first + j, top, bottom).astype(int)
                total += wy[j] * wx[i] * image[:, cy, cx]
                if first + i in (0, 1) and first + j in (0, 1):
                    low, high = np.minimum(low, image[:, cy, cx]), np.maximum(high, image[:, cy, cx])
        sides.append(total)
    return sides, low, high


def expected(tensors, bicubic=True, time=.5, visible=None):
    """Référence indépendante de la couche."""
    mask = tensors['mask'][0].astype(np.float64)
    sides, low, high = warped(tensors, bicubic)
    if time != .5:
        mask = mask + 1.5 * np.clip((.5 - time) * 10, -1, 1) * contradiction(tensors, sides, mask, visible)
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


@pytest.mark.parametrize('device,precision,time', [
    ('cpu', 'fp32', .5), ('vulkan', 'fp32', .5), ('vulkan', 'fp32', .4), ('vulkan', 'fp16', .4)])
def test_flow_and_mask_in_one_tensor_give_the_same_image(tmp_path, device, precision, time):
    """Forme rendue par TensorRT : cinq canaux planaires, flux puis masque."""
    tensors = scene('fin', 37, 23)
    joined = {k: tensors[k] for k in ('in0', 'in1')} | {'flowmask': np.concatenate([tensors['flow'], tensors['mask']])}
    graph = ('7767517\n4 4\nInput a 0 1 in0\nInput b 0 1 in1\nInput f 0 1 flowmask\n'
             'mvo.WarpBlend blend 3 1 in0 in1 flowmask out0 0=1\n')
    assert np.array_equal(run(tmp_path, graph, joined, device, precision, time=time),
                          run(tmp_path, BICUBIC, tensors, device, precision, time=time))


@pytest.mark.parametrize('time', [.5, .4])
@pytest.mark.parametrize('joined', [False, True])
def test_half_size_flow_is_the_upsampled_flow(tmp_path, joined, time):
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
    out = run(tmp_path, graph, given, 'vulkan', 'fp32', time=time)
    assert np.abs(out - run(tmp_path, BICUBIC, full, 'vulkan', 'fp32', time=time)).max() < 5e-4
    assert run(tmp_path, graph, given, 'cpu', 'fp32', refused=True) is None   # jamais de lecture hors du flux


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
    assert run(tmp_path, graph, scene('nul', 32, 32), 'cpu', 'fp32', refused=True) is None


def test_wrong_shapes_are_refused(tmp_path):
    tensors = scene('nul', 32, 32)
    tensors['flow'] = tensors['flow'][:3]
    assert run(tmp_path, BICUBIC, tensors, 'cpu', 'fp32', refused=True) is None


def window(side: int):
    """Petite fenêtre claire sur fond sombre, présente dans une seule des deux images ; masque indécis."""
    tensors = {name: np.full((3, 64, 64), .1, dtype='<f4') for name in ('in0', 'in1')}
    tensors[f'in{side}'][:, 26:38, 26:38] = .8
    return tensors | {'flow': np.zeros((4, 64, 64), '<f4'), 'mask': np.zeros((1, 64, 64), '<f4')}


@pytest.mark.parametrize('time', [.2, .4, .45, .6, .8])
@pytest.mark.parametrize('kind', ['fin', 'hors-plage', 'sortie', 'aplats'])
@pytest.mark.parametrize('precision', ['fp32', 'fp16'])
def test_contradicting_images_lean_to_the_nearest(tmp_path, time, kind, precision):
    """Penchant conforme à la référence indépendante, y compris hors du cadre."""
    tensors = scene('fin' if kind == 'aplats' else kind, 61, 43)
    if kind == 'aplats':   # texture peu marquée sur des niveaux différents : penchant entier par endroits
        tensors['in0'] = (tensors['in0'] / 8 + .1).astype('<f2').astype('<f4')
        tensors['in1'] = (tensors['in1'] / 8 + np.linspace(.1, .8, 61)).astype('<f2').astype('<f4')
        tensors['mask'] /= 8
    out = run(tmp_path, BICUBIC, tensors, 'vulkan', precision, time=time)
    reference = expected(tensors, time=time)
    assert kind != 'aplats' or np.abs(reference - expected(tensors)).max() > .1
    assert np.abs(out - reference).max() < (6e-4 if precision == 'fp16' else 1e-4)


def test_nothing_changes_midway(tmp_path):
    """À mi-chemin aucune image n'est la plus proche : même image, au bit près, que sans instant."""
    tensors = scene('fin', 61, 43)
    assert np.array_equal(run(tmp_path, BICUBIC, tensors, 'vulkan', 'fp16', time=.5), run(tmp_path, BICUBIC, tensors, 'vulkan', 'fp16'))


@pytest.mark.parametrize('side,time,bright', [(0, .4, True), (0, .6, False), (1, .4, False), (1, .6, True)])
def test_one_sided_window_is_no_longer_grey(tmp_path, side, time, bright):
    out = run(tmp_path, BICUBIC, window(side), 'vulkan', 'fp32', time=time)[0]
    centre = out[32, 32]
    assert centre > .65 if bright else centre < .25   # moyenne des deux images : 0,45
    assert np.allclose(out[:16], .1)                  # rien ailleurs


def test_swapped_images_and_time_give_the_same_image(tmp_path):
    """Passe inversée (Ultra, TTA) : images, flux, masque et instant échangés ensemble."""
    tensors = scene('fin', 61, 43)
    swapped = {'in0': tensors['in1'], 'in1': tensors['in0'], 'flow': tensors['flow'][[2, 3, 0, 1]], 'mask': -tensors['mask']}
    a = run(tmp_path, BICUBIC, tensors, 'vulkan', 'fp32', time=.4)
    assert np.abs(a - run(tmp_path, BICUBIC, swapped, 'vulkan', 'fp32', time=.6)).max() < 1e-5


def test_slightly_shifted_texture_keeps_its_blend(tmp_path):
    """Texture contrastée décalée d'un pixel entre les deux images : pas une contradiction."""
    x = np.arange(96)
    line = .5 + .3 * np.sin(x * 2 * np.pi / 16)
    tensors = {name: np.broadcast_to(np.roll(line, s), (3, 48, 96)).astype('<f4').copy() for s, name in enumerate(('in0', 'in1'))}
    tensors |= {'flow': np.zeros((4, 48, 96), '<f4'), 'mask': np.zeros((1, 48, 96), '<f4')}
    assert np.array_equal(run(tmp_path, BICUBIC, tensors, 'vulkan', 'fp32', time=.4), run(tmp_path, BICUBIC, tensors, 'vulkan', 'fp32'))


def test_lean_is_refused_on_the_processor(tmp_path):
    assert run(tmp_path, BICUBIC, scene('nul', 32, 32), 'cpu', 'fp32', time=.4, refused=True) is None


def test_no_jump_when_the_flow_crosses_half_a_pixel(tmp_path):
    """Barre de trois pixels décalée d'un pixel : la sortie suit le flux sans saut."""
    tensors = {name: np.full((3, 32, 48), .1, dtype='<f4') for name in ('in0', 'in1')}
    tensors['in0'][:, :, 20:23] = tensors['in1'][:, :, 21:24] = .9
    outputs = []
    for shift in (.4999, .5001):
        given = tensors | {'flow': np.full((4, 32, 48), shift, '<f4'), 'mask': np.zeros((1, 32, 48), '<f4')}
        outputs.append(run(tmp_path, BICUBIC, given, 'vulkan', 'fp32', time=.4))
    assert np.abs(outputs[0] - outputs[1]).max() < 2e-3


@pytest.mark.parametrize('axis', [1, 2])
def test_mirrored_images_give_the_mirrored_image(tmp_path, axis):
    """Variantes en miroir du TTA : même décision, flux d'un demi-pixel compris."""
    tensors = scene('fin', 61, 43)
    tensors['flow'][:, ::3] = .5
    mirrored = {k: np.flip(v, axis).copy() for k, v in tensors.items()}
    mirrored['flow'][[0, 2] if axis == 2 else [1, 3]] *= -1
    a = run(tmp_path, BICUBIC, tensors, 'vulkan', 'fp32', time=.4)
    assert np.abs(a - np.flip(run(tmp_path, BICUBIC, mirrored, 'vulkan', 'fp32', time=.4), axis)).max() < 1e-4


def test_padding_does_not_weaken_the_lean(tmp_path):
    """Aplats différents prolongés par un remplissage noir : penchant entier jusqu'au bord visible."""
    tensors = {'flow': np.zeros((4, 48, 64), '<f4'), 'mask': np.zeros((1, 48, 64), '<f4')}
    for name, level in (('in0', .8), ('in1', .6)):
        tensors[name] = np.zeros((3, 48, 64), '<f4')
        tensors[name][:, 8:, :50] = level
    out = run(tmp_path, BICUBIC, tensors, 'vulkan', 'fp32', time='0.4,0,49,8,47')[:, 8:, :50]
    assert np.ptp(out) < 1e-5 and out.min() > .76
    assert run(tmp_path, BICUBIC, tensors, 'vulkan', 'fp32', time=.4)[0, 20, 49] < .75   # sans les bornes


@pytest.mark.parametrize('visible', [(0, 49, 0, 36), (11, 60, 6, 42)])
def test_padded_images_match_the_reference(tmp_path, visible):
    """Images texturées et remplissage noir, à droite et en bas, ou en miroir : seuls les pixels visibles décident."""
    tensors = scene('fin', 61, 43)
    left, right, top, bottom = visible
    for name in ('in0', 'in1'):
        inside = np.zeros((43, 61), dtype=bool)
        inside[top:bottom + 1, left:right + 1] = True
        tensors[name] = np.where(inside, tensors[name], 0).astype('<f4')
    out = run(tmp_path, BICUBIC, tensors, 'vulkan', 'fp32', time=','.join(map(str, (.4, *visible))))
    assert np.abs(out - expected(tensors, time=.4, visible=visible)).max() < 1e-4
    assert np.abs(expected(tensors, time=.4) - expected(tensors, time=.4, visible=visible)).max() > 1e-2


def test_padding_is_not_a_contradiction(tmp_path):
    """Même aplat dans les deux images, flux d'un demi-pixel vers le remplissage : aucun penchant."""
    tensors = {'flow': np.zeros((4, 48, 64), '<f4'), 'mask': np.zeros((1, 48, 64), '<f4')}
    tensors['flow'][0] = .5
    for name in ('in0', 'in1'):
        tensors[name] = np.zeros((3, 48, 64), '<f4')
        tensors[name][:, :, :50] = .8
    lean, middle = (run(tmp_path, BICUBIC, tensors, 'vulkan', 'fp32', time=f'{t},0,49,0,47') for t in (.4, .5))
    assert middle[0, 20, 49] < .7 and np.array_equal(lean[:, :, :50], middle[:, :, :50])


@pytest.mark.parametrize('time', ['nan', 'inf', '-0.1', '1.5', '1.00000001', '0.4x', '0.4,0,49', '0.4,4294967296,49,0,31', ''])
def test_invalid_time_is_refused_by_the_runner(tmp_path, time):
    assert run(tmp_path, BICUBIC, scene('nul', 32, 32), 'vulkan', 'fp32', time=time, refused=True) is None
