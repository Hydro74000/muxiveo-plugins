"""Graphe de rife-v4.15-mvo2 : dérivé de mvo1 par le script versionné, optimisations du moteur conservées."""

import importlib.util
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from test_muxiveo_rife import RIFE_BIN, _test_gpu, make_y4m, parse_y4m, run_rife
from test_muxiveo_rife import pytestmark as pytestmark

MODELS = Path(RIFE_BIN).parent / 'rife-models'
SCRIPT = Path(__file__).resolve().parents[2] / 'mvo-rife-models' / 'scripts' / 'warpblend_param.py'
needs_models = pytest.mark.skipif(
    not all((MODELS / f'rife-v4.15-{name}' / 'flownet.param').is_file() for name in ('mvo1', 'mvo2')),
    reason='modèles mvo1 et mvo2 requis')


@pytest.fixture(scope='module')
def script():
    spec = importlib.util.spec_from_file_location('warpblend_param', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_models
def test_graph_is_derived_from_mvo1(script):
    source = (MODELS / 'rife-v4.15-mvo1' / 'flownet.param').read_text()
    result = script.rewrite(source)
    assert result == (MODELS / 'rife-v4.15-mvo2' / 'flownet.param').read_text()
    assert result.splitlines()[1] == '307 379'
    weighted = [line.split()[:2] for line in source.splitlines()[2:]
                if line.split()[0] in ('Convolution', 'Deconvolution', 'MemoryData')]
    assert weighted == [line.split()[:2] for line in result.splitlines()[2:]
                        if line.split()[0] in ('Convolution', 'Deconvolution', 'MemoryData')]


@needs_models
@pytest.mark.parametrize('old,new', [('0=6', '0=5'), ('2=1.000000e+00', '2=9.000000e-01'), ('313 387', '313 386'),
                                     ('Split                    splitncnn_input1', 'Noop                     splitncnn_input1')])
def test_other_graphs_are_refused(script, old, new):
    source = (MODELS / 'rife-v4.15-mvo1' / 'flownet.param').read_text()
    assert old in source
    with pytest.raises(ValueError):
        script.rewrite(new.join(source.rsplit(old, 1)))


@needs_models
@pytest.mark.parametrize('mode', [['--engine', 'rife'], ['--engine', 'hybrid', '--uhd'],
                                  ['--engine', 'hybrid', '--large-motion', '1'],
                                  ['--engine', 'hybrid', '--ultra', '--large-motion', '1']])
def test_engine_keeps_its_optimisations(mode):
    data = make_y4m('testsrc2=size=320x192:rate=25', frames=4, pix_fmt='yuv420p10le')
    counters = []
    for name in ('mvo1', 'mvo2'):
        result = subprocess.run([RIFE_BIN, '-g', str(_test_gpu()), '--model', f'rife-v4.15-{name}', '--feature-cache', '--factor', '3',
                                 '--matrix', 'bt709', '--scene-threshold', '0', *mode], input=data, capture_output=True, timeout=300)
        log = result.stderr.decode()
        assert result.returncode == 0, log
        heads = re.search(r'cache des têtes ncnn : (\d+) réutilisation', log)
        # mode rapide : passe sur images entières propre à mvo2, comptée à part
        large = re.search(r'grands mouvements : (\d+ paire\(s\) sur \d+)', log) if '--uhd' not in mode else None
        counters.append((heads and int(heads[1]), large and large[1]))
    assert counters[0] == counters[1] and counters[0][0] and (counters[0][1] or '1') != '0'


FAST = ('--engine', 'hybrid', '--uhd', '--factor', '2', '--matrix', 'bt709', '--scene-threshold', '0', '--nvof', 'off')


@needs_models
def test_joined_flow_and_mask_run_in_fast_mode(tmp_path):
    """Flux et masque en un seul tenseur : pas de fin séparable, mais un modèle valide partout."""
    lines = (MODELS / 'rife-v4.15-mvo2' / 'flownet.param').read_text().splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith('mvo.WarpBlend'))
    kind, name, _, tops, first, second, flow, mask, *rest = lines[at].split()
    lines[at:at + 1] = [f'Concat fin_jointe 2 1 {flow} {mask} fin_jointe 0=0', f'{kind} {name} 3 {tops} {first} {second} fin_jointe {" ".join(rest)}']
    layers, blobs = map(int, lines[1].split())
    lines[1] = f'{layers + 1} {blobs + 1}'
    model = tmp_path / 'rife-v4.15-essai'
    model.mkdir()
    (model / 'flownet.param').write_text('\n'.join(lines) + '\n')
    (model / 'flownet.bin').symlink_to((MODELS / 'rife-v4.15-mvo2' / 'flownet.bin').resolve())
    data = make_y4m('testsrc2=size=320x192:rate=25', frames=3, pix_fmt='yuv420p10le')
    plain = run_rife(data, '--model', str(model), '--matrix', 'bt709', '--scene-threshold', '0')
    assert plain.returncode == 0, plain.stderr.decode()
    fast = run_rife(data, '--model', str(model), *FAST)
    assert fast.returncode in (0, 3), fast.returncode
    assert fast.returncode == 0 or b'mode UHD' in fast.stderr, fast.stderr.decode()


@needs_models
@pytest.mark.parametrize('padding,accepted', [('65', False), ('66', False), ('96', False), ('1', True), ('16', True), ('64', True), ('128', True)])
def test_padding_follows_the_network(padding, accepted):
    data = make_y4m('testsrc2=size=64x64:rate=25', frames=2, pix_fmt='yuv420p10le')
    fast = run_rife(data, '--model', 'rife-v4.15-mvo2', *FAST, '--padding', padding)
    assert (fast.returncode == 0) == accepted, fast.stderr.decode()
    assert accepted or 'multiples de 64 requises' in fast.stderr.decode()


@needs_models
def test_picture_reworked_after_the_last_warp_is_kept(tmp_path):
    """Gain appliqué après mvo.WarpBlend : la fin n'est plus séparable, le mode rapide ne la court-circuite pas."""
    lines = (MODELS / 'rife-v4.15-mvo2' / 'flownet.param').read_text().splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith('mvo.WarpBlend'))
    lines[at] = lines[at].replace(' out0', ' avant_gain')
    lines.insert(at + 1, 'BinaryOp gain 1 1 avant_gain out0 0=2 1=1 2=0.0')
    layers, blobs = map(int, lines[1].split())
    lines[1] = f'{layers + 1} {blobs + 1}'
    model = tmp_path / 'rife-v4.15-essai'
    model.mkdir()
    (model / 'flownet.param').write_text('\n'.join(lines) + '\n')
    (model / 'flownet.bin').symlink_to((MODELS / 'rife-v4.15-mvo2' / 'flownet.bin').resolve())
    data = make_y4m('testsrc2=size=320x192:rate=25', frames=2, pix_fmt='yuv420p10le')
    fast = run_rife(data, '--model', str(model), '--engine', 'rife', '--uhd', '--factor', '2', '--matrix', 'bt709', '--scene-threshold', '0')
    if fast.returncode:   # graphe que le mode rapide ne sait pas réécrire : refusé, jamais rendu sans son gain
        assert 'mode UHD' in fast.stderr.decode()
    else:
        middle = np.frombuffer(parse_y4m(fast.stdout).frames[1], '<u2')[:320 * 192]
        assert middle.max() <= 65   # gain nul : image noire


@needs_models
@pytest.mark.parametrize('extra,status', [(['--selector', 'off'], 'images entières au-delà de'), (['--tta', '2'], None), ([], 'images entières sur les mouvements extrêmes')])
def test_fast_mode_reports_the_passes_it_runs(extra, status):
    data = make_y4m('testsrc2=size=640x352:rate=25', frames=4, pix_fmt='yuv420p10le')
    # extension absente : tout en Vulkan, mais chaque réseau exécuté est compté au journal
    done = subprocess.run([RIFE_BIN, '--model', 'rife-v4.15-mvo2', *FAST, '--trt-plugin', 'absent', *extra], input=data, capture_output=True, timeout=300)
    log = done.stderr.decode()
    assert done.returncode == 0 and re.search(r'réseau principal : 0 inférence\(s\) TensorRT, [1-9]', log), log
    assert (status in log) if status else 'images entières' not in log, log
    counted = re.search(r'grands mouvements : (\d+) paire\(s\) sur \d+', log)
    ran = re.search(r'réseau des grands mouvements : 0 inférence\(s\) TensorRT, (\d+) Vulkan', log)
    assert (int(counted[1]) if counted else 0) == (int(ran[1]) if ran else 0), log
