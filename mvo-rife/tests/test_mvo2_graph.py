"""Graphe de rife-v4.15-mvo2 : dérivé de mvo1 par le script versionné, optimisations du moteur conservées."""

import importlib.util
import re
from pathlib import Path

import pytest

from test_muxiveo_rife import RIFE_BIN, make_y4m, run_rife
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
        result = run_rife(data, '--model', f'rife-v4.15-{name}', '--feature-cache', '--factor', '3', '--matrix', 'bt709',
                          '--scene-threshold', '0', *mode)
        log = result.stderr.decode()
        assert result.returncode == 0, log
        counters.append(re.findall(r'cache des têtes ncnn : (\d+)|grands mouvements : (\d+ paire\(s\) sur \d+)', log))
    assert counters[0] == counters[1] and int(counters[0][0][0]) > 0
