"""Modèles à fin séparée : flux et masque par TensorRT, fin en Vulkan, même image que l'inférence Vulkan."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from test_muxiveo_rife import RIFE_BIN, TRT_PLUGIN, _psnr, _trt_gpu, make_y4m, needs_trt_plugin, parse_y4m
from test_muxiveo_rife import pytestmark as pytestmark

MODEL = 'rife-v4.15-mvo2'
needs_model = pytest.mark.skipif(not (Path(RIFE_BIN).parent / 'rife-models' / MODEL / 'flownet.bin').is_file(),
                                 reason='modèle mvo2 requis')
needs_flow = pytest.mark.skipif(not TRT_PLUGIN or not (Path(TRT_PLUGIN) / 'models-flow' / f'{MODEL}.onnx').is_file(),
                                reason='mvo-rife-trt 1.4.0 ou plus récent requis')
HAS_EXTREME = all((Path(RIFE_BIN).parent / 'rife-models' / MODEL / name).is_file()
                  for name in ('extreme.param', 'extreme.bin', 'zone.param', 'zone.bin')) \
    and bool(TRT_PLUGIN) and (Path(TRT_PLUGIN) / 'models-flow' / f'{MODEL}-extreme.onnx').is_file()


@pytest.fixture(scope='module')
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp('trt')


@pytest.fixture(scope='module')
def clip():
    return make_y4m('testsrc2=size=320x192:rate=25', frames=5, pix_fmt='yuv420p10le')


@pytest.fixture(scope='module')
def fast_clip():
    """Défilement de 16 px par image, au-delà d'un quarante-huitième de la largeur : mouvement extrême partout."""
    return make_y4m('testsrc2=size=320x192:rate=25,loop=-1:1,gblur=2,scroll=horizontal=0.05', frames=5, pix_fmt='yuv420p10le')


def run(clip, cache, backend, *extra, plugin=TRT_PLUGIN, env=None):
    return subprocess.run(
        [RIFE_BIN, '-g', str(_trt_gpu()), '--model', MODEL, '--backend', backend, '--trt-plugin', str(plugin),
         '--trt-cache', str(cache), '--matrix', 'bt709', '--scene-threshold', '0', '--nvof', 'off', '--factor', '3', *extra],
        input=clip, capture_output=True, timeout=300, env={**os.environ, **(env or {})})


@needs_trt_plugin
@needs_model
@needs_flow
@pytest.mark.parametrize('mode,expected', [
    (['--engine', 'rife'], {'principal'}),
    (['--engine', 'hybrid', '--uhd'], {'principal', 'des grands mouvements', 'des mouvements extrêmes'}),
    (['--engine', 'hybrid', '--ultra', '--large-motion', '1'], {'principal', 'sur images réduites'}),
    (['--engine', 'hybrid', '--ultra', '--large-motion', '1'], {'principal', 'des grands mouvements', 'des mouvements extrêmes'}),
    (['--engine', 'rife', '--tta', '8'], {'principal'})])
def test_same_image_as_vulkan(clip, fast_clip, cache, mode, expected):
    if 'des mouvements extrêmes' in expected and not HAS_EXTREME:
        pytest.skip('réseau des mouvements extrêmes requis, dans le modèle et dans l’extension')
    clip = fast_clip if 'des grands mouvements' in expected else clip
    trt, vulkan = run(clip, cache, 'tensorrt', *mode), run(clip, cache, 'vulkan', *mode)
    assert trt.returncode == vulkan.returncode == 0, trt.stderr.decode()
    passes = re.findall(r'réseau (.+?) : (\d+) inférence\(s\) TensorRT, (\d+) Vulkan', trt.stderr.decode())
    assert {name for name, _, _ in passes} == expected, trt.stderr.decode()
    assert all(int(done) > 0 and int(other) == 0 for _, done, other in passes), trt.stderr.decode()
    a, b = parse_y4m(trt.stdout).frames, parse_y4m(vulkan.stdout).frames
    assert a[0::3] == b[0::3] == parse_y4m(clip).frames
    # Même couche finale : seul le réseau (FP16, deux bibliothèques) diffère. Mire à très grands mouvements.
    assert min(_psnr(x, y, 10) for x, y in zip(a, b) if x != y) > 34


@needs_trt_plugin
@needs_model
@needs_flow
@pytest.mark.parametrize('mode', [['--engine', 'rife'], ['--engine', 'hybrid', '--ultra', '--large-motion', '1']])
def test_failure_midway_switches_to_vulkan(tmp_path, clip, cache, mode):
    compiler = shutil.which('c++') or shutil.which('g++')
    if not compiler:
        pytest.skip('compilateur C++ requis')
    plugin = tmp_path / 'plugin'
    plugin.mkdir()
    subprocess.run([compiler, '-std=c++17', '-shared', '-fPIC', str(Path(__file__).with_name('trt_failing_plugin.cpp')),
                    '-o', str(plugin / 'libmvo_rife_trt.so'), '-ldl'], check=True)
    for name in ('models', 'models-flow'):
        (plugin / name).symlink_to(Path(TRT_PLUGIN) / name)
    env = {'MVO_TEST_FAIL_AT': '3', 'MVO_TEST_PLUGIN': str(Path(TRT_PLUGIN) / 'libmvo_rife_trt.so')}
    result = run(clip, cache, 'tensorrt', *mode, plugin=plugin, env=env)
    log = result.stderr.decode()
    assert result.returncode == 0 and 'panne simulée' in log and 'bascule après' in log, log
    reference = parse_y4m(run(clip, cache, 'vulkan', *mode).stdout).frames
    frames = parse_y4m(result.stdout).frames
    assert len(frames) == len(reference) and frames[-2] == reference[-2]


@needs_trt_plugin
@needs_model
def test_extension_without_the_model_keeps_vulkan(tmp_path, clip, cache):
    plugin = tmp_path / 'plugin'
    shutil.copytree(TRT_PLUGIN, plugin, ignore=shutil.ignore_patterns('models-flow', 'LICENSES'))
    result = run(clip, cache, 'auto', '--engine', 'rife', plugin=plugin)
    assert result.returncode == 0 and f'modèle {MODEL} non fourni par le plugin' in result.stderr.decode()
    assert run(clip, cache, 'tensorrt', '--engine', 'rife', plugin=plugin).returncode != 0


@needs_trt_plugin
@needs_model
@needs_flow
def test_image_model_in_the_flow_folder_is_refused(tmp_path, clip, cache):
    """Un graphe à trois canaux là où cinq sont attendus : refus, jamais une image lue de travers."""
    plugin = tmp_path / 'plugin'
    shutil.copytree(TRT_PLUGIN, plugin, ignore=shutil.ignore_patterns('models-flow', 'LICENSES'))
    (plugin / 'models-flow').mkdir()
    shutil.copy(Path(TRT_PLUGIN) / 'models' / 'rife-v4.15-mvo1.onnx', plugin / 'models-flow' / f'{MODEL}.onnx')
    result = run(clip, tmp_path / 'cache', 'auto', '--engine', 'rife', plugin=plugin)
    assert result.returncode == 0 and re.search('1 x 3 x .* au lieu de 1 x 5 x', result.stderr.decode()), result.stderr.decode()
