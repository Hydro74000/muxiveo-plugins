"""Réseau dédié des mouvements extrêmes : facultatif, réservé à ces paires, jamais bloquant."""

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from test_flow_output import MODEL, cache, needs_flow, needs_model, run  # noqa: F401 — cache : fixture
from test_muxiveo_rife import RIFE_BIN, TRT_PLUGIN, _test_gpu, make_y4m, needs_trt_plugin, parse_y4m
from test_muxiveo_rife import pytestmark as pytestmark

SHIPPED = Path(RIFE_BIN).parent / 'rife-models' / MODEL
EXTRA = ('extreme.param', 'extreme.bin', 'zone.param', 'zone.bin')
needs_extreme = pytest.mark.skipif(not all((SHIPPED / name).is_file() for name in EXTRA), reason='réseau des mouvements extrêmes requis')
MODES = pytest.mark.parametrize('mode', [[], ['--uhd'], ['--ultra']], ids=['qualité', 'rapide', 'ultra'])


def model(folder: Path, *, without: tuple[str, ...] = ()) -> Path:
    copy = folder / MODEL
    copy.mkdir(parents=True)
    for source in SHIPPED.iterdir():
        if source.suffix != '.pkl' and source.name not in without:
            shutil.copyfile(source, copy / source.name)
    return copy


def moving(step: float, size: str = '320x192', pix_fmt: str = 'yuv420p10le') -> bytes:
    """Mire adoucie défilant de ``step`` largeur d'image par trame (extrême à partir d'un 48e)."""
    return make_y4m(f'testsrc2=size={size}:rate=25,loop=-1:1,gblur=2,scroll=horizontal={step}', frames=4, pix_fmt=pix_fmt)


def interpolate(data: bytes, folder: Path, *extra: str):
    return subprocess.run([RIFE_BIN, '-g', str(_test_gpu()), '--model', str(folder), '--engine', 'hybrid', '--factor', '2', '--matrix',
                           'bt709', '--scene-threshold', '0', '--nvof', 'off', '--backend', 'vulkan', *extra],
                          input=data, capture_output=True, timeout=300)


@needs_extreme
@MODES
def test_only_extreme_pairs_change(tmp_path, mode):
    bare = model(tmp_path / 'sans', without=EXTRA)
    mode = [*mode, '--large-motion', '1']   # seuil compté en pixels : trop haut pour une mire de 320 px
    for step, same in ((0.005, True), (0.05, False)):
        data = moving(step)
        own, reference = interpolate(data, SHIPPED, *mode), interpolate(data, bare, *mode)
        assert own.returncode == reference.returncode == 0, own.stderr.decode()
        assert 'mouvements extrêmes : réseau dédié' in own.stderr.decode()
        assert 'mouvements extrêmes :' not in reference.stderr.decode()
        assert (own.stdout == reference.stdout) is same
        assert parse_y4m(own.stdout).frames[0::2] == parse_y4m(data).frames


@needs_extreme
@pytest.mark.parametrize('damaged', EXTRA)
def test_damaged_file_never_stops_the_run(tmp_path, damaged):
    copy = model(tmp_path / 'abîmé')
    (copy / damaged).write_bytes((copy / damaged).read_bytes()[:500])
    data = moving(0.05)
    done, bare = interpolate(data, copy), interpolate(data, model(tmp_path / 'sans', without=EXTRA))
    assert done.returncode == 0 and 'réseau dédié indisponible (' in done.stderr.decode(), done.stderr.decode()
    assert done.stdout == bare.stdout


@needs_extreme
@MODES
@pytest.mark.parametrize('name,old,new', [
    ('zone.param', '1 1 e out0 0=1 1=3 3=1 4=1', '1 1 e out0 0=1 1=3 3=1 4=0'),
    ('extreme.param', '1 1 545_splitncnn_0 557 -23309=1,4 -23310=1,5 -23311=1,0', '1 1 545_splitncnn_0 557 -23309=2,4,0 -23310=2,5,-32 -23311=2,0,1')], ids=['choix rogné', 'masque rogné'])
def test_wrong_output_size_keeps_the_ordinary_pass(tmp_path, mode, name, old, new):
    """Graphe lisible dont une sortie n'a pas la taille attendue : jamais lue hors limites, jamais d'arrêt."""
    copy = model(tmp_path / 'abîmé')
    text = (copy / name).read_text()
    assert text.count(old) == 1
    (copy / name).write_text(text.replace(old, new))
    data = moving(0.05)
    mode = [*mode, '--large-motion', '1']   # seuil compté en pixels : trop haut pour une mire de 320 px
    done, bare = interpolate(data, copy, *mode), interpolate(data, model(tmp_path / 'sans', without=EXTRA), *mode)
    assert done.returncode == 0, done.stderr.decode()
    assert done.stderr.decode().count('réseau des mouvements extrêmes désactivé (') == 1
    assert done.stdout == bare.stdout


@needs_extreme
@MODES
@pytest.mark.parametrize('size', ['64x320', '64x64', '128x64'])
def test_narrow_video(mode, size):
    done = interpolate(make_y4m(f'testsrc2=size={size}:rate=25,loop=-1:1,gblur=2,scroll=vertical=0.05:horizontal=0.05', frames=4),
                       SHIPPED, '--large-motion', '1', *mode)
    assert done.returncode == 0, done.stderr.decode()
    log = done.stderr.decode()
    assert ('image trop étroite' in log) is size.startswith('64x')
    assert 'grands mouvements : 3 paire(s) sur 3' in log, log


@needs_extreme
@pytest.mark.parametrize('without', [name for name in EXTRA if name != 'extreme.param'])
def test_missing_companion_file_is_reported(tmp_path, without):
    done = interpolate(moving(0.05), model(tmp_path, without=(without,)))
    assert done.returncode == 0 and 'réseau dédié indisponible (' in done.stderr.decode(), done.stderr.decode()


@needs_extreme
@MODES
@pytest.mark.parametrize('size', ['130x98', '322x194', '720x402'])
def test_any_size(mode, size):
    """Dimensions jamais multiples de 64 : bords prolongés, aucune bande sombre ni colorée sur une mire unie."""
    width, height = map(int, size.split('x'))
    data = moving(0.05, size, 'yuv420p')
    done = interpolate(data, SHIPPED, *mode)
    assert done.returncode == 0, done.stderr.decode()
    frames, sources = parse_y4m(done.stdout).frames, parse_y4m(data).frames
    luma = [np.frombuffer(frame, np.uint8)[:width * height].reshape(height, width).astype(float) for frame in frames]
    origin = [np.frombuffer(frame, np.uint8)[:width * height].reshape(height, width).astype(float) for frame in sources]
    for index in range(1, len(luma) - 1, 2):
        # moyennes par ligne : invariantes au défilement horizontal
        wanted = origin[index // 2].mean(1)
        assert np.abs(luma[index].mean(1) - wanted).max() < 12


@needs_extreme
@pytest.mark.parametrize('extra', [['--selector', 'off'], ['--tta', '2'], ['--engine', 'rife'], ['--selector-weights', 'absent.txt']])
def test_not_loaded_without_the_selector(extra):
    done = interpolate(moving(0.05), SHIPPED, *extra)
    assert done.returncode == 0 and 'mouvements extrêmes : réseau dédié' not in done.stderr.decode()


@needs_trt_plugin
@needs_model
@needs_flow
@needs_extreme
def test_altered_weights_stay_on_vulkan(tmp_path, cache):  # noqa: F811
    """Poids modifiés : ce seul réseau quitte TensorRT, avec sa raison."""
    copy = model(tmp_path)
    data = bytearray((copy / 'extreme.bin').read_bytes())
    data[-1] ^= 1
    (copy / 'extreme.bin').write_bytes(bytes(data))
    done = run(moving(0.05), cache, 'tensorrt', '--engine', 'hybrid', '--large-motion', '1', '--model', str(copy))
    log = done.stderr.decode()
    assert done.returncode == 0 and re.search(r'réseau dédié \(Vulkan : .*diffèrent de ceux livrés', log), log
    assert re.search(r'réseau principal : [1-9]\d* inférence\(s\) TensorRT, 0 Vulkan', log), log
    assert re.search(r'réseau des mouvements extrêmes : 0 inférence\(s\) TensorRT, [1-9]', log), log


@needs_trt_plugin
@needs_model
@needs_flow
@needs_extreme
def test_extension_without_this_network(tmp_path):
    plugin = tmp_path / 'plugin'
    shutil.copytree(TRT_PLUGIN, plugin, ignore=shutil.ignore_patterns(f'{MODEL}-extreme.onnx', 'LICENSES'))
    done = run(moving(0.05), tmp_path / 'cache', 'tensorrt', '--engine', 'hybrid', plugin=plugin)
    log = done.stderr.decode()
    assert done.returncode == 0 and re.search(r'réseau dédié \(Vulkan : .*non fourni par le plugin', log), log
