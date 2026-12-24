"""TensorRT exécute les poids de l'extension : il n'est admis que pour le modèle livré sous ce nom."""

import hashlib
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from test_muxiveo_rife import RIFE_BIN, TRT_PLUGIN, _trt_gpu, make_y4m, needs_trt_plugin
from test_muxiveo_rife import pytestmark as pytestmark

MODEL = 'rife-v4.15-mvo1'


@pytest.fixture(scope='module')
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp('trt')


def shipped() -> Path:
    return Path(RIFE_BIN).parent / 'rife-models' / MODEL


def altered() -> bytes:
    data = bytearray((shipped() / 'flownet.bin').read_bytes())
    data[-1] ^= 1
    return bytes(data)


def run(cache, model, backend, *extra):
    return subprocess.run(
        [RIFE_BIN, '-g', str(_trt_gpu()), '--model', str(model), '--backend', backend, '--trt-plugin', TRT_PLUGIN,
         '--trt-cache', str(cache), '--matrix', 'bt709', '--scene-threshold', '0', *extra],
        input=make_y4m('testsrc2=size=160x96:rate=25', frames=4, pix_fmt='yuv420p10le'), capture_output=True, timeout=300)


@needs_trt_plugin
def test_shipped_files_are_admitted_from_any_folder(tmp_path, cache):
    copy = tmp_path / MODEL
    shutil.copytree(shipped(), copy)
    for model in (MODEL, shipped(), copy):
        result = run(cache, model, 'tensorrt')
        assert result.returncode == 0, result.stderr.decode()
        assert 'réseau principal' in result.stderr.decode()
        assert ' 0 Vulkan' in result.stderr.decode()


@needs_trt_plugin
@pytest.mark.parametrize('case,reason', [('poids', 'diffèrent de ceux livrés'), ('graphe', 'diffèrent de ceux livrés'),
                                         ('nom', 'absent de models.json')])
def test_other_files_stay_on_vulkan(tmp_path, cache, case, reason):
    copy = tmp_path / ('mon-modele' if case == 'nom' else MODEL)
    shutil.copytree(shipped(), copy)
    if case == 'poids':
        (copy / 'flownet.bin').write_bytes(altered())
    elif case == 'graphe':
        text = (copy / 'flownet.param').read_text()
        (copy / 'flownet.param').write_text(text + '\n')
    result = run(cache, copy, 'auto')
    log = result.stderr.decode()
    assert result.returncode == 0 and 'Vulkan (TensorRT indisponible' in log and reason in log
    assert ' 0 inférence(s) TensorRT' in log
    forced = run(cache, copy, 'tensorrt')
    assert forced.returncode != 0 and reason in forced.stderr.decode()


@needs_trt_plugin
@pytest.mark.skipif(sys.platform == 'win32', reason='tube nommé POSIX')
@pytest.mark.parametrize('backend', ['auto', 'tensorrt'])
def test_file_replaced_before_the_second_network(tmp_path, cache, backend):
    """Le réseau des grands mouvements relit le dossier : ses poids sont contrôlés à leur tour."""
    copy = tmp_path / MODEL
    shutil.copytree(shipped(), copy)
    weights, original = copy / 'flownet.bin', (copy / 'flownet.bin').read_bytes()
    (tmp_path / 'autres.bin').write_bytes(altered())
    weights.unlink()
    os.mkfifo(weights)

    def feed():
        # le premier réseau tient le tube ouvert : le nom désigne déjà les autres poids quand il finit de lire
        with open(weights, 'wb') as pipe:
            os.replace(tmp_path / 'autres.bin', weights)
            pipe.write(original)

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()
    result = run(cache, copy, backend, '--engine', 'hybrid', '--large-motion', 'auto')
    feeder.join(10)
    log = result.stderr.decode()
    assert not feeder.is_alive() and 'diffèrent de ceux livrés' in log, log
    if backend == 'tensorrt':
        assert result.returncode != 0
    else:
        assert result.returncode == 0 and 'inférence RIFE : TensorRT' in log


def test_build_ships_the_pinned_manifest():
    """Le manifeste accompagne l'exécutable, même hors paquet."""
    source = Path(__file__).resolve().parent.parent / 'models.json'
    shipped_copy = Path(RIFE_BIN).parent / 'models.json'
    assert hashlib.sha256(shipped_copy.read_bytes()).digest() == hashlib.sha256(source.read_bytes()).digest()
