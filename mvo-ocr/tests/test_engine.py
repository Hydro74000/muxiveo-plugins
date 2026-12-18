"""Tests natifs de MVO-OCR par ctypes : lignes rendues (polices OFL Liberation / Noto, Pillow), routage, limites,
ncnn et Tesseract dans le même processus, fils, annulation, mémoire.

Usage : test_engine.py <bibliothèque> <données du paquet>. MVO_OCR_FONTS : dossier de polices en plus des
dossiers système ; MVO_OCR_REQUIRE_FONTS=1 : police absente = échec (CI) au lieu d'un cas sauté.
"""
from __future__ import annotations

import ctypes
import json
import locale
import os
import sys
import threading
import time
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, features

HEIGHT = 48
OK, ERROR, INPUT_ERROR, UNAVAILABLE, CANCELLED = range(5)

# Langue → police (premier fichier trouvé), texte attendu, erreur de caractères tolérée.
CASES = [
    ("fra", ("LiberationSans-Regular.ttf", "NotoSans-Regular.ttf"), "Je ne sais pas, Luke. Où étiez-vous ?", 0.0),
    ("eng", ("LiberationSans-Regular.ttf", "NotoSans-Regular.ttf"), "Where are you going tonight?", 0.0),
    ("deu", ("LiberationSans-Regular.ttf", "NotoSans-Regular.ttf"), "Größe und Übermut, das wäre schön.", 0.0),
    ("rus", ("LiberationSans-Regular.ttf", "NotoSans-Regular.ttf"), "Где ты был всё это время?", 0.0),
    ("ell", ("NotoSans-Regular.ttf", "LiberationSans-Regular.ttf"), "Καλημέρα σας, φίλοι μου.", 0.05),
    ("tur", ("LiberationSans-Regular.ttf", "NotoSans-Regular.ttf"), "Çok güzel bir gün, değil mi?", 0.05),
    ("isl", ("LiberationSans-Regular.ttf", "NotoSans-Regular.ttf"), "Það er gott að sjá þig.", 0.05),
    ("heb", ("LiberationSans-Regular.ttf",), "שלום לכולם, מה שלומכם?", 0.1),
    ("tha", ("NotoSansThai-Regular.ttf",), "สวัสดีครับ ยินดีต้อนรับ", 0.1),
    ("jpn", ("NotoSansCJK-Regular.ttc", "NotoSansJP-Regular.otf", "NotoSansJP-Regular.ttf"), "こんにちは、元気ですか", 0.1),
    ("zho", ("NotoSansCJK-Regular.ttc", "NotoSansSC-Regular.otf", "NotoSansSC-Regular.ttf"), "我们明天见面吧", 0.1),
    ("kor", ("NotoSansCJK-Regular.ttc", "NotoSansKR-Regular.otf", "NotoSansKR-Regular.ttf"), "안녕하세요 반갑습니다", 0.1),
    ("ara", ("NotoSansArabic-Regular.ttf",), "مرحبا بكم في بيتنا", 0.15),
]
# Faces de Noto Sans CJK (.ttc) ; écritures dont le rendu exige la mise en forme raqm (bidi, ligatures).
TTC_FACE = {"jpn": 0, "kor": 1, "zho": 2}
COMPLEX = {"heb", "ara", "tha"}


def font_dirs() -> list[Path]:
    dirs = [Path(p) for p in (os.environ.get("MVO_OCR_FONTS", ""),) if p]
    dirs += [Path("/usr/share/fonts"), Path.home() / ".local/share/fonts", Path("/Library/Fonts"),
             Path("/System/Library/Fonts"), Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"]
    return [d for d in dirs if d.is_dir()]


def find_font(names: tuple[str, ...]) -> Path | None:
    for name in names:
        for root in font_dirs():
            for path in root.rglob(name):
                return path
    return None


def render(text: str, font_path: Path, language: str) -> bytes:
    """Ligne au style sous-titre (texte blanc, contour noir) recadrée sur l'encre, marge verticale de 15 %, ramenée
    à 48 lignes : le prétraitement de Muxiveo (core/subtitles/ocr.py:state_lines)."""
    index = TTC_FACE.get(language, 0) if font_path.suffix == ".ttc" else 0
    font = ImageFont.truetype(str(font_path), 56, index=index)
    box = font.getbbox(text, stroke_width=3)
    canvas = Image.new("L", (box[2] - box[0] + 40, box[3] - box[1] + 40), 0)
    ImageDraw.Draw(canvas).text((20 - box[0], 20 - box[1]), text, font=font, fill=235, stroke_width=3,
                                stroke_fill=16)
    ink = canvas.point(lambda v: 255 if v >= 128 else 0).getbbox()
    assert ink, "rendu vide"
    pad = max(1, round((ink[3] - ink[1]) * 0.15))
    line = canvas.crop((ink[0], max(0, ink[1] - pad), ink[2], min(canvas.height, ink[3] + pad)))
    width = max(1, round(line.width * HEIGHT / line.height))
    return line.resize((width, HEIGHT), Image.BILINEAR).tobytes()


def cer(found: str, expected: str) -> float:
    a, b = unicodedata.normalize("NFC", found), unicodedata.normalize("NFC", expected)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1] / max(1, len(b))


class Engine:
    def __init__(self, library: ctypes.CDLL, data: Path, threads: int = 0) -> None:
        self.lib = library
        self.handle = library.mvo_ocr_open(str(data).encode(), threads)
        assert self.handle

    def recognize(self, language: str, lines: list[bytes]) -> tuple[int, list[dict]]:
        widths = (ctypes.c_int32 * len(lines))(*(len(line) // HEIGHT for line in lines))
        buffers = [ctypes.create_string_buffer(line, len(line)) for line in lines]
        pointers = (ctypes.c_void_p * len(lines))(*(ctypes.addressof(b) for b in buffers))
        status = self.lib.mvo_ocr_recognize(self.handle, language.encode(), len(lines), pointers, widths, HEIGHT)
        return status, json.loads(self.lib.mvo_ocr_result(self.handle)) if status == OK else []

    def error(self) -> str:
        return self.lib.mvo_ocr_error(self.handle).decode()

    def close(self) -> None:
        self.lib.mvo_ocr_close(self.handle)


def load(path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(path)
    lib.mvo_ocr_abi_version.restype = ctypes.c_uint32
    lib.mvo_ocr_capabilities.restype = ctypes.c_char_p
    lib.mvo_ocr_open.restype = ctypes.c_void_p
    lib.mvo_ocr_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
    for name in ("mvo_ocr_routes", "mvo_ocr_result", "mvo_ocr_error"):
        getattr(lib, name).restype = ctypes.c_char_p
        getattr(lib, name).argtypes = [ctypes.c_void_p]
    lib.mvo_ocr_recognize.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p,
                                      ctypes.c_void_p, ctypes.c_int32]
    lib.mvo_ocr_cancel.argtypes = [ctypes.c_void_p]
    lib.mvo_ocr_close.argtypes = [ctypes.c_void_p]
    return lib


def rss_mb() -> float | None:
    status = Path("/proc/self/status")
    if not status.exists():
        return None
    for line in status.read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")  # type: ignore[attr-defined]  # console cp1252
    lib = load(sys.argv[1])
    data = Path(sys.argv[2])
    require_fonts = os.environ.get("MVO_OCR_REQUIRE_FONTS") == "1"
    assert lib.mvo_ocr_abi_version() == 1
    caps = json.loads(lib.mvo_ocr_capabilities())
    assert caps["line_height"] == HEIGHT and caps["max_batch"] == 64 and caps["max_width"] == 4096, caps
    assert caps["min_width"] == 1 and caps["right_margin"] == 0, caps

    missing = Engine(lib, data / "absent")
    assert missing.error() and json.loads(lib.mvo_ocr_routes(missing.handle)) == {}
    assert missing.recognize("fra", [bytes(HEIGHT * 10)])[0] == UNAVAILABLE
    missing.close()

    engine = Engine(lib, data)
    assert engine.error() == "", engine.error()
    routes = json.loads(lib.mvo_ocr_routes(engine.handle))
    for language in ("fra", "eng", "deu", "rus", "ell", "jpn", "zho", "kor", "tha", "ara", "heb", "tur", "isl"):
        assert language in routes, (language, routes)
    assert "und" not in routes and "srp" not in routes

    # Limites du contrat.
    blank = bytes(HEIGHT * 50)
    assert engine.recognize("fra", [blank] * 65)[0] == INPUT_ERROR
    status = lib.mvo_ocr_recognize(engine.handle, b"fra", 1, (ctypes.c_void_p * 1)(None),
                                   (ctypes.c_int32 * 1)(50), HEIGHT)
    assert status == INPUT_ERROR
    buffer = ctypes.create_string_buffer(blank, len(blank))
    pointer = (ctypes.c_void_p * 1)(ctypes.addressof(buffer))
    assert lib.mvo_ocr_recognize(engine.handle, b"fra", 1, pointer, (ctypes.c_int32 * 1)(50), 47) == INPUT_ERROR
    assert lib.mvo_ocr_recognize(engine.handle, b"fra", 1, pointer, (ctypes.c_int32 * 1)(4097), HEIGHT) == INPUT_ERROR
    assert engine.recognize("und", [blank])[0] == UNAVAILABLE and "und" in engine.error()
    assert engine.recognize("xyz", [blank])[0] == UNAVAILABLE
    status, empty = engine.recognize("fra", [blank])
    assert status == OK and empty == [{"text": "", "confidence": 0.0, "chars": []}], empty
    status, empty = engine.recognize("heb", [blank])
    assert status == OK and empty[0]["text"] == "" and empty[0]["chars"] == [], empty

    # Texte rendu, langue par langue (ncnn et Tesseract dans le même processus).
    rendered: dict[str, bytes] = {}
    # raqm sans FriBiDi (bibliothèque chargée à l'exécution) dessine l'hébreu dans l'ordre logique, à l'envers.
    raqm = bool(features.check("raqm") and features.check_feature("fribidi"))
    for language, fonts, text, tolerance in CASES:
        if language in COMPLEX and not raqm:
            assert not require_fonts, "Pillow sans raqm ni FriBiDi : rendu des écritures complexes impossible"
            print(f"[sauté] {language} : Pillow sans raqm ni FriBiDi")
            continue
        font = find_font(fonts)
        if font is None:
            assert not require_fonts, f"police absente pour {language} : {fonts}"
            print(f"[sauté] {language} : police absente")
            continue
        line = render(text, font, language)
        rendered[language] = line
        status, result = engine.recognize(language, [line])
        assert status == OK, (language, engine.error())
        found = result[0]["text"]
        score = cer(found.replace(" ", "") if language in ("zho", "jpn", "kor", "tha") else found,
                    text.replace(" ", "") if language in ("zho", "jpn", "kor", "tha") else text)
        print(f"{language} [{routes[language]}] {found!r} CER {score:.3f} confiance {result[0]['confidence']:.3f}")
        assert score <= tolerance, (language, found, text)
        assert len(result[0]["chars"]) == len(found) and 0 < result[0]["confidence"] <= 1
    assert "fra" in rendered and "heb" in rendered or not require_fonts

    # Lot complet sur tous les fils = lignes une à une sur un fil (mêmes octets de résultat).
    sample = rendered.get("fra") or render("Bonjour", find_font(CASES[0][1]), "fra")  # type: ignore[arg-type]
    batch = [sample, blank] * 32
    status, many = engine.recognize("fra", batch)
    assert status == OK and len(many) == 64
    single = Engine(lib, data, threads=1)
    status, one = single.recognize("fra", batch)
    assert status == OK and one == many
    if "heb" in rendered:
        status, tess_many = engine.recognize("heb", [rendered["heb"]] * 16)
        status_one, tess_one = single.recognize("heb", [rendered["heb"]] * 16)
        assert status == status_one == OK and tess_many == tess_one
    single.close()

    # Annulation depuis un autre fil : l'appel en cours s'arrête, le suivant fonctionne.
    wide = (rendered.get("heb") or sample)
    outcome: list[int] = []
    language = "heb" if "heb" in rendered else "fra"
    worker = threading.Thread(target=lambda: outcome.append(engine.recognize(language, [wide] * 64)[0]))
    worker.start()
    time.sleep(0.02)
    lib.mvo_ocr_cancel(engine.handle)
    worker.join()
    assert outcome[0] in (OK, CANCELLED), outcome
    assert engine.recognize("fra", [sample])[0] == OK

    # Locale à virgule décimale (comme après setlocale de Qt) : routes lues, nombres du résultat en JSON.
    try:
        locale.setlocale(locale.LC_NUMERIC, "fr_FR.UTF-8")
    except locale.Error:
        print("[sauté] locale fr_FR.UTF-8 absente")
    else:
        try:
            french = Engine(lib, data)
            assert french.error() == "" and "fra" in json.loads(lib.mvo_ocr_routes(french.handle))
            status, read = french.recognize("fra", [sample])
            assert status == OK and 0 < read[0]["confidence"] <= 1
            french.close()
        finally:
            locale.setlocale(locale.LC_NUMERIC, "C")

    # Mémoire stable sur des lots répétés (Linux).
    before = None
    for k in range(30):
        assert engine.recognize("fra", [sample] * 16)[0] == OK
        if k == 9:
            before = rss_mb()
    after = rss_mb()
    if before is not None and after is not None:
        print(f"RSS {before:.0f} → {after:.0f} Mo")
        assert after - before < 32, (before, after)
    engine.close()
    print("ok")


if __name__ == "__main__":
    main()
