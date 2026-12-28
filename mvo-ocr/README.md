# MVO-OCR

Extension de Muxiveo qui lit le texte des sous-titres image (PGS, VobSub). Muxiveo s'en sert pour apparier une
piste image avec une piste texte dans le Synchro Studio, et pour la synchro automatique.

- Bibliothèque C (`docs/ocr-abi.md`) chargée par Muxiveo. Tout est inclus : aucun outil à installer.
- Modèles :
  - PP-OCRv6 small (écritures latines, chinois) ;
  - PP-OCRv5 mobile (japonais, cyrillique, grec, coréen, thaï, arabe), exécutés par ncnn sur CPU ;
  - Tesseract 5 avec `tessdata_best` pour l'hébreu, le vietnamien, le hindi, l'islandais, le turc et le
    roumain.
- Langues : `routes.json`. Une langue sans route n'a pas d'OCR, et Muxiveo apparie alors par l'image.
- Licences : MIT pour le code de l'extension, Apache-2.0 pour les modèles et Tesseract, BSD pour ncnn et
  Leptonica. Détail dans `NOTICES.md` et `LICENSES/`. Aucune ne demande d'acceptation.

## Configuration requise

Processeur seul, aucun GPU ; environ 0,3 Go de RAM pendant la lecture. Linux x86-64 (glibc 2.28 ou plus récente), Windows 10/11
x64, macOS 12 ou plus récent sur Apple Silicon. Tout ordinateur qui fait tourner Muxiveo convient (8 Go de RAM).

## Construction

```bash
python scripts/build_deps.py build                       # ncnn, Leptonica, Tesseract en statique (build/prefix)
cmake -S . -B build/ocr -G Ninja -DCMAKE_PREFIX_PATH=$PWD/build/prefix
cmake --build build/ocr
python scripts/fetch_models.py data --cache cache        # modèles convertis (pnnx, PyYAML), tessdata, routes
python tests/test_engine.py build/ocr/libmvo_ocr.so data # tests natifs (Pillow, polices Liberation / Noto)
python scripts/package.py linux-x86_64 build/ocr/libmvo_ocr.so data dist
```

`fetch_models.py` vérifie chaque fichier téléchargé, puis chaque modèle converti, par sa SHA-256
(`dependencies.json`). `package.py` refuse un paquet dont un fichier n'a ni licence ni notice
(`scripts/check_notices.py`).
