# MVO-OCR — notices

MVO-OCR reconnaît le texte des sous-titres image pour Muxiveo. Son code est sous licence MIT
(`LICENSES/MIT-mvo-ocr.txt`). Les noms PaddleOCR, PP-OCR et Tesseract ne figurent ici que pour indiquer
l'origine des composants (Apache-2.0, § 6). Ils ne désignent pas ce produit.

Les révisions et les sommes SHA-256 de chaque source sont épinglées dans `dependencies.json`.

## Composants liés dans la bibliothèque

- **ncnn** : copyright Tencent, BSD-3-Clause. Les fonctions mathématiques SSE/AVX de Julien Pommier et
  Giovanni Garberoglio sont sous licence zlib. Notices complètes : `LICENSES/ncnn.txt`.
  - Source : https://github.com/Tencent/ncnn, tag 20261020, révision `7e36d25cb153092ba87a60530455c7376fedf452`.
  - Vulkan, OpenMP et les outils ne sont pas construits.
- **Tesseract** : copyright Google et contributeurs de Tesseract, Apache-2.0 (`LICENSES/Apache-2.0.txt`). Non modifié.
  - Source : https://github.com/tesseract-ocr/tesseract, tag 5.5.5, révision `4292f6890aa86ef64eba32090358f40f69dd6d28`.
  - Ne sont pas construits : le moteur historique, les outils d'apprentissage, libarchive, libcurl, libtiff et l'affichage.
- **Leptonica** : copyright Leptonica (Dan Bloomberg), licence BSD-2-Clause (`LICENSES/Leptonica.txt`). Non modifié.
  - Source : https://github.com/DanBloomberg/leptonica, tag 1.87.0, révision `13275a278eb55b5746e33f95fbf5a2c8f604b3ab`.
  - Aucune bibliothèque d'image n'est liée : ni png, jpeg, tiff, webp, gif, openjpeg ni zlib.
- **Runtimes GCC** (libgcc, libstdc++, constructions Linux et Windows) : GPL-3.0 avec l'exception GCC Runtime
  Library 3.1 (`LICENSES/GPL-3.0.txt`, `LICENSES/GCC-RUNTIME-EXCEPTION.txt`).
- **winpthreads** (construction Windows MinGW) : notices dans `LICENSES/MinGW-winpthreads.txt`.

## Modèles PP-OCR

Copyright PaddlePaddle Authors, Apache-2.0 (`LICENSES/Apache-2.0.txt`). Les cartes des modèles ne posent
aucune restriction d'usage, et les dépôts d'origine n'ont pas de fichier NOTICE.

| Fichiers `models/` | Dépôt d'origine (Hugging Face) | Révision |
|---|---|---|
| `ppocr-v6-small.*` | `PaddlePaddle/PP-OCRv6_small_rec_onnx` | `b8f84f0b80c529de40b4fbb3544b84fa7233a513` |
| `ppocr-v5-mobile.*` | `PaddlePaddle/PP-OCRv5_mobile_rec_onnx` | `ed152b8b495f84de93cda5709d768548a9127622` |
| `ppocr-v5-cyrillic.*` | `PaddlePaddle/cyrillic_PP-OCRv5_mobile_rec_onnx` | `2cef88145434beb8afa9dd82d77d799eb1ad7b29` |
| `ppocr-v5-el.*` | `PaddlePaddle/el_PP-OCRv5_mobile_rec_onnx` | `8152b89d2ee0e1d4c92decab75fe75e5e3d836b6` |
| `ppocr-v5-korean.*` | `PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx` | `5c6f574b8e2230adf4287b33e736d71b9fabd28e` |
| `ppocr-v5-th.*` | `PaddlePaddle/th_PP-OCRv5_mobile_rec_onnx` | `1d4adbbafb1034a2fd6618498575b81ea7b69f69` |
| `ppocr-v5-arabic.*` | `PaddlePaddle/arabic_PP-OCRv5_mobile_rec_onnx` | `14aaedcd75825982689ecf5cd64ab33ee083215a` |

**Modifications** (Apache-2.0, § 4 b), faites par Muxiveo le 2026-12-17 avec `scripts/fetch_models.py` :

- chaque `inference.onnx` est converti au format ncnn (`.ncnn.param`, `.ncnn.bin`) par pnnx 20261020, avec
  des poids en fp16 et une largeur d'entrée dynamique ;
- chaque `.dict.txt` reprend le `character_dict` de `inference.yml`, une entrée par ligne, avec l'espace
  en dernier.

## tessdata_best

Copyright Google et contributeurs de Tesseract, Apache-2.0 (`LICENSES/Apache-2.0.txt`). Les fichiers sont
livrés sans modification.

- Fichiers : `tessdata/heb`, `vie`, `hin`, `isl`, `tur` et `ron` `.traineddata`.
- Source : https://github.com/tesseract-ocr/tessdata_best, révision `e12c65a915945e4c28e237a9b52bc4a8f39a0cec`.
