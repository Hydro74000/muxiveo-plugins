# ABI C de MVO-OCR (version 1)

En-tête : `include/ocr_abi.h`. Bibliothèque : `libmvo_ocr.so`, `mvo_ocr.dll`, `libmvo_ocr.dylib`.
Toutes les chaînes sont en UTF-8. Le contrat reprend le protocole `OcrEngine` de Muxiveo
(`core/ocr/engine.py`).

## Entrées

- Un appel reconnaît un lot de 1 à 64 lignes (`MVO_OCR_MAX_BATCH`).
- Chaque ligne est une image en niveaux de gris 8 bits, contiguë, sans pas de ligne.
- Le texte est clair sur fond noir, comme un sous-titre composé sur noir.
- Hauteur : `line_height` des capacités (48). Largeur : 1 à 4 096 colonnes (`MVO_OCR_MAX_WIDTH`).
- Muxiveo recadre chaque ligne sur son encre et lui laisse une marge verticale. Les capacités `min_width` et
  `right_margin` valent 1 et 0 : les marges propres à chaque modèle sont ajoutées par la bibliothèque.
- La langue est une clé ISO 639-2/T (`fra`, `deu`, `zho`…), celle que rend `core.lang_tags.language_key`.

## Sorties

`mvo_ocr_result` rend un tableau JSON, une entrée par ligne, dans l'ordre du lot :

```json
[{"text": "Bonjour.", "confidence": 0.993, "chars": [0.999, 0.998, 0.97, 1.0, 0.99, 0.99, 0.98, 1.0]}]
```

- `confidence` (0 à 1) : moyenne des caractères (modèles CTC) ou des mots (Tesseract). Elle vaut 0 pour une
  ligne sans texte reconnu.
- `chars` : une confiance par caractère produit (points de code), vide pour une ligne sans texte.

## Statuts

| Valeur | Sens |
|---|---|
| `MVO_OCR_OK` | lot reconnu, résultat disponible |
| `MVO_OCR_INPUT_ERROR` | lot hors contrat : nombre de lignes, hauteur, largeur, pointeur nul |
| `MVO_OCR_UNAVAILABLE` | langue sans route, modèle absent ou illisible (message dans `mvo_ocr_error`) |
| `MVO_OCR_CANCELLED` | `mvo_ocr_cancel` reçu pendant l'appel |
| `MVO_OCR_ERROR` | échec interne |

## Routes

`routes.json` (dossier du paquet) associe chaque langue à un modèle. `mvo_ocr_routes` rend la table effective
`{"fra": "ppocr-v6-small", …}` : seules y figurent les routes dont les fichiers existent. Une langue absente
n'a pas d'OCR, et Muxiveo apparie alors par l'image. Chaque modèle est chargé à sa première demande, puis gardé
jusqu'à `mvo_ocr_close`.

## Fils

- Un moteur traite un appel à la fois. Muxiveo sérialise les appels d'une session. Un appel concurrent rend
  `MVO_OCR_ERROR` sans toucher au message ni au résultat de l'appel en cours.
- Les lignes d'un lot sont réparties sur `threads` fils internes. En automatique, 6 au plus : sur un Ryzen 9
  9950X3D2 et des lignes de 650 px, ≈ 250 Mo et ≈ 240 lignes/s.
- Chaque fil a son propre extracteur ncnn, avec sa mémoire de travail en pool, et sa propre instance Tesseract.
- `mvo_ocr_cancel` peut être appelé depuis n'importe quel fil. Il n'agit que sur l'appel en cours.

## Capacités

`mvo_ocr_capabilities` rend un objet JSON :

- `version`, `abi` ;
- `line_height`, `min_width`, `right_margin`, `max_batch`, `max_width` ;
- `input` (`gray8-light-on-black`) ;
- `engines` : révisions de ncnn, Tesseract et Leptonica.
