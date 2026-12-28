# mvo-face-models — Réseaux des visages reconstruits

Réseaux de l'option `--faces` du moteur `muxiveo-rife`, exécutés en Vulkan sur toutes les machines, ou par l'extension
[`mvo-rife-trt`](../mvo-rife-trt/README.md) (TensorRT) sur les cartes NVIDIA. Ils sont livrés dans l'archive de l'extension
[`mvo-rife`](../mvo-rife/README.md) (`face-models/`) : rien à installer à part.

C'est un **composant séparé** : modèles, licences et version propres. Le moteur ne l'annonce (`--capabilities` :
`faces.models`) que s'il est complet ; sans lui, tous les autres traitements sont inchangés. Pour assembler l'extension sans
les visages : `mvo-rife/scripts/package.py … --without-faces`.

| Fichiers | Rôle | Origine |
|---|---|---|
| `yunet.ncnn.*` | recherche des visages et de leurs repères | [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), converti pour ncnn |
| `face-kind.ncnn.*` | visage filmé, ou dessiné et laissé tel quel | architecture MobileNetV3 de [torchvision](https://github.com/pytorch/vision), poids affinés par Muxiveo |
| `face-encoder.ncnn.*`, `face-decoder.ncnn.*`, `codebook.bin` | reconstruction, version rapide | dérivée de [RestoreFormer](https://github.com/wzhouxiff/RestoreFormer) : cœur et dictionnaire conservés, entrée et sortie allégées et réapprises par Muxiveo |
| `face-graph.bin` | recette du graphe TensorRT, recomposé des poids ci-dessus | Muxiveo |

## Configuration requise

Celle du [moteur vidéo MVO](../mvo-rife/README.md#configuration-requise) : carte graphique de 6 Go en 1080p, de 8 Go en 4K
(16 Go recommandés avec tous les traitements).

## Organisation

- `catalog.json` : source de vérité (version, fichiers, tailles, SHA-256, noms d'asset).
- Release `mvo-face-models-vX.Y.Z` (jamais « latest ») : fichiers du catalogue, `manifest.json` et licences.

## Publier une version

```bash
python mvo-face-models/scripts/package.py <dossier contenant face-models/> dist/mvo-face-models
gh release create mvo-face-models-vX.Y.Z dist/mvo-face-models/* --latest=false --title "mvo-face-models X.Y.Z"
```

Puis reporter les sommes dans `mvo-rife/face_models.json`. Cette release doit exister avant celle de `mvo-rife`.

## Licences

RestoreFormer : Apache 2.0 (réseaux modifiés par Muxiveo). YuNet : MIT. torchvision : BSD 3 clauses. Apports de Muxiveo :
MIT. Textes et avis de modification (`NOTICE-mvo-face-models.txt`) dans `LICENSES/`, copiés dans
`face-models/LICENSES/` de l'extension.
