# Plugins Muxiveo

Extensions facultatives de [Muxiveo](https://github.com/Hydro74000/muxiveo), téléchargées à la demande par
l'application (page Extensions) sur les seules machines compatibles. Muxiveo fonctionne entièrement sans
elles.

## Plugins

| Plugin | Rôle | Plates-formes |
|---|---|---|
| [`mvo-rife`](mvo-rife/README.md) — Moteur vidéo MVO | Débruitage MVO-R2, amélioration de l'image, netteté et interpolation d'images (moteur hybride, sélecteur appris), avec modèles et préréglages | Linux x86_64, Windows x64, macOS arm64 ; GPU Vulkan |
| [`mvo-rife-trt`](mvo-rife-trt/README.md) — Accélération NVIDIA (TensorRT) | Réseaux du moteur vidéo MVO exécutés sur les Tensor Cores (TensorRT for RTX) ; repli automatique sur Vulkan | Linux x86_64, Windows x64 ; GPU NVIDIA Turing ou plus récent |
| [`mvo-fel`](mvo-fel/README.md) — Reconstruction Dolby Vision FEL | Reconstruction BL + EL + RPU avant encodage, mesures du HDR Studio | Linux x86_64 et Windows x64 (GPU Vulkan ou processeur), macOS arm64 (processeur) |
| [`mvo-ocr`](mvo-ocr/README.md) — Lecture des sous-titres image | Texte des sous-titres PGS et VobSub, pour la synchro et la conversion en SRT | Linux x86_64, Windows x64, macOS arm64 ; processeur seul |

Composants livrés avec le moteur vidéo MVO, rien à installer à part :

| Composant | Rôle |
|---|---|
| [`mvo-rife-models`](mvo-rife-models/README.md) | Modèles d'interpolation affinés par Muxiveo |
| [`mvo-face-models`](mvo-face-models/README.md) | Réseaux de l'option « Améliorer les visages » |

Les versions publiées sont dans les [releases](https://github.com/Hydro74000/muxiveo-plugins/releases).

## Configuration requise

| Extension | Minimum | Recommandé |
|---|---|---|
| Moteur vidéo MVO, film en 1080p | carte graphique de 6 Go, 16 Go de RAM | carte graphique de 8 Go |
| Moteur vidéo MVO, film en 4K, un seul traitement | carte graphique de 8 Go, 16 Go de RAM | carte graphique de 12 Go, 32 Go de RAM |
| Moteur vidéo MVO, film en 4K, tout activé | carte graphique de 8 Go, 32 Go de RAM | carte graphique de 16 Go, 32 Go de RAM |
| Accélération NVIDIA (TensorRT) | GeForce RTX ou GTX 16, pilote 575 ; carte de 6 Go en 1080p, 8 Go en 4K, 12 Go en 4K tout activé | carte de 8 Go en 1080p, 12 Go en 4K, 16 Go en 4K tout activé |
| Reconstruction Dolby Vision FEL | 16 Go de RAM, sans carte graphique (lent) | carte graphique de 6 Go |
| Lecture des sous-titres image | 8 Go de RAM, sans carte graphique | — |

- Les tailles de carte graphique sont celles de sa propre mémoire, encodage sur la même carte compris. « Tout activé » =
  amélioration de l'image, visages et interpolation dans le même encodage.
- **Cartes** : NVIDIA GeForce, AMD Radeon ou Intel Arc des dix dernières années environ (compatibles Vulkan), pilote à jour. La
  puce graphique intégrée au processeur convient, en beaucoup plus lent ; elle prend sa mémoire dans la RAM.
- **Systèmes** : Linux 64 bits (glibc 2.28 ou plus récente : Debian 11, Ubuntu 20.04, RHEL 8…), Windows 10 ou 11 en 64 bits,
  Mac à puce Apple (macOS 12, ou macOS 14 pour `mvo-fel`).
- Mémoire mesurée extension par extension dans chaque README.

## Organisation

- Un dossier par plugin (`<plugin>/`), avec ses sources, son build et sa documentation.
- Releases taguées `<plugin>-vX.Y.Z` (jamais « latest ») ; chaque archive contient un `manifest.json`
  (version, contrat ou interface, modèles, SHA-256 des fichiers).
- Flux des versions : release `extensions-feed`, un `<plugin>.json` par plugin mis à jour par sa CI
  (`scripts/update_feed.py`). Muxiveo y choisit la version la plus récente compatible avec lui (contrat de
  `mvo-rife`, interface de `mvo-rife-trt`), avec une version minimale épinglée en repli, puis vérifie les sommes
  SHA-256 avant installation.
- L'interface C entre muxiveo-rife et `mvo-rife-trt` est `mvo-rife/src/trt_plugin_abi.h`, incluse directement
  par le plugin.

## Licences

Le code de ce dépôt est sous licence MIT (`LICENSE`), sauf indication contraire : le code C++ de
[`mvo-fel`](mvo-fel/NOTICES.md), adapté de libplacebo, est sous LGPL-2.1-or-later.
Les plugins peuvent embarquer des composants tiers sous
leur propre licence (par exemple NVIDIA TensorRT for RTX) : leurs notices sont livrées dans chaque plugin et
présentées à l'installation.
