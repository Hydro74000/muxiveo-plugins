# mvo-fel — Reconstruction Dolby Vision FEL

Extension facultative de Muxiveo. Le moteur reconstruit l'apport de la couche FEL
dans les pixels avant les filtres, le tone mapping, l'interpolation et l'encodage,
indépendamment de la conservation du RPU en sortie.

**Préversion `mvo-fel-v0.7.0`.** Trois précisions : Lent (exact certifié, identique au CPU au bit
près), Standard (≤ 1 code 16 bits) et Rapide (float32). Le Lent en virgule fixe utilise une
[EOTF à deux niveaux](docs/2026-10-16-eotf-deux-niveaux.md) et une sortie Y'CbCr exacte en
entiers ; deux images sont en vol par défaut. Paquets : Linux x86_64 GPU (Vulkan, transport direct
NVIDIA), Windows x86_64 GPU (Vulkan), macOS arm64 CPU. Attestations de schéma 5 sur RTX 4070 Ti
SUPER, iGPU AMD Raphael, GTX 1070 et Intel UHD 630. L'épinglage dans Muxiveo attend l'accord du
mainteneur. La lecture sur matériel Dolby Vision reste à valider avant une release générale.

Nouveau en 0.7.0 : décodage choisi et garanti (capacités `decoders`, `decode_guarantees` et
`decode_failure_status`). Les capacités du pilote sont interrogées avant toute sonde, et la mémoire vidéo
libre est comparée au besoin estimé : décodage processeur dès le départ si elles ne suffisent pas, avec la
raison dans le compte rendu. Trois niveaux : `g0` (processeur), `g1` (défaut : décodeur GPU vérifié au
départ) et `g1+` (chaque capture du FEL Analyzer comparée au décodage processeur). Un décodeur GPU qui
échoue en cours de traitement est signalé par un statut à part : Muxiveo recommence une fois en décodage
processeur, sans perdre le FEL. Une erreur de la source n'est jamais prise pour une panne de la carte. Les
fils de calcul sont répartis selon le décodeur retenu. Ces appels sont facultatifs :
les versions antérieures de Muxiveo restent compatibles.

Correctif en 0.6.3 : décodage Vulkan Video des flux sans Dolby Vision. La vérification au départ du job
(deux décodages GPU comparés au logiciel) exigeait un RPU sur chaque image de la couche de base : un flux
HDR10 ou HDR10+ était toujours déclaré « différent du logiciel » et décodé sur CPU (mesure rapide d'un
film HDR10 UHD : 42 s, contre 7,5 s en Vulkan Video sur RTX 4070 Ti SUPER). La comparaison porte maintenant sur ce que le rendu utilise
selon le mode : RPU propre et métadonnées Dolby effectives (héritées comprises) présents des deux côtés
ou absents des deux côtés, pixels, horodatages, durée et position chroma. Elle est comptée sur les
images que le job livre (images de tête écartées, images clés seules en mesure rapide), avec des
longueurs égales exigées jusqu'à la fin pour un extrait court. Le compte rendu donne toujours la raison
d'un décodage CPU : périphérique Vulkan de FFmpeg non créé ou refusé, décodeur indisponible (avec le
motif du pilote), écart précis (couche, image, plan, position). Statistiques identiques à l'octet près
au décodage CPU.

Correctif en 0.6.2 : NAL à en-tête invalide (bit interdit à 1, `nuh_temporal_id_plus1` nul) et types
VCL réservés ignorés pour reconnaître l'image de chaque couche, comme le décodeur. Un rip dont la
première unité d'accès commence par une telle NAL (DVDFab : type 31 devant l'IDR) faisait attendre
l'image clé suivante : premier GOP absent de la production et de la mesure, statistiques et HDR10+
décalés d'autant.

Correctif en 0.6.1 : positionnement et flux coupés au milieu d'un GOP de la couche EL. Chaque
couche n'est décodée qu'à partir de sa propre image IRAP, et les images produites des deux couches
sont réalignées par rang de présentation (images RASL de chaque IRAP comptées). Quand les images clés
de l'EL ne suivent pas celles de la BL, un positionnement reprend la lecture à une image clé BL
antérieure jusqu'à ce que l'EL couvre l'image demandée : mêmes images, au bit près, qu'un décodage
complet depuis le début (auparavant « Envoi couche au décodeur : Invalid data found »). Un flux qui
commence avant la première IRAP de l'EL (extrait) recompose ces premières images avec le RPU de
l'image, sans résiduel, comme un lecteur Dolby Vision, et les compte (`el_unavailable_frames` des
statistiques).

Nouveau en 0.6.0 : session de capture (capacité `capture`, `mvo_fel_capture_frame_size` et
`mvo_fel_capture_pair`) pour le FEL Analyzer de Muxiveo. La source, les décodeurs et le GPU sont
ouverts une fois ; chaque appel se positionne, décode une seule fois et livre l'image reconstruite
puis la couche `mapped` de chaque image, avec les mêmes octets qu'une production par couche. En
précision exacte sur RTX, un instant de l'analyse (deux couches, deux images) passe d'environ 1,2 s
à 0,1–0,2 s. Mesure seule plus rapide, avec des statistiques identiques au bit près : l'image n'est
plus rapatriée vers l'hôte (aucune copie de 50 Mo par image UHD), et les statistiques sont calculées
en deux passes (histogrammes et maxima en parallèle, somme de chaque ligne dans l'ordre des
colonnes). Mesure complète d'un film UHD : environ 150 → 350 images/s sur RTX en précision rapide,
désormais limitée par le décodage.

Nouveau en 0.5.0 : mesure rapide (capacité `measure_sampling`, `mvo_fel_set_measure_sampling`) :
seules les images clés sont décodées et mesurées, environ une image toutes les deux à trois secondes
sur un film (quelques dizaines de secondes au lieu d'un quart d'heure). Estimation : MaxCLL et pics
par plan fidèles, MaxFALL souvent sous-estimée (moments lumineux brefs) ; horodatage `time_s` dans
chaque ligne de statistiques ([format](docs/statistiques-image.md)).

Nouveau en 0.4.0 : mesure seule (capacité `measure`, aucune image produite)
de la couche de base lue comme un signal HDR10 (`base`, toute piste HEVC, Dolby Vision ou non) ou
de l'image reconstruite (`reconstructed`), avec les mêmes chemins de rendu et de statistiques :
MaxCLL/MaxFALL réels et courbes de luminance du HDR Studio de Muxiveo.
Couches produites (capacité `layers`, `mvo_fel_set_layer`, aussi en rendu normal) :
`reconstructed` (BL + RPU + EL, défaut), `base` (BL lue comme HDR10) et `mapped` (BL passée par
les courbes du RPU sans résiduel, soit l'image d'une lecture P8.1) : le FEL Analyzer de Muxiveo
compare `reconstructed` et `mapped` pour mesurer l'apport réel du FEL.

Nouveau en 0.3.0 : statistiques de l'image produite (capacité `frame_statistics`,
[format](docs/statistiques-image.md)) mesurées sur GPU ou CPU dans la zone active Dolby Vision,
pour que Muxiveo recalcule le HDR10+ et les MaxCLL/MaxFALL d'une sortie dont le FEL est intégré
([étalonnage](docs/2026-10-17-hdr10plus-etalonnage.md)).

Correctifs 0.2.1 : BL et EL appariées par rang de présentation (flux dont l'EL n'a pas la
structure de GOP de la BL, auparavant refusés) ; access units sans RPU ni EL recomposées sans
résiduel avec la courbe du RPU précédent ; liste des composantes à reprendre du Lent agrandie à
la demande sur le GPU (auparavant limitée à 65 536 par image : échec puis repli BL), CPU
certifié en dernier recours, réparti sur les fils du plugin.

Dans Encodage → HDR → Dolby Vision, la case reste **décochée par défaut pour tous
les profils, P5/P7 compris**. Seule une activation explicite demande la
reconstruction, puis libdovi confirme la présence d'un FEL au lancement. Un MEL
ou une source sans EL donnent une opération sans effet annoncée au journal.

## Configuration requise

| | Minimum | Recommandé |
|---|---|---|
| Carte graphique | aucune : calcul sur le processeur (lent) | carte de 6 Go compatible Vulkan 1.3, pilote à jour |
| RAM de l'ordinateur | 16 Go | 32 Go avec d'autres traitements en 4K |

Linux 64 bits (glibc 2.28 ou plus récente), Windows 10/11 64 bits, macOS 14 ou plus récent sur puce Apple. Pour un film 4K,
l'extension occupe au plus 1,8 Go sur la carte et 0,9 Go de RAM (relevé sur RTX 4070 Ti SUPER), à ajouter à ceux de
l'encodeur et du [moteur vidéo MVO](../mvo-rife/README.md#configuration-requise) s'ils sont utilisés en même temps. Une carte
sans calcul en double précision convient en précision Rapide ; en Lent et Standard, Muxiveo passe alors sur le processeur.

## Plateformes et validation (15/10/2026)

| Plateforme | Rendu | Décodage BL/EL | Validation |
|---|---|---|---|
| Linux x86_64 | Vulkan (AMD, NVIDIA), CPU | Vulkan Video contrôlé, sinon CPU | 6 scènes FEL réelles × 2 GPU |
| Windows x86_64 | Vulkan (NVIDIA, Intel), CPU | Vulkan Video contrôlé, sinon CPU | 6 scènes × GTX 1070 + UHD 630 ([lot 9](docs/2026-10-15-lot9-plateformes.md)) |
| macOS arm64 | CPU ; GPU MoltenVK en choix manuel seulement | CPU | CI uniquement : sonde non bloquante |

Écart maximal sur toutes les attestations : 0,125 code PQ12 face au CPU et 0,107
face à l'oracle `kernel64`, pour une limite de 2. Cette borne GPU est mesurée sur
contenu réel : les shaders calculent en float32, comme libplacebo, et sur le
domaine synthétique une composante proche de zéro dans une couleur saturée très
lumineuse peut la dépasser. Le CPU produit la référence certifiée : l'arrondi exact de la
formule, voir [CPU certifié](docs/2026-10-16-cpu-certifie.md).

Débit du plugin seul, 300 images UHD, sortie 10 bits finale (Ryzen 7800X3D) :

| Moteur | 0.1.0 | 0.2.0 |
|---|---:|---:|
| RTX 4070 Ti SUPER | 12,3 i/s (callback Python, RGB) | 85–88 i/s |
| iGPU AMD Raphael | ~14 i/s | 22,8 i/s |
| CPU, 12 threads | 0,7 i/s | 7,9 i/s (certifié) |

Les durées de workflow complètes (x265, NVEncC, FFmpeg/NVENC NUT et direct) sont
consignées avec le plan de continuation.

## Précision du rendu GPU

Muxiveo propose trois modes (`mvo_fel_set_precision`, capacité `precision`). Le CPU produit
toujours la référence certifiée, quel que soit le mode.

| Mode | Calcul GPU | Écart au CPU | RTX 4070 Ti SUPER | iGPU Raphael |
|---|---|---|---:|---:|
| `exact` (Lent, recommandé) | classement certifié entre seuils PQ, Y'CbCr en entiers exacts ; variante choisie par auto-test : virgule fixe ([A2'](docs/2026-10-16-a2-virgule-fixe.md) : EOTF rapide à borne démontrée, puis multi-mots pour les pixels indécis, puis CPU certifié) ou double ([A1](docs/2026-10-16-gpu-exact-certifie.md), reprises par le CPU certifié) | identique au bit près (référence certifiée) | 117–143 i/s (virgule fixe, [EOTF à deux niveaux](docs/2026-10-16-eotf-deux-niveaux.md)) | 2,5 i/s (double) |
| `standard` | float32 reformulé, borne d'erreur par pixel, recalcul en double au-delà de 0,4 code | ≤ 1 code 16 bits | 171–207 i/s | 6,1 i/s |
| `fast` (défaut de l'ABI) | shader float32 Muxiveo : sommes, segments et zéro NLQ exacts, EOTF et OETF sans annulation ([détails](docs/2026-10-16-rapide-ameliore.md)) | 1 code 16 bits sur scènes réelles ; jusqu'à 112 codes 16 bits sur le stress synthétique le plus défavorable | 270 i/s | 15 i/s |

Débit du plugin seul, écrit sur `/dev/null` : environ 480 images UHD de Saving Private Ryan (MMR) et de Toy Story 5, sortie 10 bits finale, 2 images en vol ([mesures](docs/2026-10-16-mesures-bout-en-bout.md)) ; Raphael sur Ryan ; CPU (7800X3D) : 7,9 i/s.

Le rendu GPU garde par défaut 2 images en vol, chacune avec son propre contexte sur le même
périphérique ([recouvrement](docs/2026-10-16-recouvrement.md)). `mvo_fel_set_render_workers`
(capacité `render_workers`, de 1 à 4) règle ce nombre avant `run`. Une seule image suffit quand
un autre traitement GPU limite déjà le débit, par exemple l'interpolation RIFE
([mesures de bout en bout](docs/2026-10-16-mesures-bout-en-bout.md)).

Dans les modes `exact` et `standard` :

- le segment de mapping (pivots) et le zéro du résiduel NLQ sont décidés sur les sommes
  entières exactes ;
- le mapping, la NLQ et la matrice Y'CbCr→LMS' sont calculés en double ;
- un GPU calculant en double (`shaderFloat64`, clé `float64` de
  `mvo_fel_devices_features`) est requis ; sinon le rendu passe sur le CPU.

Le float-float (deux float32) a été écarté : ses termes correcteurs sont perdus selon
l'optimiseur du pilote, ce qui a été mesuré sur NVIDIA et sur AMD
([proposition](docs/2026-10-16-gpu-exact-proposition.md)).

Choix automatique du GPU :

| Mode | GPU retenu |
|---|---|
| `exact` | GPU dédié calculant en double (sur iGPU, plus lent que le CPU), sinon CPU |
| `standard` | GPU dédié, puis intégré, calculant en double, sinon CPU |
| `fast` | GPU dédié, sinon le premier GPU |

`fel_gpu_precision_test` vérifie chaque mode sur trois stress de 200 graines face au CPU.

## Architecture

- **Bibliothèque** `libmvo_fel.so`, `mvo_fel.dll` ou `libmvo_fel.dylib`. ABI C 1
  et extensions additives annoncées par `mvo_fel_capabilities()` : `seek`,
  `fd_output`, `output_formats` / `dithers`, `crop`, `timestamps`,
  `direct_formats`. L'adaptateur Python `ctypes` est dans Muxiveo
  (`core/fel/`).
- **Dépendances statiques et symboles privés** : FFmpeg minimal (démuxeurs,
  HEVC, `dovi_split`, NUT ; `hevc_vulkan` dans la version GPU), libdovi,
  libplacebo et glslang. Aucune modification du PATH ni du FFmpeg système. Les
  chargeurs Vulkan et pilotes sont ouverts à l'exécution.
- **Pipeline natif à trois étages bornés** :
  1. lecture, décodage BL/EL et appariement strict avec le RPU (ordre de
     présentation, identité des access units) ;
  2. rendu ;
  3. écriture.

  Les paquets viennent d'un pool réutilisé. Le seek natif positionne la source
  (aperçus) sans reconstruire ce qui précède.
- **Rendu GPU** (Vulkan) : une seule passe de composition lit les plans BL/EL.
  Le rééchantillonnage Spline16 se fait en entiers exacts : chroma BL et trois
  résiduels EL, avec zéro et signe du résiduel exacts. Viennent ensuite le shader
  couleur Muxiveo (modes `exact`/`standard`) ou les shaders libplacebo (mode `fast`),
  puis la conversion de sortie (en double en mode `exact`).
- **Rendu CPU certifié** : même arithmétique entière, passes séparables, PQ et matrice
  LMS→RGB en double vectorisées (AVX2+FMA choisi à l'exécution, NEON sur arm64) avec
  une borne d'erreur démontrée par composante, classement entre seuils PQ précalculés
  et reprise en double-double des rares cas indécidés (≈ 10⁻⁷) : le code est l'arrondi
  exact de la formule ([détails](docs/2026-10-16-cpu-certifie.md)). Conversion Y'CbCr en
  entiers exacts. Repli en double non certifié pour une géométrie non rationnelle.
- **Décodage Vulkan Video** : au départ du job, 48 images par couche sont
  décodées deux fois sur le GPU et comparées au décodage logiciel. Au moindre
  écart, sans l'extension ou faute de mémoire vidéo, le décodage reste sur CPU.
  Un échec en cours de job rend un statut propre, pour une relance sur CPU.
- **Sorties** : RGB PQ 16 bits, ou Y'CbCr BT.2020nc limité 4:2:0 (16, 10 ou
  8 bits) sous-échantillonné à la position chroma du BL, avec un tramage
  déterministe (bruit bleu par défaut) identique sur CPU et GPU. Recadrage pair
  et PTS relatifs possibles.
- **Transports** :
  - NUT écrit directement sur le pipe du consommateur (descripteur ou HANDLE),
    sans callback ;
  - NVEncC lit le plugin sans étage FFmpeg quand l'aval ne touche pas aux
    pixels ;
  - direct expérimental Linux/NVIDIA : P010 final → CUDA → `hevc_nvenc` par
    `ffmpeg-fel`, avec couches décodées sur le même GPU.
- **Hors périmètre** : ni Display Management, ni trim d'écran, ni détection de
  « faux FEL ». Installation, mise à jour et suppression depuis Extensions,
  release autonome `mvo-fel-vX.Y.Z` et flux `extensions-feed/mvo-fel.json`.
  Aucun téléchargement pendant l'encodage.

Décisions documentées :

- [lot 7](docs/2026-10-15-lot7-coeurs-tensoriels.md) : cœurs tensoriels non
  retenus, aucun gain de bout en bout mesurable ;
- [lot 9](docs/2026-10-15-lot9-plateformes.md) : direct VAAPI/QSV non livré.

## Construction et paquet local

Prérequis : Python ≥ 3.10, CMake ≥ 3.22, Ninja, make, compilateur C++17,
pkg-config, NASM et Rust ≥ 1.88. Windows utilise MSYS2 UCRT64 et Rust GNU.
Les sources des dépendances sont téléchargées pendant la construction, avec
révisions et SHA-256 épinglés dans [dependencies.json](dependencies.json).

Depuis ce dossier :

```sh
python3 scripts/build.py build
python3 scripts/package.py linux-x86_64 build build/dist
```

Remplacer la plateforme par `windows-x86_64` ou `macos-arm64` selon le système.
La construction exécute les tests mathématiques et une reconstruction via l'ABI.
Le packaging refait ce test sur la bibliothèque copiée dans le paquet, puis
produit le manifeste et les sommes SHA-256. La CI dédiée construit les trois
plateformes indépendamment de RIFE.
Les builds CPU Linux, Windows et macOS, ainsi que la référence numérique Mesa,
ont passé la CI pour la première publication du code.

Pour les seuls tests mathématiques, des en-têtes FFmpeg système suffisent :

```sh
cmake -S . -B build/math -G Ninja -DMVO_FEL_MATH_ONLY=ON
cmake --build build/math
ctest --test-dir build/math --output-on-failure
```

La référence numérique nécessite Vulkan (Mesa llvmpipe convient), shaderc,
lcms2, libunwind, Meson et Jinja2. Elle construit libplacebo épinglé :

```sh
python3 scripts/reference.py build
```

Les tests comparent mapping polynomial/MMR, NLQ, matrices et images complètes
avec Spline16 et positions chromatiques identiques. Les intermédiaires de la
référence sont en float32 ; les FBO 16 bits du renderer par défaut introduisent
une quantification supplémentaire. Les maxima locaux observés sont 0,046 et
0,411 code PQ 12 bits, sous la limite de 2. Cela ne remplace pas une validation
sur de vrais films FEL. Les tests de workflows résident dans Muxiveo, notamment
`tests/integration/test_encode_fel.py`.

Pour un média FEL local (jamais ajouté au dépôt), le projet de référence produit
aussi `build/oracle/fel_reference_file` :

```sh
build/oracle/fel_reference_file /chemin/extrait.mkv 0 3 8 gpu32
build/oracle/fel_reference_file /chemin/extrait.mkv 0 3 8 kernel64
```

Les arguments indiquent la piste globale, le nombre d'images comparées et leur
espacement. `gpu32` conserve les shaders de rééchantillonnage ; `kernel64`
évalue les noyaux officiels libplacebo en double et centre le résiduel avant les
shaders NLQ/mapping/couleurs. Cette seconde référence évite la perte du signe
près du zéro NLQ en float32. Les deux résultats restent distincts : le média
réel testé atteint 0,066 code PQ12 en `kernel64`, mais 2,279 en `gpu32` avec
quelques pixels hors du seuil de 2. Cette divergence historique de l'oracle brut
reste documentée. Le nouveau backend de production centre l'EL avant
interpolation et calcule Spline16 avec compensation de précision. Sur trois
scènes, il reste sous deux codes PQ12 face au CPU **et** à l'oracle indépendant
`kernel64`, sur les deux GPU testés.

Le prototype GPU demande aussi Meson et les en-têtes Vulkan :

```sh
python3 scripts/build.py build --gpu
build/plugin/fel_reference_file extrait.mkv 0 3 8 validate
python3 scripts/validate_gpu.py build/plugin/libmvo_fel.so \
  build/plugin/fel_reference_file build/gpu-validation.json \
  extrait-1.mkv extrait-2.mkv extrait-3.mkv
python3 scripts/package.py linux-x86_64 build build/dist \
  --validation build/gpu-validation.json
```

`validate_gpu.py` teste tous les GPU énumérés sur trois scènes distinctes, dans
chaque précision : `fast` sur tout GPU, `standard` et `exact` sur les GPU
calculant en double. Il utilise le FFmpeg de validation pour lire en pipe le NUT
produit par la bibliothèque exacte : les images 0, 8 et 16 doivent avoir les
mêmes empreintes GBRP16LE que le renderer, comparé aux références CPU et
`kernel64`. Aucun intermédiaire vidéo n'est écrit.

Critères par précision :

- `fast` : ≤ 2 codes PQ12 face au CPU et à `kernel64` ;
- `standard` : en plus, ≤ 1 code 16 bits face au chemin CPU rapide (sommes entières exactes) ;
- `exact` : 0 code ; images RGB et Y'CbCr du producteur identiques octet pour octet à celles du CPU
  certifié ; aucune composante indécise, ni sur le CPU de référence ni sur le GPU ; variante retenue
  (virgule fixe ou double) consignée ; mêmes pixels avec une seule image en vol.

Les sorties finales Y'CbCr 4:2:0 10 bits du même NUT sont ensuite comparées à une
conversion de référence en double (numpy), recalculée depuis ce RGB attesté :

- position chroma `topleft` recadrée sans tramage : arrondi exact, ≤ 0,5 code ;
- position `left` avec le tramage livré : < 1 code.

L'attestation de schéma 5 contient, par précision, ces empreintes et ces écarts ; en mode
`exact`, les compteurs de reprises et d'indécises du CPU et du GPU. Elle contient aussi les
SHA-256 du moteur, des dépendances et des sources du rendu GPU et de la référence certifiée
(`gpu_backend.c`, `certified.cpp`, `fixed_point.cpp`, `reconstruction.cpp`, shaders, table des
seuils PQ). Les schémas 1 à 4 ne sont plus acceptés.
Le packaging refuse un paquet GPU sans attestation valide. Il est autorisé sur
Linux et Windows ; macOS reste CPU, faute de contenu réel en CI. Le paquet est
autonome hors pilote graphique : `package.py` vérifie les dépendances ELF, ou les
imports de DLL Windows. La voie CPU reste utilisable sans chargeur Vulkan. La CI
prépare les candidats GPU Linux et Windows avec l'entrée `prepare_gpu`, et sonde
MoltenVK sur macOS. Leur publication exige ensuite l'attestation sur les GPU
physiques et les scènes réelles.

Le transport direct se construit et s'atteste séparément, sur Linux NVIDIA :

```sh
python3 scripts/build_direct.py build
python3 scripts/validate_gpu.py build/plugin/libmvo_fel.so \
  build/plugin/fel_reference_file build/gpu-validation.json \
  extrait-1.mkv extrait-2.mkv extrait-3.mkv --direct-ffmpeg build/ffmpeg-direct/ffmpeg
python3 scripts/package.py linux-x86_64 build build/dist \
  --validation build/gpu-validation.json --direct-ffmpeg build/ffmpeg-direct/ffmpeg \
  --max-glibc 2.28
```

L'attestation vérifie aussi les images Vulkan produites par ce binaire exact,
après lecture de 17 images, et refuse une différence d'empreinte avec le renderer
de référence aux images 0/8/16, dans chaque précision (option `precision` du
filtre). Les images P010 finales du filtre (position chroma, recadrage, tramage)
doivent être identiques, octet pour octet, aux sorties Y'CbCr attestées du
producteur. Le paquet contient le binaire `ffmpeg-fel`, ses
sources et configurations, les en-têtes NVIDIA MIT épinglés et leurs notices.
Muxiveo ne l'utilise que si le manifeste du plugin l'annonce et que le workflow
est compatible. Sinon, la reconstruction FEL continue par NUT.

Un paquet local peut être installé sans release depuis la racine Muxiveo :

```sh
python3 -m scripts.install_fel_prototype /chemin/mvo-fel-0.1.0-linux-x86_64-prototype.tar.gz
```

Cette commande utilise le gestionnaire Extensions et ses vérifications de
manifeste, sommes et ABI. `--root /chemin/test` isole l'installation du dossier
utilisateur. Après installation normale, rouvrir Muxiveo pour retrouver
l'extension et la liste dynamique des GPU. La case FEL reste décochée.

Les workflows réels s'exécutent dans le dépôt Muxiveo :

```sh
MUXIVEO_TEST_FEL_SOURCE=/chemin/film.mkv \
MUXIVEO_TEST_FEL_LIBRARY=/chemin/libmvo_fel.so \
QT_QPA_PLATFORM=offscreen pytest tests/integration/test_encode_fel_real.py
```

La fixture prélève environ une seconde à 480 s (`MUXIVEO_TEST_FEL_START` pour
changer ce point), au CRA, sans les RASL antérieures. Le fichier fourni reste
intact. Aucun média commercial n'est téléchargé ni redistribué.

Pour comparer le workflow Dolby Vision existant et le même workflow avec FEL,
depuis le dépôt Muxiveo :

```sh
QT_QPA_PLATFORM=offscreen python3 -m scripts.benchmark_fel_workflow /chemin/film.mkv \
  --library /chemin/libmvo_fel.so --work-dir /chemin/benchmarks \
  --duration 3 --runs 3 --threads 12
```

Le script compare x265 medium CRF 18 et NVEncC preset default CQP 18:20:22,
avec RPU conservé et sortie 10 bits. Il alterne l'ordre BL/FEL, mesure le
workflow complet (préparation, encodage, injection et assemblage), vérifie les
sorties hors chronométrage et conserve les temps bruts et médianes dans
`results.json`. `--codecs libx265` permet de mesurer sans NVIDIA. La découpe de
l'extrait est hors chronométrage ; des extraits courts ne prédisent pas le coût
d'un film complet.
Le [benchmark local appairé](docs/2026-10-10-fel-workflow-benchmark.md) contient
les mesures sur le média réel fourni.
Les [deux optimisations de transport](docs/2026-10-10-fel-transport-optimizations.md)
décrivent la nouvelle voie directe et le pipe allégé. Pour comparer FFmpeg/NVENC,
utiliser `--codecs hevc_nvenc`, puis ajouter
`--direct-ffmpeg /chemin/ffmpeg-fel` pour la série directe.
L'[investigation GPU](docs/2026-10-10-performance-gpu.md) détaille la correction
PQ, la distribution locale et les performances. La
[matrice de placements](docs/2026-10-10-gpu-pipeline-matrix.md) compare x265 et
NVEncC, avec/sans RIFE, et explicite les configurations encore à mesurer.

Pour reproduire cette matrice depuis Muxiveo :

```sh
QT_QPA_PLATFORM=offscreen python3 -m scripts.benchmark_fel_matrix /chemin/film.mkv \
  --library /chemin/libmvo_fel.so --work-dir /chemin/benchmarks \
  --duration 3 --runs 3 --fel-devices off cpu all --rife-gpus off auto
```

Les placements sont explicites pour comparer les mêmes étapes. Les charges
GPU calcul/encodage/décodage et la mémoire NVIDIA sont échantillonnées si
`nvidia-smi` existe ; sysfs est facultatif sur Linux AMD/Intel. L'absence de
télémétrie reste une valeur inconnue. `--codecs libx265` fonctionne sans NVIDIA ;
`--rife-gpus off` permet une machine sans RIFE. `--resume results.json --runs 3`
complète les passages manquants avec les mêmes paramètres.

## Sources et remplacement des composants

Chaque paquet contient `sources.tar.gz` : code du moteur, scripts de build,
sources FFmpeg/libdovi, archives vérifiées et dépendances Rust vendoriées.
Pour reconstruire ou remplacer un composant LGPL :

```sh
mkdir rebuild
tar -xf sources.tar.gz -C rebuild
cd rebuild/mvo-fel
mkdir -p build
mv ../dependencies build/sources
python3 scripts/build.py build
```

Les dépendances déjà présentes sont réutilisées et Cargo fonctionne hors ligne
avec les sources vendoriées. Modifier les sources extraites du composant voulu
avant la construction, puis remplacer la bibliothèque du plugin par celle de
`build/plugin/` (ABI inchangée). Aucun objet propriétaire de Muxiveo n'est
nécessaire au reliage. Pour changer la révision téléchargée, mettre aussi à jour
le verrou de dépendances. Le manifeste du paquet de remplacement doit être
régénéré par `scripts/package.py` avant installation.

## Licences

Code C++ adapté de libplacebo : **LGPL-2.1-or-later**, voir [NOTICES.md](NOTICES.md)
et [LICENSES](LICENSES/). FFmpeg est construit sans composants GPL/nonfree ;
libdovi est sous MIT. Aucun code GPL de FelBaker/DoViBaker n'est intégré.
La licence MIT du code Python de Muxiveo reste inchangée.
