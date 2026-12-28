# mvo-rife-trt — Accélération NVIDIA (TensorRT) pour Muxiveo

Plugin facultatif de [Muxiveo](https://github.com/Hydro74000/muxiveo) : le moteur vidéo MVO (outil natif
`muxiveo-rife`) exécute ses réseaux — interpolation RIFE et débruitage MVO-R2 — avec **NVIDIA TensorRT for RTX**
sur les Tensor Cores des cartes NVIDIA, au lieu du calcul Vulkan générique. Les images sont les mêmes à l'œil ;
le traitement est plus rapide.

Muxiveo propose ce plugin uniquement sur les machines compatibles et l'installe, le met à jour et le supprime
lui-même (page Extensions). Sans lui, ou au moindre problème, le traitement continue en Vulkan.

## Nouveautés 1.4.0

- Modèle `rife-v4.15-mvo2`, dans `models-flow/` : le réseau rend le flux et le masque, muxiveo-rife (1.16.0 ou plus
  récent) calcule les déformations finales bicubiques et le mélange avec la même couche qu'en Vulkan.
- Modèle `rife-v4.15-mvo2-extreme` (`models-flow/`) : cascade des mouvements extrêmes du même modèle, sur les images
  réduites de moitié.
- Session refusée si le nombre de canaux produits diffère de celui du tampon annoncé par muxiveo-rife.
- Un moteur plus ancien ne lit que `models/` : mêmes modèles, mvo2 lui est inconnu.
- Graphes de tous les modèles allégés, à calcul égal : images réduites avant d'être assemblées, déformations limitées
  aux pixels lus ensuite, canaux inutiles jamais produits. Images identiques à l'œil.
- Export refusé pour un graphe qui réduit de 4 ou plus par une opération « Resize » : TensorRT for RTX 1.6.1 peut le
  calculer faux sans le signaler.

## Nouveautés 1.3.0

- Débruitage MVO-R2 de Muxiveo par TensorRT (graphes `r2_flow` et `r2_body` livrés avec muxiveo-rife), avec
  muxiveo-rife 1.13.0 ou plus récent : interface 2 du plugin (sessions de graphe génériques). Images identiques à
  l'œil au calcul Vulkan ; au moindre problème, le débruitage continue en Vulkan.
- Interpolation inchangée : le plugin répond toujours à l'interface 1 (muxiveo-rife 1.4.0 ou plus récent).

## Nouveautés 1.2.0

- Modèles RIFE v4.15 (Qualité, Ultra, Light) : l'encodeur des caractéristiques est aussi exporté à part
  (`<modèle>-head.onnx`, `<modèle>[-uhd]-body.onnx`). Avec muxiveo-rife 1.9.0 ou plus récent, il n'est calculé
  qu'une fois par image ; ses résultats servent à toutes les sorties d'une paire, au passage grands mouvements et
  à la passe inverse d'Ultra. Images identiques à l'œil (arrondis d'au plus un code 10 bits).
- Interface inchangée : avec un muxiveo-rife plus ancien, le modèle complet est utilisé comme avant.

## Compatibilité

- GPU NVIDIA **Turing (RTX 20xx, GTX 16xx) ou plus récent** ; pilote NVIDIA **575 ou plus récent**.
- Linux x86-64 (glibc 2.28 ou plus récente) et Windows 10/11 x64.
- muxiveo-rife 1.4.0 ou plus récent (interface 1) ; débruitage MVO-R2 : muxiveo-rife 1.13.0 ou plus récent
  (interface 2).
- Préréglages couverts : Rapide, Équilibré, Qualité, Ultra et Light (modèles RIFE v4.6, v4.15 et v4.15-lite, avec
  ou sans le mode Fast).

| Film | Mémoire de la carte, minimum | Recommandée |
|---|---|---|
| 1080p | 6 Go | 8 Go |
| 4K, un seul traitement | 8 Go | 12 Go |
| 4K, amélioration, visages et interpolation | 12 Go | 16 Go |

Encodage sur la même carte compris. RAM de l'ordinateur : 16 Go en 1080p, 32 Go en 4K. En 4K avec tous les traitements, une
carte de 8 Go manque de mémoire : Muxiveo garde alors de lui-même le calcul Vulkan, qui en occupe moins, et le signale (moteur
1.17.0 ou plus récent ; sinon, désactiver l'accélération dans la page Extensions).

Au premier usage d'un modèle, le moteur TensorRT est préparé pour votre carte puis mis en cache (quelques
secondes) ; les utilisations suivantes démarrent immédiatement.

## Contenu d'une release

`mvo-rife-trt-<version>-<plate-forme>.tar.gz` (Linux) ou `.zip` (Windows) :

| Fichier | Rôle |
|---|---|
| `libmvo_rife_trt.so` / `mvo_rife_trt.dll` | plugin (code de ce dépôt, MIT) |
| `libtensorrt_rtx.so.1`, `libtensorrt_onnxparser_rtx.so.1` / `tensorrt_rtx_1_6.dll`, `tensorrt_onnxparser_rtx_1_6.dll` | NVIDIA TensorRT for RTX (licence NVIDIA) |
| `models/*.onnx` | modèles RIFE exportés des poids officiels (Practical-RIFE, MIT) ; v4.15 : aussi encodeur et corps séparés |
| `models-flow/*.onnx` | modèles à fin séparée (flux et masque), pour muxiveo-rife 1.16.0 ou plus récent |
| `LICENSES/` | licences et mentions des composants |
| `manifest.json` | version, interface, empreintes SHA-256 de chaque fichier |

## Construire

Prérequis : CMake ≥ 3.20, compilateur C++17, Python 3. Le SDK TensorRT for RTX est téléchargé à la version
épinglée (`sdk.json`, SHA-256 vérifié) ; aucun CUDA Toolkit n'est nécessaire.

```
SDK=$(python3 scripts/fetch_sdk.py linux-x86_64 build/sdk)
cmake -S . -B build/plugin -G Ninja -DTRTRTX_ROOT="$SDK" && cmake --build build/plugin
python3 models/export_onnx.py build/weights build/models          # torch + onnx requis
python3 scripts/package.py linux-x86_64 build/plugin/libmvo_rife_trt.so "$SDK" build/models build/dist
python3 scripts/selftest.py build/dist/mvo-rife-trt-*-linux-x86_64 build/models/rife-v4.6.onnx build/cache   # GPU NVIDIA
```

L'interface avec muxiveo-rife est l'en-tête du moteur lui-même (`../mvo-rife/src/trt_plugin_abi.h`, même dépôt) :
aucune copie à synchroniser.

## Publier

Incrémenter `project(mvo-rife-trt VERSION …)` dans `CMakeLists.txt`, puis pousser le tag
`mvo-rife-trt-vX.Y.Z` : la CI construit les deux plates-formes et publie la release. Muxiveo épingle ensuite cette
version (`core/version.py`).

## Licences

- Code de ce dépôt : MIT.
- NVIDIA TensorRT for RTX : licence NVIDIA (`LICENSES/NVIDIA-TensorRT-RTX-License.txt`), redistribué intégré à
  Muxiveo, pour un usage sur GPU NVIDIA ; mentions des composants tiers de TensorRT dans
  `LICENSES/NVIDIA-TensorRT-RTX-Acknowledgements.txt`.
- Architectures des modèles reprises de [vs-rife](https://github.com/HolyWu/vs-rife) (MIT), poids
  [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) (MIT).
