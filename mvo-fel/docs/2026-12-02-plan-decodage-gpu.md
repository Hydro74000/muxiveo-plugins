# Plan : décodage GPU dynamique dans mvo-fel

2 décembre 2026, révision 6 (après les relectures Codex n° 1 à 5). Point de départ : la mesure complète d'un film HDR10 interpolé (Frozen, 3840 × 2160 à 59,94 i/s, 367 605 images) dans le HDR Studio a duré environ 30 minutes, à 204 i/s. Le GPU ne faisait que le calcul de la mesure.

## Constat

### Répartition observée pendant la mesure (RTX 4070 Ti SUPER, pilote 620.70, Linux)

| Étape | Où | Charge |
|---|---|---|
| Décodage HEVC 4K 10 bits | CPU, FFmpeg privé (6 fils `av:hevc`) | 45–55 % par fil |
| Préparation et téléversement (2 images en vol) | CPU, 2 fils du plugin | ≈ 80 % par fil |
| Calcul de la mesure | GPU | SM ≈ 38 % |
| Moteur de décodage NVIDIA | — | 0 % |

### Cause : défaut de la vérification, pas du pilote

Le plugin sait déjà décoder en Vulkan Video, sous contrôle : `verify_hw_decode` (`src/producer.cpp`) compare au décodage logiciel deux décodages GPU de 48 images par couche. Au moindre écart, le décodage reste sur CPU.

Compte rendu de la mesure de ce fichier :

> `décodage CPU (Vulkan Video différent du logiciel)`

Or `same_frame` **exige un RPU Dolby Vision** sur les deux images de la couche de base (`producer.cpp:715`) :

```cpp
if (!a || !b || a->size != b->size || std::memcmp(a->data, b->data, a->size) || ...) return false;
```

Pour un flux HDR10 ou HDR10+ sans Dolby Vision, `a` et `b` sont nuls : la comparaison échoue toujours, et le décodage GPU est écarté à tort. Contre-épreuve sur la même machine et le même pilote, avec une source DV P8 : `décodage Vulkan Video vérifié (2 × 48 images)`.

| Usage | Flux | Décodage aujourd'hui |
|---|---|---|
| Intégration FEL à l'encodage, FEL Analyzer, captures | DV (RPU présent) | Vulkan Video si la sonde passe |
| Mesure de l'image d'une source DV, HDR10+ généré depuis le DV | DV | Vulkan Video si la sonde passe |
| **Mesure de l'image HDR10 / HDR10+ (HDR Studio, `inspect --hdr measure`)** | sans RPU | **toujours CPU** (défaut) |

### Autres limites relevées

1. **La sonde ne couvre pas le job.**
   - Elle compare 48 images par couche, mais peut accepter un extrait plus court sans vérifier que les trois sorties ont la même longueur.
   - La production ouvre ensuite d'autres instances de décodeur, et aucune divergence ultérieure n'est détectée. Le lot 9 montre une sonde réussie sur Pascal, suivie d'images divergentes en production.
   - La sonde décode toutes les images, même pour une mesure par images clés (`AVDISCARD_NONKEY` n'est posé que sur le décodeur de production).
   - Une session de capture n'est sondée qu'à l'ouverture, puis repositionnée à chaque demande sans nouvelle sonde.
2. **Comptes rendus muets ou ambigus.**
   - Si FFmpeg ne crée pas son périphérique Vulkan, ou si `fel_gpu_import` échoue, le décodage passe sur CPU sans aucun motif. Seul cas différent : sur un UUID imposé, si le rendu autonome échoue aussi, une erreur est levée.
   - Les retours anticipés de la sonde laissent `decode_note` vide.
   - « Différent du logiciel » couvre aussi bien un écart de pixels qu'un RPU ou un PTS différent.
3. **Un seul accélérateur.** Le FFmpeg privé n'embarque que `hevc_vulkan`, et seulement dans les paquets GPU (`scripts/build.py:95`) : ni NVDEC, ni VAAPI, ni D3D11VA / D3D12VA, ni VideoToolbox.
4. **Vulkan Video pas partout fiable.** Non déterministe sur Pascal : la GTX 1070 est refusée 5 fois sur 5 ([lot 9](2026-10-15-lot9-plateformes.md)). Absent sur l'UHD 630 (Gen9) et sur macOS (MoltenVK). L'iGPU Raphael (RADV, Mesa 26.2.6) déclare désormais `VK_KHR_video_decode_h265`. Profil, surfaces et décodage effectif restent à vérifier.
5. **Cache des verdicts.** Succès et échecs sont gardés par UUID, chemin, piste et mode mono ou bicouche. Jamais en « auto ».
6. **Budgets figés.**
   - Fils : la moitié du budget va au décodage de la BL en `base` et `mapped`, alors que le décodeur matériel force ensuite son propre `thread_count` à 1.
   - Mémoire vidéo : aucune estimation avant l'ouverture. Rectification (2026-12-31) : les 16 surfaces demandées par `extra_hw_frames` n'étaient jamais réservées, le pool Vulkan de FFmpeg les alloue à la demande (`initial_pool_size` nul).

## Objectifs

1. **Décoder sur GPU partout où c'est fiable**, en le décidant à l'exécution d'après le matériel, le pilote et le flux, jamais d'après une liste figée de modèles.
2. **Garantie annoncée, jamais implicite.** Chaque usage a un niveau de garantie défini (section suivante). Le décodage logiciel reste la référence et le repli.
3. **Aucun job en échec à cause du décodage GPU.** En cas de refus, d'erreur ou de divergence, le job est relancé sur CPU, au niveau du job.
4. **Décision lisible.** Moteur de décodage effectivement utilisé, raison du choix, refus initial ou reprise en cours de job : dans le compte rendu, dans le journal Muxiveo et dans les attestations.
5. **Aucune dépendance dure ajoutée** : bibliothèques des pilotes chargées à l'exécution, et le plugin se charge sans elles.
6. **Rétrocompatibilité.** ABI 1 additive (symboles facultatifs, clés historiques conservées), testée avec le Muxiveo de `main`. Le flux FEL n'est pas épinglé.

## Niveaux de garantie

Le décodage HEVC est exact par norme : un écart avec le logiciel signale un défaut de pilote ou de décodeur. On ne peut le prouver absent qu'en décodant aussi sur CPU, donc sans gain. Ce plan retient deux niveaux, plus une variante pour les captures :

| Niveau | Contrôle | Coût CPU |
|---|---|---|
| **G0 — référence** | Décodage CPU | Total |
| **G1 — sonde** | 2 × 48 images **admissibles** comparées par couche à l'ouverture de chaque contexte, y compris chaque session de capture, chaque repositionnement et chaque départ décalé ; longueurs égales exigées. Comportement actuel, corrigé | ≈ 1 s par contexte |
| **G1+ — captures** | G1, plus chaque demande comparée avant livraison à une **session de capture de référence en décodage CPU**. Ouverte sur la même source, cette session reçoit la même demande (instant ou rang) et suit donc le même code de repositionnement (`LayerStart`, reculs pour l'EL, paires BL / EL), avec le même état Dolby effectif. Une comparaison manquante ou divergente rejette la demande entière : le résultat CPU est livré, et la session passe en G0 jusqu'à sa fermeture | Un GOP décodé sur CPU par demande |

Les images après la sonde ne sont pas contrôlées. C'est le risque résiduel d'aujourd'hui, désormais annoncé : le niveau effectif accompagne chaque résultat (compte rendu, caches des mesures et du FEL Analyzer). Les résultats produits avant ce plan ont un niveau **inconnu**, car l'ancienne sonde pouvait réutiliser un verdict et accepter des longueurs différentes.

Proposition par usage (**à valider**, décision 2) :

| Usage | Niveau proposé |
|---|---|
| Mesure de l'image, HDR10+ recalculé ou généré (statistiques) | G1 |
| Captures du FEL Analyzer, moments, aperçus | G1+ |
| Intégration FEL à l'encodage, précision Rapide / Standard | G1 (comme aujourd'hui) |
| Intégration FEL à l'encodage, précision **Lent (exacte certifiée)** | **G0 ou G1, à trancher.** En G1, la certification porte sur le calcul à partir des images reçues, pas sur le décodage. Aujourd'hui G1 |
| Attestations, oracle | G0 imposé, puis G1 comparé à G0 image par image |

**Hors périmètre, idée ultérieure (« G2 »)** : contrôle par échantillons pendant le job, avec un décodeur logiciel parallèle. Il faudrait d'abord spécifier :
- le point de rejeu qui rétablit l'état Dolby des deux couches (IRAP différentes, RASL, reculs pour l'EL) ;
- l'identité de l'image comparée (rang de présentation, PTS) ;
- la file de contrôle bornée, et l'attente des comparaisons avant le succès du job ;
- le résultat si un échantillon manque ou si le contrôleur prend du retard.

Rien n'est construit à cet effet ici.

## Sélection dynamique

Pour chaque contexte, le plugin classe les décodeurs candidats, puis retient le premier qui passe trois étapes.

1. **Compilé** dans ce paquet : capacité `decoders`.
2. **Capable pour chaque couche** (paramètres codés de la BL, et de l'EL s'il y en a une) : profil, profondeur, chroma, dimensions codées, nombre de références, formats de sortie utilisables par les files activées et par le rendu.
   - Vulkan : `vkGetPhysicalDeviceVideoCapabilitiesKHR` et `vkGetPhysicalDeviceVideoFormatPropertiesKHR`.
   - Autres décodeurs : `avcodec_get_hw_config` ne décrit que les configurations du codec FFmpeg. Il faut un essai d'ouverture et de décodage représentatif sur le périphérique visé.
3. **Sondé** (G1), puis contrôlé selon le niveau de l'usage.

Ordre « auto » :

| Rendu sur | 1ᵉʳ choix | 2ᵉ choix | Repli |
|---|---|---|---|
| GPU Vulkan X (Linux, Windows) | Vulkan Video sur X | Décodeur natif de X avec rapatriement (D3) : NVDEC si NVIDIA ; VAAPI (Linux) ou D3D11VA puis D3D12VA (Windows) sinon | CPU |
| CPU (Lent sans `float64`, ou rendu CPU demandé) avec décodeur `auto` explicite | Décodeur natif avec rapatriement (D3), sur un GPU choisi par énumération native indépendante de Vulkan : moins chargé si la télémétrie existe, sinon dédié avant intégré | — | CPU |
| macOS | CPU (comportement du lot 9 conservé) ; VideoToolbox en choix manuel tant qu'il n'est pas validé sur un Mac physique | — | CPU |

**Priorités**, appliquées aux quatre chemins (D5) :

1. **Décodage CPU impératif**, s'il est demandé par l'une des voies suivantes : niveau G0, `mvo_fel_set_decoder(ctx, "cpu")`, `MVO_FEL_DECODE=cpu`. Rien ne le lève, ni la variable de diagnostic, ni le choix « auto ». C'est le mode de toute relance et de l'oracle.
2. Sinon, la variable de diagnostic `MVO_FEL_DECODE=<décodeur GPU>` (essais seulement).
3. Sinon, le décodeur choisi par l'appelant (`"auto"` ou nom).
4. Sinon (ancien Muxiveo, sans `mvo_fel_set_decoder`), le comportement actuel : Vulkan Video seulement avec un rendu Vulkan, décodage CPU avec `device=cpu`.

`device` ne désigne que le rendu. **Avec un ancien plugin**, qui ignore ces fonctions, Muxiveo obtient le G0 en passant `device=cpu` : rendu CPU, donc décodage CPU, plus lent mais sûr. Le journal le signale.

**Politique résolue avant tout le reste.** Le niveau effectif de la demande est fixé avant toute lecture de cache et avant le choix du transport. Le CPU imposé, par le réglage, par `MVO_FEL_DECODE=cpu` ou par une relance, vaut G0. **Le transport direct n'est jamais choisi en G0** : l'ancien filtre exige Vulkan et y injecte le décodeur. Le lanceur bascule alors en NUT, comme il le fait déjà quand le rendu retenu est `cpu`. Pour un nouveau filtre, la capacité G0 est vérifiée à la fois sur le binaire FFmpeg exécuté et sur les symboles de la bibliothèque qu'il charge.

Le décodeur natif est apparié au périphérique de rendu par identifiant, jamais par numéro d'ordre :

| API du décodeur | Identifiant | Correspondance Vulkan |
|---|---|---|
| CUDA | UUID (`cuDeviceGetUuid`) | `VkPhysicalDeviceIDProperties.deviceUUID` |
| D3D11 / D3D12 | LUID DXGI et nœud de l'adaptateur | `deviceLUID` si `deviceLUIDValid`, et `deviceNodeMask` |
| VAAPI | nœud de rendu ouvert par majeur / mineur | `VK_EXT_physical_device_drm` (`hasRender`) ; périphérique ouvert revérifié |

Sans correspondance certaine, le décodeur natif n'est pas utilisé pour ce périphérique.

## Lots

| Lot | Contenu | Critère |
|---|---|---|
| **D1** | Comparateur et sonde corrects, comptes rendus explicites | Mire HDR10 sans RPU et cas DV à métadonnées héritées : Vulkan Video retenu sur une configuration compatible, sorties identiques au décodage CPU |
| **D2** | Capacités par couche, cache, statut d'échec négocié, relance au niveau du job (FEL conservé), budgets de fils et de mémoire | Aucun job en échec à cause du décodage ; injections de pannes réussies |
| **D3** | Décodeurs natifs avec rapatriement (NVDEC, VAAPI, D3D11VA / D3D12VA ; VideoToolbox en manuel) | Pascal et UHD 630 décodés sur GPU après sonde ; aucune dépendance dure |
| **D4** | *Conditionnel* : décodeurs natifs sans copie | Seulement si D3 montre que le rapatriement limite le débit |
| **D5** | Muxiveo et transport direct | Politique appliquée sur les quatre chemins ; compatibilité croisée des versions |

### D1 — Comparateur et sonde

- **Comparer ce que le rendu utilise réellement**, par mode :
  - **`base`** : l'absence de Dolby Vision est permise (mapping identité). RPU brut comparé symétriquement : présent des deux côtés et identique, ou absent des deux côtés. Si DV, métadonnées effectives comparées.
  - **`mapped`** : `AV_FRAME_DATA_DOVI_METADATA` exigé et comparé champ par champ, sur ce que le mapping utilise : courbes, matrices, NLQ, changement de plan, zone L5. Une image sans RPU propre porte des métadonnées héritées, comparées elles aussi.
  - **`reconstructed`**, captures de paires : en plus, l'état FEL (EL appariée, résiduel).
  - Toujours : position chroma, durée, PTS, dimensions.
- **Pixels**. Avant toute lecture, contrôle des formats, des pas de ligne (*strides*) et des dimensions. Puis égalité des codes 10 bits, et **6 bits de poids faible du P010 nuls** contrôlés explicitement.
- **Sonde**.
  - Les trois sorties doivent avoir la même longueur à la fin du flux ; un extrait plus court que 48 images est accepté seulement s'il est comparé jusqu'au bout.
  - Comptage sur les **images admissibles**, celles que le job livrera, après l'écart des images de tête (RASL / RADL d'un GOP ouvert, images avant la cible), après le repositionnement de l'EL (`LayerStart`, reculs) et au rang demandé en HEVC brut. Le préroulage n'est pas compté, pour que les 48 comparaisons ne tombent pas toutes avant la cible.
  - Même configuration que le décodeur de production : images clés seules en mesure rapide. La nouvelle sonde à chaque repositionnement d'une session de capture est portée par G1+ (D2) : une sonde de 2 × 48 images à chaque demande coûterait trop cher au FEL Analyzer (des centaines de captures).
  - `mapped` : le changement de plan effectif (qui dépend de la présence du RPU propre, en plus du champ hérité) fait partie de la comparaison.
- **`decode_note` toujours renseigné**, avec des raisons distinctes :
  - rendu demandé impossible ;
  - périphérique FFmpeg non créé ou import refusé ;
  - extension, profil ou dimensions refusés ;
  - échec d'ouverture ou de rapatriement ;
  - écart de pixels (rang de l'image, plan, premier écart) ;
  - RPU ou métadonnées différents ;
  - PTS, durée ou longueur différents.
- **Comparateur extrait en fonction pure**, testé sans GPU sur des images logicielles fabriquées :
  - égalité, écart d'un code ;
  - bits faibles non nuls, pas de ligne différents ;
  - RPU absent d'un seul côté, métadonnées héritées différentes ;
  - chroma, durée, PTS.
- **Tests natifs.**
  - Mire HDR10 synthétique sans RPU.
  - Mire DV dont des images n'ont pas de RPU propre (métadonnées héritées).
  - CI (lavapipe, sans Vulkan Video) : logique et messages.
- **Attestation qui exige Vulkan Video** : le décodeur effectivement utilisé figure dans le rapport. Sur une configuration compatible (RTX ; Raphael si la sonde passe), un repli CPU fait échouer l'attestation.
- **Banc proposé**, pas lancé d'office : mesure complète de Frozen MVO (CPU : 204 i/s, environ 30 min), puis Vulkan Video. Mêmes rendu et précision. Comparés : JSONL à l'octet près, débit, charge CPU et GPU, pic de mémoire vidéo.

### D2 — Capacités, statut d'échec, relance, budgets

- **Capacités par couche** (étape 2) avant la sonde. Un refus déterministe, de profil ou de dimensions, évite la sonde et donne sa raison.
- **Pas de cache des capacités** (révisé le 2026-12-31) : l'interrogation du pilote (`vkGetPhysicalDeviceVideoCapabilitiesKHR`, formats compris) est immédiate et déterministe. Elle est faite à chaque ouverture avec les paramètres exacts de la couche ; un cache n'épargnerait rien et pourrait se périmer.
- **Statut d'échec négocié (ABI 1 additive).** Les statuts publics vont de 0 à 4, et le transport direct lit déjà 5 comme une fin de flux.
  - **Nouveau statut** `MVO_FEL_DECODE_FAILED = 6`. Il est émis **seulement** si l'appelant l'a activé pour le contexte (`mvo_fel_set_decode_failure_status(ctx, 1)`, symbole facultatif). Sinon, l'erreur reste `MVO_FEL_ERROR`, comme aujourd'hui pour les anciens appelants.
  - **Cas couverts** : erreur de décodage GPU après la sonde ; divergence d'une comparaison G1+ (capture) ; perte du périphérique de décodage. Également la perte du périphérique Vulkan **partagé** avec le rendu (`VK_ERROR_DEVICE_LOST`) détectée au rendu ou au transfert Vulkan → CUDA : le rendu et le filtre CUDA la classent aujourd'hui en échec générique ou en `MVO_FEL_RECOVERABLE`, et la classeront en « périphérique perdu ».
  - **Python** : exception `FelDecodeFailed(FelError)` levée par `measure`, `run` / `run_fd` (producteur NUT, au lieu de « statut inconnu ») et `capture_pair`.
  - **Ouverture d'une capture** (`capture_frame_size` ne renvoie qu'une taille ou 0) : `mvo_fel_last_status(ctx)`, symbole facultatif, donne la cause d'un 0.
  - **Transport direct** :
    - **Filtre inchangé** (révisé le 2026-12-31) : tout échec du transport direct étant rejoué de la même façon quelle que soit sa cause (ci-dessous), un marqueur dédié et sa négociation n'apporteraient rien. `MVO_FEL_RECOVERABLE` suffit, anciens et nouveaux binaires compris.
    - Le lanceur (`core/runner.py`) le **mémorise dès la lecture de la ligne**, au lieu de le chercher dans les 2 000 derniers caractères, que les messages de fermeture de FFmpeg peuvent repousser. Le diagnostic de cette première tentative est conservé pour le journal, même si la relance échoue.
    - **Rejeu sans dépendre de la cause** : le filtre CUDA ne reçoit qu'un code FFmpeg (`AVERROR_EXTERNAL`), qui a perdu le `VkResult`. Tout échec direct de cette classe (`MVO_FEL_RECOVERABLE`) est donc rejoué en NUT, avec réélection du rendu et décodage CPU. On ne cherche pas à distinguer la perte du périphérique de l'erreur de décodage.
- **Relance au niveau du job, en G0**, pas dans le flux : une reprise dans le flux exigerait de reconstruire les références et l'état Dolby hérité des deux couches.
  - **Mesure** : relancée entière en décodage CPU, JSONL partiel jeté. Le rendu est réélu après une perte du périphérique, sinon rendu CPU, pour ne pas rouvrir le GPU perdu (`FelEngine.measure` choisit le rendu à part). Dans `hdr10plus_generation`, cette relance précède le repli actuel vers l'estimation L1.
  - **Capture** : session rouverte en décodage CPU, demande rejouée. Après la perte du Vulkan partagé, le rendu est réélu, sinon rendu CPU, pour ne pas rouvrir le GPU perdu. Avec une bibliothèque sans comparaison G1+, une demande G1+ passe explicitement en G0.
  - **Production** :
    - `FelDecodeFailed` (ou l'échec du transport direct) est intercepté **avant** `fallback_video()`, qui retire `fel_context`.
    - Le producteur est recréé avec le même contexte FEL et le décodeur `cpu`.
    - Les sorties de la tentative sont invalidées : vidéo, statistiques (FEL, HDR10+), fichiers de passe.
    - Puis l'étape vidéo est rejouée par les mécanismes de reprise existants : multipiste, NVEncC, transport direct.
    - **Périphérique Vulkan partagé perdu** : rejeu en NUT (jamais en transport direct), FEL conservé, décodage CPU. Le périphérique de rendu est réélu ; sans GPU utilisable, rendu CPU (`device=cpu`).
    - **Échec de l'encodeur pendant la relance** (`CommandError`, par exemple encodeur matériel ayant lui aussi perdu son périphérique) : les reprises multipiste et NVEncC n'interceptent que les erreurs FEL. L'encodage s'arrête donc en erreur, avec la cause de la première tentative et celle de la relance au journal. Pas de repli FEL → BL dans ce cas, comme aujourd'hui.
  - **HEVC brut** : relu depuis le début, sans exception.
- **Niveau effectif enregistré**, dans le cache des mesures du HDR Studio (`core/hdr_inspection/cache.py`) et dans le cache du FEL Analyzer (échantillons, images de moments : `<clé>.fel.npz`) : décodeur et niveau (G0, G1, G1+).
  - **Règle de compatibilité** : une entrée ancienne, sans provenance, a un niveau **inconnu**. Elle est admise par une politique G1 (mesures) et signalée comme telle dans le compte rendu et le rapport. Jamais par une politique G0 ou G1+ : un FEL Analyzer en G1+ recalcule les échantillons inconnus au lieu de les fusionner.
  - **Résultat neuf d'une ancienne bibliothèque** (compatibilité croisée) : G0 si son compte rendu indique un décodage CPU ; **inconnu** s'il indique un décodage GPU (l'ancienne sonde peut encore réutiliser un verdict), ou s'il annonce un rendu Vulkan sans préciser le décodeur. Si l'usage exige G0 ou G1+, Muxiveo le rejoue en `device=cpu`.
  - **Provenance par élément.** Elle reste attachée à chaque échantillon et à chaque image de moment lors des fusions, y compris quand une session commence en G1+ et finit en G0. Le rapport donne le niveau le plus faible présent, et le décompte par niveau.
  - Une demande G0 n'est satisfaite que par une entrée G0.
  - La génération HDR10+ applique la même règle avant de réutiliser une mesure en cache.
- **Budget de fils.**
  - Répartition explicite selon le décodeur retenu, dans le budget de l'appelant (concurrence avec x265).
  - Petits budgets (1 ou 2 fils) : exécution séquentielle des étages, BL puis EL puis rendu, dans un même fil. Elle s'applique aussi à la sonde, qui décode alors les instances l'une après l'autre.
  - Décodage GPU : les fils de décodage logiciel sont rendus au rendu et aux reprises du CPU certifié.
  - Décodage CPU avec rendu GPU : le décodage reçoit le budget libéré par le rendu.
- **Mémoire vidéo.**
  - Pic estimé avant l'ouverture : surfaces minimales et de réordonnancement de chaque couche, réserve, quatre instances matérielles pendant une sonde bicouche, files d'appariement et de rendu, demandes de capture, textures de rendu.
  - Lecture du budget : par `VK_EXT_memory_budget` quand il existe, sinon dans la limite du tas local ; décodeur natif sans Vulkan (D3) : mémoire libre de l'API (`cuMemGetInfo`, DXGI `QueryVideoMemoryInfo`), sinon réserve minimale.
  - Échec d'allocation à l'ouverture : moins de surfaces, puis CPU. Après l'ouverture : `MVO_FEL_DECODE_FAILED`, puis relance G0.

### D3 — Décodeurs natifs avec rapatriement

Pour les cas où Vulkan Video manque ou n'est pas fiable : Pascal, Intel Gen9 et Gen11, rendu CPU. Les images sont décodées par le moteur matériel, rapatriées, puis reprennent le chemin des images logicielles.

- **Décodeur FFmpeg HEVC avec hwaccel**, de préférence à `hevc_cuvid` : les données Dolby (RPU, métadonnées effectives, séparation BL / EL par `dovi_split`) restent produites par le même code que le chemin logiciel. Toute variante CUVID devrait prouver la restitution du RPU et du mapping effectif.
- **Construction.** Avec `--disable-everything`, activer à la fois les bibliothèques et les hwaccels HEVC :

  | Plate-forme | Options |
  |---|---|
  | Linux / Windows, NVIDIA | `--enable-ffnvcodec --enable-cuda --enable-nvdec --enable-hwaccel=hevc_nvdec` (CUDA requis par le périphérique `AVHWDeviceContext`, autodétection désactivée) |
  | Linux, AMD / Intel | `--enable-vaapi --enable-hwaccel=hevc_vaapi` |
  | Windows | `--enable-d3d11va --enable-d3d12va --enable-hwaccel=hevc_d3d11va2,hevc_d3d12va` (`hevc_d3d11va2` : chemin moderne par `AVHWDeviceContext`, avec rapatriement) |
  | macOS (manuel) | `--enable-videotoolbox --enable-hwaccel=hevc_videotoolbox` |

- **Chargement sans dépendance dure.**
  - NVDEC : `libcuda` / `nvcuda.dll` et `nvcuvid` chargés à l'exécution par ffnvcodec (en-têtes MIT, aucun binaire NVIDIA livré).
  - VAAPI : **module séparé** `mvo_fel_vaapi.so` qui embarque **son propre** FFmpeg statique (`dovi_split`, décodeur HEVC avec `hevc_vaapi`, rapatriement). Isoler seulement la création du périphérique laisserait les dépendances libva dans la bibliothèque principale.
    - **La bibliothèque principale garde la lecture et le repositionnement de la source** : démultiplexage, positionnement, appariement BL / EL, `LayerStart`. Le module ne voit que des paquets.
    - Interface C minimale :
      - **ouverture** : paramètres de la piste (`extradata`, dimensions, base de temps), mode du séparateur (`bl_rpu` / `el`), nœud DRM ;
      - **envoi d'un paquet** : données, PTS, DTS, durée, drapeaux, données annexes ; `NULL` pour la vidange de fin de flux ;
      - **remise à zéro** (`reset`) : séparateur et décodeur vidés et réinitialisés pour un repositionnement, comme le fait aujourd'hui le chemin logiciel, sans vidange de fin de flux ;
      - **mode images clés seules** à l'ouverture (`AVDISCARD_NONKEY` côté module), pour la mesure rapide ;
      - **réception** : image P010 rapatriée, PTS, durée, position chroma, RPU et métadonnées Dolby effectives sérialisés ; statut « plus d'image » ou « fin de vidange » ;
      - **erreurs** : statut, plus un message ;
      - **fermeture**.
    - Le module possède ses contextes et ses images ; la bibliothèque principale ne reçoit que des tampons mémoire.
    - Refus VAAPI sans Vulkan : mis en cache **pour le processus seulement**, faute d'identité persistante certaine du nœud DRM.
    - Ouvert par `dlopen` ; plugin intact si le module ou libva manque.
    - Inscrit au manifeste (SHA-256) ; son empreinte et sa version figurent dans le rapport d'attestation quand il est exercé.
  - D3D11 / D3D12 et VideoToolbox : bibliothèques système.
  - `package.py --validation` refuse toute bibliothèque de pilote liée en dur dans le binaire principal.
- **Normalisation sans perte.** Le rendu attend du 10 bits planaire. Un adaptateur P010 → `yuv420p10le` décale les 10 bits utiles après avoir contrôlé les 6 bits faibles. Le Main 8 bits (NV12) reste hors périmètre : les sources FEL / HDR sont en 10 bits.
- **Même sonde et mêmes niveaux** que Vulkan Video. Le non-déterminisme vu sur Pascal en Vulkan Video est recherché aussi en NVDEC, D3D11VA et D3D12VA, testés séparément sur l'adaptateur visé.
- **Coût du rapatriement.** Une image UHD P010 4:2:0 occupe environ 24,9 Mo, soit environ 5 Go/s par couche à 200 i/s, plus le réalignement, la conversion planaire et le téléversement. Supportable en PCIe 4.0 x16. Sur iGPU, pas de PCIe, mais des coûts de bande passante et de synchronisation. Le gain attendu vient du décodage retiré au CPU, à mesurer.
- **macOS.** VideoToolbox est construit et proposé en choix manuel seulement. Activation automatique après une preuve de décodage **matériel** sur un Mac physique, avec le paquet livré.

### D4 — Sans copie (conditionnel)

Seulement si D3 montre que le rapatriement limite le débit ou coûte trop de CPU. À établir par API :
- surfaces du décodeur exportables vers Vulkan avec le format, le modificateur et les usages requis ;
- synchronisation, et durée de vie empêchant le recyclage d'une surface pendant le rendu.

Rappels : le transfert existant de `ffmpeg-fel` va de Vulkan vers CUDA, pas l'inverse, et le lot 9 documente un échec de Vulkan vers VAAPI. Mesurer séparément le gain du passage par la RAM supprimé et celui d'une copie GPU supprimée, face à D3 avec le même décodeur et le même rendu.

### D5 — Muxiveo et transport direct

- **Quatre chemins reçoivent la même politique** :
  - `FelEngine.measure` ;
  - `FelProducer` (production NUT) ;
  - `CaptureSession` (FEL Analyzer) ;
  - filtre direct Linux (`vsrc_mvo_fel`), qui crée son propre contexte et injecte le périphérique Vulkan de FFmpeg par `mvo_fel_set_decoder_device`. Un réglage côté Python ne suffit donc pas pour lui : option du filtre, et contrôle de version `libavutil` conservé.
- **Symboles facultatifs**, déclarés et exportés sur chaque plate-forme (`exports.macos` compris) : `mvo_fel_set_decoder(ctx, "auto" | "cpu" | nom)`, `mvo_fel_set_decode_guarantee(ctx, "g0" | "g1" | "g1+")`, `mvo_fel_set_decode_failure_status`, `mvo_fel_last_status`. Muxiveo ne les appelle que s'ils existent. Clés historiques des capacités et de l'énumération conservées.
- **Priorités** de la section « Sélection dynamique » sur les quatre chemins. La capture convertit aujourd'hui `device="cpu"` en `device="auto"` pour la session (`fel_analyzer.py`) : elle passe désormais le décodeur explicitement, sans changer son rendu.
- **Journal.** Décodeur effectif et raison, déjà repris par le compte rendu. Refus initial et relance en cours de job distingués.
- **Réglage** *(décision 3)* : « Décodage : Auto / CPU » visible dans le HDR Studio et l'option FEL de l'Encodage, ou diagnostic seulement (`MVO_FEL_DECODE`).
- **Contention.**
  - `probe_load` remonte l'activité NVDEC, mais `select_device` ne l'utilise pas.
  - Les commandes réelles décident de la contention : le transport direct retire les options de décodage d'entrée ; NVEncC reçoit le NUT avec `--avsw`.
  - D'abord mesurer la concurrence (validation), puis ajuster Auto seulement si elle pénalise.
- **Compatibilité croisée**, testée avant publication (y compris un couple FFmpeg direct–bibliothèque incapable d'appliquer la politique demandée : bascule en NUT vérifiée) :
  - Muxiveo `main` avec le nouveau paquet ;
  - le nouveau Muxiveo avec l'ancien paquet ;
  - les couples de binaires directs pris en charge.

## Validation (bancs proposés, à lancer avec accord, jamais pendant un encodage de l'utilisateur, machine au repos)

| Machine | Périphériques | Décodeurs à vérifier |
|---|---|---|
| Locale, Linux | RTX 4070 Ti SUPER, Raphael (RADV) | Vulkan Video (D1, D2) ; NVDEC, VAAPI (D3) |
| PC Windows (192.168.1.147) | GTX 1070, UHD 630 | Vulkan Video refusé attendu ; NVDEC, D3D11VA, D3D12VA (D3) |
| macOS | CI : construction et repli ; Mac physique pour VideoToolbox | Choix manuel seulement d'ici là |
| jonsbo (UHD 730) | Production | Exclue sauf accord explicite |

- **Contenus.** HDR10 x265 (Frozen MVO), HDR10+ sans DV, DV P8.1, P7 FEL (Saving Private Ryan, Toy Story 5), MEL. Mires du dépôt : IRAP décalées, NAL invalides, coupe en milieu de GOP EL, images DV sans RPU propre.
- **Critères**, CPU (G0) face au GPU (G1), à rendu et précision identiques :
  - décodeur effectivement exercé dans le rapport (un rendu Vulkan alimenté par du décodage CPU ne compte pas) ;
  - toutes les images comparées, pas seulement les 3 par scène du schéma 5 : pixels, nombre, ordre, PTS et durées, appariement BL / EL, JSONL à l'octet près, captures de paires ;
  - essais répétés au-delà de la sonde : non-déterminisme ;
  - pannes injectées à l'ouverture, en cours de flux et à la vidange, puis relance G0 vérifiée ;
  - captures à plusieurs positions, relancées ;
  - sans pilote ou module (bibliothèque absente), et sous pression mémoire ;
  - débit, charge CPU et GPU, pic de mémoire vidéo ;
  - concurrence avec NVEncC et avec x265.
- **D1 seul**, minimum avant publication : mire sans RPU, cas DV à métadonnées héritées, attestation qui exige Vulkan Video sur la RTX.

## Risques

- **Défauts de pilote dépendant du contenu.** Sonde G1 sur les images admissibles de chaque contexte, captures en G1+, relance G0 sur erreur. Le risque résiduel après la sonde est annoncé (niveau effectif enregistré), pas caché.
- **Mémoire vidéo partagée avec RIFE, MVO-R2 et l'encodeur.** Pic estimé, réserve réduite, puis CPU ; relance G0 après l'ouverture.
- **Compatibilité.** ABI 1 additive, symboles facultatifs, compte rendu en texte libre ; compatibilité croisée testée.
- **Licences.** En-têtes ffnvcodec (MIT), bibliothèques des pilotes chargées à l'exécution, jamais livrées : à reporter dans `NOTICES.md`.

## Décisions prises

1. **D1 seul en correctif rapide** : publié (0.6.3, 2026-12-02).
2. **Niveaux de garantie** (2026-12-30) : tableau proposé retenu, et **G1 pour l'intégration FEL en précision Lent**, comme aujourd'hui. G2 abandonné pour l'instant.
3. **Pas de réglage visible** (2026-12-30) : `MVO_FEL_DECODE` pour le diagnostic seulement.
4. **D3** (2026-12-30) : Windows d'abord, plus tard et seulement si le besoin apparaît.

## Avancement

| Lot | État |
|---|---|
| D1 | Fait (0.6.3) : comparateur `src/hw_compare.h` (test `fel_compare` sans GPU), sonde sur images admissibles et à la configuration de production, longueurs égales en fin de flux, motifs explicites, test natif `smoke.py:hardware_decode_probe` (mires HDR10 sans RPU et DV à métadonnées héritées ; `MVO_FEL_REQUIRE_VULKAN_VIDEO=1` exige le décodage matériel), attestation `validate_producer.py` avec la même exigence. Mesure rapide de Frozen HDR10 (RTX 4070 Ti SUPER) : 42,1 s en décodage CPU → 7,5 s en Vulkan Video, statistiques identiques à l'octet près ; extrait FEL réel : base, mapped et reconstructed vérifiés en Vulkan Video. EL de la mire (128 × 72) refusée par le décodeur NVIDIA (dimensions minimales) : motif « indisponible » explicite. Sonde : recul de la production reproduit (y compris après la vidange de fin de flux), EL comptée aux rangs livrés, BL seule si aucune EL ne commence ; cache des sondes supprimé (sonde à chaque contexte, ≈ 1 s : une fois par mesure ou par session de capture), identité du fichier (taille, date) relevée avant et après chaque ouverture (job, sonde) — limite acceptée par l'utilisateur : remplacement par un fichier de même taille et de même date, ou échange A → B → A pendant l'ouverture de la sonde ; test du remplacement de fichier. Limite : le recul après vidange n'est couvert que par la relecture et le CPU (EL de la mire non décodable en Vulkan Video sur NVIDIA) ; reconstruction en précision exacte sur l'extrait FEL réel aux départs 0 / 0,5 / 1,5 / 2,5 s : statistiques identiques au CPU |
| D2, extension | Fait (0.7.0, non publiée) : capacités du pilote interrogées par couche avant la sonde (`src/gpu_video.c`), motif du refus dans le compte rendu ; niveaux G0 / G1 / G1+ ; statut 6 négocié, perte du périphérique signalée ; budget de fils selon le décodeur, étages successifs à 1 ou 2 fils ; mémoire vidéo libre comparée à une estimation (24 surfaces P010 par couche + 256 Mio), sinon CPU ; test natif `decode_policy.py` à pannes injectées (`MVO_FEL_TEST_FAULT`), aussi sur extraits FEL réels en Vulkan Video. Constat annexe : en précision Rapide, la première session après une mise à jour du pilote ou du plugin peut différer d'un code sur quelques centaines d'échantillons (cache de shaders du pilote vide, compilation différente ; 0.6.3 identique) ; Lent reste identique au CPU au bit près |
| D2 et D5, Muxiveo | Fait (non publié) : reprise unique et complète en décodage CPU avant toute reprise sur le BL (encodages x265 / NVENC / NVEncC, transport direct, mesures, captures), autre GPU si le premier est perdu ; niveau de décodage gardé dans les caches et les rapports, instants du FEL Analyzer sous G1+ recalculés ; `MVO_FEL_DECODE=cpu` en diagnostic. Vérifié sur extraits FEL réels avec pannes injectées (sortie identique au décodage CPU) ; Muxiveo avec 0.6.3 et Muxiveo stable 5.2.1 avec 0.7.0 : tests FEL verts |
| D3, D4 | Reportés (décision 4) |
