# mvo-rife — moteur vidéo MVO : débruitage et interpolation (muxiveo-rife)

Moteur vidéo de Muxiveo sur GPU (Vulkan via [ncnn](https://github.com/Tencent/ncnn)), en flux **y4m** :
`stdin → stdout`. Deux traitements, seuls ou enchaînés dans le même passage :

- **débruitage MVO-R2** (`--restore`, 1.13.0) : filtre « Débruitage » par défaut du panneau Encodage ;
- **interpolation d'images RIFE v4** : multiplication de la cadence (ex. 29,97 → 59,94 fps).

Extension de Muxiveo : installée, mise à jour et supprimée par l'application (page Extensions), dans le dossier
utilisateur. Le moteur, ses modèles, les poids de son sélecteur et ses préréglages évoluent sans release de
Muxiveo : l'application retient la version la plus récente dont le contrat (`--capabilities`) lui est connu.

## Configuration requise

| Film | Minimum | Recommandé |
|---|---|---|
| 1080p | carte graphique de 6 Go, 16 Go de RAM | carte graphique de 8 Go |
| 4K, un seul traitement | carte graphique de 8 Go, 16 Go de RAM | carte graphique de 12 Go, 32 Go de RAM |
| 4K, tout activé (image, visages et interpolation) | carte graphique de 8 Go, 32 Go de RAM | carte graphique de 16 Go, 32 Go de RAM |

Tailles de la mémoire propre à la carte, encodage sur la même carte compris. Carte compatible Vulkan : NVIDIA GeForce, AMD
Radeon ou Intel Arc des dix dernières années environ, pilote à jour ; puce intégrée au processeur admise, en beaucoup plus
lent. Linux 64 bits (glibc 2.28 ou plus récente), Windows 10/11 64 bits, macOS 12 ou plus récent sur puce Apple. Accélération
TensorRT : voir [`mvo-rife-trt`](../mvo-rife-trt/README.md#compatibilité).

Mémoire occupée au plus haut, en Vulkan (préréglage Qualité, ×2) :

| Traitement | 1080p : carte / RAM | 4K : carte / RAM |
|---|---:|---:|
| Interpolation | 1,4 / 0,7 Go | 3,5 / 1,3 Go |
| Débruitage ou amélioration de l'image | 0,8 / 1,6 Go | 1,9 / 4,2 Go |
| Amélioration, visages et interpolation | 3,3 / 2,1 Go | 6,6 / 5,9 Go |

Ce tableau compte le moteur seul (RTX 4070 Ti SUPER sous Linux et RTX 3070 8 Go sous Windows, la plus haute des deux valeurs).
En 4K, l'encodeur NVIDIA ajoute 2 à 4 Go sur la carte selon ses réglages ; le décodage et l'encodage ajoutent 6 à 8 Go de RAM.

Avec 8 Go et tout activé en 4K, la carte est pleine : fermer les autres logiciels qui l'utilisent et garder les réglages
d'encodage courants. Relevé sur RTX 3070 : NVEncC P4 et P7 aboutissent ; P7 avec UHQ, anticipation de 32 images et deux passes
échoue, le pilote graphique étant réinitialisé faute de mémoire.

## Nouveautés 1.17.0

- **Visages reconstruits** (`--faces`, avec `--restore`) : un visage flou retrouve du détail, sans devenir bien plus net que
  les cheveux et le cou. Un visage net, un profil marqué, un visage trop petit, dessiné ou animé restent tels quels. Luma
  seule, couleurs du film gardées.
  - Stabilité : le détail ajouté est un seul dessin, tiré de 25 images et déplacé avec le film. Là où ces images se
    contredisent, rien n'est ajouté ; les contours du film ne bougent pas ; la force est tenue sur tout le plan.
  - Une image sans visage retouché sort de l'étage identique à l'octet.
  - Composant séparé ([`mvo-face-models`](../mvo-face-models/README.md)), livré dans `<exe>/face-models/` et chargé au premier
    visage ; absent ou en échec : avertissement, film traité sans lui.
- **Mémoire de la carte** : `--list-gpus` l'indique (`memory_mb`, 0 pour un GPU intégré). Muxiveo s'en sert pour garder le calcul
  Vulkan quand TensorRT ne tiendrait pas sur la carte.

## Nouveautés 1.16.0

- **Netteté** (`--sharpen <k>`, k ∈ ]0 ; 4], absente par défaut) : accentue la luma de toutes les trames produites, après
  le débruitage et l'interpolation. Elle agit sur les contours et les textures orientées, reconnus par un tenseur de
  structure, et épargne le grain isolé et les aplats ; elle ne dépasse jamais les valeurs extrêmes du voisinage 3 × 3
  (pas de halo) ni, en HDR, le pic de ce voisinage. U et V inchangés. Utilisable seule (`--factor 1`), sans réseau.
- **Netteté adaptative** (`--sharpen-max <k>`, avec `--sharpen`) : une image interpolée est plus molle que le film, plus ou
  moins selon le mouvement. La force y monte par zone de 16 px, de `--sharpen` jusqu'à `k`, pour rendre le détail moyen de
  ses deux images d'origine accentuées ; un fond fixe et les images d'origine restent à la force de base.
- **Relief** (`--relief <r>`, r ∈ ]0 ; 2], avec `--sharpen`) : contraste local de la luma et creux des textures plus profonds, sans
  halo (base guidée, rayon ≈ 24 px). Presque nul sur la peau et le ciel, éteint dans les hautes lumières et près du noir.
- **Débruitage « total »** (`--restore total`) : une part infime du grain est remise (contre 60 % à tout au niveau moyen sur
  un film courant), pour un traitement en aval qui accentue l'image.
- **Débruitage contrôlé face à la source** (`--restore-check on|off`, actif par défaut, tous niveaux) : le détail fin que la
  source n'a pas est retiré (stries d'une voisine mal recalée), les traits effacés (flocons, gouttes) et la trame fine des
  tissus sont rendus d'après les images voisines, la sortie reste dans les valeurs de la source alentour ; bandes noires
  recopiées, lignes voisines au niveau du film.
- **Sortie 8 bits unique** (`--output-depth 8`, entrée 10 bits 4:2:0) : tous les traitements restent en 10 bits, la
  réduction tramée est faite une seule fois, à l'écriture. Les codes venant d'une source 8 bits montée en 10 bits sont
  rendus exactement. Les statistiques de lumière portent sur les trames écrites.
- **Traitement en 16 bits** (`--work-depth 16`, entrée 10 bits 4:2:0) : débruitage, interpolation et netteté s'enchaînent
  sans arrondi intermédiaire ; la trame est arrondie une seule fois, à l'écriture (10 bits, ou 8 avec
  `--output-depth 8`), avec un tramage de ±½ code en 10 bits. Les codes non modifiés sont rendus exactement. Les images
  interpolées passent par un réseau en demi-précision (≤ ¼ de code 10 bits ; `--fp32` en Vulkan pour l'éviter).
- **Changements de plan** : une seconde détection, par la structure de l'image (blocs cherchés d'une trame à l'autre sur
  des vignettes), complète l'écart de luma de `--scene-threshold`. Deux plans sombres ou de même luminosité ne sont plus
  mélangés : la dernière image du premier plan est répétée, comme pour les autres coupes. Un flash, un panoramique ou un
  mouvement rapide restent interpolés. `--scene-threshold 0` désactive les deux, `100` la seconde seulement. Les débuts
  de plan annoncés par un moteur en amont (`--scene-marks`) sont respectés de même (seulement transmis avec `0`), et ceux trouvés ici sont transmis.
- **Débruitage MVO-R2 en TensorRT** : graphes de flux 1.1.0, mêmes poids, positions d'échantillonnage en pleine
  précision ; recalage des voisines et mesure du grain identiques à Vulkan. Le nom du moteur en cache porte l'empreinte
  du graphe : un graphe corrigé ne reprend jamais l'ancien moteur.
- **Modèle `rife-v4.15-mvo2`** : mvo1 réappris avec deux déformations finales bicubiques ; grain et détail fin de la
  source mieux conservés sur les images interpolées. Fin du réseau en une passe (`mvo.WarpBlend`), images bornées à
  [0, 1] à l'entrée du réseau comme à l'apprentissage (`mvo.Clamp`) ; sur-blancs et couleurs hors gamut de la source
  conservés en sortie.
- **Sélecteur de mvo2** : petit réseau par bloc (section `network` de `selector.txt`, format 2, actif avec ce seul
  modèle) ajouté aux scores linéaires ; il compare aussi les candidats entre eux, leur contraste et celui des sources, et
  mesure les motifs fins (2 à 24 px) en pleine résolution, invisibles au quart de résolution. Lames, barreaux et façades
  quadrillées suivent leur mouvement réel ; priorité MC étendue aux motifs très contrastés. Sa correction ne s'applique
  qu'aux motifs répétitifs et aux textures nettes ; ailleurs (zones unies, flou de bougé), le choix linéaire est gardé.
  Là où le mélange de deux candidats décalés effacerait des lames, des barreaux ou un montant, un seul est retenu pour la
  zone : celui que d'autres confirment, jamais un candidat isolé ; le fond d'un titre incrusté garde le mélange.
- **Images contradictoires** (mvo2) : un petit motif visible dans une seule des deux images déformées (barreaux, fenêtres,
  gouttes) devenait gris une fois mélangé. Le mélange y penche vers l'image de la source la plus proche dans le temps ;
  les textures dont l'écart reste faible face à leur propre contraste gardent leur mélange, et l'effet diminue à mesure
  que le réseau est sûr de lui. Sans effet à mi-chemin (×2, image centrale du ×4), où aucune image n'est la plus proche.
  Calculé en Vulkan dans la fin du réseau, aussi avec TensorRT ; son coût dépend de la surface en désaccord.
- **Candidats plus fins** : avec un modèle à déformation bicubique (mvo2), la compensation de mouvement et le flux NVIDIA
  déplacent aussi les images en bicubique (même noyau, mêmes bornes) ; les autres modèles gardent leur rendu.
- **Recherche de mouvement plus rapide**, à résultat égal aux arrondis près : lectures partagées entre lignes, blocs unis
  que l'arbitrage écarterait non recherchés, prédictions identiques calculées une fois.
- **Préparation du flux NVIDIA plus rapide**, à résultat identique : luma d'une image reprise pour la paire suivante,
  médianes par bloc calculées par lots.
- **Mode rapide de mvo2** (`--uhd`) : réseau propre au flux demi-résolution (`network v415mvo2uhd`), seul juge par bloc ;
  la compensation l'emporte quand elle explique bien un motif répétitif ou que le flux NVIDIA la confirme.
- **Grands mouvements et passe inverse d'Ultra plus rapides avec mvo2** : le second réseau lit les images réduites de
  moitié, comme le mode rapide, et son flux est appliqué aux images entières. Sur les mouvements extrêmes (5 % des blocs
  déplacés d'au moins 1/48 de la largeur, 80 px en 4K), où ce raccourci perd parfois l'objet, le calcul reste fait sur
  les images entières ; le mode rapide y passe aussi, et y écarte bloc par bloc une compensation ou un flux NVIDIA que
  rien ne confirme.
- **Réseau dédié aux mouvements extrêmes** (`extreme.*` et `zone.*`, livrés avec mvo2) : une cascade lit d'abord les
  images réduites au quart, puis à la moitié, et retrouve des déplacements hors de portée du réseau principal ; un petit
  réseau choisit, zone par zone, entre elle et le calcul sur les images entières. Là où tout le voisinage est emporté,
  ce résultat est pris seul, sauf titre immobile ou objet net bien suivi. Les autres paires sont inchangées, au bit
  près. Fichiers facultatifs : absents ou illisibles, le moteur s'en passe et le dit.
- **Titre immobile sur fond mobile, mvo2** : la compensation et le flux NVIDIA, qui suivent le fond, ne recopient plus le
  titre à côté de lui-même ; le résultat y vient des réseaux. **Façades et rambardes sur mouvement extrême** : le réseau
  dédié l'emporte sur des candidats calés ensemble sur l'étage voisin.
- Préréglages Qualité et Ultra : `rife-v4.15-mvo2`.
- **Compensation de mouvement, tous les modèles hybrides** : un groupe de blocs resté calé sur la période voisine d'un
  motif répétitif est ramené au mouvement dominant du voisinage, seulement à coût presque égal ou meilleur, et jamais
  s'il effaçait les contours d'un titre immobile.
- **Passes de l'hybride allégées** (dépôt du flux NVIDIA cumulé par groupe, luminance des sources réutilisée, sommes
  regroupées) : le nouveau sélecteur ne coûte rien de plus que l'ancien.
- TensorRT réservé aux modèles livrés : `flownet.param` et `flownet.bin` doivent porter les empreintes de
  `models.json`, sinon Vulkan (`auto`) ou refus (`tensorrt`). Un dossier homonyme aux poids différents donnait
  l'image de l'extension, pas la sienne.
- Bilan par réseau en fin d'exécution : inférences TensorRT et Vulkan, rang d'une éventuelle bascule.

## Nouveautés 1.15.1

Correctif : plantage à la sortie (`free(): double free detected`, SIGABRT) **après** la fin du traitement, avec
l'interpolation hybride et le flux optique NVIDIA actif, quand la dernière paire du flux est figée (fin de film sur
une image fixe) : le flux optique de cette paire, calculé en avance et jamais utilisé, rendait ses tampons à une
réserve déjà détruite. Toutes les images étaient livrées, mais le code de sortie faisait échouer l'encodage.
Calculs et sorties inchangés.

## Nouveautés 1.15.0

Débruitage MVO-R2 : un peu moins de grain gardé en Auto et en Moyen, et un peu plus rapide en Vulkan.

- **Auto et Moyen recalés** : la part du grain réinjectée vise un niveau plus bas (k 1 → 0,8), le grain restant
  jugé un peu trop présent. Banc de 48 extraits : grain −10 % en médiane (−16 % en 4K, −18 % sur un film très
  granuleux), détail médian inchangé, aucun banding visible. Léger, Fort, l'Auto sur un contenu animé (toujours
  au niveau de Fort) et les plans dont le grain n'est pas mesurable (sources très propres ou très sombres) sont
  inchangés.
- **Images d'analyse** : seuls les flux lus par la mesure du grain sont rapatriés du GPU, convertis hors du fil GPU
  (sorties identiques).
- **Tuiles Vulkan presque égales** d'au plus 640 px, côtés multiples de 32 (4K : 6 × 4 tuiles de 640 × 544 au lieu de
  8 × 5 de 512 dont une rangée de 112 px) : sorties aussi proches de l'image entière qu'avant.
- En 4K, Vulkan : ≈ +10 % en mode rapide, +2 % en mode normal face à la 1.14.0 (débruitage seul).
- Interpolation sans `--restore` : calculs inchangés depuis la 1.11.0.

## Nouveautés 1.14.0

Débruitage MVO-R2 plus rapide, sans nouvelle option : en 4K, +42 % en mode rapide et +46 % en mode normal face à la
1.13.0 (Vulkan, débruitage seul ; le mode normal dépasse désormais le mode rapide de la 1.13.0).

- **Lecture et GPU en parallèle** : l'étage attendait que le GPU soit vide avant de lire la suite quand sa réserve
  d'images était pleine ; à chaque début de plan, la courbe de grain et le rapport du plan bloquaient l'envoi de travail
  au GPU. La courbe du plan suivant est désormais calculée dès que ses images sont lues, et jusqu'à 8 images sont
  confiées au GPU. Sorties identiques ; gain d'autant plus grand que les plans sont courts.
- **Flux à ± 2 composés** : le flux vers t ± 2 est composé des flux à ± 1, gardés d'une image à l'autre (2 calculs du
  flux par image au lieu de 4). Les images qui servent à mesurer le grain de chaque plan gardent les flux directs
  (dosage de l'Auto inchangé). Sorties très légèrement différentes ; banc sur des scènes d'action très animées : grain,
  détail, instabilité et pompage inchangés.
- Moins de copies : flux de mesure recadrés sur le GPU avant leur rapatriement, sortie et entrées TensorRT écrites
  sans tampon intermédiaire (sorties identiques).
- Interpolation sans `--restore` : calculs inchangés depuis la 1.11.0.

## Nouveautés 1.13.0

Première version publiée avec le débruitage (la 1.12.0, interne, n'a pas été publiée).


- **Débruitage MVO-R2** (`--restore auto|leger|moyen|fort`) : réseau appris qui débruite chaque image à partir
  d'une fenêtre de 5 images recalées par son propre flux optique ; il retire le grain et le bruit en gardant le
  détail que les images voisines confirment. Aucun modèle RIFE n'est chargé en débruitage seul (`--factor 1`).
  Détails : [Débruitage MVO-R2](#débruitage-mvo-r2---restore-1130).
- Débruitage puis interpolation dans le même processus (trames d'origine = trames débruitées).
- Graphes livrés avec l'extension (`restore-models/r2`, `restore-models/r2q`, release `mvo-restore-models`).
- NVIDIA TensorRT : débruitage par `mvo-rife-trt` 1.3.0 ou plus récent (interface 2 : sessions de graphe
  génériques), repli Vulkan au moindre problème ; avec `mvo-rife-trt` 1.2.0, l'interpolation TensorRT reste
  inchangée et le débruitage passe en Vulkan.
- Statistiques de lumière de chaque trame (`--frame-statistics`, `--source-statistics`, format
  `mvo-fel-frame-statistics`) : MaxCLL / MaxFALL de l'image produite et de la source, comparés par Muxiveo.
- **Compensation de netteté** (`--restore-sharpen <force>`, Muxiveo : force 1 par défaut) : contre-accentuage
  temporel de la luma, qui rend une partie du détail fin retiré par le débruitage, seulement là où il est stable
  d'une image à l'autre (borne : médiane de l'image et de ses voisines recalées, où le grain s'annule) et jamais plus
  que ce que le débruitage a retiré ; nul sur les aplats.
- Dosage plafonné : la sortie reste toujours entre l'image débruitée et la source, même sur une image bien plus
  propre que le reste de son plan.
- Débit : travail GPU dans un fil dédié, mesures du dosage et statistiques hors du fil critique, sortie en virgule
  fixe calculée sur le GPU.
- Débruitage et interpolation dans un même moteur : exécution GPU sérialisée entre leurs fils (correctif de ncnn),
  ce qui supprime une perte du périphérique NVIDIA ; `--watchdog` (perte du GPU détectée, blocage, sortie code 3
  au lieu d'une attente sans fin) ; `--scene-marks` (débuts de plan transmis à un moteur en aval).
- Interpolation sans `--restore` : calculs inchangés depuis la 1.11.0.
- macOS en machine virtuelle (GPU Metal paravirtuel) : périphérique écarté de `--list-gpus` et refusé proprement
  (code 3) au lieu d'un plantage de MoltenVK.

## Nouveautés 1.11.0

- Moteur hybride, candidat NV (flux optique NVIDIA) : le flux vers l'instant interpolé est obtenu par projection avant
  (chaque pixel des deux sources déposé à sa position à l'instant t, pondéré par la cohérence aller / retour du flux)
  au lieu d'une approximation prise à la position des sources ; une zone découverte est prise sur la seule source qui
  la voit. Bords d'objets en mouvement, flou rapide, pluie : beaucoup moins de taches (fond voisin ramené dans le
  premier plan).
- Sommes en virgule fixe (additions atomiques entières) : projection indépendante de l'ordre d'exécution.
- Sélecteur, priorité MC sur motif répétitif (bardages nervurés, persiennes, façades quadrillées) : là où la source est
  périodique, où le champ MC explique bien les deux sources et reste cohérent avec lui-même (prédictions des blocs
  voisins concordantes) et où l'image de RIFE s'en écarte nettement sur une zone étendue, MC seul. RIFE y ondule ou
  dédouble les lignes ; MC suit la translation des deux sources.
- Compensation de mouvement : là où les prédictions des blocs voisins de l'OBMC se contredisent, la plus proche de RIFE
  est retenue (plus de montants dédoublés par MC sur les façades quadrillées).
- Sélecteur : R05 ou NV seul contre RIFE et MC concordants est écarté aussi sur motif répétitif à mouvement modéré
  (quelques vecteurs MC aberrants tolérés) et, pour R05, partout où le mouvement reste lent ; dans une zone lente où
  RIFE et MC concordent, R05 ne s'écarte plus de RIFE de plus de 16 codes par pixel (traits fins, montants de façade
  vitrée : plus de fantômes), sauf écart étalé sans structure voisine (mouvement que MC ne voit pas : lueurs sombres en
  mouvement rapide, où R05 est juste). Même écrêtage sur motif répétitif lent quand R05 s'écarte de RIFE au moins quatre
  fois plus que MC (barreaux texturés, où RIFE et MC diffèrent un peu sans se tromper : plus de barreaux baveux).
- Vitesse : flux NVIDIA de la paire suivante calculé pendant la paire courante, statistiques du sélecteur calculées en
  parallèle, recherche MC allégée (raffinement pleine résolution en deux temps, arbitrages répartis), copies des images
  d'entrée et de sortie hors du fil principal.
- Qualité mesurée sur les bancs de référence (×2 et ×2,5 avec vérité terrain) : en hausse en moyenne (PSNR et VMAF)
  pour Qualité, Équilibré et Ultra ; une scène de mouvement fort en léger retrait sans flux NVIDIA (≈ −0,05 dB) ;
  environ 8 % plus rapide que la 1.10.0 en Vulkan (Qualité 4K ×2,5).

## Nouveautés 1.10.0

- Moteur hybride, motifs répétitifs (façades à grilles de fenêtres, barreaux, rambardes) : la compensation de
  mouvement ne retient plus le déplacement d'une période voisine. Niveau 1/8 de la pyramide lissé avant la recherche
  exhaustive, puis positions demi-pixel autour des meilleurs minima ; hypothèse « petit mouvement » arbitrée bloc
  par bloc sur structure contrastée ; cohérence avec les blocs voisins à pleine résolution. Le flux NVIDIA et le
  flux demi-résolution, appariés à la même période voisine, sont de nouveau écartés par les garde-fous : plus de
  dédoublement sur les plans lents de bâtiments.
- Recherche MC : un échantillon hors de l'image compte comme un pixel mal expliqué (il donnait auparavant un coût
  nul aux vecteurs sortant du cadre, d'où des accrocs sur les bords).
- Garde-fou R05 élargi là où le mouvement reste sous le seuil des grands mouvements (ramené à la largeur de
  l'image) ; consensus RIFE / MC du garde-fou NV pris sur les blocs voisins.
- Qualité mesurée sur les bancs de référence (×2 et ×2,5 avec vérité terrain) : inchangée en moyenne, sans
  régression ; coût de calcul : environ +5 % en Vulkan (Qualité 4K ×2,5).

## Nouveautés 1.9.0

- Accélération NVIDIA (extension mvo-rife-trt 1.2.0 ou plus récente) : identités des images transmises au plugin,
  qui calcule l'encodeur des modèles v4.15 une seule fois par image et le réutilise entre les sorties d'une paire,
  le passage grands mouvements et la passe inverse d'Ultra. Images identiques à l'œil.
- Interface du plugin étendue sans changer de version (champs `id0`, `id1` couverts par `struct_size`) :
  compatible dans les deux sens avec les plugins et moteurs antérieurs.

## Nouveautés 1.8.0

- Graphe RIFE révisé au chargement, calcul conservé : têtes partagées entre côtés et paires, addition résiduelle
  fusionnée (repli natif hors GPU validés), sortie de flux inutilisée supprimée, Warp RGB et caractéristiques
  regroupés. Qualité 4K ×2,5 en Vulkan : environ +18 % de débit avec le cache des caractéristiques, +11 % sans
  (voir [Warp RGB](docs/2026-10-11-warp-rgb.md) et [caractéristiques](docs/2026-10-11-warp-caracteristiques.md)).
- Garde-fous du sélecteur hybride : candidat du flux NVIDIA écarté là où RIFE et MC concordent et où il s'en écarte,
  ou là où ce flux est incohérent (changement de plan, fondu) ; candidat demi-résolution écarté selon la même règle ;
  vecteurs NVIDIA de la recherche MC retenus seulement s'ils l'emportent nettement. Supprime les barreaux et grilles
  dédoublés ou tordus, les textes fantômes de génériques et les plaques sur pluie ou fondus.
- Contrat, ABI TensorRT, modèles, poids et poids du sélecteur inchangés.

## Nouveautés 1.7.1

- Calculs MC inutilisés supprimés et invariants réutilisés dans les préréglages hybrides, Ultra compris.
- Recherche MC : prédicteur partagé et vecteurs strictement identiques dédupliqués, sans changer les candidats utiles.
- Entrées TensorRT réutilisées entre sorties et entre paires ; Ultra et TTA temporel inversent leurs adresses sans recopie.
- Cache optionnel des caractéristiques Vulkan pour v4.15 et Light, y compris Ultra, UHD et TTA 2/4/8,
  avec réserve VRAM et repli automatique. Aucun changement de modèle ni de poids.
- Priorité aux conversions 23,976 → 59,94 et 24 → 60. Voir le [rapport des mesures](docs/2026-10-10-performance-qualite.md).

```
ffmpeg -i src.mkv -map 0:v:0 -pix_fmt yuv420p10le -f yuv4mpegpipe -strict -1 - \
  | muxiveo-rife --factor 2 --matrix bt2020nc --chroma-loc topleft \
  | ffmpeg -f yuv4mpegpipe -i - -c:v libx265 out.hevc
```

## Garanties

- Trames d'origine recopiées **octet pour octet** ; seules les trames intermédiaires sont générées.
- Entrées 4:2:0 / 4:2:2 / 4:4:4, **8 à 16 bits** ; conversion YUV ↔ RGB sur le GPU
  (matrice, plage et position chroma respectées), calcul fp16 (ou `--fp32`).
- Coupes de scène (score façon `scdet`) et trames figées : duplication au lieu d'un fondu.
- Nombre de trames de sortie exact : `N × facteur` pour un facteur entier
  (la dernière trame est dupliquée), ce qui garde l'alignement des métadonnées par trame.
- Fonctionne sur tout GPU Vulkan (NVIDIA, AMD, Intel, Apple via MoltenVK) ; llvmpipe en secours (lent).

## Mode rapide (`--uhd`)

**`rife-v4.15-mvo2`** (fin de réseau séparée, `mvo.WarpBlend`) : le réseau d'origine lit les images réduites de moitié ;
son flux et son masque, agrandis, sont appliqués aux images entières. Le détail vient donc toujours de la pleine
résolution, et le réseau traite quatre fois moins de pixels : plus rapide, plus léger en mémoire et plus juste que le
graphe réécrit ci-dessous, gardé pour les autres modèles et, avec celui-ci, pour les seuls mouvements extrêmes, où il est
associé au réseau dédié (`extreme.*`, `zone.*`). Même chemin en Vulkan et avec TensorRT.

**Autres modèles** : Flux optique calculé à demi-résolution, équivalent du `scale=0.5` de Practical-RIFE : l'échelle
de chaque bloc du réseau est doublée (16/8/4/2/1 → 32/16/8/4/2) par réécriture du graphe ncnn au
chargement (`src/uhd.cpp`), sans modèle dédié ; padding doublé. Mesuré en 4K (RTX 4070 Ti SUPER,
×2) : +16 % (`rife-v4.26`) à +36 % (`rife-v4.25-heavy`) de débit pour −0,1 à −0,6 dB de PSNR ;
en 1080p, environ −1 dB. Avec le moteur hybride, le sélecteur appris ne sert dans ce mode qu'aux modèles qui y ont leur
réseau (`-mvo2`) ; les autres gardent la règle fixe.

## Moteur hybride (`--engine hybrid`, 1.3.0)

RIFE retient parfois la mauvaise période sur les motifs fins et répétitifs (barreaux devant un bardage
rayé, grilles en panoramique) : les barreaux ondulent ou se dédoublent. Le moteur hybride ajoute, dans le
même lot de commandes Vulkan que RIFE, une **compensation de mouvement par blocs** :

1. pyramide de luminance 1/8 → 1/1, recherche bilatérale par blocs de 16 centrée sur l'image à créer
   (recherche exhaustive au niveau 1/8, puis raffinement avec pénalité de cohérence), deux passes de
   propagation aux niveaux grossiers (repliement de période) ; un seul champ de vecteurs par paire,
   réutilisé pour toutes les positions intermédiaires ;
2. reconstruction recouvrante (OBMC) des blocs voisins, en écartant le côté qui échantillonne hors image ;
3. décision par région : RIFE là où la densité de pixels mal expliqués dépasse 25 % (fenêtre de 31 px)
   et au bord du cadre, compensation ailleurs, moyenne des deux là où ils coïncident ; transition adoucie.

**Flux optique NVIDIA (`--nvof auto|off`)** : sur une carte NVIDIA compatible (Turing ou plus récente,
pilote avec CUDA et Optical Flow), les médianes par bloc du flux matériel aller / retour servent de
candidats supplémentaires au niveau final. Le pilote est chargé à l'exécution
(`libnvidia-opticalflow.so.1` + `libcuda.so.1`, `nvofapi64.dll` + `nvcuda.dll`) : aucune dépendance
au lancement. Le flux est calculé sur un thread, pendant l'inférence RIFE. Sans carte NVIDIA, ou si le
GPU n'a pas d'accélérateur de flux optique (Pascal et antérieurs), le moteur reste entièrement en Vulkan,
avec une qualité très proche. `--list-gpus` indique la disponibilité par GPU (`nvof`, `nvof_status`).

Mesures (4K, RTX 4070 Ti SUPER, PSNR-Y en dB image entière / zone des barreaux) : barrières ×2
35,30 / 32,54 (RIFE v4.6) → 36,48 / 34,67 (hybride v4.6) ; ville avec hélice ×2 identique à RIFE.
Vrai 24 → 59,94 en 4K : hybride ≈ 1,35 × le temps de RIFE avec `rife-v4.6`, ≈ 2 × avec `rife-v4.15`.
`--engine mc` (compensation seule) sert au diagnostic.

**Grands mouvements (`--large-motion auto|off|<px>`, 1.5.0)** : dans le flou de bougé et les occultations
d'un mouvement rapide (panoramique derrière un poteau, objet flou qui traverse le cadre), la compensation
par blocs trouve des vecteurs faux à faible coût et déforme l'image (« gouttes », contours ondulés), et
RIFE pleine résolution suit mal les grands déplacements. Le moteur hybride charge donc un second réseau
RIFE à flux demi-résolution (images réduites pour `rife-v4.15-mvo2` hors mouvements extrêmes, graphe réécrit sinon :
voir « Mode rapide », padding ×2) et l'utilise là où le déplacement entre les deux sources est grand :

1. décision par paire : champ de vecteurs relu une fois ; passe lancée si au moins 1 % des blocs
   dépassent 1,5 × le seuil (aucun coût sur les plans calmes) ;
2. poids par pixel : amplitude du champ dilatée (maximum sur 9 × 9 blocs), rampe du seuil (16 px par
   défaut) à 3 × le seuil ; plancher pour toute l'image quand le mouvement médian de la paire dépasse
   1,5 × le seuil (complet à 2,5 ×), la compensation sous-estimant les vecteurs d'un panoramique flou.

Avec le plugin TensorRT, ce réseau utilise le même modèle sur images réduites et `<modèle>-uhd` (sinon Vulkan). Mesures
(4K, images paires interpolées ×2 comparées aux impaires, PSNR-Y en dB image entière / 1 % des blocs
64 × 64 les pires) : passage derrière un poteau 27,33 / 16,09 → 29,09 / 16,93, descente en rappel
34,16 / 19,63 → 34,70 / 20,44 ; barreaux et hélice inchangés (36,75 / 34,82 et 35,39 / 32,86, image
entière / zone). Vrai 24 → 59,94 en 4K (Vulkan) : +20 % de temps sur une séquence de barreaux où la passe
s'active pour 43 % des paires, rien sur un plan calme.

## Sélecteur appris (`--selector auto|off`, `--ultra`, 1.6.0)

Le moteur hybride ne combine plus RIFE et la compensation par une règle fixe : un **sélecteur appris** choisit,
zone par zone, le mélange des candidats calculés pour chaque image :

| Candidat | Origine | Présent |
|---|---|---|
| R1 | RIFE (modèle choisi) | toujours |
| R05 | RIFE à flux demi-résolution | paires à grand mouvement (`--large-motion`) |
| MC | compensation de mouvement par blocs | toujours |
| Rbwd | RIFE dans le sens inverse (sources échangées, `1 - t`) | `--ultra` |
| NV | flux optique NVIDIA projeté à l'instant t (1.11.0), déformation dense | carte NVIDIA avec NVOFA |

- Blocs proportionnels à la largeur de l'image (`largeur / 120`, de 8 px en SD à 64 px en 8K) : même
  comportement de la SD à la 8K. Poids des candidats interpolés entre centres de blocs (aucune couture).
- Indices par bloc : désaccords de chaque candidat avec R1 (et maximum sur 3 × 3 blocs), texture, écart
  temporel, luminance, incohérence et amplitude du flux NVIDIA, proximité du bord, taille de bloc ; modèle
  linéaire suivi d'un softmax (`src/shaders/sel_*.comp`, coût négligeable).
- Poids appris par famille de modèle RIFE (`rife-v4.6`, `rife-v4.15`, `rife-v4.15-mvo1`), avec et sans flux
  NVIDIA, et par bande de taille de bloc quand c'est utile : fichier de données `selector/selector.txt`, livré
  dans `rife-models/selector.txt` et lu au lancement (format : `src/selector_weights.h` ; autre fichier :
  `--selector-weights`). `rife-v4.15-mvo2` y ajoute un réseau de 102 entrées par bloc (section `network`,
  `src/shaders/sel_net.comp`), et un second pour `--uhd`. Améliorer le sélecteur revient à remplacer ce fichier. Fichier absent ou invalide :
  règle fixe, raison affichée sur la ligne `info: moteur` ; `--ultra` est alors refusé (code 3).
- `--ultra` ajoute le candidat Rbwd (une inférence RIFE de plus, environ 1,5 × le temps du préréglage
  Qualité) ; exige le moteur hybride et le sélecteur, incompatible avec `--uhd` et `--tta`.
- `--selector off` revient à la règle fixe de la 1.5 (diagnostic).

**Modèle `rife-v4.15-mvo1`** : RIFE v4.15 affiné par Muxiveo, graphe ncnn identique au modèle d'origine
(seuls les poids changent : même coût, `--uhd` et TensorRT inchangés) ; publié par l'extension
`mvo-rife-models` du dépôt muxiveo-plugins (release `mvo-rife-models-v1.0.0`) et épinglé par sha256 dans
`models.json`.

Mesures (images paires interpolées ×2 comparées aux impaires, ΔPSNR-Y moyen par rapport à RIFE v4.15 seul ;
scènes jamais vues à l'apprentissage : 30 scènes de 10 films en 4K, réduites en 1080p, 720p et SD, et 30
scènes de 5 titres SD / 720p natifs) :

| Configuration | 4K | 1080p | SD / 720p natifs | SD / 720p réduits |
|---|---|---|---|---|
| Hybride 1.5 (règle fixe) | +0,31 | +0,01 | −0,05 | −0,28 |
| Hybride v4.15-mvo1 (Qualité) | +0,81 | +0,52 | +0,34 | +0,32 |
| Hybride v4.15-mvo1 + `--ultra` (Ultra) | +0,86 | +0,60 | +0,43 | +0,41 |
| Qualité sans flux NVIDIA | +0,77 | +0,51 | +0,35 | +0,32 |
| Hybride v4.6 (Équilibré), par rapport à RIFE v4.6 | +0,73 | +0,60 | +0,43 | +0,55 |

## Débruitage MVO-R2 (`--restore`, 1.13.0)

```
muxiveo-rife --factor 1 --restore auto [--restore-fast] [--restore-animation] --transfer sdr|pq|hlg ...
muxiveo-rife --factor 2 --restore moyen ...          # débruitage puis interpolation, même passage
```

- Réseau : flux optique entre l'image courante et ses 4 voisines (t ± 2 composé des flux à ± 1 depuis la 1.14.0,
  sauf sur les images de mesure du grain), recalage, puis image débruitée ;
  fenêtre glissante sans état (aucune image future au-delà de t + 2). Coupes de scène respectées.
- **Dosage par plan** : le réseau rend l'estimation propre ; une part du résidu réel (source − sortie) est
  réinjectée, égalisée par image sur le niveau du plan. `auto` dose d'après le grain mesuré du plan
  (`--restore-animation` : un cran vers `fort`), `leger` / `moyen` / `fort` / `total` du plus au moins de texture gardée.
  Une ligne `info` par plan donne le grain mesuré et la part réinjectée.
- `--restore-fast` : graphes `r2q`, flux optique au quart de la définition au lieu de la moitié (plus rapide,
  perte de qualité très faible).
- `--restore-sharpen <force>` (0 à 2, défaut 0) : compensation de netteté de la luma après le dosage ;
  accentuation `image − flou 3 × 3` bornée sur 3 × 3 par l'écart à la référence temporelle (médiane de l'image et de
  ses 4 voisines recalées, calculée sur le GPU) et par le détail retiré (source − sortie dosée), pondérée par la
  texture de la référence (nulle sur les aplats). Chroma inchangée.
- Sortie : dosage en flottant à un seul arrondi, tramé ±1 code (`--restore-dither auto`, déterministe) ;
  `--restore-dither 8` pour un encodeur 8 bits. `--transfer` indique la fonction de transfert de la source (PQ,
  HLG ou SDR).
- Mémoire GPU : image découpée en tuiles égales d'au plus 640 px de côté (`--restore-tile`, 512 jusqu'à la 1.14.0),
  avec marge miroir, repli sur des tuiles plus petites au lieu d'un échec. Avec TensorRT, image entière.
- Déterministe : deux passes identiques (GPU non partagé avec un autre programme ; sinon, écarts d'un pas de la
  virgule fixe sur certaines images).
- Graphes : `<exe>/restore-models/<modèle>/r2_{flow,body}.ncnn.{param,bin}` (Vulkan) et `.onnx` (TensorRT) ;
  `--restore-model <dossier>` pour d'autres graphes. `--capabilities` liste les niveaux, tramages et graphes
  présents (`restore`).

## Accélération NVIDIA (TensorRT, 1.4.0)

Avec le plugin facultatif `mvo-rife-trt` ([dépôt muxiveo-plugins](https://github.com/Hydro74000/muxiveo-plugins)),
l'inférence RIFE passe par NVIDIA TensorRT for RTX sur les GPU Turing ou plus récents (Linux et Windows x86-64) ;
la compensation de mouvement, la conversion des couleurs et le reste du traitement restent en Vulkan.

```
muxiveo-rife --trt-plugin <dossier du plugin> [--trt-cache <dossier>] [--backend auto|vulkan|tensorrt] ...
```

- Les images passent de Vulkan à CUDA par des tampons partagés (`VK_KHR_external_memory_fd` / `_win32`,
  activées par un correctif de ncnn : voir UPSTREAM.md), sans copie par le processeur.
- Le moteur TensorRT d'un modèle est construit au premier usage puis mis en cache (`--trt-cache`, défaut :
  `~/.cache/muxiveo/trt-engines` ou `%LOCALAPPDATA%\Muxiveo\cache\trt-engines`), de même que les noyaux
  spécialisés pour chaque résolution. Le cache est validé par TensorRT (version, GPU, pilote).
- `auto` (défaut) : TensorRT si le plugin est présent et le GPU compatible, sinon Vulkan ; la ligne
  `info: inférence RIFE : …` donne le moteur retenu ou la raison du repli. Une erreur du plugin en cours de
  traitement bascule sur Vulkan pour la suite (une ligne `warning`) : le traitement n'échoue jamais à cause de lui.
  `tensorrt` : erreur (code 3) si TensorRT est indisponible.
- L'extension exécute ses propres poids : elle n'est utilisée que si les fichiers du modèle chargé sont ceux de
  `models.json`, livré à côté de l'exécutable (contrôle répété pour le réseau des grands mouvements).
- Modèles fournis par le plugin : `rife-v4.6`, `rife-v4.15`, `rife-v4.15-lite` et leurs variantes `--uhd` ;
  calcul fp16 (avec `--fp32`, inférence Vulkan).
- `--list-gpus` indique `trt_compatible` (Turing ou plus récent, pilote NVIDIA 575 ou plus récent), et avec
  `--trt-plugin`, `trt` et `trt_status` (plugin réellement utilisable).

## Cache optionnel des têtes ncnn (`--feature-cache`)

Désactivé par défaut. Sur les graphes compatibles v4.15 et Light, cette option conserve les caractéristiques des
deux images sources pour les sorties successives d'une même paire, en particulier à 23,976 → 59,94 et
24 → 60. Le graphe et la forme des tenseurs sont vérifiés ; les réseaux normal et à flux demi-résolution
ont des caches séparés. Chaque entrée est identifiée par sa source et son miroir. Les deux côtés restent
séparés sauf si leurs opérations, paramètres et poids décodés sont vérifiés identiques au chargement.
Dans ce cas, B qui devient A dans la paire suivante réutilise sa tête ; Ultra et TTA 2/4/8 bénéficient
aussi du partage entre sens temporels, avec des miroirs distincts. Un graphe inconnu ou des poids
différents conserve les caches séparés. v4.6 n'a pas ces têtes indépendantes et suit son calcul courant.

Une première inférence amorce l'allocateur. La réutilisation demande ensuite une mesure de mémoire fiable
et une réserve d'au moins 1 Gio et 20 % du budget GPU, en plus du coût estimé des têtes. Si la réserve
manque ou ne peut pas être mesurée, le moteur recalcule normalement. L'inférence TensorRT suit son
graphe courant. La ligne `info: cache des têtes ncnn` compte les
réutilisations effectives ; un compteur supplémentaire indique les partages entre branches lorsqu'ils
ont lieu. `--feature-cache-reserve <MiB>` permet d'augmenter la réserve minimale
(défaut : 1024), par exemple pour garder davantage de place à un encodeur GPU. Voir les
[mesures ciblées et décisions](docs/2026-10-10-performance-qualite.md).

## Optimisations du graphe (1.8.0)

Le [partage vérifié des têtes](docs/2026-10-11-partage-tetes.md) étend le cache
optionnel. La [fusion addition/activation](docs/2026-10-11-fusion-residuelle.md)
simplifie le calcul Vulkan de v4.6 et v4.15 en conservant l’arrondi intermédiaire.
Elle s’applique aussi aux autres modes compatibles, dont Ultra, avec ou sans cache.

Depuis la 1.16.0, le graphe ncnn est aussi réordonné au chargement, sans changer le modèle : les images sont
réduites avant d'être assemblées, les assemblages qui se suivent n'en font plus qu'un, les copies sans effet ou en
double disparaissent et le facteur par canal rejoint l'addition fusionnée. Un graphe inconnu est laissé tel quel.
Même calcul : en 32 bits, écart d'un code sur 1023 au plus ; en 16 bits, seuls les arrondis diffèrent. En Vulkan
4K ×2 (RTX 4070 Ti SUPER, cache des têtes actif), débit en hausse d'environ 12 à 20 % sur une scène calme et de 25 à
30 % sur des mouvements extrêmes. L'accélération TensorRT a ses propres graphes, allégés dans mvo-rife-trt 1.4.0.

Le moteur retire également les sorties de flux inutilisées lors du
chargement Vulkan : une déconvolution à 24 sorties suivie d'un PixelShuffle ×2
peut passer à 20 sorties si tous ses consommateurs ne lisent que les quatre
canaux de flux et le masque. Les coefficients et biais actifs sont conservés ;
les fichiers restent inchangés. Un graphe, une disposition de poids ou un usage
non reconnu garde son calcul natif. Cette transformation concerne aussi les
réseaux UHD, TTA, Light et Ultra compatibles. Limite connue : en hybride 4K ×2,5,
de rares valeurs peuvent varier d'un code 10 bits d'un rendu à l'autre (variation
déjà présente avant ces optimisations, localisée dans la reconstruction MC).

## TTA (`--tta 2|4|8`)

Moyenne de plusieurs inférences de la même trame intermédiaire : `2` ajoute le sens temporel inverse
(trames échangées, temps `1 - t`), `4` le miroir horizontal, `8` les miroirs vertical et double. Les sorties
sont remises à l'endroit puis moyennées en fp32 ; coût ×n, VRAM d'une seule inférence (une soumission par
variante). Lisse les petites erreurs d'estimation (léger flou là où les variantes divergent) ; sans effet sur
les erreurs d'appariement de motifs répétitifs (barreaux en panoramique), communes à toutes les variantes.

## Sortie stderr (lue par Muxiveo)

```
info: inférence RIFE : TensorRT, plugin 1.0.0 (TensorRT-RTX 1.6.1)
info: moteur hybrid | flux optique NVIDIA : actif | grands mouvements : RIFE flux demi-résolution au-delà de 16 px | sélecteur : appris (v4.15 MVO, Ultra)
info: 3832x1592 10 bits … | 24/1 -> 48/1 fps | modèle rife-v4.15-mvo1 | GPU … (fp16)
progress in=120 out=240 interpolated=119 scenes=1 static=0 fps=28.4
info: grands mouvements : 57 paire(s) sur 238
info: sélecteur : 238 image(s) avec le candidat flux NVIDIA
done in=240 out=480 interpolated=238 scenes=1 static=0 seconds=16.89 exit=0
```

Codes de sortie : `0` OK, `1` usage, `2` entrée invalide, `3` GPU/modèle, `4` E/S (pipe fermé),
`5` mémoire GPU (VRAM) insuffisante.
`--list-gpus` affiche les GPU en JSON (avec la mémoire de la carte et la disponibilité du flux optique NVIDIA).

En-têtes y4m et options numériques sont lus strictement (1.2.3) : jetons
entièrement numériques, dimensions de 1 à 32768 et au plus 2²⁸ échantillons de
luma (16384 × 16384), termes de cadence et rapport sortie/entrée sur 31 bits,
réels finis ; une entrée hors limites est refusée (code `2` pour le flux, `1`
pour une option) avant tout calcul.

Avec `-i` et `-o`, l'entrée et la sortie doivent désigner des fichiers distincts,
y compris à travers un lien symbolique ou un hardlink. Sinon, la commande est
refusée avec le code `1` avant toute écriture. Le pipeline Muxiveo utilise
`stdin → stdout` et conserve ce fonctionnement.

## Contrat avec Muxiveo (`--capabilities`, 1.7.0)

`muxiveo-rife --capabilities` écrit sur stdout, sans initialiser le GPU, un JSON : `contract` (flux y4m, règle du
nombre de trames, lignes `info` / `progress` / `done` sur stderr, codes de sortie ; incrémenté seulement à une
rupture), `version`, `options` reconnues, `engines`, `tta`, `backends`, `trt_abi`, `models` présents dans
`rife-models/`, `custom_layers` (couches propres au moteur admises dans `flownet.param`) et `selector` (`format`, `status` = `ok` ou raison, `families`). Muxiveo valide les réglages
d'après ces capacités.

Les préréglages proposés par Muxiveo (Rapide, Équilibré, Qualité, Ultra, Light : identifiants fixes, libellés
et règles d'interface dans l'application) prennent leur moteur, leur modèle et d'éventuels arguments
supplémentaires dans `presets.json` : un nouveau modèle ou réglage ne demande pas de release de Muxiveo.

## Build

Prérequis : CMake ≥ 3.20, compilateur C++17, Git (ncnn et glslang sont téléchargés au tag épinglé).
Aucun SDK Vulkan requis : ncnn charge le pilote dynamiquement (`NCNN_SIMPLEVK`).

```
cmake -S mvo-rife -B build/mvo-rife -G Ninja
cmake --build build/mvo-rife                     # copie aussi rife-models/selector.txt
python3 mvo-rife/scripts/fetch_models.py build/mvo-rife/rife-models
cmake --build build/mvo-rife --target graph_runner   # tests de couches (MUXIVEO_GRAPH_RUNNER=<chemin>, facultatif)
MUXIVEO_RIFE_BIN=build/mvo-rife/muxiveo-rife pytest mvo-rife/tests     # GPU Vulkan (llvmpipe accepté)
python3 mvo-rife/scripts/package.py linux-x86_64 build/mvo-rife/muxiveo-rife build/dist
```

Option : `-DMUXIVEO_RIFE_NCNN_SOURCE_DIR=<checkout ncnn>` pour compiler hors ligne.

Releases : Linux compilé dans `manylinux_2_28` (glibc ≥ 2.28, runtime C++ statique), macOS 12+ (arm64,
MoltenVK livré à côté du binaire), Windows x64 (runtime MSVC statique).

Publication : incrémenter `project()` du CMakeLists, pousser, puis le tag `mvo-rife-vX.Y.Z`. La CI
(`.github/workflows/mvo-rife.yml`) publie les archives (`manifest.json` : SHA-256 de chaque fichier, contrat,
modèles, préréglages) et ajoute la version au flux `mvo-rife.json` de la release `extensions-feed`. Une rupture
du contrat (incrément de `MUXIVEO_RIFE_CONTRACT`) n'est proposée qu'aux versions de Muxiveo qui la connaissent.

Les modèles (`models.json`, sha256 épinglés) sont cherchés dans `<dossier de l'exécutable>/rife-models/<nom>`
ou passés avec `-m <dossier>`. Préréglages Muxiveo (`presets.json` ; Ultra et Light ajoutent `--ultra` / `--uhd`) :

| Préréglage | Moteur | Modèle |
|---|---|---|
| Rapide | `rife` | `rife-v4.6` |
| Équilibré (défaut) | `hybrid` | `rife-v4.6` |
| Qualité | `hybrid` | `rife-v4.15-mvo2` |
| Ultra | `hybrid` + `--ultra` | `rife-v4.15-mvo2` |
| Light (petites cartes graphiques) | `rife` + `--uhd` | `rife-v4.15-lite` |

Choix issus d'un banc de 17 modèles sur 4 contenus (v4.6 : meilleur VMAF moyen, débit le plus élevé, VRAM la
plus basse ; v4.15-lite + `--uhd` : configuration la plus sobre, 1,7 Go en 4K), puis du banc des motifs
répétitifs (hybride + v4.15 : meilleur résultat ; v4.25 / v4.26 sans gain sur ces contenus).

Provenance du code et procédure de mise à jour : [UPSTREAM.md](UPSTREAM.md).
