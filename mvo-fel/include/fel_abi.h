/* SPDX-License-Identifier: LGPL-2.1-or-later */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef _WIN32
#define MVO_FEL_EXPORT __declspec(dllexport)
#else
#define MVO_FEL_EXPORT __attribute__((visibility("default")))
#endif
#define MVO_FEL_ABI 1u
#ifdef __cplusplus
extern "C" {
#endif
typedef struct mvo_fel_context mvo_fel_context;
/* Le callback consomme le tampon avant son retour : 0 succès, sinon pipe fermé.
 * Appelé sur le thread de run ; aucun autre appel concurrent hormis cancel.
 * destroy ne doit être appelé qu'après la fin de run. Les chemins sont UTF-8. */
typedef int (*mvo_fel_write)(void *, const uint8_t *, size_t);
typedef void (*mvo_fel_progress)(void *, int64_t);
enum mvo_fel_status {
    MVO_FEL_OK=0, MVO_FEL_ERROR=1, MVO_FEL_OUTPUT_CLOSED=2,
    MVO_FEL_CANCELLED=3, MVO_FEL_INPUT_ERROR=4,
    /* 5 : fin de flux du transport direct. 6 : rendu seulement après mvo_fel_set_decode_failure_status. */
    MVO_FEL_DECODE_FAILED=6
};
/* INPUT_ERROR : lecture/ouverture de la source, sans reprise FEL vers BL. */
/* classification d'un NAL RPU original : -1 invalide, 0 sans EL,
 * 1 FEL, 2 MEL, 3 P7 réutilisant le mapping précédent. */
MVO_FEL_EXPORT uint32_t mvo_fel_abi_version(void);
MVO_FEL_EXPORT const char *mvo_fel_capabilities(void);
MVO_FEL_EXPORT int mvo_fel_classify(const uint8_t *nal, size_t size);
MVO_FEL_EXPORT mvo_fel_context *mvo_fel_create(const char *source, int stream,
    int threads, int fps_num, int fps_den);
/* Extensions additives ABI 1 ; disponibles si capabilities.device_selection vaut 1.
 * devices : taille nécessaire, NUL compris ; 0 en cas d'erreur d'énumération.
 * set_device avant run uniquement : "auto", "cpu" ou UUID Vulkan hexadécimal. */
MVO_FEL_EXPORT size_t mvo_fel_devices(char *buffer, size_t capacity);
/* Extension additive ABI 1 (capabilities.device_features) : même liste que mvo_fel_devices,
 * enrichie des fonctionnalités annoncées (float64 : double natif, requis par les précisions
 * exacte et standard). La liste historique garde ses clés pour les appelants antérieurs. */
MVO_FEL_EXPORT size_t mvo_fel_devices_features(char *buffer, size_t capacity);
MVO_FEL_EXPORT int mvo_fel_set_device(mvo_fel_context *, const char *device);
MVO_FEL_EXPORT const char *mvo_fel_backend(const mvo_fel_context *);
/* Extension additive ABI 1 ; disponible si capabilities.seek vaut 1. Avant run
 * uniquement : première image produite à start_us du début du fichier (sémantique
 * -ss d'entrée de FFmpeg), horodatages de sortie relatifs à ce point. */
MVO_FEL_EXPORT int mvo_fel_set_start(mvo_fel_context *, int64_t start_us);
/* Extension additive ABI 1 ; formats listés par capabilities.output_formats. Avant run :
 * gbrp16le (défaut, RGB PQ), ou Y'CbCr BT.2020nc limité 4:2:0 yuv420p16le / yuv420p10le /
 * yuv420p, sous-échantillonné au point chroma (noms FFmpeg : left, topleft...) et quantifié
 * avec le tramage déterministe demandé (none, ordered, blue ; capabilities.dithers). */
/* Extension additive ABI 1 ; modes listés par capabilities.timestamps. Avant run :
 * "source" (défaut) garde les PTS de la piste ; "zero" les rend relatifs à la première
 * image produite, comme FFmpeg le fait à l'entrée d'un NUT (alimentation directe d'un
 * encodeur sans étage FFmpeg intermédiaire). */
/* Extension additive ABI 1 ; capabilities.crop. Avant run : marges paires retirées des
 * images Y'CbCr produites (pas du RGB), la grille chroma restant celle de la source. */
MVO_FEL_EXPORT int mvo_fel_set_crop(mvo_fel_context *, int left, int top, int right, int bottom);
MVO_FEL_EXPORT int mvo_fel_set_timestamps(mvo_fel_context *, const char *mode);
/* Extension additive ABI 1 ; modes listés par capabilities.precision. Avant run, rendu GPU :
 * "fast" (défaut, shader float32 Muxiveo, tous GPU), "standard" (hybride borné, ≤ 1 code 16 bits du CPU)
 * ou "exact" (double natif, classement certifié : identique au CPU). Les deux derniers exigent un GPU calculant en double
 * (devices : float64) ; sinon le rendu passe sur CPU (référence certifiée). */
MVO_FEL_EXPORT int mvo_fel_set_precision(mvo_fel_context *, const char *mode);
/* Extension additive ABI 1 (capacité render_workers : [min, max]) : images en vol du rendu GPU, une
 * par fil et par contexte sur le même périphérique (2 par défaut). Avant run ; sans effet en CPU. */
MVO_FEL_EXPORT int mvo_fel_set_render_workers(mvo_fel_context *, int count);
/* Extension additive ABI 1 (capacité frame_statistics) : statistiques de chaque image produite
 * (fenêtre encodée, RGB reconstruit : maxRGB, luminance, maxima par canal) et histogramme de maxRGB
 * de chaque plan Dolby Vision, en JSON Lines UTF-8 dans path. Avant mvo_fel_run / mvo_fel_run_fd ;
 * refusé en transport direct (mvo_fel_next_layers). Format : docs/statistiques-image.md. */
MVO_FEL_EXPORT int mvo_fel_set_frame_statistics(mvo_fel_context *, const char *path);
/* Extension additive ABI 1 (capacité layers : ["base", "mapped", "reconstructed"]) : couche
 * produite, avant run. "reconstructed" (défaut) : image reconstruite (RPU + EL) ; "base" : couche
 * de base lue comme un signal HDR10 BT.2020 PQ (RPU identité ; le RPU éventuel ne fournit que la
 * zone active L5 et les plans), toute piste HEVC ; "mapped" : couche de base passée par les courbes
 * du RPU de chaque image, résiduel désactivé (lecture Dolby Vision sans EL), sources Dolby Vision.
 * L'EL n'est décodée que pour "reconstructed". Refusées (base, mapped) en transport direct. */
MVO_FEL_EXPORT int mvo_fel_set_layer(mvo_fel_context *, const char *layer);
/* Extension additive ABI 1 (capacité measure : mêmes couches) : couche choisie et mesure seule,
 * aucune image produite ; mvo_fel_run accepte alors un callback d'écriture nul. Avant run, avec
 * mvo_fel_set_frame_statistics (obligatoire). Sortie RGB pleine image imposée : set_output Y'CbCr
 * et set_crop refusés. Refusée en transport direct. */
MVO_FEL_EXPORT int mvo_fel_set_measure(mvo_fel_context *, const char *layer);
/* Extension additive ABI 1 (capacité measure_sampling : ["all", "keyframes"]) : échantillonnage de la
 * mesure, avant run. "keyframes" : seules les images clés (IRAP) sont décodées et mesurées (mesure rapide,
 * environ une image par seconde) ; mesure seule de la couche base ou mapped, source en conteneur
 * (horodatages) ; chaque ligne de statistiques porte son horodatage (time_s) et le callback de progression
 * reçoit la position dans le flux (images) au lieu du nombre d'images mesurées. */
MVO_FEL_EXPORT int mvo_fel_set_measure_sampling(mvo_fel_context *, const char *mode);
/* Extension additive ABI 1 (capacité capture : ["pair"]) : session de capture (FEL Analyzer). Après
 * mvo_fel_create et les réglages (set_output Y'CbCr obligatoire, set_device, set_precision, set_crop),
 * sans run : le premier appel ouvre la source, les décodeurs et le GPU, conservés jusqu'à destroy.
 * capture_frame_size : octets d'une image produite (0 en cas d'erreur, voir mvo_fel_error).
 * capture_pair : positionnement à start_us (sémantique set_start), décodage unique BL/EL/RPU puis, pour
 * chacune des count images suivantes, l'image reconstruite puis la couche mapped (même image, résiduel
 * désactivé : mêmes octets que set_layer("mapped")), plans contigus, dans buffer (au moins
 * 2 × count × capture_frame_size octets). Appels successifs sur un seul thread ; cancel est définitif. */
MVO_FEL_EXPORT size_t mvo_fel_capture_frame_size(mvo_fel_context *);
MVO_FEL_EXPORT int mvo_fel_capture_pair(mvo_fel_context *, int64_t start_us, int count, uint8_t *buffer,
    size_t capacity);
/* Extensions additives ABI 1 (capacités decoders, decode_guarantees, decode_failure_status), avant run.
 * set_decoder : décodeur des couches, "auto" (défaut), "cpu" ou "vulkan" (Vulkan Video) ; device ne désigne que
 * le rendu. set_decode_guarantee : "g0" décodage CPU ; "g1" (défaut) décodeur GPU retenu seulement si 2 × 48
 * images par couche sont identiques au CPU ; "g1+" (sessions de capture, sinon comme g1) : en plus, chaque
 * demande est comparée à une session décodée sur CPU, dont le résultat est livré au moindre écart. Le décodage
 * CPU demandé par "g0", "cpu" ou MVO_FEL_DECODE=cpu n'est jamais levé.
 * set_decode_failure_status(1) : un échec du décodage GPU après la sonde, du rendu d'une image décodée sur GPU
 * (mémoire vidéo partagée avec le décodeur), ou la perte du périphérique Vulkan, rend MVO_FEL_DECODE_FAILED au lieu de MVO_FEL_ERROR : relancer le travail entier en "g0" (sur un autre
 * périphérique de rendu si device_lost), sorties partielles jetées.
 * last_status : statut du dernier appel (cause d'un capture_frame_size nul).
 * mvo_fel_statistics donne le décodage effectif : decoder, decode_level, decode_note, device_lost. */
MVO_FEL_EXPORT int mvo_fel_set_decoder(mvo_fel_context *, const char *decoder);
MVO_FEL_EXPORT int mvo_fel_set_decode_guarantee(mvo_fel_context *, const char *level);
MVO_FEL_EXPORT int mvo_fel_set_decode_failure_status(mvo_fel_context *, int enabled);
MVO_FEL_EXPORT int mvo_fel_last_status(const mvo_fel_context *);
MVO_FEL_EXPORT int mvo_fel_set_output(mvo_fel_context *, const char *pixel_format,
    const char *chroma_location, const char *dither);
/* Mesures locales après run ; pipe_s est inclus dans nut_s. */
MVO_FEL_EXPORT const char *mvo_fel_statistics(mvo_fel_context *);
MVO_FEL_EXPORT int mvo_fel_run(mvo_fel_context *, mvo_fel_write, mvo_fel_progress, void *);
/* Extension additive ABI 1 ; disponible si capabilities.fd_output vaut 1. Écrit le NUT
 * directement sur un descripteur POSIX ou un HANDLE Windows (pipe), sans callback ni
 * copie de l'hôte. Le descripteur reste à l'appelant. SIGPIPE est bloqué sur le thread
 * appelant pendant l'appel : un aval fermé rend MVO_FEL_OUTPUT_CLOSED. */
MVO_FEL_EXPORT int mvo_fel_run_fd(mvo_fel_context *, intptr_t fd, mvo_fel_progress, void *);
MVO_FEL_EXPORT void mvo_fel_cancel(mvo_fel_context *);
/* Erreur valide jusqu'à destroy, à consulter après run uniquement. */
MVO_FEL_EXPORT const char *mvo_fel_error(const mvo_fel_context *);
MVO_FEL_EXPORT void mvo_fel_destroy(mvo_fel_context *);
#ifdef __cplusplus
}
#endif
