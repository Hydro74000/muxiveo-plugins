/* SPDX-License-Identifier: MIT */
/* MVO-OCR : reconnaissance de lignes de sous-titres image. Contrat : docs/ocr-abi.md. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef _WIN32
#define MVO_OCR_EXPORT __declspec(dllexport)
#else
#define MVO_OCR_EXPORT __attribute__((visibility("default")))
#endif
#define MVO_OCR_ABI 1u
#define MVO_OCR_MAX_BATCH 64
#define MVO_OCR_MAX_WIDTH 4096
#ifdef __cplusplus
extern "C" {
#endif
typedef struct mvo_ocr_engine mvo_ocr_engine;
enum mvo_ocr_status {
    MVO_OCR_OK = 0, MVO_OCR_ERROR = 1, MVO_OCR_INPUT_ERROR = 2, MVO_OCR_UNAVAILABLE = 3, MVO_OCR_CANCELLED = 4
};
MVO_OCR_EXPORT uint32_t mvo_ocr_abi_version(void);
/* JSON statique : version, prétraitement attendu, limites, révisions des moteurs. */
MVO_OCR_EXPORT const char *mvo_ocr_capabilities(void);
/* data_dir : dossier du paquet (routes.json, models/, tessdata/), UTF-8 ; threads <= 0 : automatique.
 * Rend NULL seulement faute de mémoire ; sinon consulter mvo_ocr_error (vide = moteur prêt). */
MVO_OCR_EXPORT mvo_ocr_engine *mvo_ocr_open(const char *data_dir, int threads);
/* Langues reconnues (clé ISO 639-2/T → modèle), JSON valide jusqu'à close. */
MVO_OCR_EXPORT const char *mvo_ocr_routes(const mvo_ocr_engine *);
/* count lignes (1 à MVO_OCR_MAX_BATCH) de height lignes de pixels, widths[i] colonnes (1 à MVO_OCR_MAX_WIDTH),
 * niveaux de gris 8 bits contigus, texte clair sur fond noir. Un appel à la fois par moteur (sinon MVO_OCR_ERROR
 * sans message). */
MVO_OCR_EXPORT int mvo_ocr_recognize(mvo_ocr_engine *, const char *language, int count,
    const uint8_t *const *lines, const int32_t *widths, int32_t height);
/* Résultat du dernier appel réussi : tableau JSON, valide jusqu'à l'appel suivant ou close. */
MVO_OCR_EXPORT const char *mvo_ocr_result(const mvo_ocr_engine *);
/* Dernière erreur (UTF-8, français), valide jusqu'à l'appel suivant ou close. */
MVO_OCR_EXPORT const char *mvo_ocr_error(const mvo_ocr_engine *);
/* Depuis n'importe quel fil : l'appel en cours rend MVO_OCR_CANCELLED au plus tôt ; sans effet sur les suivants. */
MVO_OCR_EXPORT void mvo_ocr_cancel(mvo_ocr_engine *);
MVO_OCR_EXPORT void mvo_ocr_close(mvo_ocr_engine *);
#ifdef __cplusplus
}
#endif
