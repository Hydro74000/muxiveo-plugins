// Couches des modèles « -mvo2 » et suivants.
// mvo.WarpBlend : fin de réseau, deux déformations et leur mélange en une passe.
// mvo.Clamp : image bornée à [0, 1] à l'entrée du réseau, comme à l'apprentissage.
#ifndef MUXIVEO_WARP_BLEND_H
#define MUXIVEO_WARP_BLEND_H
#include "layer.h"

ncnn::Layer* WarpBlend_layer_creator(void* userdata);
// Instant (0 : première image, 1 : seconde) des prochaines mvo.WarpBlend enregistrées par ce fil. Là où les deux
// images déformées se contredisent, le mélange penche vers la plus proche dans le temps ; 0,5 (défaut) : aucune.
// `visible` : colonnes puis lignes (première, dernière) de l'image sans son remplissage ; nul : tout le tampon.
void set_warp_blend_time(float t, const int* visible = nullptr);
ncnn::Layer* Clamp_layer_creator(void* userdata);
#endif
