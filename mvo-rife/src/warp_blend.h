// Couches des modèles « -mvo2 » et suivants.
// mvo.WarpBlend : fin de réseau, deux déformations et leur mélange en une passe.
// mvo.Clamp : image bornée à [0, 1] à l'entrée du réseau, comme à l'apprentissage.
#ifndef MUXIVEO_WARP_BLEND_H
#define MUXIVEO_WARP_BLEND_H
#include "layer.h"

ncnn::Layer* WarpBlend_layer_creator(void* userdata);
ncnn::Layer* Clamp_layer_creator(void* userdata);
#endif
