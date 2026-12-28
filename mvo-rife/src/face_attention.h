// Attention du réseau des visages (couche SDPA des graphes) : remplace celle de ncnn, dont la variante 16 bits à matrices
// coopératives rend des valeurs non finies sur ces graphes.
#pragma once
#include "layer.h"

ncnn::Layer* FaceAttention_layer_creator(void* userdata);
