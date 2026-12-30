/* SPDX-License-Identifier: LGPL-2.1-or-later */
#pragma once
#include <stddef.h>
#include <stdint.h>
/* Paramètres codés d'une couche HEVC, lus dans son SPS par le décodeur (get_format). */
struct fel_video_layer { int profile, level, width, height, pixel_format; };
/* device : AVHWDeviceContext Vulkan. 1 si le pilote annonce le décodage de cette couche vers des images
 * que le rendu peut lire ; sinon 0 et reason. L'annonce ne dispense jamais de la sonde. */
int fel_video_supported(const void *device, const struct fel_video_layer *layer, char *reason, size_t size);
/* Mémoire vidéo encore allouable par ce processus (VK_EXT_memory_budget), -1 si inconnue. */
int64_t fel_video_free_memory(const void *device);
/* 1 si le périphérique logique est perdu ; attend la fin des travaux : aucun autre fil ne doit l'utiliser. */
int fel_video_device_lost(const void *device);
