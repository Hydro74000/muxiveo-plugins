// Netteté (--sharpen k) : accentue la luma de chaque trame produite, recopiée ou interpolée, juste avant l'écriture.
// y' = clamp(y + k · w · d, min 3×3, max 3×3) sur les codes, d = y − G(y, σ 1,0), w = structure du tenseur rapportée au
// grain mesuré de l'image ; garde HDR sur le maxRGB (voir shaders/sharpen_apply.comp). U et V inchangés.
#pragma once
#include <cstdint>
#include <mutex>
#include <string>

#include "allocator.h"
#include "command.h"
#include "engine.h"
#include "gpu.h"
#include "option.h"
#include "pipeline.h"
#include "y4m.h"

class SharpenStage
{
public:
    SharpenStage() = default;
    ~SharpenStage();
    SharpenStage(const SharpenStage&) = delete;
    SharpenStage& operator=(const SharpenStage&) = delete;

    bool init(ncnn::VulkanDevice* device, const FrameFormat& fmt, const ColorParams& color, double strength, double top,
              double relief, bool pq, std::string& error);
    // src et dst : trames complètes (padded_frame_bytes), distinctes ; src n'est jamais modifiée.
    bool process(const uint8_t* src, uint8_t* dst, std::string& error);

    // Trame déjà sur ce GPU (image interpolée, trame source envoyée) : ajoute les passes à `cmd`, luma accentuée écrite dans `dst`, sans
    // aller-retour par la mémoire centrale. Tampons de travail partagés avec process() : garder `lock()` de
    // l'enregistrement jusqu'à la fin de l'exécution de `cmd`.
    std::unique_lock<std::mutex> lock() { return std::unique_lock<std::mutex>(busy); }
    // `detail` : relevé de cette trame (detail_words mots), écrit si demandé. `before` et `after` : relevés des deux trames
    // d'origine d'une image interpolée à l'instant t ; la force suit alors leur détail. `dst` vide : relevé seul.
    void record(ncnn::VkCompute& cmd, const ncnn::VkMat& raw, const ncnn::VkMat& dst, const ncnn::VkMat* detail = nullptr,
                const ncnn::VkMat* before = nullptr, const ncnn::VkMat* after = nullptr, float t = 0.5f);
    bool adaptive() const { return top > strength; }
    int detail_words() const { return 1 + 17 * blocks(); }

private:
    int blocks() const { return ((fmt.width + 15) / 16) * ((fmt.height + 15) / 16); }
    ncnn::Pipeline* make_pipeline(const char* data, int size, int lx, int ly);

    std::mutex busy;

    ncnn::VulkanDevice* vkdev = nullptr;
    ncnn::VkBlobAllocator* blobs = nullptr;
    ncnn::VkStagingAllocator* host = nullptr;
    ncnn::Option opt;
    FrameFormat fmt;
    ColorParams color;
    float strength = 0.f, top = 0.f, relief = 0.f, light0 = 0.f, light1 = 0.f;
    int band = 0;
    ncnn::Pipeline *p_blur = nullptr, *p_tensor = nullptr, *p_weight = nullptr, *p_force = nullptr, *p_hist = nullptr,
                   *p_sigma = nullptr, *p_maxrgb = nullptr, *p_apply = nullptr, *p_relief = nullptr;
    ncnn::VkMat out_host;                        // tampon visible du CPU
    ncnn::VkMat g1, tensor, weights, maxrgb, hist, sigma, force_tmp, force, own, relief_a, relief_b;
};

// Profondeur de travail (--work-depth 16) : trame 10 bits 4:2:0 montée en 16 bits sur place, avant tous les traitements.
void raise_to_16bit(uint8_t* frame, const FrameFormat& from, bool full_range);

// Réduction unique d'une trame 4:2:0 (16 ou 10 bits) à `depth` bits, après tous les traitements. Un code que la montée
// peut produire est rendu exactement ; sinon arrondi tramé déterministe (rang de la trame et de l'échantillon) : bruit
// triangulaire ±1 code en 8 bits, uniforme ±½ code en 10 bits. Plage limitée : codes réservés jamais créés.
void reduce_depth(const uint8_t* src, uint8_t* dst, const FrameFormat& from, int depth, bool full_range, int64_t frame);
