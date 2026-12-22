// Netteté (--sharpen k) : accentue la luma de chaque trame produite, recopiée ou interpolée, juste avant l'écriture.
// y' = clamp(y + k · w · d, min 3×3, max 3×3) sur les codes, d = y − G(y, σ 1,0), w = structure du tenseur rapportée au
// grain mesuré de l'image ; garde HDR sur le maxRGB (voir shaders/sharpen_apply.comp). U et V inchangés.
#pragma once
#include <cstdint>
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

    bool init(ncnn::VulkanDevice* device, const FrameFormat& fmt, const ColorParams& color, double strength, std::string& error);
    // src et dst : trames complètes (padded_frame_bytes), distinctes ; src n'est jamais modifiée.
    bool process(const uint8_t* src, uint8_t* dst, std::string& error);

private:
    ncnn::Pipeline* make_pipeline(const char* data, int size, int lx, int ly);
    bool record(ncnn::VkCompute& cmd, const ncnn::VkMat& raw);

    ncnn::VulkanDevice* vkdev = nullptr;
    ncnn::VkBlobAllocator* blobs = nullptr;
    ncnn::VkStagingAllocator* host = nullptr;
    ncnn::Option opt;
    FrameFormat fmt;
    ColorParams color;
    float strength = 0.f;
    int band = 0;
    ncnn::Pipeline *p_blur = nullptr, *p_tensor = nullptr, *p_hist = nullptr, *p_sigma = nullptr, *p_maxrgb = nullptr,
                   *p_apply = nullptr;
    ncnn::VkMat in_host, out_host;               // tampons visibles du CPU
    ncnn::VkMat tmp, g1, tensor, maxrgb, hist, sigma;
};

// Réduction unique 10 → 8 bits d'une trame 4:2:0 (--output-depth 8), après tous les traitements. Un code issu d'une
// montée 8 → 10 bits de FFmpeg est rendu exactement ; sinon bruit triangulaire ±1 code 8 bits et arrondi au plus proche,
// déterministes (rang de la trame et de l'échantillon). Plage limitée : codes réservés 0 et 255 jamais créés.
void reduce_to_8bit(const uint8_t* src, uint8_t* dst, const FrameFormat& fmt, bool full_range, int64_t frame);
