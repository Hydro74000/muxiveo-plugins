#include "sharpen.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "restore_auto.h"

#include "sharpen_apply.comp.hex.h"
#include "sharpen_blur.comp.hex.h"
#include "sharpen_hist.comp.hex.h"
#include "sharpen_maxrgb.comp.hex.h"
#include "sharpen_sigma.comp.hex.h"
#include "sharpen_tensor.comp.hex.h"

namespace
{
const int BAND_ROWS = 512;   // image traitée par bandes : mémoire de travail indépendante de la hauteur ; multiple de 4
                             // (bande alignée sur un mot de 32 bits, quelle que soit la largeur)
const int BLUR_RADIUS = 4;   // σ 1,0
const int TENSOR_RADIUS = 8; // σ 2,0

ncnn::VkMat extent(int w, int h)
{
    ncnn::VkMat d;
    d.w = w;
    d.h = h;
    d.c = 1;
    return d;
}

struct Rows
{
    int first, count;
};

// lignes [first − margin, first + count + margin[ ramenées à l'image
Rows widen(Rows r, int margin, int h)
{
    const int a = std::max(0, r.first - margin), b = std::min(h, r.first + r.count + margin);
    return {a, b - a};
}

inline uint64_t mix64(uint64_t z)
{
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
}  // namespace

SharpenStage::~SharpenStage()
{
    for (ncnn::Pipeline* p : {p_blur, p_tensor, p_hist, p_sigma, p_maxrgb, p_apply})
        delete p;
    for (ncnn::VkMat* m : {&in_host, &out_host, &tmp, &g1, &tensor, &maxrgb, &hist, &sigma})
        m->release();
    delete blobs;
    delete host;
}

ncnn::Pipeline* SharpenStage::make_pipeline(const char* data, int size, int lx, int ly)
{
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(data, size, opt, spirv) != 0)
        return nullptr;
    ncnn::Pipeline* p = new ncnn::Pipeline(vkdev);
    p->set_optimal_local_size_xyz(lx, ly, 1);
    if (p->create(spirv.data(), spirv.size() * 4, std::vector<ncnn::vk_specialization_type>()) != 0)
    {
        delete p;
        return nullptr;
    }
    return p;
}

bool SharpenStage::init(ncnn::VulkanDevice* device, const FrameFormat& f, const ColorParams& c, double k, std::string& error)
{
    vkdev = device;
    fmt = f;
    color = c;
    strength = (float)k;
    opt.use_vulkan_compute = true;
    opt.use_fp16_packed = opt.use_fp16_storage = opt.use_fp16_arithmetic = opt.use_int8_storage = false;
    blobs = new ncnn::VkBlobAllocator(vkdev);
    host = new ncnn::VkStagingAllocator(vkdev);
    opt.blob_vkallocator = opt.workspace_vkallocator = blobs;
    opt.staging_vkallocator = host;

    p_blur = make_pipeline(sharpen_blur_comp_data, sizeof(sharpen_blur_comp_data), 8, 8);
    p_tensor = make_pipeline(sharpen_tensor_comp_data, sizeof(sharpen_tensor_comp_data), 8, 8);
    p_hist = make_pipeline(sharpen_hist_comp_data, sizeof(sharpen_hist_comp_data), 16, 16);
    p_sigma = make_pipeline(sharpen_sigma_comp_data, sizeof(sharpen_sigma_comp_data), 1, 1);
    p_maxrgb = make_pipeline(sharpen_maxrgb_comp_data, sizeof(sharpen_maxrgb_comp_data), 8, 8);
    p_apply = make_pipeline(sharpen_apply_comp_data, sizeof(sharpen_apply_comp_data), 8, 8);
    if (!p_blur || !p_tensor || !p_hist || !p_sigma || !p_maxrgb || !p_apply)
    {
        error = "compilation des shaders de netteté impossible";
        return false;
    }

    const int words = (int)(fmt.padded_frame_bytes() / 4);
    const int w = fmt.width, h = fmt.height;
    band = std::min(BAND_ROWS, h);
    auto rows = [&](int margin) { return std::min(h, band + 2 * margin); };
    in_host.create(words, (size_t)4u, 1, host);
    out_host.create(words, (size_t)4u, 1, host);
    tmp.create(w * rows(TENSOR_RADIUS + 1 + BLUR_RADIUS), (size_t)4u, 1, blobs);
    g1.create(w * rows(TENSOR_RADIUS + 1), (size_t)4u, 1, blobs);
    tensor.create(w * rows(TENSOR_RADIUS) * 3, (size_t)4u, 1, blobs);
    maxrgb.create(w * rows(1), (size_t)4u, 1, blobs);
    hist.create(512, (size_t)4u, 1, blobs);
    sigma.create(4, (size_t)4u, 1, blobs);
    for (const ncnn::VkMat* m : {&in_host, &out_host, &tmp, &g1, &tensor, &maxrgb, &hist, &sigma})
        if (m->empty())
        {
            error = "mémoire GPU insuffisante pour la netteté";
            return false;
        }
    if (!in_host.mapped_ptr() || !out_host.mapped_ptr())
    {
        error = "tampons de netteté inaccessibles au processeur";
        return false;
    }
    return true;
}

bool SharpenStage::record(ncnn::VkCompute& cmd, const ncnn::VkMat& raw)
{
    using Constants = std::vector<ncnn::vk_constant_type>;
    const int w = fmt.width, h = fmt.height;
    const int bytes = fmt.bytes_per_sample;
    const float shift = (float)(1 << (fmt.bit_depth - 8));
    const float maxcode = (float)((1 << fmt.bit_depth) - 1);
    // mêmes constantes que FrameStatsWriter::measure
    const float y_off = color.full_range ? 0.f : 16.f * shift;
    const float y_scale = color.full_range ? 1.f / maxcode : 1.f / (219.f * shift);
    const float c_off = color.full_range ? (float)(1 << (fmt.bit_depth - 1)) : 128.f * shift;
    const float c_scale = color.full_range ? 1.f / maxcode : 1.f / (224.f * shift);
    const int mode_x = fmt.sub_x == 1 ? 0 : (color.siting == ChromaSiting::Center ? 2 : 1);
    const int mode_y = fmt.sub_y == 1 ? 0 : (color.siting == ChromaSiting::TopLeft ? 1 : 2);
    const float s = (color.full_range ? maxcode : 219.f * shift) / 876.f;  // échelle des seuils absolus

    auto sigma_pass = [&](int mode) {
        Constants k(4);
        k[0].i = mode;
        k[1].i = w >= 3 && h >= 3 ? (w - 2) * (h - 2) : 0;
        k[2].f = s / 8.f;
        k[3].f = s;
        cmd.record_pipeline(p_sigma, {hist, sigma}, k, extent(1, 1));
    };
    sigma_pass(0);
    {
        Constants k(4);
        k[0].i = w;
        k[1].i = h;
        k[2].i = bytes;
        k[3].f = s / 8.f;
        cmd.record_pipeline(p_hist, {raw, hist}, k, extent((w + 3) / 4, (h + 3) / 4));
    }
    sigma_pass(1);

    for (int y = 0; y < h; y += band)
    {
        const Rows out{y, std::min(band, h - y)};
        const Rows rt = widen(out, TENSOR_RADIUS, h), rg = widen(out, TENSOR_RADIUS + 1, h),
                   rb = widen(out, TENSOR_RADIUS + 1 + BLUR_RADIUS, h), rm = widen(out, 1, h);
        for (int dir = 0; dir < 2; dir++)
        {
            const Rows& dst = dir == 0 ? rb : rg;
            Constants k(7);
            k[0].i = w;
            k[1].i = h;
            k[2].i = bytes;
            k[3].i = dir;
            k[4].i = rb.first;
            k[5].i = dst.first;
            k[6].i = dst.count;
            // premier passage : la source flottante n'est pas lue (tampon quelconque distinct de la destination)
            cmd.record_pipeline(p_blur, {raw, dir == 0 ? g1 : tmp, dir == 0 ? tmp : g1}, k, extent(w, dst.count));
        }
        {
            Constants k(5);
            k[0].i = w;
            k[1].i = h;
            k[2].i = rg.first;
            k[3].i = rt.first;
            k[4].i = rt.count;
            cmd.record_pipeline(p_tensor, {g1, tensor}, k, extent(w, rt.count));
        }
        {
            Constants k(15);
            k[0].i = w;
            k[1].i = h;
            k[2].i = fmt.chroma_width();
            k[3].i = fmt.chroma_height();
            k[4].i = bytes;
            k[5].i = mode_x;
            k[6].i = mode_y;
            k[7].i = rm.first;
            k[8].i = rm.count;
            k[9].f = y_off;
            k[10].f = y_scale;
            k[11].f = c_off;
            k[12].f = c_scale;
            k[13].f = color.kr;
            k[14].f = color.kb;
            cmd.record_pipeline(p_maxrgb, {raw, maxrgb}, k, extent(w, rm.count));
        }
        const int per_word = 4 / bytes;
        const int64_t first = (int64_t)out.first * w / per_word,
                      last = ((int64_t)(out.first + out.count) * w + per_word - 1) / per_word;
        const int dispatch_w = std::max(1, (w + per_word - 1) / per_word);
        Constants k(22);
        k[0].i = w;
        k[1].i = h;
        k[2].i = fmt.chroma_width();
        k[3].i = fmt.chroma_height();
        k[4].i = bytes;
        k[5].i = mode_x;
        k[6].i = mode_y;
        k[7].i = out.first;
        k[8].i = out.count;
        k[9].i = rg.first;
        k[10].i = rt.first;
        k[11].i = rm.first;
        k[12].i = dispatch_w;
        k[13].f = y_off;
        k[14].f = y_scale;
        k[15].f = c_off;
        k[16].f = c_scale;
        k[17].f = color.kr;
        k[18].f = color.kb;
        k[19].f = strength;
        k[20].f = s;
        k[21].f = maxcode;
        cmd.record_pipeline(p_apply, {raw, g1, tensor, maxrgb, sigma, out_host}, k,
                            extent(dispatch_w, (int)((last - first + dispatch_w - 1) / dispatch_w)));
    }
    return true;
}

bool SharpenStage::process(const uint8_t* src, uint8_t* dst, std::string& error)
{
    std::memcpy(in_host.mapped_ptr(), src, fmt.frame_bytes());
    host->flush(in_host.data);
    ncnn::VkCompute cmd(vkdev);
    ncnn::VkMat raw;
    cmd.record_clone(in_host, raw, opt);
    if (raw.empty())
    {
        error = "mémoire GPU insuffisante pour la netteté";
        return false;
    }
    // transfert soumis à part : dans la même soumission, l'histogramme de la toute première trame lisait des zéros
    // (pilote NVIDIA, malgré la barrière transfert → calcul de ncnn), d'où un résultat variable d'une exécution à l'autre
    if (cmd.submit_and_wait() != 0)
    {
        error = "échec du transfert vers le GPU (netteté)";
        return false;
    }
    cmd.reset();
    record(cmd, raw);
    if (cmd.submit_and_wait() != 0)
    {
        error = "échec d'exécution GPU (netteté)";
        return false;
    }
    host->invalidate(out_host.data);
    const size_t luma = (size_t)fmt.luma_samples() * fmt.bytes_per_sample;
    std::memcpy(dst, out_host.mapped_ptr(), luma);
    std::memcpy(dst + luma, src + luma, fmt.frame_bytes() - luma);
    return true;
}

void reduce_to_8bit(const uint8_t* src, uint8_t* dst, const FrameFormat& fmt, bool full_range, int64_t frame)
{
    const size_t n = (size_t)fmt.total_samples(), luma = (size_t)fmt.luma_samples();
    const float lo = full_range ? 0.f : 1.f, hi = full_range ? 255.f : 254.f;
    const size_t BLOCK = 65536;
    // sel : bruit indépendant de celui du dosage de MVO-R2 (même mélangeur, mêmes rangs)
    const uint64_t key = ((uint64_t)frame << 40) ^ 0xD1B54A32D192ED03ull;
    restore_auto::detail::for_rows((int)((n + BLOCK - 1) / BLOCK), [&](int b0, int b1) {
        for (size_t i = (size_t)b0 * BLOCK; i < std::min(n, (size_t)b1 * BLOCK); i++)
        {
            const int v = src[2 * i] | (src[2 * i + 1] << 8);
            const bool stretched = full_range && i < luma;  // montée FFmpeg : 4c + ⌊c / 64⌋ en luma pleine plage, 4c sinon
            const int c = std::min(v >> 2, 255);
            if (v == (stretched ? (c << 2) + (c >> 6) : c << 2))
            {
                dst[i] = (uint8_t)c;
                continue;
            }
            const float x = stretched ? (float)v * (255.f / 1023.f) : (float)v * 0.25f;
            const uint64_t z = mix64(key ^ (uint64_t)i);
            const float t = (float)((z >> 40) * (1.0 / 16777216.0)) + (float)((z & 0xFFFFFFull) * (1.0 / 16777216.0)) - 1.f;
            dst[i] = (uint8_t)std::clamp(std::nearbyint(x + t), lo, hi);
        }
    });
}
