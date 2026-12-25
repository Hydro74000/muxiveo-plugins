#include "sharpen.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "restore_auto.h"

#include "sharpen_apply.comp.hex.h"
#include "sharpen_blur.comp.hex.h"
#include "sharpen_force.comp.hex.h"
#include "sharpen_hist.comp.hex.h"
#include "sharpen_maxrgb.comp.hex.h"
#include "sharpen_relief.comp.hex.h"
#include "sharpen_sigma.comp.hex.h"
#include "sharpen_tensor.comp.hex.h"
#include "sharpen_weight.comp.hex.h"

namespace
{
const int BAND_ROWS = 512;   // image traitée par bandes : mémoire de travail indépendante de la hauteur ; multiple de 4
                             // (bande alignée sur un mot de 32 bits, quelle que soit la largeur)
const int CELL_ROWS = BAND_ROWS / 2;   // lignes de cellules par bande : multiple de 8 (groupes entiers)
const int CELL_RADIUS = 4;   // lissage vertical du tenseur, en cellules de 2 px
const float GAIN = 0.33f;    // hausse relative du détail par unité de force (mesurée : 0,29–0,40)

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
    for (ncnn::Pipeline* p : {p_blur, p_tensor, p_weight, p_force, p_hist, p_sigma, p_maxrgb, p_apply, p_relief})
        delete p;
    for (ncnn::VkMat* m : {&out_host, &g1, &tensor, &weights, &maxrgb, &hist, &sigma, &force_tmp, &force, &own, &relief_a, &relief_b})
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

bool SharpenStage::init(ncnn::VulkanDevice* device, const FrameFormat& f, const ColorParams& c, double k, double k_top,
                        double k_relief, bool pq, std::string& error)
{
    vkdev = device;
    fmt = f;
    color = c;
    strength = (float)k;
    top = (float)k_top;
    relief = (float)k_relief;
    light0 = pq ? 620.f : 780.f;
    light1 = pq ? 760.f : 900.f;
    opt.use_vulkan_compute = true;
    opt.use_fp16_packed = opt.use_fp16_storage = opt.use_fp16_arithmetic = opt.use_int8_storage = false;
    blobs = new ncnn::VkBlobAllocator(vkdev);
    host = new ncnn::VkStagingAllocator(vkdev);
    opt.blob_vkallocator = opt.workspace_vkallocator = blobs;
    opt.staging_vkallocator = host;

    p_blur = make_pipeline(sharpen_blur_comp_data, sizeof(sharpen_blur_comp_data), 8, 8);
    p_tensor = make_pipeline(sharpen_tensor_comp_data, sizeof(sharpen_tensor_comp_data), 8, 8);
    p_weight = make_pipeline(sharpen_weight_comp_data, sizeof(sharpen_weight_comp_data), 8, 8);
    p_force = make_pipeline(sharpen_force_comp_data, sizeof(sharpen_force_comp_data), 8, 8);
    p_hist = make_pipeline(sharpen_hist_comp_data, sizeof(sharpen_hist_comp_data), 16, 16);
    p_sigma = make_pipeline(sharpen_sigma_comp_data, sizeof(sharpen_sigma_comp_data), 1, 1);
    p_maxrgb = make_pipeline(sharpen_maxrgb_comp_data, sizeof(sharpen_maxrgb_comp_data), 8, 8);
    p_relief = make_pipeline(sharpen_relief_comp_data, sizeof(sharpen_relief_comp_data), 8, 8);
    p_apply = make_pipeline(sharpen_apply_comp_data, sizeof(sharpen_apply_comp_data), 8, 8);
    if (!p_blur || !p_tensor || !p_weight || !p_force || !p_hist || !p_sigma || !p_maxrgb || !p_apply || !p_relief)
    {
        error = "compilation des shaders de netteté impossible";
        return false;
    }
    // ces passes partagent la mémoire d'un groupe de 8 × 8 exactement ; ncnn l'agrandit si un sous-groupe le dépasse
    for (const ncnn::Pipeline* p : {p_blur, p_tensor, p_weight})
        if (p->local_size_x() != 8 || p->local_size_y() != 8)
        {
            error = "taille de groupe de calcul non prise en charge par la netteté sur ce GPU";
            return false;
        }

    const int words = (int)(fmt.padded_frame_bytes() / 4);
    const int w = fmt.width, h = fmt.height;
    band = std::min(BAND_ROWS, h);
    auto rows = [&](int margin) { return std::min(h, band + 2 * margin); };
    out_host.create(words, (size_t)4u, 1, host);
    const int hw = (w + 1) / 2, hh = (h + 1) / 2;
    g1.create((w + 1) / 2 * h, (size_t)4u, 1, blobs);
    tensor.create(hw * std::min(hh, CELL_ROWS + 2 * CELL_RADIUS) * 3, (size_t)4u, 1, blobs);
    weights.create(hw * hh, (size_t)4u, 1, blobs);
    force_tmp.create(blocks() * 2, (size_t)4u, 1, blobs);
    force.create(blocks(), (size_t)4u, 1, blobs);
    own.create(detail_words(), (size_t)4u, 1, blobs);
    maxrgb.create(w * rows(1), (size_t)4u, 1, blobs);
    hist.create(512, (size_t)4u, 1, blobs);
    sigma.create(4, (size_t)4u, 1, blobs);
    const int cells = relief > 0.f ? ((w + 3) / 4) * ((h + 3) / 4) : 1;
    relief_a.create(cells * 4, (size_t)4u, 1, blobs);
    relief_b.create(cells * 4, (size_t)4u, 1, blobs);
    for (const ncnn::VkMat* m : {&out_host, &g1, &tensor, &weights, &maxrgb, &hist, &sigma, &force_tmp, &force, &own, &relief_a, &relief_b})
        if (m->empty())
        {
            error = "mémoire GPU insuffisante pour la netteté";
            return false;
        }
    if (!out_host.mapped_ptr())
    {
        error = "tampons de netteté inaccessibles au processeur";
        return false;
    }
    return true;
}

void SharpenStage::record(ncnn::VkCompute& cmd, const ncnn::VkMat& raw, const ncnn::VkMat& dst, const ncnn::VkMat* detail,
                          const ncnn::VkMat* before, const ncnn::VkMat* after, float t)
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

    const int hist_step = w >= 1280 ? 2 : 1;   // médiane sur un pixel sur quatre : assez d'échantillons
    auto sigma_pass = [&](int mode) {
        Constants k(4);
        k[0].i = mode;
        k[1].i = w >= 3 && h >= 3 ? (hist_step == 2 ? ((w - 2) / 2) * ((h - 2) / 2) : (w - 2) * (h - 2)) : 0;
        k[2].f = s / 8.f;
        k[3].f = s;
        cmd.record_pipeline(p_sigma, {hist, sigma}, k, extent(1, 1));
    };
    sigma_pass(0);
    {
        Constants k(6);
        k[0].i = w;
        k[1].i = h;
        k[2].i = bytes;
        k[3].f = s / 8.f;
        k[4].i = hist_step;
        k[5].i = (int)(p_hist->local_size_x() * p_hist->local_size_y());
        cmd.record_pipeline(p_hist, {raw, hist}, k, extent((w + 3) / 4, (h + 3) / 4));
    }
    sigma_pass(1);

    const int stride = (w + 1) / 2, hw = (w + 1) / 2, hh = (h + 1) / 2, bw = (w + 15) / 16, bh = (h + 15) / 16;
    const float g_scale = 65535.f / maxcode, g_unit = maxcode / 65535.f;
    const bool adaptive = before && after;
    const ncnn::VkMat& sheet = detail ? *detail : own;
    {
        Constants k(7);
        k[0].i = w;
        k[1].i = h;
        k[2].i = bytes;
        k[3].i = 0;
        k[4].i = h;
        k[5].f = g_scale;
        k[6].i = stride;
        cmd.record_pipeline(p_blur, {raw, g1}, k, extent(w, h));
    }
    for (int y = 0; y < hh; y += CELL_ROWS)
    {
        const Rows out{y, std::min(CELL_ROWS, hh - y)}, rt = widen(out, CELL_RADIUS, hh);
        {
            Constants k(7);
            k[0].i = w;
            k[1].i = h;
            k[2].i = stride;
            k[3].i = hw;
            k[4].i = rt.first;
            k[5].i = rt.count;
            k[6].f = g_unit;
            cmd.record_pipeline(p_tensor, {g1, tensor}, k, extent(hw, rt.count));
        }
        Constants k(13);
        k[0].i = w;
        k[1].i = h;
        k[2].i = stride;
        k[3].i = hw;
        k[4].i = hh;
        k[5].i = rt.first;
        k[6].i = out.first;
        k[7].i = out.count;
        k[8].i = bytes;
        k[9].i = bw;
        k[10].i = detail || adaptive ? bw * bh : 0;
        k[11].f = g_unit;
        k[12].f = s;
        cmd.record_pipeline(p_weight, {tensor, g1, raw, sigma, weights, sheet}, k, extent((hw + 7) / 8 * 8, (out.count + 7) / 8 * 8));
    }
    if (adaptive)
        for (int mode = 0; mode < 2; mode++)
        {
            Constants k(8);
            k[0].i = mode;
            k[1].i = bw;
            k[2].i = bh;
            k[3].f = t;
            k[4].f = strength;
            k[5].f = top;
            k[6].f = GAIN;
            k[7].f = s;
            cmd.record_pipeline(p_force, {*before, *after, sheet, force_tmp, force}, k, extent(bw, bh));
        }
    if (dst.empty())
        return;
    const int qw = (w + 3) / 4, qh = (h + 3) / 4;
    if (relief > 0.f)
        for (int mode = 0; mode < 5; mode++)
        {
            Constants k(8);
            k[0].i = mode;
            k[1].i = w;
            k[2].i = h;
            k[3].i = stride;
            k[4].i = qw;
            k[5].i = qh;
            k[6].f = g_unit / s;
            k[7].f = s;
            const ncnn::VkMat &in = mode & 1 ? relief_a : relief_b, &out = mode & 1 ? relief_b : relief_a;
            cmd.record_pipeline(p_relief, {g1, in, out, sigma, weights}, k, extent(qw, qh));
        }

    for (int y = 0; y < h; y += band)
    {
        const Rows out{y, std::min(band, h - y)};
        const Rows rm = widen(out, 1, h);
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
        Constants k(30);
        k[0].i = w;
        k[1].i = h;
        k[2].i = fmt.chroma_width();
        k[3].i = fmt.chroma_height();
        k[4].i = bytes;
        k[5].i = mode_x;
        k[6].i = mode_y;
        k[7].i = out.first;
        k[8].i = out.count;
        k[9].i = stride;
        k[10].i = hw;
        k[11].i = hh;
        k[12].i = rm.first;
        k[13].i = dispatch_w;
        k[14].f = y_off;
        k[15].f = y_scale;
        k[16].f = c_off;
        k[17].f = c_scale;
        k[18].f = color.kr;
        k[19].f = color.kb;
        k[20].f = strength;
        k[21].f = maxcode;
        k[22].f = g_unit;
        k[23].i = adaptive ? bw : 0;
        k[24].i = bh;
        k[25].f = relief;
        k[26].f = light0;
        k[27].f = light1;
        k[28].i = qw;
        k[29].i = qh;
        cmd.record_pipeline(p_apply, {raw, g1, weights, maxrgb, force, dst, relief_a, sigma}, k,
                            extent(dispatch_w, (int)((last - first + dispatch_w - 1) / dispatch_w)));
    }
}

bool SharpenStage::process(const uint8_t* src, uint8_t* dst, std::string& error)
{
    const auto held = lock();
    // jamais VkTransfer : sa soumission échappe à la sérialisation entre fils du correctif ncnn (patch_ncnn.cmake)
    ncnn::VkCompute cmd(vkdev);
    ncnn::VkMat raw;
    cmd.record_clone(ncnn::Mat((int)(fmt.padded_frame_bytes() / 4), (void*)src, (size_t)4u, 1), raw, opt);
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
    record(cmd, raw, out_host);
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

// Montée d'une valeur, réversible : zéros à droite, sauf la luma pleine plage étendue comme le fait FFmpeg (blanc = blanc).
static inline unsigned raise_code(unsigned c, int from, int to, bool stretched)
{
    if (from == 8 && to == 16)  // l'entrée du moteur est en 10 bits : même chemin qu'une source 8 bits montée par FFmpeg
        return raise_code(raise_code(c, 8, 10, stretched), 10, 16, stretched);
    return stretched ? (c << (to - from)) | (c >> (2 * from - to)) : c << (to - from);
}

void raise_to_16bit(uint8_t* frame, const FrameFormat& from, bool full_range)
{
    const size_t n = (size_t)from.total_samples(), luma = (size_t)from.luma_samples();
    const size_t BLOCK = 65536;
    uint16_t* s = reinterpret_cast<uint16_t*>(frame);
    const unsigned top = (1u << from.bit_depth) - 1;
    restore_auto::detail::for_rows((int)((n + BLOCK - 1) / BLOCK), [&](int b0, int b1) {
        const size_t a = (size_t)b0 * BLOCK, b = std::min(n, (size_t)b1 * BLOCK), m = full_range ? std::clamp(luma, a, b) : a;
        for (size_t i = a; i < m; i++)
            s[i] = (uint16_t)raise_code(std::min<unsigned>(s[i], top), from.bit_depth, 16, true);
        for (size_t i = m; i < b; i++)
            s[i] = (uint16_t)raise_code(std::min<unsigned>(s[i], top), from.bit_depth, 16, false);
    });
}

void reduce_depth(const uint8_t* src, uint8_t* dst, const FrameFormat& from, int depth, bool full_range, int64_t frame)
{
    const size_t n = (size_t)from.total_samples(), luma = (size_t)from.luma_samples();
    const int shift = from.bit_depth - depth;
    const unsigned top = (1u << depth) - 1, unit = 1u << (depth - 8);
    const float lo = full_range ? 0.f : (float)unit, hi = full_range ? (float)top : (float)(255 * unit - 1);
    // luma dans sa plage nominale : le tramage ne la fait pas passer sous le noir ni au-dessus du blanc
    const unsigned black = 16u << (from.bit_depth - 8), white = 235u << (from.bit_depth - 8);
    const float step = 1.f / (float)(1 << shift), stretch = (float)top / (float)((1 << from.bit_depth) - 1);
    const size_t BLOCK = 65536;
    // sel : bruit indépendant de celui du dosage de MVO-R2 (même mélangeur, mêmes rangs)
    const uint64_t key = ((uint64_t)frame << 40) ^ 0xD1B54A32D192ED03ull;
    restore_auto::detail::for_rows((int)((n + BLOCK - 1) / BLOCK), [&](int b0, int b1) {
        for (size_t i = (size_t)b0 * BLOCK; i < std::min(n, (size_t)b1 * BLOCK); i++)
        {
            const unsigned v = src[2 * i] | (src[2 * i + 1] << 8);
            const bool stretched = full_range && i < luma;
            unsigned c = std::min(v >> shift, top);
            if (v != raise_code(c, depth, from.bit_depth, stretched))
            {
                const float x = stretched ? (float)v * stretch : (float)v * step;
                const uint64_t z = mix64(key ^ (uint64_t)i);
                const float u = (float)((z >> 40) * (1.0 / 16777216.0));
                // 8 bits : bruit triangulaire ±1 code ; au-delà : uniforme ±½ code (moyenne exacte, erreur moindre)
                const float t = depth == 8 ? u + (float)((z & 0xFFFFFFull) * (1.0 / 16777216.0)) - 1.f : u - 0.5f;
                const bool nominal = !full_range && i < luma;
                c = (unsigned)std::clamp(std::nearbyint(x + t), nominal && v >= black ? (float)(16 * unit) : lo,
                                         nominal && v <= white ? (float)(235 * unit) : hi);
            }
            if (depth == 8)
                dst[i] = (uint8_t)c;
            else
            {
                dst[2 * i] = (uint8_t)c;
                dst[2 * i + 1] = (uint8_t)(c >> 8);
            }
        }
    });
}
