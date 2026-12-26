// Restauration (R2) : réseau de restauration sur GPU (voir restore_net.h).
#include "restore_net.h"
#include "big_blocks.h"
#include "model_fingerprint.h"

#include "restore_auto.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

#include "command.h"
#include "layer.h"
#include "mat.h"

#include "restore_assemble.comp.hex.h"
#include "restore_copy.comp.hex.h"
#include "restore_fixed16.comp.hex.h"
#include "restore_median_luma.comp.hex.h"
#include "restore_near.comp.hex.h"
#include "restore_texture.comp.hex.h"
#include "restore_verify.comp.hex.h"
#include "restore_flow_compose.comp.hex.h"
#include "restore_luma_area.comp.hex.h"
#include "restore_resize.comp.hex.h"
#include "restore_rgb_to_yuv_aa.comp.hex.h"
#include "restore_tile.comp.hex.h"
#include "restore_yuv_to_rgb.comp.hex.h"

ncnn::Layer* Warp_layer_creator(void* userdata);  // engine.cpp (couche rife.Warp du moteur)

namespace
{

bool read_file(const std::filesystem::path& path, std::vector<unsigned char>& bytes)
{
#ifdef _WIN32
    FILE* fp = _wfopen(path.wstring().c_str(), L"rb");
#else
    FILE* fp = fopen(path.string().c_str(), "rb");
#endif
    if (!fp)
        return false;
    unsigned char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0)
        bytes.insert(bytes.end(), buf, buf + n);
    fclose(fp);
    return true;
}

bool load_net(ncnn::Net& net, const ncnn::Option& opt, ncnn::VulkanDevice* vkdev, const std::filesystem::path& dir,
              const char* name, std::string& error)
{
    net.opt = opt;
    net.set_vulkan_device(vkdev);
    net.register_custom_layer("rife.Warp", Warp_layer_creator);
    std::vector<unsigned char> param, model;
    const std::filesystem::path pp = dir / (std::string(name) + ".ncnn.param");
    const std::filesystem::path mp = dir / (std::string(name) + ".ncnn.bin");
    if (!read_file(pp, param) || !read_file(mp, model))
    {
        error = "graphe de restauration introuvable : " + pp.u8string();
        return false;
    }
    param.push_back(0);
    if (net.load_param_mem((const char*)param.data()) != 0 || net.load_model(model.data()) <= 0)
    {
        error = "graphe de restauration illisible : " + pp.u8string();
        return false;
    }
    return true;
}

struct Scale
{
    float y_off, y_range, c_off, c_range;
};

Scale code_scale(const FrameFormat& fmt, bool full_range)
{
    const float shift = (float)(1 << (fmt.bit_depth - 8));
    if (full_range)
    {
        const float maxcode = (float)((1 << fmt.bit_depth) - 1);
        return {0.f, maxcode, (float)(1 << (fmt.bit_depth - 1)), maxcode};
    }
    return {16.f * shift, 219.f * shift, 128.f * shift, 224.f * shift};
}

ncnn::VkMat dispatch_of(int w, int h, int c)
{
    ncnn::VkMat d;
    d.w = w;
    d.h = h;
    d.c = c;
    return d;
}

}  // namespace

RestoreNet::~RestoreNet() { release(); }

void RestoreNet::release()
{
    cache.clear();
    flow_cache.clear();
    trt_flow.reset();
    trt_body.reset();
    trt_on = false;
    for (ncnn::Pipeline** p : {&p_yuv_to_rgb, &p_luma_area, &p_resize, &p_assemble, &p_tile, &p_rgb_to_yuv, &p_copy, &p_fixed16, &p_median_luma, &p_flow_compose, &p_near, &p_texture, &p_verify})
    {
        delete *p;
        *p = nullptr;
    }
    if (warp)
    {
        warp->destroy_pipeline(opt);
        delete warp;
        warp = nullptr;
    }
    flow_net.clear();
    body_net.clear();
    if (vkdev && blob_alloc)
        vkdev->reclaim_blob_allocator(blob_alloc);
    if (vkdev && staging_alloc)
        vkdev->reclaim_staging_allocator(staging_alloc);
    blob_alloc = staging_alloc = nullptr;
}

ncnn::Pipeline* RestoreNet::make_pipeline(const char* data, int size, int lx, int ly, int lz)
{
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(data, size, opt, spirv) != 0)
        return nullptr;
    ncnn::Pipeline* p = new ncnn::Pipeline(vkdev);
    p->set_optimal_local_size_xyz(lx, ly, lz);
    if (p->create(spirv.data(), spirv.size() * 4, std::vector<ncnn::vk_specialization_type>()) != 0)
    {
        delete p;
        return nullptr;
    }
    return p;
}

bool RestoreNet::init(ncnn::VulkanDevice* dev, const ncnn::Option& base, const std::filesystem::path& dir, double fs,
                      std::string& error)
{
    release();
    vkdev = dev;
    flow_scale = fs;
    opt = base;
    blob_alloc = vkdev->acquire_blob_allocator();
    staging_alloc = vkdev->acquire_staging_allocator();
    opt.blob_vkallocator = blob_alloc;
    opt.workspace_vkallocator = blob_alloc;
    opt.staging_vkallocator = staging_alloc;
    opt.blob_allocator = big_block_allocator();  // images rapatriées, tenues plusieurs dizaines de trames
    elemsize = opt.use_fp16_storage ? 2u : 4u;
    if (!load_net(flow_net, opt, vkdev, dir, "r2_flow", error) || !load_net(body_net, opt, vkdev, dir, "r2_body", error))
        return false;
    warp = Warp_layer_creator(nullptr);
    warp->vkdev = vkdev;
    if (warp->create_pipeline(opt) != 0)
    {
        error = "couche de recalage indisponible";
        return false;
    }
    p_yuv_to_rgb = make_pipeline(restore_yuv_to_rgb_comp_data, sizeof(restore_yuv_to_rgb_comp_data), 8, 8, 1);
    p_luma_area = make_pipeline(restore_luma_area_comp_data, sizeof(restore_luma_area_comp_data), 8, 8, 1);
    p_resize = make_pipeline(restore_resize_comp_data, sizeof(restore_resize_comp_data), 8, 8, 1);
    p_assemble = make_pipeline(restore_assemble_comp_data, sizeof(restore_assemble_comp_data), 8, 8, 1);
    p_tile = make_pipeline(restore_tile_comp_data, sizeof(restore_tile_comp_data), 8, 8, 1);
    p_rgb_to_yuv = make_pipeline(restore_rgb_to_yuv_aa_comp_data, sizeof(restore_rgb_to_yuv_aa_comp_data), 8, 8, 1);
    p_copy = make_pipeline(restore_copy_comp_data, sizeof(restore_copy_comp_data), 8, 8, 1);
    p_fixed16 = make_pipeline(restore_fixed16_comp_data, sizeof(restore_fixed16_comp_data), 256, 1, 1);
    p_near = make_pipeline(restore_near_comp_data, sizeof(restore_near_comp_data), 8, 8, 1);
    p_texture = make_pipeline(restore_texture_comp_data, sizeof(restore_texture_comp_data), 64, 1, 1);
    p_verify = make_pipeline(restore_verify_comp_data, sizeof(restore_verify_comp_data), 8, 8, 1);
    p_median_luma = make_pipeline(restore_median_luma_comp_data, sizeof(restore_median_luma_comp_data), 8, 8, 1);
    p_flow_compose = make_pipeline(restore_flow_compose_comp_data, sizeof(restore_flow_compose_comp_data), 8, 8, 1);
    if (!p_yuv_to_rgb || !p_luma_area || !p_resize || !p_assemble || !p_tile || !p_rgb_to_yuv || !p_copy || !p_fixed16
        || !p_median_luma || !p_flow_compose || !p_near || !p_texture || !p_verify)
    {
        error = "compilation des shaders de restauration impossible";
        return false;
    }
    return true;
}

bool RestoreNet::configure(const FrameFormat& f, const ColorParams& c, bool pq_transfer, int tile_size, std::string& error)
{
    fx_scale = (float)(1 << (16 - f.bit_depth));
    fmt = f;
    color = c;
    pq = pq_transfer ? 1.f : 0.f;
    tile = std::max(64, tile_size / 4 * 4);
    cache.clear();
    W = fmt.width + 2 * EDGE;
    H = fmt.height + 2 * EDGE;
    // définition du flux (R2Net.flows : arrondi au pair, au plus proche) puis entrée du graphe (multiple de 32)
    ws = (int)std::nearbyint(W * flow_scale / 2) * 2;
    hs = (int)std::nearbyint(H * flow_scale / 2) * 2;
    wu = (ws + 31) / 32 * 32;
    hu = (hs + 31) / 32 * 32;
    if (ws < 32 || hs < 32)
    {
        error = "image trop petite pour la restauration";
        return false;
    }
    return true;
}

bool RestoreNet::resize(ncnn::VkCompute& cmd, const ncnn::VkMat& src, int inc, int outw, int outh, int outc, float mul0,
                        float mul1, ncnn::VkMat& dst)
{
    dst.create(outw, outh, outc, elemsize, 1, blob_alloc);
    if (dst.empty())
        return false;
    std::vector<ncnn::vk_constant_type> k(10);
    k[0].i = src.w;
    k[1].i = src.h;
    k[2].i = inc;
    k[3].i = (int)src.cstep;
    k[4].i = outw;
    k[5].i = outh;
    k[6].i = outc;
    k[7].i = (int)dst.cstep;
    k[8].f = mul0;
    k[9].f = mul1;
    cmd.record_pipeline(p_resize, {src, dst}, k, dispatch_of(outw, outh, outc));
    return true;
}

bool RestoreNet::add_frame(int64_t index, const void* frame, std::string& error)
{
    oom = false;
    if (cache.count(index))
        return true;
    Cached& e = cache[index];
    if (check)
    {
        const size_t row = (size_t)fmt.width * fmt.bytes_per_sample;
        e.lines.reserve(row * (size_t)(fmt.height / 16 + 1));
        for (int y = 8; y < fmt.height; y += 16)
        {
            const uint8_t* p = (const uint8_t*)frame + row * (size_t)y;
            e.lines.insert(e.lines.end(), p, p + row);
        }
    }
    ncnn::VkCompute cmd(vkdev);
    ncnn::VkMat raw;
    {
        const size_t words = fmt.padded_frame_bytes() / 4;
        ncnn::Mat host((int)words, (void*)frame, (size_t)4u, 1);
        cmd.record_clone(host, raw, opt);
    }
    e.rgb.create(W, H, 3, elemsize, 1, blob_alloc);
    ncnn::VkMat small;
    small.create(ws, hs, 1, elemsize, 1, blob_alloc);
    if (raw.empty() || e.rgb.empty() || small.empty())
    {
        cache.erase(index);
        oom = true;
        error = "restauration : mémoire GPU insuffisante";
        return false;
    }
    const Scale s = code_scale(fmt, color.full_range);
    std::vector<ncnn::vk_constant_type> k(19);
    k[0].i = fmt.width;
    k[1].i = fmt.height;
    k[2].i = fmt.chroma_width();
    k[3].i = fmt.chroma_height();
    k[4].i = (int)fmt.luma_samples();
    k[5].i = (int)(fmt.luma_samples() + fmt.chroma_samples());
    k[6].i = fmt.bytes_per_sample;
    k[7].i = W;
    k[8].i = H;
    k[9].i = (int)e.rgb.cstep;
    k[10].i = fmt.sub_x == 1 ? 0 : (color.siting == ChromaSiting::Center ? 2 : 1);
    k[11].i = fmt.sub_y == 1 ? 0 : (color.siting == ChromaSiting::TopLeft ? 1 : 2);
    k[12].i = EDGE;
    k[13].f = s.y_off;
    k[14].f = 1.f / s.y_range;
    k[15].f = s.c_off;
    k[16].f = 1.f / s.c_range;
    k[17].f = color.kr;
    k[18].f = color.kb;
    cmd.record_pipeline(p_yuv_to_rgb, {raw, e.rgb}, k, dispatch_of(W, H, 1));
    std::vector<ncnn::vk_constant_type> a(5);
    a[0].i = W;
    a[1].i = H;
    a[2].i = (int)e.rgb.cstep;
    a[3].i = ws;
    a[4].i = hs;
    cmd.record_pipeline(p_luma_area, {e.rgb, small}, a, dispatch_of(ws, hs, 1));
    if (!resize(cmd, small, 1, wu, hu, 3, 1.f, 1.f, e.flowin))
    {
        cache.erase(index);
        oom = true;
        error = "restauration : mémoire GPU insuffisante";
        return false;
    }
    if (cmd.submit_and_wait() != 0)
    {
        cache.erase(index);
        error = "conversion de l'image impossible (restauration)";
        return false;
    }
    return true;
}

void RestoreNet::drop_frame(int64_t index)
{
    cache.erase(index);
    for (auto it = flow_cache.begin(); it != flow_cache.end();)
        it = (it->first.first == index || it->first.second == index) ? flow_cache.erase(it) : std::next(it);
}

bool RestoreNet::assemble(ncnn::VkCompute& cmd, const ncnn::VkMat& rgb, const ncnn::VkMat warped[4], const uint8_t* grain_map,
                          ncnn::VkMat& x, const ncnn::VkMat* into)
{
    ncnn::VkMat map_gpu;
    {
        const size_t n = (size_t)fmt.width * fmt.height;
        std::vector<uint32_t> words((n + 3) / 4 + 4, 0u);
        std::memcpy(words.data(), grain_map, n);
        ncnn::Mat host((int)words.size(), words.data(), (size_t)4u, 1);
        cmd.record_clone(host, map_gpu, opt);
    }
    if (into)
        x = *into;  // tampon d'entrée TensorRT (dense, bords répliqués)
    else
        x.create(W, H, 17, elemsize, 1, blob_alloc);
    if (map_gpu.empty() || x.empty())
        return false;
    const int outw = into ? into->w : W, outh = into ? into->h : H;
    std::vector<ncnn::vk_constant_type> k(10);
    k[0].i = W;
    k[1].i = H;
    k[2].i = (int)rgb.cstep;
    k[3].i = fmt.width;
    k[4].i = fmt.height;
    k[5].i = EDGE;
    k[6].i = (int)x.cstep;
    k[7].f = pq;
    k[8].i = outw;
    k[9].i = outh;
    cmd.record_pipeline(p_assemble, {rgb, warped[0], warped[1], warped[2], warped[3], map_gpu, x}, k, dispatch_of(outw, outh, 1));
    return true;
}

std::vector<ncnn::vk_constant_type> RestoreNet::tile_constants(int mode, const ncnn::VkMat& x, const ncnn::VkMat& acc, int c, int x0,
                                                               int y0, int tw, int th, int tcstep, int wx0, int wy0, int tpw, int tph) const
{
    std::vector<ncnn::vk_constant_type> k(17);
    k[0].i = mode;
    k[1].i = W;
    k[2].i = H;
    k[3].i = (int)x.cstep;
    k[4].i = c;
    k[5].i = x0;
    k[6].i = y0;
    k[7].i = tw;
    k[8].i = th;
    k[9].i = tcstep;
    k[10].i = wx0;
    k[11].i = wy0;
    k[12].i = tile_w + 2 * PAD;
    k[13].i = (int)acc.cstep;
    k[14].i = tpw;
    k[15].i = tph;
    k[16].i = tile_h + 2 * PAD;
    return k;
}

bool RestoreNet::record_reference(ncnn::VkCompute& cmd, const ncnn::VkMat& rgb, const ncnn::VkMat warped[4], ncnn::Mat& host_ref)
{
    ncnn::VkMat luma, packed;
    luma.create(fmt.width * fmt.height, (size_t)4u, 1, blob_alloc);
    if (luma.empty())
        return false;
    const Scale s = code_scale(fmt, color.full_range);
    std::vector<ncnn::vk_constant_type> k(9);
    k[0].i = W;
    k[1].i = (int)rgb.cstep;
    k[2].i = fmt.width;
    k[3].i = fmt.height;
    k[4].i = EDGE;
    k[5].f = color.kr;
    k[6].f = color.kb;
    k[7].f = s.y_off;
    k[8].f = s.y_range;
    cmd.record_pipeline(p_median_luma, {rgb, warped[0], warped[1], warped[2], warped[3], luma}, k, dispatch_of(fmt.width, fmt.height, 1));
    if (!to_fixed16(cmd, luma, packed))
        return false;
    cmd.record_clone(packed, host_ref, opt);
    return !host_ref.empty();
}

unsigned RestoreNet::duplicates(int64_t t, const int64_t nb[4]) const
{
    const auto distance = [this](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
        uint64_t sum = 0;
        if (fmt.bytes_per_sample == 1)
        {
            for (size_t i = 0; i < a.size(); i++) sum += (uint64_t)std::abs((int)a[i] - (int)b[i]);
            return sum;
        }
        const uint16_t* p = reinterpret_cast<const uint16_t*>(a.data());
        const uint16_t* q = reinterpret_cast<const uint16_t*>(b.data());
        for (size_t i = 0; i < a.size() / 2; i++) sum += (uint64_t)std::abs((int)p[i] - (int)q[i]);
        return sum;
    };
    uint64_t d[4], top = 0;
    for (int j = 0; j < 4; j++)
    {
        d[j] = nb[j] == t ? 0 : distance(cache.at(t).lines, cache.at(nb[j]).lines);
        top = std::max(top, d[j]);
    }
    unsigned skip = 0;
    for (int j = 0; j < 4; j++)
        if (d[j] * 10 < top * 3)
            skip |= 1u << j;
    return skip;
}

void RestoreNet::record_near(ncnn::VkCompute& cmd, const ncnn::VkMat warped[4], unsigned skip, ncnn::VkMat& around)
{
    if (!check || fmt.width < 32 || fmt.height < 32 || p_texture->local_size_x() != 64)
        return;
    around.create(fmt.width * fmt.height, (size_t)4u, 1, blob_alloc);
    if (around.empty())
        return;
    const Scale s = code_scale(fmt, color.full_range);
    std::vector<ncnn::vk_constant_type> k(10);
    k[0].i = W;
    k[1].i = (int)warped[0].cstep;
    k[2].i = fmt.width;
    k[3].i = fmt.height;
    k[4].i = EDGE;
    k[5].f = color.kr;
    k[6].f = color.kb;
    k[7].f = s.y_off;
    k[8].f = s.y_range;
    k[9].i = (int)skip;
    cmd.record_pipeline(p_near, {warped[0], warped[1], warped[2], warped[3], around}, k, dispatch_of(fmt.width, fmt.height, 1));
}

void RestoreNet::texture(ncnn::VkCompute& cmd, const ncnn::VkMat& rgb, const ncnn::VkMat& around, ncnn::VkMat& yuv)
{
    if (around.empty())
        return;
    const int w = fmt.width, h = fmt.height, bw = (w + 7) / 8 + 1, bh = (h + 7) / 8 + 1, cw = (bw + 2) / 3, ch = (bh + 2) / 3;
    ncnn::VkMat diff, stat, gain;
    diff.create(w * h, (size_t)4u, 1, blob_alloc);
    stat.create(cw * ch * 144 * 3, (size_t)4u, 1, blob_alloc);
    gain.create(cw * ch * 144, (size_t)4u, 1, blob_alloc);
    if (diff.empty() || stat.empty() || gain.empty())   // mémoire insuffisante : image débruitée gardée telle quelle
        return;
    const Scale s = code_scale(fmt, color.full_range);
    std::vector<ncnn::vk_constant_type> k(13);
    k[1].i = W;
    k[2].i = (int)rgb.cstep;
    k[3].i = w;
    k[4].i = h;
    k[5].i = EDGE;
    k[6].f = color.kr;
    k[7].f = color.kb;
    k[8].f = s.y_off;
    k[9].f = s.y_range;
    k[10].f = std::ldexp(1.f, fmt.bit_depth - 10);
    const int size[4][2] = {{w, h}, {64 * cw, ch}, {cw * ch, 1}, {64 * ((bw + 7) / 8), (bh + 1) / 2}};
    for (int pass = 0; pass < 7; pass++)   // 3 à 6 : blocs de chaque parité
    {
        const int kind = std::min(pass, 3);
        k[0].i = kind;
        k[11].i = (pass - kind) & 1;
        k[12].i = (pass - kind) >> 1;
        cmd.record_pipeline(p_texture, {rgb, around, yuv, diff, stat, gain}, k, dispatch_of(size[kind][0], size[kind][1], 1));
    }
}

bool RestoreNet::verify(ncnn::VkCompute& cmd, const ncnn::VkMat& rgb, const ncnn::VkMat& around, ncnn::VkMat& yuv)
{
    if (!check)
        return true;
    texture(cmd, rgb, around, yuv);
    const int w = fmt.width, h = fmt.height, w4 = (w + 3) / 4, h4 = (h + 3) / 4, w2 = (w + 1) / 2, h2 = (h + 1) / 2;
    const int wg = (w2 + 7) / 8, hg = (h2 + 7) / 8;
    ncnn::VkMat mean, stat, half, wide, range, edge;
    mean.create(w4 * h4 * 4, (size_t)4u, 1, blob_alloc);
    stat.create(w4 * h4 * 4, (size_t)4u, 1, blob_alloc);
    range.create(w4 * h4 * 4, (size_t)4u, 1, blob_alloc);
    edge.create(w4 * h4 * 4, (size_t)4u, 1, blob_alloc);
    half.create(w2 * h2 * 4, (size_t)4u, 1, blob_alloc);
    wide.create(wg * hg, (size_t)4u, 1, blob_alloc);
    if (mean.empty() || stat.empty() || half.empty() || wide.empty() || range.empty() || edge.empty())
        return false;
    const Scale s = code_scale(fmt, color.full_range);
    std::vector<ncnn::vk_constant_type> k(11);
    k[1].i = W;
    k[2].i = (int)rgb.cstep;
    k[3].i = w;
    k[4].i = h;
    k[5].i = EDGE;
    k[6].f = color.kr;
    k[7].f = color.kb;
    k[8].f = s.y_off;
    k[9].f = s.y_range;
    k[10].f = std::ldexp(1.f, fmt.bit_depth - 10);
    const int size[9][2] = {{w4, h4}, {w4, h4}, {w4, h4}, {w4, h4}, {w2, h2}, {w2, h2}, {wg, hg}, {w4, h4}, {w, h}};
    for (int pass = 0; pass < 9; pass++)
    {
        k[0].i = pass;
        cmd.record_pipeline(p_verify, {rgb, yuv, mean, stat, half, wide, range, edge}, k, dispatch_of(size[pass][0], size[pass][1], 1));
    }
    return true;
}

bool RestoreNet::to_fixed16(ncnn::VkCompute& cmd, const ncnn::VkMat& yuv, ncnn::VkMat& packed)
{
    const int n = yuv.w;
    packed.create((n + 1) / 2, (size_t)4u, 1, blob_alloc);
    if (packed.empty())
        return false;
    std::vector<ncnn::vk_constant_type> k(2);
    k[0].i = n;
    k[1].f = fx_scale;
    cmd.record_pipeline(p_fixed16, {yuv, packed}, k, dispatch_of((n + 1) / 2, 1, 1));
    return true;
}

bool RestoreNet::to_yuv(ncnn::VkCompute& cmd, const ncnn::VkMat& acc, const ncnn::VkMat& wsum, ncnn::VkMat& out, const ncnn::VkMat* direct)
{
    const int cw = fmt.chroma_width(), ch = fmt.chroma_height();
    const int cmx = fmt.sub_x == 1 ? 0 : (color.siting == ChromaSiting::Center ? 2 : 1);
    const int cmy = fmt.sub_y == 1 ? 0 : (color.siting == ChromaSiting::TopLeft ? 1 : 2);
    const int cwx = cmx == 0 ? fmt.width : cw;
    ncnn::VkMat tmp;
    tmp.create(cwx * fmt.height * 2, (size_t)4u, 1, blob_alloc);
    out.create((int)(fmt.luma_samples() + 2 * fmt.chroma_samples()), (size_t)4u, 1, blob_alloc);
    if (tmp.empty() || out.empty())
        return false;
    const Scale s = code_scale(fmt, color.full_range);
    for (int pass = 0; pass < 2; pass++)
    {
        std::vector<ncnn::vk_constant_type> k(19);
        k[0].i = pass;
        k[1].i = W;
        k[2].i = (int)acc.cstep;
        k[3].i = EDGE;
        k[4].i = fmt.width;
        k[5].i = fmt.height;
        k[6].i = cw;
        k[7].i = ch;
        k[8].i = cmx;
        k[9].i = cmy;
        k[10].f = s.y_off;
        k[11].f = s.y_range;
        k[12].f = s.c_off;
        k[13].f = s.c_range;
        k[14].f = color.kr;
        k[15].f = color.kb;
        k[16].i = direct ? 1 : 0;
        k[17].i = direct ? direct->w : 0;
        k[18].i = direct ? (int)direct->cstep : 0;
        // liaisons inutilisées : un tampon valide quelconque (jamais lu)
        const ncnn::VkMat& a = direct ? *direct : acc;
        const ncnn::VkMat& ws = direct ? *direct : wsum;
        cmd.record_pipeline(p_rgb_to_yuv, {a, ws, tmp, out, direct ? *direct : acc}, k,
                            pass == 0 ? dispatch_of(std::max(fmt.width, cwx), fmt.height, 1) : dispatch_of(cw, ch, 1));
    }
    return true;
}

std::unique_ptr<float[]> RestoreNet::unpack_flows(const ncnn::Mat flows[4], unsigned mask, int w, int h)
{
    const std::size_t n = (std::size_t)w * h;
    std::unique_ptr<float[]> out(new float[4 * n * 2]);
    restore_auto::detail::for_rows(4 * h, [&](int r0, int r1) {
        for (int r = r0; r < r1; r++)
        {
            const int j = r / h, y = r % h;
            float* dst = out.get() + ((std::size_t)j * h + y) * w * 2;
            if (!(mask >> j & 1))
            {
                std::fill(dst, dst + (std::size_t)w * 2, 0.f);
                continue;
            }
            const ncnn::Mat& m = flows[j];  // déjà recadré (w × h, 2 canaux)
            for (int c = 0; c < 2; c++)
            {
                const ncnn::Mat ch = m.channel(c);
                if (m.elemsize == 2)
                {
                    const unsigned short* row = (const unsigned short*)ch.data + (std::size_t)y * m.w;
                    for (int x = 0; x < w; x++)
                        dst[(std::size_t)x * 2 + c] = ncnn::float16_to_float32(row[x]);
                }
                else
                {
                    const float* row = (const float*)ch.data + (std::size_t)y * m.w;
                    for (int x = 0; x < w; x++)
                        dst[(std::size_t)x * 2 + c] = row[x];
                }
            }
        }
    });
    return out;
}

bool RestoreNet::process(int64_t t, const int64_t nb[4], const uint8_t* grain_map, ncnn::Mat& yuv, const Crop* crop, ncnn::Mat* flows,
                         unsigned flow_mask, std::string& error, ncnn::Mat* ref)
{
    oom = false;
    auto fail = [&](const char* what) {
        error = std::string("restauration : ") + what;
        return false;
    };
    auto fail_oom = [&]() {
        oom = true;
        error = "restauration : mémoire GPU insuffisante";
        return false;
    };
    if (!cache.count(t))
        return fail("image absente du cache");
    for (int j = 0; j < 4; j++)
        if (!cache.count(nb[j]))
            return fail("voisine absente du cache");
    if (trt_on)
        return process_trt(t, nb, grain_map, yuv, crop, flows, flow_mask, error, ref);
    const Cached& ct = cache.at(t);
    ncnn::VkCompute cmd(vkdev);

    // flux et voisines recalées : flux à ± 2 composés de deux flux à ± 1, sauf sur les images d'analyse (mesure du grain
    // du plan : flux directs, sinon le rapport et le dosage de l'Auto changent)
    const bool composing = !(crop && flows);
    auto flow_pair = [&](int64_t a, int64_t b, ncnn::VkMat& outf) -> int {
        const auto hit = flow_cache.find({a, b});
        if (hit != flow_cache.end())
        {
            outf = hit->second;
            return 0;
        }
        ncnn::VkMat f;
        {
            ncnn::Extractor ex = flow_net.create_extractor();
            ex.input("in0", cache.at(a).flowin);
            ex.input("in1", cache.at(b).flowin);
            const int r = ex.extract("out0", f, cmd);
            if (r != 0)
                return r;
        }
        ncnn::VkMat f1;
        if (f.elempack != 1)
            vkdev->convert_packing(f, f1, 1, cmd, opt);
        else
            f1 = f;
        if (f1.empty())  // allocation refusée : jamais de tampon vide lié à un shader
            return -100;
        flow_cache[{a, b}] = f1;
        outf = f1;
        return 0;
    };
    ncnn::VkMat warped[4], full[4];
    for (int j = 0; j < 4; j++)
    {
        const Cached& cn = cache.at(nb[j]);
        const int64_t d = nb[j] - t;
        const int64_t m = t + d / 2;
        ncnn::VkMat f_pack1;
        int r;
        if (composing && (d == 2 || d == -2) && cache.count(m) && (nb[1] == m || nb[2] == m))
        {
            ncnn::VkMat f12, f23;
            r = flow_pair(t, m, f12);
            if (r == 0)
                r = flow_pair(m, nb[j], f23);
            if (r == 0 && !compose_flow(cmd, f12, f23, f_pack1))
                r = -100;
        }
        else
            r = flow_pair(t, nb[j], f_pack1);
        if (r == -100)
            return fail_oom();
        if (r != 0)
            return fail("graphe de flux en échec");
        if (!warp_from_flow(cmd, f_pack1, cn.rgb, full[j], warped[j], error))
            return oom ? false : fail("recalage en échec");
    }

    // référence du contre-accentuage (voisines recalées), rapatriée avec la sortie
    ncnn::VkMat around;
    if (ref && !record_reference(cmd, ct.rgb, warped, *ref))
        return fail_oom();
    record_near(cmd, warped, duplicates(t, nb), around);

    // entrée du corps (17 canaux), corps par tuiles, accumulation pondérée (fenêtre de Hann), comme r1r_infer.run
    ncnn::VkMat x, acc, wsum, dummy;
    if (!assemble(cmd, ct.rgb, warped, grain_map, x))
        return fail_oom();
    acc.create(W, H, 3, 4u, 1, blob_alloc);
    wsum.create(W, H, 1, 4u, 1, blob_alloc);
    dummy.create(4, 1, 1, elemsize, 1, blob_alloc);
    if (acc.empty() || wsum.empty() || dummy.empty())
        return fail_oom();
    cmd.record_pipeline(p_tile, {x, dummy, acc, wsum}, tile_constants(2, x, acc, 0, 0, 0, W, H, 0, 0, 0, W, H), dispatch_of(W, H, 1));
    // tuiles presque égales, d'au plus `tile` de côté : une dernière rangée étroite coûtait presque une rangée entière de
    // calcul. Côtés arrondis au multiple de 32 (débuts de tuile, marge comprise, sur la grille de sous-échantillonnage
    // du réseau, comme l'image entière : sorties plus proches de celle-ci)
    auto side = [&](int n) {
        const int k = (n + tile - 1) / tile;
        return std::min(std::max(32, tile / 32 * 32), ((n + k - 1) / k + 31) / 32 * 32);
    };
    tile_w = side(W);
    tile_h = side(H);
    for (int ty = 0; ty < H; ty += tile_h)
        for (int tx = 0; tx < W; tx += tile_w)
        {
            const int ya = std::max(0, ty - PAD), yb = std::min(H, ty + tile_h + PAD);
            const int xa = std::max(0, tx - PAD), xb = std::min(W, tx + tile_w + PAD);
            const int tw = xb - xa, th = yb - ya, tpw = (tw + 3) / 4 * 4, tph = (th + 3) / 4 * 4;
            ncnn::VkMat tin, tout, tout1;
            tin.create(tpw, tph, 17, elemsize, 1, blob_alloc);
            if (tin.empty())
                return fail_oom();
            cmd.record_pipeline(p_tile, {x, tin, acc, wsum}, tile_constants(0, x, acc, 17, xa, ya, tw, th, (int)tin.cstep, 0, 0, tpw, tph),
                                dispatch_of(tpw, tph, 1));
            {
                ncnn::Extractor ex = body_net.create_extractor();
                ex.input("in0", tin);
                const int r = ex.extract("out0", tout, cmd);
                if (r == -100)
                    return fail_oom();
                if (r != 0)
                    return fail("corps du réseau en échec");
            }
            if (tout.elempack != 1)
                vkdev->convert_packing(tout, tout1, 1, cmd, opt);
            else
                tout1 = tout;
            if (tout1.empty())
                return fail_oom();
            cmd.record_pipeline(p_tile, {tout1, dummy, acc, wsum},
                                tile_constants(1, x, acc, 3, xa, ya, tw, th, (int)tout1.cstep, xa - (tx - PAD), ya - (ty - PAD), tpw, tph),
                                dispatch_of(tw, th, 1));
        }

    // codes Y'CbCr flottants (sous-échantillonnage chroma antirepliement) ; copies brutes, flux fp16 convertis ensuite
    ncnn::VkMat out, packed;
    if (!to_yuv(cmd, acc, wsum, out) || !verify(cmd, ct.rgb, around, out) || !to_fixed16(cmd, out, packed))
        return fail_oom();
    ncnn::Mat host_out;
    cmd.record_clone(packed, host_out, opt);
    if (host_out.empty())
        return fail("mémoire vive insuffisante");
    if (crop && flows)  // flux lus par la mesure seulement, recadrés (≤ 1920 × 1080) sur le GPU avant le rapatriement
        for (int j = 0; j < 4; j++)
        {
            flows[j].release();
            if (!(flow_mask >> j & 1))
                continue;
            ncnn::VkMat region;
            if (!copy_region(cmd, full[j], 2, EDGE + crop->x0, EDGE + crop->y0, crop->w, crop->h, region))
                return fail_oom();
            cmd.record_clone(region, flows[j], opt);
            if (flows[j].empty())
                return fail("mémoire vive insuffisante");
        }
    if (cmd.submit_and_wait() != 0)
        return fail("exécution GPU en échec");
    yuv = host_out;
    return true;
}

bool RestoreNet::warp_from_flow(ncnn::VkCompute& cmd, const ncnn::VkMat& f, const ncnn::VkMat& rgb, ncnn::VkMat& full,
                                ncnn::VkMat& warped, std::string& error)
{
    // flux du graphe (wu × hu) → définition du flux (ws × hs) → image avec marge (W × H), mis à l'échelle à chaque étape
    ncnn::VkMat fs;
    if (!resize(cmd, f, 2, ws, hs, 2, (float)ws / wu, (float)hs / hu, fs) || !resize(cmd, fs, 2, W, H, 2, (float)W / ws, (float)H / hs, full))
    {
        oom = true;
        error = "restauration : mémoire GPU insuffisante";
        return false;
    }
    std::vector<ncnn::VkMat> bottoms = {rgb, full};
    std::vector<ncnn::VkMat> tops(1);
    const int r = warp->forward(bottoms, tops, cmd, opt);
    if (r == 0 && tops[0].elempack != 1)
        vkdev->convert_packing(tops[0], warped, 1, cmd, opt);
    else if (r == 0)
        warped = tops[0];
    // allocation refusée (-100 de la couche, ou tampon vide après conversion) : repli sur des tuiles plus petites
    if (r == -100 || (r == 0 && warped.empty()))
    {
        oom = true;
        error = "restauration : mémoire GPU insuffisante";
        return false;
    }
    return r == 0;
}

void RestoreNet::copy_dense(ncnn::VkCompute& cmd, const ncnn::VkMat& src, int c, const ncnn::VkMat& dst)
{
    std::vector<ncnn::vk_constant_type> k(9);
    k[0].i = src.w;
    k[1].i = src.h;
    k[2].i = c;
    k[3].i = (int)src.cstep;
    k[4].i = dst.w;
    k[5].i = dst.h;
    k[6].i = 0;
    k[7].i = 0;
    k[8].i = dst.w * dst.h;
    cmd.record_pipeline(p_copy, {src, dst}, k, dispatch_of(dst.w, dst.h, 1));
}

bool RestoreNet::compose_flow(ncnn::VkCompute& cmd, const ncnn::VkMat& f12, const ncnn::VkMat& f23, ncnn::VkMat& f13)
{
    // f13(x) = f12(x) + f23(x + f12(x)) sur la grille du graphe de flux (lecture bilinéaire, bords répliqués)
    f13.create(f12.w, f12.h, 2, f12.elemsize, 1, blob_alloc);
    if (f13.empty())
        return false;
    std::vector<ncnn::vk_constant_type> k(5);
    k[0].i = f12.w;
    k[1].i = f12.h;
    k[2].i = (int)f12.cstep;
    k[3].i = (int)f23.cstep;
    k[4].i = (int)f13.cstep;
    cmd.record_pipeline(p_flow_compose, {f12, f23, f13}, k, dispatch_of(f12.w, f12.h, 1));
    return true;
}

bool RestoreNet::copy_region(ncnn::VkCompute& cmd, const ncnn::VkMat& src, int c, int x0, int y0, int w, int h, ncnn::VkMat& dst)
{
    dst.create(w, h, c, src.elemsize, 1, blob_alloc);
    if (dst.empty())
        return false;
    std::vector<ncnn::vk_constant_type> k(9);
    k[0].i = src.w;
    k[1].i = src.h;
    k[2].i = c;
    k[3].i = (int)src.cstep;
    k[4].i = w;
    k[5].i = h;
    k[6].i = x0;
    k[7].i = y0;
    k[8].i = (int)dst.cstep;
    cmd.record_pipeline(p_copy, {src, dst}, k, dispatch_of(w, h, 1));
    return true;
}

static std::string file_sha256(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary);
    const std::string data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    return file.bad() || data.empty() ? std::string() : sha256_hex(data.data(), data.size());
}

// Graphes de flux 1.0.0 (r2, r2q) : grille en demi-précision, recalage faux d'une fraction de pixel en TensorRT
// (Vulkan n'est pas concerné).
static bool is_imprecise_flow(const std::string& sha256)
{
    return sha256 == "f4d3769dc28b1cbe25ad601ffcbc2ed45789c7670e3c37bd90c87bf916e08f19"
           || sha256 == "d8c47b07215e750ec25410a7e95dad3fe6c384bf32f12d3192e722246ec45524";
}

bool RestoreNet::enable_trt(const std::filesystem::path& plugin_dir, const std::filesystem::path& onnx_dir, const std::string& tag,
                            const std::filesystem::path& cache_dir, bool quiet, std::string& reason)
{
    trt_on = false;
    if (!opt.use_fp16_storage)
    {
        reason = "calcul fp32 demandé";
        return false;
    }
    std::error_code ec;
    const std::filesystem::path flow_graph = onnx_dir / "r2_flow.onnx", body_graph = onnx_dir / "r2_body.onnx";
    if (!std::filesystem::is_regular_file(flow_graph, ec) || !std::filesystem::is_regular_file(body_graph, ec))
    {
        reason = "graphes ONNX de restauration absents";
        return false;
    }
    // moteur en cache nommé d'après le contenu : un graphe corrigé sous le même nom ne reprend jamais celui de l'ancien
    const std::string flow_sha = file_sha256(flow_graph), body_sha = file_sha256(body_graph);
    if (flow_sha.empty() || body_sha.empty())
    {
        reason = "graphes ONNX de restauration illisibles";
        return false;
    }
    if (is_imprecise_flow(flow_sha))
    {
        reason = "graphes de restauration 1.0.0, imprécis en TensorRT (1.1.0 requise)";
        return false;
    }
    const std::string flow_name = tag + "-r2_flow-" + flow_sha.substr(0, 12), body_name = tag + "-r2_body-" + body_sha.substr(0, 12);
    trt_flow = std::make_unique<TrtBackend>();
    trt_body = std::make_unique<TrtBackend>();
    const int W4 = (W + 3) / 4 * 4, H4 = (H + 3) / 4 * 4;
    if (!trt_flow->load(plugin_dir, vkdev, quiet, reason, true) || !trt_flow->open_graph(flow_graph, flow_name, wu, hu, cache_dir, reason)
            || !trt_body->load(plugin_dir, vkdev, quiet, reason, true)
            || !trt_body->open_graph(body_graph, body_name, W4, H4, cache_dir, reason))
    {
        trt_flow.reset();
        trt_body.reset();
        return false;
    }
    trt_on = true;
    trt_summary = trt_body->description();
    return true;
}

bool RestoreNet::process_trt(int64_t t, const int64_t nb[4], const uint8_t* grain_map, ncnn::Mat& yuv, const Crop* crop, ncnn::Mat* flows,
                             unsigned flow_mask, std::string& error, ncnn::Mat* ref)
{
    // TensorRT (plugin mvo-rife-trt, interface 2) : graphes exécutés dans des tampons partagés Vulkan / CUDA, chaque
    // inférence encadrée par des soumissions Vulkan terminées (écriture des entrées, lecture de la sortie).
    auto fail = [&](const char* what) {
        error = std::string("restauration : ") + what;
        return false;
    };
    auto fail_oom = [&]() {
        oom = true;
        error = "restauration : mémoire GPU insuffisante";
        return false;
    };
    const Cached& ct = cache.at(t);
    ncnn::VkMat warped[4], full[4];
    auto cmd = std::make_unique<ncnn::VkCompute>(vkdev);
    if (!(crop && flows))
    {
        // flux à ± 2 composés (voir process) ; la sortie du graphe étant réécrite à chaque inférence, chaque flux est
        // copié dans un tampon gardé d'une image à l'autre
        auto trt_flow_pair = [&](int64_t a, int64_t b, ncnn::VkMat& outf) -> int {
            const auto hit = flow_cache.find({a, b});
            if (hit != flow_cache.end())
            {
                outf = hit->second;
                return 0;
            }
            copy_dense(*cmd, cache.at(a).flowin, 3, trt_flow->input(0));
            copy_dense(*cmd, cache.at(b).flowin, 3, trt_flow->input(1));
            if (cmd->submit_and_wait() != 0)
                return -1;
            cmd = std::make_unique<ncnn::VkCompute>(vkdev);
            if (!trt_flow->infer_graph(error))
                return -2;
            const ncnn::VkMat& o = trt_flow->output();
            outf.create(o.w, o.h, 2, o.elemsize, 1, blob_alloc);
            if (outf.empty())
                return -100;
            copy_dense(*cmd, o, 2, outf);
            if (cmd->submit_and_wait() != 0)
                return -1;
            cmd = std::make_unique<ncnn::VkCompute>(vkdev);
            flow_cache[{a, b}] = outf;
            return 0;
        };
        for (int j = 0; j < 4; j++)
        {
            const Cached& cn = cache.at(nb[j]);
            const int64_t d = nb[j] - t;
            const int64_t m = t + d / 2;
            ncnn::VkMat fj;
            int r;
            if ((d == 2 || d == -2) && cache.count(m) && (nb[1] == m || nb[2] == m))
            {
                ncnn::VkMat f12, f23;
                r = trt_flow_pair(t, m, f12);
                if (r == 0)
                    r = trt_flow_pair(m, nb[j], f23);
                if (r == 0 && !compose_flow(*cmd, f12, f23, fj))
                    r = -100;
            }
            else
                r = trt_flow_pair(t, nb[j], fj);
            if (r == -100)
                return fail_oom();
            if (r == -2)
                return false;
            if (r != 0)
                return fail("exécution GPU en échec");
            if (!warp_from_flow(*cmd, fj, cn.rgb, full[j], warped[j], error))
                return oom ? false : fail("recalage en échec");
        }
    }
    else
        for (int j = 0; j < 4; j++)
        {
            const Cached& cn = cache.at(nb[j]);
            copy_dense(*cmd, ct.flowin, 3, trt_flow->input(0));
            copy_dense(*cmd, cn.flowin, 3, trt_flow->input(1));
            if (cmd->submit_and_wait() != 0)
                return fail("exécution GPU en échec");
            if (!trt_flow->infer_graph(error))
                return false;
            cmd = std::make_unique<ncnn::VkCompute>(vkdev);
            if (!warp_from_flow(*cmd, trt_flow->output(), cn.rgb, full[j], warped[j], error))
                return oom ? false : fail("recalage en échec");
            // la sortie du graphe de flux est réécrite par l'inférence suivante : redimensionnements exécutés avant
            if (j < 3 && cmd->submit_and_wait() != 0)
                return fail("exécution GPU en échec");
            if (j < 3)
                cmd = std::make_unique<ncnn::VkCompute>(vkdev);
        }
    ncnn::VkMat around;
    if (ref && !record_reference(*cmd, ct.rgb, warped, *ref))
        return fail_oom();
    record_near(*cmd, warped, duplicates(t, nb), around);
    ncnn::VkMat x;
    // image entière assemblée directement dans le tampon d'entrée du corps (bords répliqués jusqu'au multiple de 4)
    if (!assemble(*cmd, ct.rgb, warped, grain_map, x, &trt_body->input(0)))
        return fail_oom();
    if (cmd->submit_and_wait() != 0)
        return fail("exécution GPU en échec");
    if (!trt_body->infer_graph(error))
        return false;
    cmd = std::make_unique<ncnn::VkCompute>(vkdev);
    // sortie du corps (image entière, tampon dense o.w × o.h) lue directement par la conversion Y'CbCr : mêmes valeurs
    // que la copie dans un accumulateur de poids 1, sans les 130 Mo écrits puis relus
    const ncnn::VkMat& o = trt_body->output();
    ncnn::VkMat out, packed;
    if (!to_yuv(*cmd, o, o, out, &o) || !verify(*cmd, ct.rgb, around, out) || !to_fixed16(*cmd, out, packed))
        return fail_oom();
    ncnn::Mat host_out;
    cmd->record_clone(packed, host_out, opt);
    if (host_out.empty())
        return fail("mémoire vive insuffisante");
    if (crop && flows)  // flux lus par la mesure seulement, recadrés sur le GPU avant le rapatriement
        for (int j = 0; j < 4; j++)
        {
            flows[j].release();
            if (!(flow_mask >> j & 1))
                continue;
            ncnn::VkMat region;
            if (!copy_region(*cmd, full[j], 2, EDGE + crop->x0, EDGE + crop->y0, crop->w, crop->h, region))
                return fail_oom();
            cmd->record_clone(region, flows[j], opt);
            if (flows[j].empty())
                return fail("mémoire vive insuffisante");
        }
    if (cmd->submit_and_wait() != 0)
        return fail("exécution GPU en échec");
    yuv = host_out;
    return true;
}
