// mvo.WarpBlend : out = W(in0, flux[0:2]) · σ(m) + W(in1, flux[2:4]) · (1 − σ(m)).
// Entrées : image 0, image 1, flux (4 canaux), logits du masque (1 canal) ; ou image 0, image 1 et un tenseur planaire
// de cinq canaux (flux puis masque), forme rendue par l'inférence TensorRT.
// Bicubique : sémantique de grid_sample(bicubic, border, align_corners=True), celle de l'apprentissage.
// Sortie bornée à [0, 1], élargi aux quatre échantillons centraux des deux images : un sur-blanc ou une couleur hors
// gamut de la source reste sur l'image interpolée, un dépassement du noyau jamais.
#include "warp_blend.h"

#include <algorithm>
#include <cmath>

#include "command.h"
#include "gpu.h"
#include "pipeline.h"
#include "unit_clamp.comp.hex.h"
#include "warp_blend.comp.hex.h"

namespace {
// Penchant vers l'image la plus proche, en logit du masque : entier jusqu'à un dixième du milieu, nul au milieu.
const float LEAN = 1.5f;
thread_local float blend_lean = 0.f;
thread_local int blend_visible[4] = {0, -1, 0, -1};

enum { BILINEAR = 0, BICUBIC = 1 };

inline float bounded(float v, float low, float high) { return std::min(std::max(v, low), high); }

// Première prise et poids d'un axe ; noyau cubique A = −0,75.
inline int taps(float position, int size, bool cubic, float weights[4])
{
    // Au-delà de trois pixels hors du cadre, toutes les prises valent déjà le bord.
    position = bounded(position, -3.f, size + 2.f);
    const float base = std::floor(position);
    const float t = position - base;
    if (!cubic)
    {
        weights[0] = 1.f - t;
        weights[1] = t;
        return (int)base;
    }
    const float A = -0.75f, u = 1.f - t;
    weights[0] = A * t * u * u;
    weights[1] = ((A + 2.f) * t - (A + 3.f)) * t * t + 1.f;
    weights[2] = ((A + 2.f) * u - (A + 3.f)) * u * u + 1.f;
    weights[3] = A * u * t * t;
    return (int)base - 1;
}

class WarpBlend : public ncnn::Layer
{
public:
    WarpBlend()
    {
        one_blob_only = false;
        support_inplace = false;
        support_vulkan = true;
        // Le flux est lu dans son rangement d'origine ; images et masque restent scalaires.
        support_vulkan_packing = true;
        support_vulkan_any_packing = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        interpolation = pd.get(0, -1);
        return interpolation == BILINEAR || interpolation == BICUBIC ? 0 : -1;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!vkdev) return 0;
        // En FP16 « packed » seul, un pixel compacté n'est plus lisible valeur par valeur : ncnn le décompacte.
        if (opt.use_fp16_packed && !opt.use_fp16_storage)
            support_vulkan_packing = support_vulkan_any_packing = false;
        std::vector<uint32_t> spirv;
        if (ncnn::compile_spirv_module(warp_blend_comp_data, sizeof(warp_blend_comp_data), opt, spirv)) return -1;
        std::vector<ncnn::vk_specialization_type> specializations(1);
        specializations[0].i = interpolation;
        pipeline = new ncnn::Pipeline(vkdev);
        pipeline->set_optimal_local_size_xyz(16, 8, 1);
        return pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), specializations);
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipeline;
        pipeline = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& in, std::vector<ncnn::Mat>& out, const ncnn::Option& opt) const override
    {
        // Flux à la moitié des images, penchant vers l'image proche : chemin Vulkan seul, le moteur n'infère jamais sur processeur.
        if (!valid(in) || in[2].w != in[0].w || blend_lean != 0.f) return -1;
        const ncnn::Mat mask = in.size() == 3 ? in[2].channel(4) : in[3].channel(0);
        const int w = in[0].w, h = in[0].h;
        out[0].create(w, h, 3, (size_t)4u, opt.blob_allocator);
        if (out[0].empty()) return -100;
        const bool cubic = interpolation == BICUBIC;
        const int count = cubic ? 4 : 2;
        #pragma omp parallel for num_threads(opt.num_threads)
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                float side[2][3] = {{0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}};
                float low[3] = {0.f, 0.f, 0.f}, high[3] = {1.f, 1.f, 1.f};
                for (int s = 0; s < 2; s++)
                {
                    float wx[4], wy[4];
                    const int x0 = taps(x + in[2].channel(2 * s).row(y)[x], w, cubic, wx);
                    const int y0 = taps(y + in[2].channel(2 * s + 1).row(y)[x], h, cubic, wy);
                    for (int c = 0; c < 3; c++)
                        for (int j = 0; j < count; j++)
                        {
                            const float* row = in[s].channel(c).row(std::min(std::max(y0 + j, 0), h - 1));
                            float line = 0.f;
                            for (int i = 0; i < count; i++)
                            {
                                const float v = row[std::min(std::max(x0 + i, 0), w - 1)];
                                line += wx[i] * v;
                                if (cubic && (i < 1 || i > 2 || j < 1 || j > 2)) continue;
                                low[c] = std::min(low[c], v);
                                high[c] = std::max(high[c], v);
                            }
                            side[s][c] += wy[j] * line;
                        }
                }
                const float m = 1.f / (1.f + std::exp(-mask.row(y)[x]));
                for (int c = 0; c < 3; c++)
                    out[0].channel(c).row(y)[x] = bounded(side[0][c] * m + side[1][c] * (1.f - m), low[c], high[c]);
            }
        }
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out, ncnn::VkCompute& cmd,
                const ncnn::Option& opt) const override
    {
        const bool joined = in.size() == 3;
        if (!pipeline || !valid(in)) return -1;
        const ncnn::VkMat& flow = in[2];
        const ncnn::VkMat& mask = joined ? in[2] : in[3];
        const size_t scalar = in[0].elemsize;
        // Images de même pas ; flux et masque au même type que les images, le flux compacté ou non.
        if (in[0].elempack != 1 || in[1].elempack != 1 || mask.elempack != 1 || in[1].elemsize != scalar
            || mask.elemsize != scalar || in[1].cstep != in[0].cstep || flow.elemsize != scalar * flow.elempack
            || (flow.elempack != 1 && flow.elempack != 4)) return -1;
        out[0].create(in[0].w, in[0].h, 3, scalar, 1, opt.blob_vkallocator);
        if (out[0].empty()) return -100;
        std::vector<ncnn::vk_constant_type> constants(14);
        constants[9].f = blend_lean;
        const int* v = blend_visible;
        const bool bounds = v[0] >= 0 && v[0] <= v[1] && v[1] < in[0].w && v[2] >= 0 && v[2] <= v[3] && v[3] < in[0].h;
        const int whole[4] = {0, in[0].w - 1, 0, in[0].h - 1};
        for (int k = 0; k < 4; k++) constants[10 + k].i = bounds ? v[k] : whole[k];
        constants[7].i = flow.w;
        constants[8].i = flow.h;
        constants[0].i = in[0].w;
        constants[1].i = in[0].h;
        constants[2].i = (int)in[0].cstep;
        constants[3].i = (int)out[0].cstep;
        // Écart entre pixels voisins, puis entre composantes d'un même pixel du flux.
        constants[4].i = flow.elempack;
        constants[5].i = flow.elempack == 4 ? 1 : (int)flow.cstep;
        constants[6].i = joined ? 4 * (int)flow.cstep : 0;
        ncnn::VkMat dispatch;
        dispatch.w = in[0].w;
        dispatch.h = in[0].h;
        dispatch.c = 1;
        cmd.record_pipeline(pipeline, {in[0], in[1], flow, mask, out[0]}, constants, dispatch);
        return 0;
    }

private:
    template<typename M>
    static bool valid(const std::vector<M>& in)
    {
        if (in.size() != 3 && in.size() != 4) return false;
        const int channels[4] = {3, 3, in.size() == 3 ? 5 : 4, 1};
        for (size_t i = 0; i < in.size(); i++)
        {
            // Un masque à un seul canal peut arriver en deux dimensions.
            const bool flat = i == 3 && in[i].dims == 2;
            // Flux et masque à la taille des images, ou à la moitié (réseau exécuté sur des images réduites).
            // Le padding propre à cette passe peut dépasser la moitié exacte.
            const int part = i < 2 || in[2].w == in[0].w ? 1 : 2;
            const auto fits = [&](int small, int full) { return small * part >= full && small * part < full + (part > 1 ? 128 : 1); };
            if ((in[i].dims != 3 && !flat) || !fits(in[i].w, in[0].w) || !fits(in[i].h, in[0].h)
                || (!flat && in[i].c * in[i].elempack != channels[i])) return false;
        }
        // Le masque est lu avec les pas du flux.
        return in.size() == 3 || (in[3].w == in[2].w && in[3].h == in[2].h);
    }

    int interpolation = -1;
    ncnn::Pipeline* pipeline = nullptr;
};

// Sortie séparée : l'image d'entrée appartient au moteur et reste lue telle quelle par la fin du réseau.
class Clamp : public ncnn::Layer
{
public:
    Clamp()
    {
        one_blob_only = true;
        support_inplace = false;
        support_vulkan = true;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!vkdev) return 0;
        std::vector<uint32_t> spirv;
        if (ncnn::compile_spirv_module(unit_clamp_comp_data, sizeof(unit_clamp_comp_data), opt, spirv)) return -1;
        pipeline = new ncnn::Pipeline(vkdev);
        pipeline->set_optimal_local_size_xyz(16, 8, 1);
        return pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), {});
    }

    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipeline;
        pipeline = nullptr;
        return 0;
    }

    int forward(const ncnn::Mat& in, ncnn::Mat& out, const ncnn::Option& opt) const override
    {
        if (in.dims != 3 || in.c != 3) return -1;
        out.create(in.w, in.h, 3, (size_t)4u, opt.blob_allocator);
        if (out.empty()) return -100;
        for (int c = 0; c < 3; c++)
        {
            const float* from = in.channel(c);
            float* to = out.channel(c);
            for (int i = 0; i < in.w * in.h; i++) to[i] = bounded(from[i], 0.f, 1.f);
        }
        return 0;
    }

    int forward(const ncnn::VkMat& in, ncnn::VkMat& out, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        if (!pipeline || in.dims != 3 || in.c != 3 || in.elempack != 1) return -1;
        out.create(in.w, in.h, 3, in.elemsize, 1, opt.blob_vkallocator);
        if (out.empty()) return -100;
        std::vector<ncnn::vk_constant_type> constants(4);
        constants[0].i = in.w;
        constants[1].i = in.h;
        constants[2].i = (int)in.cstep;
        constants[3].i = (int)out.cstep;
        ncnn::VkMat dispatch;
        dispatch.w = in.w;
        dispatch.h = in.h;
        dispatch.c = 1;
        cmd.record_pipeline(pipeline, {in, out}, constants, dispatch);
        return 0;
    }

private:
    ncnn::Pipeline* pipeline = nullptr;
};
}

void set_warp_blend_time(float t, const int* visible)
{
    blend_lean = t >= 0.f && t <= 1.f ? LEAN * bounded((0.5f - t) * 10.f, -1.f, 1.f) : 0.f;
    const int whole[4] = {0, -1, 0, -1};
    std::copy(visible ? visible : whole, (visible ? visible : whole) + 4, blend_visible);
}

DEFINE_LAYER_CREATOR(WarpBlend)
DEFINE_LAYER_CREATOR(Clamp)
