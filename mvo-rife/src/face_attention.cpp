#include "face_attention.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "command.h"
#include "face_attention.comp.hex.h"
#include "gpu.h"
#include "pipeline.h"

namespace {
constexpr int TOKENS = 256, DIM = 64;

class FaceAttention : public ncnn::Layer
{
public:
    FaceAttention() { support_vulkan = true; }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!vkdev) return 0;
        std::vector<uint32_t> spirv;
        if (ncnn::compile_spirv_module(face_attention_comp_data, sizeof(face_attention_comp_data), opt, spirv)) return -1;
        pipeline = new ncnn::Pipeline(vkdev);
        pipeline->set_local_size_xyz(DIM, 1, 1);
        return pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), {});
    }
    int destroy_pipeline(const ncnn::Option&) override
    {
        delete pipeline;
        pipeline = nullptr;
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& in, std::vector<ncnn::Mat>& out, const ncnn::Option& opt) const override
    {
        if (!valid(in)) return -1;
        out[0].create(DIM, TOKENS, in[0].c, 4u, opt.blob_allocator);
        if (out[0].empty()) return -100;
        for (int c = 0; c < in[0].c; c++)
            for (int t = 0; t < TOKENS; t++)
            {
                const float* q = in[0].channel(c).row(t);
                float w[TOKENS], top = -3.402823e+38f, sum = 0.f;
                for (int s = 0; s < TOKENS; s++)
                {
                    const float* k = in[1].channel(c).row(s);
                    w[s] = 0.f;
                    for (int d = 0; d < DIM; d++) w[s] += q[d] * k[d];
                    w[s] /= std::sqrt((float)DIM);
                    top = std::max(top, w[s]);
                }
                float* o = out[0].channel(c).row(t);
                std::fill(o, o + DIM, 0.f);
                for (int s = 0; s < TOKENS; s++)
                {
                    const float g = std::exp(w[s] - top);
                    const float* v = in[2].channel(c).row(s);
                    sum += g;
                    for (int d = 0; d < DIM; d++) o[d] += g * v[d];
                }
                for (int d = 0; d < DIM; d++) o[d] /= sum;
            }
        return 0;
    }

    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out, ncnn::VkCompute& cmd,
                const ncnn::Option& opt) const override
    {
        if (!pipeline || !valid(in)) return -1;
        out[0].create(DIM, TOKENS, in[0].c, in[0].elemsize, 1, opt.blob_vkallocator);
        if (out[0].empty()) return -100;
        std::vector<ncnn::vk_constant_type> constants(5);
        constants[0].i = (int)in[0].cstep;
        constants[1].i = (int)in[1].cstep;
        constants[2].i = (int)in[2].cstep;
        constants[3].i = (int)out[0].cstep;
        constants[4].f = 1.f / std::sqrt((float)DIM);
        ncnn::VkMat dispatch;
        dispatch.w = DIM;
        dispatch.h = TOKENS;
        dispatch.c = in[0].c;
        cmd.record_pipeline(pipeline, {in[0], in[1], in[2], out[0]}, constants, dispatch);
        return 0;
    }

private:
    template <typename T> static bool valid(const std::vector<T>& in)
    {
        if (in.size() != 3) return false;
        for (const T& m : in)
            if (m.dims != 3 || m.w != DIM || m.h != TOKENS || m.c != in[0].c || m.elempack != 1) return false;
        return true;
    }
    ncnn::Pipeline* pipeline = nullptr;
};
}

DEFINE_LAYER_CREATOR(FaceAttention)
