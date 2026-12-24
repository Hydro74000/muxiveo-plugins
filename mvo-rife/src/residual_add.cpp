#include "residual_add.h"
#include "command.h"
#include "gpu.h"
#include "pipeline.h"
#include "residual_add.comp.hex.h"

namespace {
class AddRelu : public ncnn::Layer
{
public:
    AddRelu() { support_vulkan = true; support_vulkan_packing = true; }
    int load_param(const ncnn::ParamDict& pd) override { slope = pd.get(0, 0.f); return 0; }

    int create_pipeline(const ncnn::Option& opt) override
    {
        // Les formes non compatibles utilisent exactement les deux couches natives.
        // Le repli CPU conserve notamment le broadcasting de BinaryOp.
        ncnn::ParamDict add_params, relu_params, mul_params;
        mul_params.set(0, 2);
        add_params.set(0, 0);
        relu_params.set(0, slope);
        for (int device = 0; device < (vkdev ? 2 : 1); device++)
        {
            add[device] = device ? ncnn::create_layer_vulkan("BinaryOp") : ncnn::create_layer_naive("BinaryOp");
            relu[device] = device ? ncnn::create_layer_vulkan("ReLU") : ncnn::create_layer_naive("ReLU");
            mul[device] = device ? ncnn::create_layer_vulkan("BinaryOp") : ncnn::create_layer_naive("BinaryOp");
            if (!add[device] || !relu[device] || !mul[device]) return -1;
            if (device) { mul[device]->vkdev = vkdev; add[device]->vkdev = vkdev; relu[device]->vkdev = vkdev; }
            if (add[device]->load_param(add_params) || relu[device]->load_param(relu_params)
                || mul[device]->load_param(mul_params) || mul[device]->create_pipeline(opt)
                || add[device]->create_pipeline(opt) || relu[device]->create_pipeline(opt)) return -1;
        }
        if (!vkdev) return 0;
        // La fusion FP16 reste limitée au constructeur dont l’arrondi a été vérifié.
        // Le contrôle matériel Intel trouve des écarts : conserver ses opérations natives.
        if ((opt.use_fp16_storage || opt.use_fp16_packed) && vkdev->info.vendor_id() != 0x10de) return 0;
        std::vector<uint32_t> spirv;
        if (ncnn::compile_spirv_module(residual_add_comp_data, sizeof(residual_add_comp_data), opt, spirv)) return -1;
        pipeline = new ncnn::Pipeline(vkdev);
        pipeline->set_optimal_local_size_xyz(64, 1, 1);
        return pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), {});
    }

    int destroy_pipeline(const ncnn::Option& opt) override
    {
        delete pipeline;
        pipeline = nullptr;
        for (int device = 0; device < 2; device++)
        {
            if (add[device]) { add[device]->destroy_pipeline(opt); delete add[device]; add[device] = nullptr; }
            if (mul[device]) { mul[device]->destroy_pipeline(opt); delete mul[device]; mul[device] = nullptr; }
            if (relu[device]) { relu[device]->destroy_pipeline(opt); delete relu[device]; relu[device] = nullptr; }
        }
        return 0;
    }

    int forward(const std::vector<ncnn::Mat>& in, std::vector<ncnn::Mat>& out,
                const ncnn::Option& opt) const override
    {
        if (in.size() != 2 && in.size() != 3) return -1;
        std::vector<ncnn::Mat> scaled(1), terms = {in[0], in[1]};
        if (in.size() == 3)
        {
            if (const int failed = mul[0]->forward({in[0], in[2]}, scaled, opt)) return failed;
            terms[0] = scaled[0];
        }
        const int result = add[0]->forward(terms, out, opt);
        return result ? result : relu[0]->forward_inplace(out[0], opt);
    }

    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out,
                ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        if (in.size() != 2 && in.size() != 3) return -1;
        const bool scaled = in.size() == 3;
        const ncnn::VkMat& gain = scaled ? in[2] : in[1];
        const ncnn::VkMat& a = in[0];
        const ncnn::VkMat& b = in[1];
        const size_t count = a.total() * a.elempack;
        if (!pipeline || a.dims != b.dims || a.w != b.w || a.h != b.h || a.d != b.d || a.c != b.c
            || a.elempack != b.elempack || a.elemsize != b.elemsize || a.cstep != b.cstep
            || count % 4 != 0 || (a.elempack != 1 && a.elempack != 4)
            || (scaled && (a.dims != 3 || a.elempack != 4 || gain.elempack != 4 || gain.elemsize != a.elemsize || gain.dims != 3
                           || gain.w != 1 || gain.h != 1 || gain.c != a.c)))
        {
            std::vector<ncnn::VkMat> product(1), terms = {a, b};
            if (scaled)
            {
                if (const int failed = mul[1]->forward({a, gain}, product, cmd, opt)) return failed;
                terms[0] = product[0];
            }
            const int result = add[1]->forward(terms, out, cmd, opt);
            return result ? result : relu[1]->forward_inplace(out[0], cmd, opt);
        }
        out[0].create_like(a, opt.blob_vkallocator);
        if (out[0].empty()) return -100;
        if (out[0].cstep != a.cstep) return -1;
        std::vector<ncnn::vk_constant_type> constants(5);
        constants[3].u32 = scaled ? (uint32_t)a.cstep : 0;
        constants[4].u32 = (uint32_t)gain.cstep;
        constants[0].u32 = count / 4;
        constants[1].f = slope;
        ncnn::VkMat dispatch;
        // 4K : plus de 65 535 groupes, limite de certains GPU (Intel) sur un axe ; répartis sur deux.
        const uint32_t local = pipeline->local_size_x();
        const uint32_t groups = (constants[0].u32 + local - 1) / local;
        const uint32_t rows = (groups - 1) / vkdev->info.max_workgroup_count_x() + 1;
        constants[2].u32 = (groups + rows - 1) / rows * local;
        dispatch.w = (int)constants[2].u32;
        dispatch.h = (int)rows;
        dispatch.c = 1;
        cmd.record_pipeline(pipeline, {a, b, out[0], gain}, constants, dispatch);
        return 0;
    }

private:
    float slope = 0.f;
    ncnn::Pipeline* pipeline = nullptr;
    ncnn::Layer* mul[2] = {nullptr, nullptr};
    ncnn::Layer* add[2] = {nullptr, nullptr};
    ncnn::Layer* relu[2] = {nullptr, nullptr};
};
}

DEFINE_LAYER_CREATOR(AddRelu)
