// Exécute un graphe ncnn (couches du moteur comprises) sur des tenseurs bruts float32.
//   graph_runner PARAM BIN vulkan|cpu fp16|fp32 pack|nopack RÉPÉTITIONS nom,w,h,c,fichier… = blob,fichier…
// MUXIVEO_BLEND_TIME : t[,colonnes,lignes] des couches mvo.WarpBlend (instant 0,5 par défaut, bornes de l'image visible).
// RÉPÉTITIONS > 0 : durée moyenne d'une exécution (ms) sur la sortie standard, soumises d'un bloc.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "command.h"
#include "face_attention.h"
#include "gpu.h"
#include "net.h"
#include "residual_add.h"
#include "rife_ops.h"
#include "warp_blend.h"

DEFINE_LAYER_CREATOR(Warp)

namespace {
std::vector<std::string> split(const std::string& text)
{
    std::vector<std::string> parts(1);
    for (const char c : text)
        if (c == ',') parts.emplace_back();
        else parts.back() += c;
    return parts;
}

int run(int argc, char** argv)
{
    const bool vulkan = std::string(argv[3]) == "vulkan", fp16 = std::string(argv[4]) == "fp16";
    const int repeats = atoi(argv[6]);
    if (const char* text = getenv("MUXIVEO_BLEND_TIME"))
    {
        int visible[4], count = 0;
        char* end = nullptr;
        const double t = strtod(text, &end);
        if (end == text || !(t >= 0. && t <= 1.)) return 2;
        for (; count < 4 && *end == ','; count++)
        {
            const char* from = end + 1;
            const long long value = strtoll(from, &end, 10);
            if (end == from || value < 0 || value > 65535) return 2;
            visible[count] = (int)value;
        }
        if (*end || (count != 0 && count != 4)) return 2;
        set_warp_blend_time((float)t, count ? visible : nullptr);
    }
    ncnn::Net net;
    net.opt.num_threads = 4;
    net.opt.use_vulkan_compute = vulkan;
    net.opt.use_fp16_packed = net.opt.use_fp16_storage = vulkan && fp16;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_int8_storage = false;
    net.opt.use_bf16_storage = false;
    net.opt.use_packing_layout = std::string(argv[5]) == "pack";
    if (vulkan) net.set_vulkan_device(ncnn::get_gpu_device());
    if (vulkan && fp16 && !ncnn::get_gpu_info().support_fp16_storage()) return 78;   // ncnn passerait en FP32 sans le dire
    net.register_custom_layer("rife.Warp", Warp_layer_creator);
    net.register_custom_layer("rife.AddRelu", AddRelu_layer_creator);
    net.register_custom_layer("mvo.WarpBlend", WarpBlend_layer_creator);
    net.register_custom_layer("mvo.FaceAttention", FaceAttention_layer_creator);
    net.register_custom_layer("mvo.Clamp", Clamp_layer_creator);
    if (net.load_param(argv[1]) || net.load_model(argv[2])) return 3;

    int i = 7;
    std::vector<std::pair<std::string, ncnn::Mat>> inputs;
    for (; i < argc && std::string(argv[i]) != "="; i++)
    {
        const std::vector<std::string> f = split(argv[i]);
        if (f.size() != 5) return 2;
        const int w = atoi(f[1].c_str()), h = atoi(f[2].c_str()), c = atoi(f[3].c_str());
        ncnn::Mat m(w, h, c);
        FILE* fp = fopen(f[4].c_str(), "rb");
        if (!fp) return 2;
        for (int q = 0; q < c; q++)
            if (fread(m.channel(q), 4, (size_t)w * h, fp) != (size_t)w * h) return 2;
        fclose(fp);
        inputs.emplace_back(f[0], m);
    }
    ncnn::Extractor ex = net.create_extractor();
    for (const auto& input : inputs) ex.input(input.first.c_str(), input.second);
    const int first = i + 1;
    for (i = first; i < argc; i++)
    {
        const std::vector<std::string> f = split(argv[i]);
        ncnn::Mat out;
        if (f.size() != 2 || ex.extract(f[0].c_str(), out) != 0) return 4;
        FILE* fp = fopen(f[1].c_str(), "wb");
        if (!fp) return 2;
        for (int q = 0; q < out.c; q++) fwrite(out.channel(q), 4, (size_t)out.w * out.h, fp);
        fclose(fp);
    }
    if (repeats <= 0 || !vulkan) return 0;

    // Micro-banc : entrées déjà sur le GPU, exécutions enregistrées dans une seule soumission.
    const ncnn::VulkanDevice* vkdev = net.vulkan_device();
    ncnn::VkAllocator* blobs = vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging = vkdev->acquire_staging_allocator();
    ncnn::Option opt = net.opt;
    opt.blob_vkallocator = opt.workspace_vkallocator = blobs;
    opt.staging_vkallocator = staging;
    std::vector<ncnn::VkMat> gpu(inputs.size());
    {
        ncnn::VkCompute cmd(vkdev);
        for (size_t k = 0; k < inputs.size(); k++) cmd.record_upload(inputs[k].second, gpu[k], opt);
        cmd.submit_and_wait();
    }
    const std::string target = split(argv[first])[0];
    double best = 1e9;
    for (int round = 0; round < 7; round++)
    {
        // Enregistrement compris : ncnn peut soumettre de lui-même un long enregistrement.
        const auto start = std::chrono::steady_clock::now();
        ncnn::VkCompute cmd(vkdev);
        for (int n = 0; n < repeats; n++)
        {
            ncnn::Extractor e = net.create_extractor();
            e.set_blob_vkallocator(blobs);
            e.set_workspace_vkallocator(blobs);
            e.set_staging_vkallocator(staging);
            for (size_t k = 0; k < inputs.size(); k++) e.input(inputs[k].first.c_str(), gpu[k]);
            ncnn::VkMat out;
            if (e.extract(target.c_str(), out, cmd) != 0) return 4;
        }
        if (cmd.submit_and_wait() != 0) return 4;
        const std::chrono::duration<double, std::milli> spent = std::chrono::steady_clock::now() - start;
        best = std::min(best, spent.count() / repeats);
    }
    printf("%.4f\n", best);
    gpu.clear();
    vkdev->reclaim_blob_allocator(blobs);
    vkdev->reclaim_staging_allocator(staging);
    return 0;
}
}

int main(int argc, char** argv)
{
    if (argc < 9) return 2;
    if (std::string(argv[3]) == "vulkan" && ncnn::get_gpu_count() <= 0) return 77;
    const int code = run(argc, argv);
    ncnn::destroy_gpu_instance();
    return code;
}
