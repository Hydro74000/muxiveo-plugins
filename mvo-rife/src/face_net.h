// Visages reconstruits : réseaux (voir face_stage.h). Détecteur YuNet sur le processeur ; reconstruction RestoreFormer,
// entrée et sortie allégées, sur le GPU : un visage à la fois. Chargés au premier visage : un film sans visage n'occupe
// aucune mémoire GPU et ne change rien aux autres étages. Avec le plugin TensorRT, le réseau entier tient dans un graphe
// recomposé dans le dossier de cache à partir des poids livrés (face-graph.bin : octets propres et renvois) ; repli Vulkan.
#pragma once
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "face_math.h"
#include "gpu.h"
#include "net.h"
#include "pipeline.h"
#include "trt_backend.h"

namespace face
{

struct Found
{
    Points points{};  // repères, en pixels de l'image réduite
    float width = 0.f;
};

class Detector
{
public:
    bool load(const std::filesystem::path& dir, std::string& error);
    // B, G, R planaire de 0 à 255 (w × h, multiples de 32) ; visages d'au moins min_width, du plus large au plus étroit
    std::vector<Found> run(const float* bgr, int w, int h, float min_width) const;

private:
    ncnn::Net net;
};

// Visage dessiné ou animé, reconnu sur le processeur : le réseau, appris sur de vrais visages, abîmerait ses traits.
class Judge
{
public:
    bool load(const std::filesystem::path& dir, std::string& error);
    bool drawn(const float* rgb) const;  // carré 3 × 512 × 512 (0 à 1) ; exception si le réseau ne répond pas

private:
    static constexpr float DRAWN = -1.f;  // un vrai visage écarté reste simplement tel que le film
    ncnn::Net net;
};

class Restorer
{
public:
    struct Accelerator  // plugin TensorRT ; dossier vide : Vulkan
    {
        std::filesystem::path plugin, cache;
        bool quiet = true;
    };
    ~Restorer();
    // Présence des fichiers (sans GPU).
    static bool present(const std::filesystem::path& dir);
    bool load(ncnn::VulkanDevice* dev, const std::filesystem::path& dir, bool fp16, const Accelerator& trt, std::string& error);
    bool loaded() const { return dev != nullptr; }
    // rgb : carré 3 × 512 × 512 (0 à 1) → luma reconstruite
    bool run(const float* rgb, Plane& luma, std::string& error);
    void trim();  // mémoire de travail rendue au GPU
    std::string backend() const { return trt ? trt->description() : "Vulkan"; }

private:
    void release();
    bool load_vulkan(std::string& error);
    bool load_trt(const Accelerator& a, std::string& reason);
    bool run_trt(const float* rgb, Plane& luma, std::string& why);
    void record_copy(ncnn::VkCompute& cmd, const ncnn::VkMat& from, int channels, const ncnn::VkMat& to) const;
    ncnn::VulkanDevice* dev = nullptr;
    std::filesystem::path dir;
    bool fp16 = true;
    std::unique_ptr<TrtBackend> trt;
    ncnn::Pipeline* copy = nullptr;
    ncnn::Option trt_opt;
    ncnn::VkAllocator *blobs = nullptr, *staging = nullptr;
    ncnn::Net encoder, decoder;
    std::vector<float> book, norm;  // dictionnaire : 1024 formes de 256 valeurs
};

}  // namespace face
