// Visages reconstruits : réseaux (voir face_stage.h). Détecteur YuNet sur le processeur ; reconstruction RestoreFormer,
// entrée et sortie allégées, sur le GPU : un visage à la fois. Chargés au premier visage : un film sans visage n'occupe
// aucune mémoire GPU et ne change rien aux autres étages.
#pragma once
#include <filesystem>
#include <string>
#include <vector>

#include "face_math.h"
#include "gpu.h"
#include "net.h"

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

class Restorer
{
public:
    ~Restorer();
    // Présence des fichiers (sans GPU).
    static bool present(const std::filesystem::path& dir);
    bool load(ncnn::VulkanDevice* dev, const std::filesystem::path& dir, bool fp16, std::string& error);
    bool loaded() const { return dev != nullptr; }
    // rgb : carré 3 × 512 × 512 (0 à 1) → luma reconstruite
    bool run(const float* rgb, Plane& luma, std::string& error);
    void trim();  // mémoire de travail rendue au GPU

private:
    void release();
    ncnn::VulkanDevice* dev = nullptr;
    ncnn::VkAllocator *blobs = nullptr, *staging = nullptr;
    ncnn::Net encoder, decoder;
    std::vector<float> book, norm;  // dictionnaire : 1024 formes de 256 valeurs
};

}  // namespace face
