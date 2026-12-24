// Empreintes des fichiers d'un modèle, comparées à celles de models.json : l'accélération TensorRT exécute les poids
// de l'extension, elle n'est donc admise que si le modèle chargé est bien celui livré sous ce nom.
#ifndef MUXIVEO_MODEL_FINGERPRINT_H
#define MUXIVEO_MODEL_FINGERPRINT_H

#include <cstddef>
#include <filesystem>
#include <string>

struct ModelFingerprint
{
    std::string param;  // SHA-256 hexadécimal de flownet.param, avant toute réécriture
    std::string bin;    // idem pour flownet.bin
};

std::string sha256_hex(const void* data, size_t size);

// manifest : models.json livré à côté de l'exécutable. Faux avec reason sinon.
bool is_shipped_model(const std::filesystem::path& manifest, const std::string& name, const ModelFingerprint& loaded,
                      std::string& reason, const std::string& stem = "flownet");

#endif
