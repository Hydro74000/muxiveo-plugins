#include "model_fingerprint.h"

#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

namespace {
inline uint32_t rotr(uint32_t v, int n) { return (v >> n) | (v << (32 - n)); }

void compress(uint32_t state[8], const unsigned char* block)
{
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = uint32_t(block[4 * i]) << 24 | uint32_t(block[4 * i + 1]) << 16 | uint32_t(block[4 * i + 2]) << 8 | block[4 * i + 3];
    for (int i = 16; i < 64; i++)
        w[i] = w[i - 16] + (rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7]
               + (rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10));
    uint32_t v[8];
    memcpy(v, state, sizeof v);
    for (int i = 0; i < 64; i++)
    {
        const uint32_t a = v[7] + (rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + K[i] + w[i];
        const uint32_t b = (rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
        for (int k = 7; k > 0; k--) v[k] = v[k - 1];
        v[4] += a;
        v[0] = a + b;
    }
    for (int k = 0; k < 8; k++) state[k] += v[k];
}

// Objet JSON qui suit la clé `key` dans [from, to) ; from et to deviennent ses bornes. Texte lu à plat : le manifeste
// est un fichier livré, de forme connue ; toute surprise équivaut à une clé absente.
bool enter(const std::string& text, const std::string& key, size_t& from, size_t& to)
{
    size_t at = text.find("\"" + key + "\"", from);
    if (at == std::string::npos || at >= to) return false;
    at += key.size() + 2;
    while (at < to && (isspace((unsigned char)text[at]) || text[at] == ':')) at++;
    if (at >= to || text[at] != '{') return false;
    from = at + 1;
    int depth = 1;
    bool quoted = false;
    for (size_t i = from; i < to; i++)
    {
        if (quoted) { if (text[i] == '\\') i++; else if (text[i] == '"') quoted = false; }
        else if (text[i] == '"') quoted = true;
        else if (text[i] == '{') depth++;
        else if (text[i] == '}' && --depth == 0) { to = i; return true; }
    }
    return false;
}

std::string file_digest(const std::string& text, const std::string& file, size_t from, size_t to)
{
    if (!enter(text, file, from, to)) return "";
    size_t at = text.find("\"sha256\"", from);
    if (at == std::string::npos || at >= to || (at = text.find('"', at + 8)) == std::string::npos || at + 65 >= to) return "";
    const std::string digest = text.substr(at + 1, 64);
    return digest.find_first_not_of("0123456789abcdef") == std::string::npos ? digest : "";
}
}

std::string sha256_hex(const void* data, size_t size)
{
    uint32_t state[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const unsigned char* bytes = static_cast<const unsigned char*>(data);
    size_t done = 0;
    for (; size - done >= 64; done += 64) compress(state, bytes + done);
    unsigned char tail[128] = {0};
    const size_t rest = size - done, total = rest < 56 ? 64 : 128;
    if (rest) memcpy(tail, bytes + done, rest);
    tail[rest] = 0x80;
    const uint64_t bits = uint64_t(size) * 8;
    for (int i = 0; i < 8; i++) tail[total - 1 - i] = (unsigned char)(bits >> (8 * i));
    for (size_t i = 0; i < total; i += 64) compress(state, tail + i);
    std::string hex;
    for (const uint32_t v : state)
        for (int shift = 28; shift >= 0; shift -= 4) hex += "0123456789abcdef"[(v >> shift) & 15];
    return hex;
}

bool is_shipped_model(const std::filesystem::path& manifest, const std::string& name, const ModelFingerprint& loaded,
                      std::string& reason, const std::string& stem)
{
    std::ifstream file(manifest, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (!file.is_open() || text.empty())
    {
        reason = "models.json absent à côté de l'exécutable, modèle non vérifiable";
        return false;
    }
    size_t from = 0, to = text.size();
    if (!enter(text, "models", from, to) || !enter(text, name, from, to) || !enter(text, "files", from, to))
    {
        reason = "modèle " + name + " absent de models.json";
        return false;
    }
    if (loaded.param.empty() || loaded.param != file_digest(text, stem + ".param", from, to)
        || loaded.bin.empty() || loaded.bin != file_digest(text, stem + ".bin", from, to))
    {
        reason = "les fichiers du modèle " + name + " diffèrent de ceux livrés sous ce nom";
        return false;
    }
    return true;
}
