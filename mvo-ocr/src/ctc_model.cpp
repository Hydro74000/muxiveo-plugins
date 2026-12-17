// SPDX-License-Identifier: MIT
// Reconnaissance PP-OCR : prétraitement et décodage CTC du banc B5 (hauteur 48, valeurs dans [-1, 1], largeur
// complétée à 320 au moins avec une marge droite de 32 colonnes à 0, soit du gris).
#include <net.h>

#include <algorithm>
#include <stdexcept>

#include "recognizer.hpp"

namespace mvo_ocr {
namespace {

std::vector<uint32_t> code_points(const std::string &text) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < text.size();) {
        auto c = static_cast<unsigned char>(text[i]);
        int extra = c < 0x80 ? 0 : c < 0xE0 ? 1 : c < 0xF0 ? 2 : 3;
        uint32_t cp = extra == 0 ? c : extra == 1 ? (c & 0x1Fu) : extra == 2 ? (c & 0x0Fu) : (c & 0x07u);
        for (int k = 1; k <= extra && i + k < text.size(); ++k)
            cp = (cp << 6) | (static_cast<unsigned char>(text[i + k]) & 0x3Fu);
        out.push_back(cp);
        i += static_cast<size_t>(extra) + 1;
    }
    return out;
}

void append_utf8(std::string &out, uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

bool kept_latin(uint32_t cp) {  // [a-zA-Z0-9 :*./%+-] de pred_reverse (PaddleOCR)
    return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') || (cp >= '0' && cp <= '9') || cp == ' ' ||
           cp == ':' || cp == '*' || cp == '.' || cp == '/' || cp == '%' || cp == '+' || cp == '-';
}

// Ordre visuel → logique (modèle arabe) : séquences latines et chiffres gardés, le reste inversé.
void reverse_visual(std::vector<uint32_t> &cps, std::vector<double> &confs) {
    std::vector<std::pair<std::vector<uint32_t>, std::vector<double>>> parts;
    std::pair<std::vector<uint32_t>, std::vector<double>> current;
    for (size_t i = 0; i < cps.size(); ++i) {
        if (!kept_latin(cps[i])) {
            if (!current.first.empty()) parts.push_back(std::move(current));
            current = {};
            parts.push_back({{cps[i]}, {confs[i]}});
        } else {
            current.first.push_back(cps[i]);
            current.second.push_back(confs[i]);
        }
    }
    if (!current.first.empty()) parts.push_back(std::move(current));
    cps.clear();
    confs.clear();
    for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
        cps.insert(cps.end(), it->first.begin(), it->first.end());
        confs.insert(confs.end(), it->second.begin(), it->second.end());
    }
}

}  // namespace

struct CtcScratch::State {
    ncnn::UnlockedPoolAllocator blobs;
    ncnn::PoolAllocator workspace;
};

CtcScratch::CtcScratch() : state(std::make_unique<State>()) {}
CtcScratch::~CtcScratch() = default;

struct CtcModel::State {
    ncnn::Net net;
    std::vector<std::string> tokens;  // indice 0 = blanc CTC
    bool reverse = false;
};

CtcModel::CtcModel(const std::string &base, bool reverse) : state_(std::make_unique<State>()) {
    state_->reverse = reverse;
    state_->net.opt.num_threads = 1;  // parallélisme par lignes (un fil par ligne)
    state_->net.opt.use_vulkan_compute = false;
    {
        File param(base + ".ncnn.param");
        if (state_->net.load_param(param.get()) != 0)
            throw std::runtime_error("graphe du modèle illisible : " + base + ".ncnn.param");
        File weights(base + ".ncnn.bin");
        if (state_->net.load_model(weights.get()) != 0)
            throw std::runtime_error("poids du modèle illisibles : " + base + ".ncnn.bin");
    }
    std::string dict = read_file(base + ".dict.txt");
    state_->tokens.emplace_back();
    size_t start = 0;
    while (start < dict.size()) {
        size_t end = dict.find('\n', start);
        if (end == std::string::npos) end = dict.size();
        state_->tokens.push_back(dict.substr(start, end - start));
        start = end + 1;
    }
    if (state_->tokens.size() < 2) throw std::runtime_error("dictionnaire vide : " + base + ".dict.txt");
}

CtcModel::~CtcModel() = default;

LineResult CtcModel::recognize(const LineImage &line, CtcScratch &scratch) const {
    const int width = std::max(line.width + 32, 320);
    ncnn::Mat input(width, kHeight, 3, 4u, &scratch.state->blobs);
    input.fill(0.f);
    for (int y = 0; y < kHeight; ++y) {
        const uint8_t *row = line.pixels + static_cast<size_t>(y) * line.width;
        float *c0 = input.channel(0).row(y);
        for (int x = 0; x < line.width; ++x) c0[x] = row[x] / 127.5f - 1.f;
        std::copy(c0, c0 + line.width, static_cast<float *>(input.channel(1).row(y)));
        std::copy(c0, c0 + line.width, static_cast<float *>(input.channel(2).row(y)));
    }
    ncnn::Extractor extractor = state_->net.create_extractor();
    extractor.set_blob_allocator(&scratch.state->blobs);
    extractor.set_workspace_allocator(&scratch.state->workspace);
    ncnn::Mat output;
    if (extractor.input("in0", input) != 0 || extractor.extract("out0", output) != 0)
        throw std::runtime_error("inférence ncnn en échec");
    if (output.dims != 2 || output.w != static_cast<int>(state_->tokens.size()))
        throw std::runtime_error("sortie du modèle incompatible avec son dictionnaire");
    std::vector<uint32_t> cps;
    std::vector<double> confs;
    double sum = 0;  // confiance de la ligne : moyenne par jeton gardé (banc B5)
    int kept = 0;
    int previous = -1;
    for (int t = 0; t < output.h; ++t) {
        const float *probabilities = output.row(t);
        int best = static_cast<int>(std::max_element(probabilities, probabilities + output.w) - probabilities);
        if (best != previous && best != 0) {
            sum += probabilities[best];
            ++kept;
            for (uint32_t cp : code_points(state_->tokens[static_cast<size_t>(best)])) {
                cps.push_back(cp);
                confs.push_back(probabilities[best]);
            }
        }
        previous = best;
    }
    if (state_->reverse) reverse_visual(cps, confs);
    LineResult result;
    for (uint32_t cp : cps) append_utf8(result.text, cp);
    result.chars = confs;
    result.confidence = kept ? sum / kept : 0.0;
    return result;
}

}  // namespace mvo_ocr
