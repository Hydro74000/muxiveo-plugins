// SPDX-License-Identifier: MIT
// Reconnaissance Tesseract (LSTM, ligne unique) : image inversée (texte sombre sur clair) bordée de 8 pixels
// blancs, mots joints par une espace, confiance moyenne des mots (banc B5).
#include <tesseract/baseapi.h>
#include <tesseract/resultiterator.h>

#include <memory>
#include <mutex>
#include <stdexcept>

#include "recognizer.hpp"

namespace mvo_ocr {
namespace {

constexpr int kBorder = 8;

#ifdef _WIN32
constexpr const char *kNullDevice = "NUL";
#else
constexpr const char *kNullDevice = "/dev/null";
#endif

size_t utf8_length(const std::string &text) {
    size_t count = 0;
    for (char c : text) count += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
    return count;
}

std::string trimmed(const std::string &text) {
    size_t start = text.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return {};
    size_t end = text.find_last_not_of(" \t\r\n");
    return text.substr(start, end - start + 1);
}

}  // namespace

struct TessLine::State {
    tesseract::TessBaseAPI api;
    std::vector<uint8_t> canvas;
};

void quiet_tesseract() {
    // ``debug_file`` est un paramètre global de Tesseract : fixé une seule fois pour tout le processus, avant toute
    // instance (une écriture par instance, concurrente entre fils, serait une course sur la même chaîne).
    static std::once_flag once;
    std::call_once(once, [] {
        tesseract::TessBaseAPI api;
        api.SetVariable("debug_file", kNullDevice);
    });
}

TessLine::TessLine(const std::string &traineddata, const std::string &language) : state_(std::make_unique<State>()) {
    if (state_->api.Init(traineddata.data(), static_cast<int>(traineddata.size()), language.c_str(),
                         tesseract::OEM_LSTM_ONLY, nullptr, 0, nullptr, nullptr, false, nullptr) != 0)
        throw std::runtime_error("modèle Tesseract « " + language + " » illisible");
    state_->api.SetPageSegMode(tesseract::PSM_SINGLE_LINE);
}

TessLine::~TessLine() {
    state_->api.End();
}

LineResult TessLine::recognize(const LineImage &line) {
    const int width = line.width + 2 * kBorder;
    const int height = line.height + 2 * kBorder;
    state_->canvas.assign(static_cast<size_t>(width) * height, 255);
    for (int y = 0; y < line.height; ++y) {
        const uint8_t *row = line.pixels + static_cast<size_t>(y) * line.width;
        uint8_t *target = state_->canvas.data() + static_cast<size_t>(y + kBorder) * width + kBorder;
        for (int x = 0; x < line.width; ++x) target[x] = static_cast<uint8_t>(255 - row[x]);
    }
    auto &api = state_->api;
    api.SetImage(state_->canvas.data(), width, height, 1, width);
    api.SetSourceResolution(70);  // résolution supposée par la ligne de commande sur une image sans DPI
    if (api.Recognize(nullptr) != 0) throw std::runtime_error("reconnaissance Tesseract en échec");
    std::vector<std::pair<std::string, double>> words;
    std::unique_ptr<tesseract::ResultIterator> it(api.GetIterator());
    if (it) {
        do {
            std::unique_ptr<char[]> word(it->GetUTF8Text(tesseract::RIL_WORD));
            if (!word) continue;
            std::string text = trimmed(word.get());
            if (!text.empty()) words.emplace_back(text, it->Confidence(tesseract::RIL_WORD) / 100.0);
        } while (it->Next(tesseract::RIL_WORD));
    }
    api.Clear();
    LineResult result;
    double sum = 0;
    for (const auto &word : words) sum += word.second;
    result.confidence = words.empty() ? 0.0 : sum / static_cast<double>(words.size());
    for (size_t i = 0; i < words.size(); ++i) {
        if (i) {
            result.text += ' ';
            result.chars.push_back(result.confidence);
        }
        result.text += words[i].first;
        result.chars.insert(result.chars.end(), utf8_length(words[i].first), words[i].second);
    }
    return result;
}

}  // namespace mvo_ocr
