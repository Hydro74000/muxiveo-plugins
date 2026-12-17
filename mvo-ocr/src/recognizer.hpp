// SPDX-License-Identifier: MIT
// Modèles de reconnaissance d'une ligne : CTC PP-OCR (ncnn) et Tesseract (LSTM).
#pragma once
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace mvo_ocr {

struct LineImage {
    const uint8_t *pixels;  // niveaux de gris, texte clair sur noir, contigu
    int width;
    int height;
};

struct LineResult {
    std::string text;
    double confidence = 0;
    std::vector<double> chars;  // une confiance par point de code de text
};

// Fichier ouvert en lecture binaire (chemin UTF-8, aussi sous Windows) ; std::runtime_error si absent.
class File {
public:
    explicit File(const std::string &path);
    ~File();
    File(const File &) = delete;
    File &operator=(const File &) = delete;
    std::FILE *get() const { return file_; }

private:
    std::FILE *file_;
};

std::string read_file(const std::string &path);
bool file_exists(const std::string &path);

// Mémoire de travail ncnn d'un fil (allocateurs en pool réutilisés d'un lot à l'autre).
class CtcScratch {
public:
    CtcScratch();
    ~CtcScratch();
    struct State;
    std::unique_ptr<State> state;
};

// Modèle CTC partagé entre les fils (un extracteur ncnn par ligne).
class CtcModel {
public:
    CtcModel(const std::string &base, bool reverse);  // base.ncnn.param, base.ncnn.bin, base.dict.txt
    ~CtcModel();
    LineResult recognize(const LineImage &line, CtcScratch &scratch) const;
    static constexpr int kHeight = 48;

private:
    struct State;
    std::unique_ptr<State> state_;
};

// Paramètres globaux de Tesseract fixés une fois (avant toute instance, depuis un seul fil).
void quiet_tesseract();

// Instance Tesseract d'un fil (non partageable).
class TessLine {
public:
    TessLine(const std::string &traineddata, const std::string &language);
    ~TessLine();
    LineResult recognize(const LineImage &line);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace mvo_ocr
