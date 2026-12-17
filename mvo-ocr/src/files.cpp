// SPDX-License-Identifier: MIT
#include <stdexcept>
#include <string>

#include "recognizer.hpp"

#ifdef _WIN32
#include <windows.h>
#endif

namespace mvo_ocr {
namespace {

std::FILE *open_utf8(const std::string &path) {
#ifdef _WIN32
    int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, nullptr, 0);
    if (size <= 0) return nullptr;
    std::wstring wide(static_cast<size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, wide.data(), size);
    return _wfopen(wide.c_str(), L"rb");
#else
    return std::fopen(path.c_str(), "rb");
#endif
}

}  // namespace

File::File(const std::string &path) : file_(open_utf8(path)) {
    if (!file_) throw std::runtime_error("fichier introuvable : " + path);
}

File::~File() {
    std::fclose(file_);
}

std::string read_file(const std::string &path) {
    File file(path);
    std::string data;
    char buffer[1 << 16];
    size_t count;
    while ((count = std::fread(buffer, 1, sizeof buffer, file.get())) > 0) data.append(buffer, count);
    if (std::ferror(file.get())) throw std::runtime_error("lecture impossible : " + path);
    return data;
}

bool file_exists(const std::string &path) {
    std::FILE *file = open_utf8(path);
    if (file) std::fclose(file);
    return file != nullptr;
}

}  // namespace mvo_ocr
