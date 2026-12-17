// SPDX-License-Identifier: MIT
// Lecture JSON minimale (routes.json) et échappement des chaînes de sortie.
#pragma once
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mvo_ocr {

struct Json {
    enum class Kind { Null, Bool, Number, String, Array, Object } kind = Kind::Null;
    bool boolean = false;
    double number = 0;
    std::string string;
    std::vector<Json> array;
    std::map<std::string, Json> object;

    const Json *find(const std::string &key) const {
        auto it = object.find(key);
        return kind == Kind::Object && it != object.end() ? &it->second : nullptr;
    }
};

// Document complet ; std::runtime_error si mal formé.
Json parse_json(const std::string &text);
// Chaîne JSON entre guillemets (UTF-8 conservé, caractères de contrôle échappés).
std::string quote_json(const std::string &value);

}  // namespace mvo_ocr
