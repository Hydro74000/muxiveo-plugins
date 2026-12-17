// SPDX-License-Identifier: MIT
#include "json.hpp"

#include <cmath>
#include <cstdio>

namespace mvo_ocr {
namespace {

struct Parser {
    const std::string &text;
    size_t pos = 0;
    int depth = 0;

    [[noreturn]] void fail(const char *what) const {
        throw std::runtime_error(std::string("JSON invalide (") + what + ", octet " + std::to_string(pos) + ")");
    }
    void skip() {
        while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\n' || text[pos] == '\r' || text[pos] == '\t'))
            ++pos;
    }
    bool take(const char *word) {
        size_t n = std::char_traits<char>::length(word);
        if (text.compare(pos, n, word) != 0) return false;
        pos += n;
        return true;
    }
    static void append_utf8(std::string &out, unsigned cp) {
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
    unsigned hex4() {
        if (pos + 4 > text.size()) fail("échappement \\u tronqué");
        unsigned value = 0;
        for (int i = 0; i < 4; ++i) {
            char c = text[pos++];
            value <<= 4;
            if (c >= '0' && c <= '9') value |= unsigned(c - '0');
            else if (c >= 'a' && c <= 'f') value |= unsigned(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') value |= unsigned(c - 'A' + 10);
            else fail("échappement \\u invalide");
        }
        return value;
    }
    std::string string() {
        ++pos;  // guillemet ouvrant
        std::string out;
        while (true) {
            if (pos >= text.size()) fail("chaîne non terminée");
            char c = text[pos++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20) fail("caractère de contrôle dans une chaîne");
            if (c != '\\') {
                out += c;
                continue;
            }
            if (pos >= text.size()) fail("échappement tronqué");
            char e = text[pos++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    unsigned cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00) {
                        if (!take("\\u")) fail("paire de substitution incomplète");
                        unsigned low = hex4();
                        if (low < 0xDC00 || low >= 0xE000) fail("paire de substitution invalide");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    } else if (cp >= 0xDC00 && cp < 0xE000) {
                        fail("substitution basse isolée");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("échappement inconnu");
            }
        }
    }
    // Nombre JSON lu chiffre à chiffre : indépendant de la locale du processus (strtod lirait « 1,5 » en français).
    double number() {
        auto digit = [&] { return pos < text.size() && text[pos] >= '0' && text[pos] <= '9'; };
        double sign = 1;
        if (pos < text.size() && text[pos] == '-') sign = -1, ++pos;
        if (!digit()) fail("valeur inconnue");
        double value = 0;
        while (digit()) value = value * 10 + (text[pos++] - '0');
        if (pos < text.size() && text[pos] == '.') {
            ++pos;
            if (!digit()) fail("nombre invalide");
            for (double scale = 0.1; digit(); scale /= 10) value += (text[pos++] - '0') * scale;
        }
        if (pos < text.size() && (text[pos] == 'e' || text[pos] == 'E')) {
            ++pos;
            int exponent_sign = 1, exponent = 0;
            if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) exponent_sign = text[pos++] == '-' ? -1 : 1;
            if (!digit()) fail("nombre invalide");
            while (digit() && exponent < 10000) exponent = exponent * 10 + (text[pos++] - '0');
            value *= std::pow(10.0, exponent_sign * exponent);
        }
        return sign * value;
    }
    Json value() {
        if (++depth > 64) fail("imbrication trop profonde");
        skip();
        if (pos >= text.size()) fail("fin inattendue");
        Json out;
        char c = text[pos];
        if (c == '{') {
            out.kind = Json::Kind::Object;
            ++pos;
            skip();
            if (pos < text.size() && text[pos] == '}') {
                ++pos;
            } else {
                while (true) {
                    skip();
                    if (pos >= text.size() || text[pos] != '"') fail("clé attendue");
                    std::string key = string();
                    skip();
                    if (pos >= text.size() || text[pos] != ':') fail("« : » attendu");
                    ++pos;
                    out.object[key] = value();
                    skip();
                    if (pos < text.size() && text[pos] == ',') { ++pos; continue; }
                    if (pos < text.size() && text[pos] == '}') { ++pos; break; }
                    fail("« , » ou « } » attendu");
                }
            }
        } else if (c == '[') {
            out.kind = Json::Kind::Array;
            ++pos;
            skip();
            if (pos < text.size() && text[pos] == ']') {
                ++pos;
            } else {
                while (true) {
                    out.array.push_back(value());
                    skip();
                    if (pos < text.size() && text[pos] == ',') { ++pos; continue; }
                    if (pos < text.size() && text[pos] == ']') { ++pos; break; }
                    fail("« , » ou « ] » attendu");
                }
            }
        } else if (c == '"') {
            out.kind = Json::Kind::String;
            out.string = string();
        } else if (take("true")) {
            out.kind = Json::Kind::Bool;
            out.boolean = true;
        } else if (take("false")) {
            out.kind = Json::Kind::Bool;
        } else if (take("null")) {
            out.kind = Json::Kind::Null;
        } else {
            out.number = number();
            out.kind = Json::Kind::Number;
        }
        --depth;
        return out;
    }
};

}  // namespace

Json parse_json(const std::string &text) {
    Parser parser{text};
    Json out = parser.value();
    parser.skip();
    if (parser.pos != text.size()) parser.fail("contenu après le document");
    return out;
}

std::string quote_json(const std::string &value) {
    std::string out = "\"";
    for (char c : value) {
        auto u = static_cast<unsigned char>(c);
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (u < 0x20) {
            char buffer[8];
            std::snprintf(buffer, sizeof buffer, "\\u%04x", u);
            out += buffer;
        } else out += c;
    }
    return out + "\"";
}

}  // namespace mvo_ocr
