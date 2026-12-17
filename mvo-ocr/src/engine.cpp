// SPDX-License-Identifier: MIT
// ABI C de MVO-OCR (docs/ocr-abi.md) : routes par langue, modèles chargés à la demande, lignes d'un lot réparties
// sur les fils (un extracteur ncnn par ligne, une instance Tesseract par fil et par langue).
#include <leptonica/allheaders.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <map>
#include <mutex>
#include <thread>

#include "json.hpp"
#include "ocr_abi.h"
#include "recognizer.hpp"

using namespace mvo_ocr;

namespace {

struct ModelSpec {
    std::string engine;    // "ncnn" | "tesseract"
    std::string files;     // ncnn : base relative au paquet
    std::string language;  // tesseract : nom du traineddata
    bool reverse = false;
};

struct UnavailableError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Nombre de 0 à 1 écrit sans dépendre de la locale du processus (virgule décimale exclue).
void append_unit(std::string &out, double value) {
    if (!std::isfinite(value)) value = 0;
    auto micro = static_cast<long long>(std::llround(std::clamp(value, 0.0, 1.0) * 1e6));
    out += std::to_string(micro / 1000000);
    out += '.';
    std::string fraction = std::to_string(micro % 1000000);
    out.append(6 - fraction.size(), '0');
    out += fraction;
}

bool uniform(const LineImage &line) {
    const size_t size = static_cast<size_t>(line.width) * static_cast<size_t>(line.height);
    return std::all_of(line.pixels, line.pixels + size, [&](uint8_t v) { return v == line.pixels[0]; });
}

std::string capabilities_json() {
    std::string out = "{\"name\":\"mvo-ocr\",\"version\":\"" MVO_OCR_VERSION "\",\"abi\":";
    out += std::to_string(MVO_OCR_ABI);
    out += ",\"line_height\":" + std::to_string(CtcModel::kHeight);
    out += ",\"min_width\":1,\"right_margin\":0";
    out += ",\"max_batch\":" + std::to_string(MVO_OCR_MAX_BATCH);
    out += ",\"max_width\":" + std::to_string(MVO_OCR_MAX_WIDTH);
    out += ",\"input\":\"gray8-light-on-black\"";
    out += ",\"engines\":{\"ncnn\":\"" MVO_OCR_NCNN_VERSION "\",\"tesseract\":\"" MVO_OCR_TESSERACT_VERSION
           "\",\"leptonica\":\"" MVO_OCR_LEPTONICA_VERSION "\"}}";
    return out;
}

}  // namespace

struct mvo_ocr_engine {
    std::string root;
    int threads = 1;
    std::map<std::string, ModelSpec> models;
    std::map<std::string, std::string> routes;  // langue → modèle
    std::string routes_json = "{}";
    std::string result = "[]";
    std::string error;
    std::atomic<bool> cancel{false};
    std::atomic<bool> busy{false};
    std::mutex load;
    std::map<std::string, std::unique_ptr<CtcModel>> ctc;
    std::map<std::string, std::string> tessdata;  // octets du traineddata, partagés par les fils
    std::vector<std::map<std::string, std::unique_ptr<TessLine>>> tess;  // par fil
    std::vector<std::unique_ptr<CtcScratch>> scratch;                     // par fil

    std::string path(const std::string &relative) const { return root + "/" + relative; }

    bool available(const ModelSpec &spec) const {
        if (spec.engine == "ncnn")
            return file_exists(path(spec.files + ".ncnn.param")) && file_exists(path(spec.files + ".ncnn.bin")) &&
                   file_exists(path(spec.files + ".dict.txt"));
        return spec.engine == "tesseract" && file_exists(path("tessdata/" + spec.language + ".traineddata"));
    }

    void read_routes() {
        Json doc = parse_json(read_file(path("routes.json")));
        const Json *version = doc.find("version");
        if (!version || version->number != 1) throw std::runtime_error("routes.json : version inconnue");
        const Json *models_doc = doc.find("models");
        const Json *languages = doc.find("languages");
        if (!models_doc || !languages || models_doc->kind != Json::Kind::Object ||
            languages->kind != Json::Kind::Object)
            throw std::runtime_error("routes.json : « models » ou « languages » absent");
        for (const auto &[name, entry] : models_doc->object) {
            ModelSpec spec;
            if (const Json *engine = entry.find("engine")) spec.engine = engine->string;
            if (const Json *files = entry.find("files")) spec.files = files->string;
            if (const Json *language = entry.find("language")) spec.language = language->string;
            if (const Json *reverse = entry.find("reverse")) spec.reverse = reverse->boolean;
            models[name] = spec;
        }
        routes_json = "{";
        for (const auto &[language, model] : languages->object) {
            auto it = models.find(model.string);
            if (it == models.end() || !available(it->second)) continue;
            routes[language] = model.string;
            if (routes_json.size() > 1) routes_json += ',';
            routes_json += quote_json(language) + ":" + quote_json(model.string);
        }
        routes_json += "}";
    }

    const CtcModel &ctc_model(const std::string &name, const ModelSpec &spec) {
        std::lock_guard<std::mutex> guard(load);
        auto &slot = ctc[name];
        if (!slot) {
            try {
                slot = std::make_unique<CtcModel>(path(spec.files), spec.reverse);
            } catch (const std::exception &exc) {
                throw UnavailableError(std::string("modèle « ") + name + " » indisponible : " + exc.what());
            }
        }
        return *slot;
    }

    CtcScratch &ctc_scratch(size_t worker) {
        auto &slot = scratch[worker];
        if (!slot) slot = std::make_unique<CtcScratch>();
        return *slot;
    }

    TessLine &tess_line(size_t worker, const std::string &name, const ModelSpec &spec) {
        auto &slot = tess[worker][name];
        if (!slot) {
            const std::string *data;
            {
                std::lock_guard<std::mutex> guard(load);
                auto &bytes = tessdata[name];
                if (bytes.empty()) {
                    try {
                        bytes = read_file(path("tessdata/" + spec.language + ".traineddata"));
                    } catch (const std::exception &exc) {
                        throw UnavailableError(std::string("modèle « ") + name + " » indisponible : " + exc.what());
                    }
                }
                data = &bytes;
            }
            try {
                slot = std::make_unique<TessLine>(*data, spec.language);
            } catch (const std::exception &exc) {
                throw UnavailableError(exc.what());
            }
        }
        return *slot;
    }
};


namespace {

void set_error(mvo_ocr_engine *engine, const char *message) noexcept {
    try {
        engine->error = message;
    } catch (...) {
        engine->error.clear();
    }
}

int recognize_batch(mvo_ocr_engine *engine, const char *language, int count, const uint8_t *const *lines,
                    const int32_t *widths, int32_t height) {
    engine->cancel.store(false);
    engine->error.clear();
    if (count < 1 || count > MVO_OCR_MAX_BATCH || !lines || !widths || height != CtcModel::kHeight) {
        engine->error = "lot hors contrat (1 à 64 lignes de " + std::to_string(CtcModel::kHeight) + " pixels)";
        return MVO_OCR_INPUT_ERROR;
    }
    for (int i = 0; i < count; ++i) {
        if (!lines[i] || widths[i] < 1 || widths[i] > MVO_OCR_MAX_WIDTH) {
            engine->error = "ligne " + std::to_string(i) + " hors contrat (largeur 1 à 4096)";
            return MVO_OCR_INPUT_ERROR;
        }
    }
    auto route = engine->routes.find(language ? language : "");
    if (route == engine->routes.end()) {
        engine->error = std::string("langue « ") + (language && *language ? language : "und") + " » sans modèle OCR";
        return MVO_OCR_UNAVAILABLE;
    }
    const std::string &name = route->second;
    const ModelSpec &spec = engine->models.at(name);
    std::vector<LineResult> results(static_cast<size_t>(count));
    std::atomic<int> next{0};
    std::mutex failure;
    std::string message;
    int status = MVO_OCR_OK;
    auto fail = [&](int code, const char *what) noexcept {  // jamais d'exception hors d'un fil
        std::lock_guard<std::mutex> guard(failure);
        if (status != MVO_OCR_OK) return;
        status = code;
        try {
            message = what;
        } catch (...) {
            message.clear();
        }
    };
    auto work = [&](size_t worker) {
        try {
            while (!engine->cancel.load()) {
                int i = next.fetch_add(1);
                if (i >= count) return;
                LineImage line{lines[i], widths[i], height};
                if (uniform(line)) continue;  // aucun contenu : texte vide (Tesseract inventerait un signe)
                results[static_cast<size_t>(i)] = spec.engine == "ncnn"
                    ? engine->ctc_model(name, spec).recognize(line, engine->ctc_scratch(worker))
                    : engine->tess_line(worker, name, spec).recognize(line);
            }
        } catch (const UnavailableError &exc) {
            fail(MVO_OCR_UNAVAILABLE, exc.what());
        } catch (const std::exception &exc) {
            fail(MVO_OCR_ERROR, exc.what());
        } catch (...) {
            fail(MVO_OCR_ERROR, "échec interne de mvo-ocr");
        }
        next.store(count);
    };
    size_t workers = std::min(static_cast<size_t>(engine->threads), static_cast<size_t>(count));
    std::vector<std::thread> pool;
    try {
        pool.reserve(workers);
        for (size_t w = 1; w < workers; ++w) pool.emplace_back(work, w);
    } catch (const std::exception &) {
        // Fil refusé par le système : les fils déjà lancés et l'appelant se partagent le lot.
    }
    work(0);
    for (auto &thread : pool) thread.join();
    if (status != MVO_OCR_OK) {
        engine->error = message;
        return status;
    }
    if (engine->cancel.load()) {
        engine->error = "reconnaissance annulée";
        return MVO_OCR_CANCELLED;
    }
    std::string out = "[";
    for (size_t i = 0; i < results.size(); ++i) {
        if (i) out += ',';
        out += "{\"text\":" + quote_json(results[i].text) + ",\"confidence\":";
        append_unit(out, results[i].confidence);
        out += ",\"chars\":[";
        for (size_t k = 0; k < results[i].chars.size(); ++k) {
            if (k) out += ',';
            append_unit(out, results[i].chars[k]);
        }
        out += "]}";
    }
    engine->result = out + "]";
    return MVO_OCR_OK;
}

}  // namespace

extern "C" {

MVO_OCR_EXPORT uint32_t mvo_ocr_abi_version(void) {
    return MVO_OCR_ABI;
}

MVO_OCR_EXPORT const char *mvo_ocr_capabilities(void) {
    try {
        static const std::string value = capabilities_json();
        return value.c_str();
    } catch (...) {
        return "{}";  // mémoire épuisée : capacités inconnues, refusées par Muxiveo
    }
}

MVO_OCR_EXPORT mvo_ocr_engine *mvo_ocr_open(const char *data_dir, int threads) {
    std::unique_ptr<mvo_ocr_engine> engine;
    try {
        engine = std::make_unique<mvo_ocr_engine>();
        static std::once_flag quiet;
        std::call_once(quiet, [] { setMsgSeverity(L_SEVERITY_NONE); });
        quiet_tesseract();  // paramètre global, avant tout fil de reconnaissance
        unsigned hardware = std::max(1u, std::thread::hardware_concurrency());
        engine->threads = threads > 0 ? threads : static_cast<int>(std::min(6u, hardware));
        engine->tess.resize(static_cast<size_t>(engine->threads));
        engine->scratch.resize(static_cast<size_t>(engine->threads));
    } catch (...) {
        return nullptr;
    }
    try {
        if (!data_dir || !*data_dir) throw std::runtime_error("dossier du paquet non indiqué");
        engine->root = data_dir;
        engine->read_routes();
    } catch (const std::exception &exc) {
        engine->routes.clear();
        engine->routes_json = "{}";
        set_error(engine.get(), exc.what());
    } catch (...) {
        engine->routes.clear();
        engine->routes_json = "{}";
        set_error(engine.get(), "échec interne de mvo-ocr");
    }
    return engine.release();
}

MVO_OCR_EXPORT const char *mvo_ocr_routes(const mvo_ocr_engine *engine) {
    return engine ? engine->routes_json.c_str() : "{}";
}

MVO_OCR_EXPORT int mvo_ocr_recognize(mvo_ocr_engine *engine, const char *language, int count,
                                     const uint8_t *const *lines, const int32_t *widths, int32_t height) {
    if (!engine) return MVO_OCR_INPUT_ERROR;
    if (engine->busy.exchange(true)) return MVO_OCR_ERROR;  // hors contrat : rien d'écrit (l'autre appel s'en sert)
    struct Release {
        std::atomic<bool> &flag;
        ~Release() { flag.store(false); }
    } release{engine->busy};
    try {
        return recognize_batch(engine, language, count, lines, widths, height);
    } catch (const std::exception &exc) {
        set_error(engine, exc.what());
    } catch (...) {
        set_error(engine, "échec interne de mvo-ocr");
    }
    return MVO_OCR_ERROR;
}

MVO_OCR_EXPORT const char *mvo_ocr_result(const mvo_ocr_engine *engine) {
    return engine ? engine->result.c_str() : "[]";
}

MVO_OCR_EXPORT const char *mvo_ocr_error(const mvo_ocr_engine *engine) {
    return engine ? engine->error.c_str() : "moteur absent";
}

MVO_OCR_EXPORT void mvo_ocr_cancel(mvo_ocr_engine *engine) {
    if (engine) engine->cancel.store(true);
}

MVO_OCR_EXPORT void mvo_ocr_close(mvo_ocr_engine *engine) {
    delete engine;
}

}  // extern "C"
