// Muxiveo — muxiveo-rife : interpolation d'images RIFE v4 (Vulkan/ncnn) en flux y4m.
//
//   ffmpeg -i src.mkv -f yuv4mpegpipe -strict -1 - | muxiveo-rife --factor 2 | encodeur
//
// Les trames d'origine sont recopiées octet pour octet ; seules les trames
// intermédiaires sont générées. Les changements de scène (et les trames
// identiques) produisent une duplication au lieu d'une interpolation.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#if _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#include <shellapi.h>
#elif __APPLE__
#include <mach-o/dyld.h>
#include <unistd.h>
#else
#include <unistd.h>
#endif
#ifdef __GLIBC__
#include <malloc.h>
#endif

#include "engine.h"
#include "gpu_watchdog.h"
#include "nvof.h"
#include "cuda_driver.h"
#include "trt_backend.h"
#include "restore_stage.h"
#include "face_stage.h"
#include "scene_cut.h"
#include "sharpen.h"
#include "frame_stats.h"
#include "numparse.h"
#include <limits>
#include "y4m.h"

#ifndef MUXIVEO_RIFE_VERSION
#define MUXIVEO_RIFE_VERSION "dev"
#endif
// Contrat avec Muxiveo (flux y4m, règle du nombre de trames, lignes info/progress/done sur stderr, codes de
// sortie) : incrémenté à toute rupture ; les ajouts compatibles se lisent dans --capabilities.
#define MUXIVEO_RIFE_CONTRACT 1
#ifndef MUXIVEO_RIFE_NCNN_VERSION
#define MUXIVEO_RIFE_NCNN_VERSION "?"
#endif

enum ExitCode
{
    EXIT_OK = 0,
    EXIT_USAGE = 1,
    EXIT_INPUT = 2,
    EXIT_GPU = 3,
    EXIT_IO = 4,
    EXIT_VRAM = 5,
};

static const char* DEFAULT_MODEL = "rife-v4.6";

// ---------------------------------------------------------------------------
// Utilitaires
// ---------------------------------------------------------------------------

namespace fs = std::filesystem;

static fs::path path_from_utf8(const std::string& s)
{
#if _WIN32
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, 0, 0);
    std::wstring w(n > 0 ? n - 1 : 0, L'\0');
    if (n > 1)
        MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    return fs::path(w);
#else
    return fs::path(s);
#endif
}

static std::string path_to_utf8(const fs::path& p)
{
#if _WIN32
    const std::wstring& w = p.native();
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, 0, 0, 0, 0);
    std::string s(n > 0 ? n - 1 : 0, '\0');
    if (n > 1)
        WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, &s[0], n, 0, 0);
    return s;
#else
    return p.string();
#endif
}

static fs::path executable_dir(const char* argv0)
{
#if _WIN32
    wchar_t buf[32768];
    DWORD n = GetModuleFileNameW(0, buf, 32768);
    if (n > 0 && n < 32768)
        return fs::path(std::wstring(buf, n)).parent_path();
#elif __APPLE__
    char buf[4096];
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) == 0)
        return fs::weakly_canonical(fs::path(buf)).parent_path();
#else
    std::error_code ec;
    const fs::path executable = fs::read_symlink("/proc/self/exe", ec);
    if (!ec)
        return executable.parent_path();
#endif
    return fs::absolute(fs::path(argv0 ? argv0 : ".")).parent_path();
}

static FILE* open_file(const fs::path& path, bool write)
{
#if _WIN32
    return _wfopen(path.c_str(), write ? L"wb" : L"rb");
#else
    return fopen(path.c_str(), write ? "wb" : "rb");
#endif
}

static bool parse_ratio(const std::string& s, int64_t& num, int64_t& den)
{
    int64_t n = 0, d = 1;
    const size_t sep = s.find_first_of("/:");
    if (sep != std::string::npos)
    {
        // « a/b » ou « a:b » : deux entiers stricts, chacun sur 31 bits.
        if (!parse_int64_strict(s.substr(0, sep), 1, Y4M_MAX_RATE_TERM, n)
                || !parse_int64_strict(s.substr(sep + 1), 1, Y4M_MAX_RATE_TERM, d))
            return false;
    }
    else
    {
        // décimal toléré (ex. 59.94) : converti en fraction /1000 ; NaN, infini
        // et suffixes refusés.
        double v = 0.0;
        if (!parse_double_strict(s, 0.0, (double)Y4M_MAX_RATE_TERM, v))
            return false;
        if (std::floor(v) == v)
        {
            n = (int64_t)v;
            d = 1;
        }
        else
        {
            n = (int64_t)std::llround(v * 1000.0);
            d = 1000;
        }
    }
    if (n <= 0 || d <= 0)
        return false;
    int64_t g = std::gcd(n, d);
    num = n / g;
    den = d / g;
    return true;
}

// Option entière stricte : message d'erreur explicite si la valeur est invalide.
static bool parse_int_option(const std::string& name, const std::string& text, int64_t min_value,
                             int64_t max_value, int& out, std::string& error)
{
    int64_t value = 0;
    if (!parse_int64_strict(text, min_value, max_value, value))
    {
        error = name + " : entier attendu entre " + std::to_string(min_value) + " et "
                + std::to_string(max_value) + " (reçu : " + text + ")";
        return false;
    }
    out = (int)value;
    return true;
}

static bool parse_double_option(const std::string& name, const std::string& text, double min_value,
                                double max_value, double& out, std::string& error)
{
    if (!parse_double_strict(text, min_value, max_value, out))
    {
        error = name + " : nombre fini attendu (reçu : " + text + ")";
        return false;
    }
    return true;
}

static void reduce(int64_t& num, int64_t& den)
{
    int64_t g = std::gcd(num, den);
    if (g > 1)
    {
        num /= g;
        den /= g;
    }
}

// ---------------------------------------------------------------------------
// Tampons et files bornées
// ---------------------------------------------------------------------------

typedef std::vector<uint32_t> Words;
typedef std::shared_ptr<Words> FrameBuffer;

// État partagé avec chaque tampon : un tampon rendu après la destruction du pool (calcul NVOF lancé en avance
// et jamais consommé, détruit avec son std::future à la sortie de run) retrouve une liste encore vivante.
class BufferPool
{
public:
    explicit BufferPool(size_t _words) : words(_words), shared(std::make_shared<Shared>()) {}

    FrameBuffer acquire()
    {
        Words* buf = 0;
        {
            std::lock_guard<std::mutex> lock(shared->mutex);
            if (!shared->free_list.empty())
            {
                buf = shared->free_list.back();
                shared->free_list.pop_back();
            }
        }
        if (!buf)
            buf = new Words(words, 0u);
        std::shared_ptr<Shared> state = shared;
        return FrameBuffer(buf, [state](Words* p) {
            std::lock_guard<std::mutex> lock(state->mutex);
            state->free_list.push_back(p);
        });
    }

private:
    struct Shared
    {
        std::mutex mutex;
        std::vector<Words*> free_list;

        ~Shared()
        {
            for (Words* w : free_list)
                delete w;
        }
    };

    size_t words;
    std::shared_ptr<Shared> shared;
};

template <typename T>
class BoundedQueue
{
public:
    explicit BoundedQueue(size_t _capacity) : capacity(_capacity), closed(false) {}

    bool push(T item)
    {
        std::unique_lock<std::mutex> lock(mutex);
        cond_not_full.wait(lock, [this] { return closed || items.size() < capacity; });
        if (closed)
            return false;
        items.push_back(std::move(item));
        cond_not_empty.notify_one();
        return true;
    }

    // Retourne false quand la file est fermée et vide.
    bool pop(T& item)
    {
        std::unique_lock<std::mutex> lock(mutex);
        cond_not_empty.wait(lock, [this] { return closed || !items.empty(); });
        if (items.empty())
            return false;
        item = std::move(items.front());
        items.pop_front();
        cond_not_full.notify_one();
        return true;
    }

    // Place libre (ou file fermée) : le prochain ajout de l'unique producteur n'attendra pas.
    bool has_room()
    {
        std::lock_guard<std::mutex> lock(mutex);
        return closed || items.size() < capacity;
    }

    void close()
    {
        std::lock_guard<std::mutex> lock(mutex);
        closed = true;
        cond_not_empty.notify_all();
        cond_not_full.notify_all();
    }

private:
    size_t capacity;
    bool closed;
    std::deque<T> items;
    std::mutex mutex;
    std::condition_variable cond_not_empty;
    std::condition_variable cond_not_full;
};

// ---------------------------------------------------------------------------
// Détection de changement de scène (score façon ffmpeg scdet, luma seule)
// ---------------------------------------------------------------------------

static inline uint32_t sample_at(const uint8_t* data, int64_t idx, int bps)
{
    if (bps == 2)
        return (uint32_t)data[idx * 2] | ((uint32_t)data[idx * 2 + 1] << 8);
    return data[idx];
}

// Différence absolue moyenne de luma, en pourcentage de la pleine échelle.
static double luma_mafd(const uint8_t* a, const uint8_t* b, const FrameFormat& fmt)
{
    const int step = std::max(1, std::min(fmt.width, fmt.height) / 540);
    const int bps = fmt.bytes_per_sample;
    uint64_t sad = 0;
    uint64_t count = 0;
    for (int y = 0; y < fmt.height; y += step)
    {
        const int64_t row = (int64_t)y * fmt.width;
        for (int x = 0; x < fmt.width; x += step)
        {
            int32_t d = (int32_t)sample_at(a, row + x, bps) - (int32_t)sample_at(b, row + x, bps);
            sad += (uint64_t)(d < 0 ? -d : d);
            count++;
        }
    }
    if (count == 0)
        return 0.0;
    return (double)sad * 100.0 / (double)count / (double)(1u << fmt.bit_depth);
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

struct Options
{
    std::string input = "-";
    std::string output = "-";
    std::string model = DEFAULT_MODEL;
    std::string factor;
    std::string fps;
    std::string matrix;
    std::string range;
    std::string chroma_loc;
    int gpu = -1;
    int threads = 2;
    int padding = 0;
    int tta = 1;
    std::string engine = "rife";   // rife | hybrid | mc (diagnostic)
    std::string nvof = "auto";     // auto | off : flux optique matériel NVIDIA si disponible
    std::string large_motion = "auto";  // auto | off | seuil (px) : moteur hybride, RIFE demi-résolution sur les grands mouvements
    double large_motion_px = 16.0;      // seuil bas (déplacement entre les sources) ; remplacement complet à 3x
    std::string selector = "auto";      // auto | off : moteur hybride, choix appris des candidats par bloc
    std::string selector_weights;       // fichier de poids du sélecteur (défaut : <exe>/rife-models/selector.txt)
    bool ultra = false;                 // moteur hybride : candidat supplémentaire RIFE inversé
    std::string backend = "auto";  // auto | vulkan | tensorrt : inférence RIFE
    std::string trt_plugin;        // dossier du plugin TensorRT (mvo-rife-trt), vide = Vulkan
    std::string trt_cache;         // moteurs et caches TensorRT (défaut : cache utilisateur)
    double scene_threshold = 10.0;
    bool fp32 = false;
    bool feature_cache = false;
    int feature_cache_reserve = 1024;
    bool uhd = false;
    bool list_gpus = false;
    bool capabilities = false;
    bool version = false;
    bool quiet = false;
    bool scene_marks = false;  // débuts de plan marqués dans les en-têtes de trame y4m (moteur aval)
    bool verbose = false;
    bool allow_interlaced = false;
    bool roundtrip = false;
    double progress_interval = 1.0;
    int watchdog = 600;  // secondes sans progrès avant d'arrêter (0 : pas de détection de blocage)
    // Restauration (R2), étage avant l'interpolation
    std::string restore;                  // vide : désactivée | auto | leger | moyen | fort | total
    bool restore_animation = false;       // contenu animé (niveau auto : un cran vers fort)
    bool restore_fast = false;            // poids du mode rapide (flux au quart)
    std::string restore_model;            // dossier des graphes (défaut : <exe>/restore-models/r2 ou r2q)
    bool restore_check = true;            // contrôle de la luma débruitée face à la source
    double restore_sharpen = 0.0;          // contre-accentuage temporel après le dosage (0 : aucun)
    bool faces = false;                    // visages flous reconstruits (exige restore)
    double sharpen = 0.0;                  // netteté de toutes les trames produites (0 : aucune)
    double relief = 0.0;                   // contraste local et creux (0 : aucun ; exige sharpen)
    double sharpen_max = 0.0;              // plafond de la force adaptée des images interpolées (0 : force constante)
    int output_depth = 0;                  // 8 : réduction unique à l'écriture (0 : profondeur d'entrée)
    int work_depth = 0;                    // 16 : traitements en 16 bits (0 : profondeur d'entrée)
    std::string restore_dither = "auto";  // auto (±1 code) | off | 8 (±1 pas 8 bits : sortie 10 bits vers un encodeur 8 bits)
    std::string transfer;                 // sdr | pq | hlg : canal de transfert du réseau (PQ ou non)
    int restore_tile = 640;               // côté maximal des tuiles du réseau de restauration (tuiles égales)
    std::string frame_statistics;         // statistiques de chaque trame produite (JSON Lines, sources PQ)
    std::string source_statistics;        // mêmes statistiques des trames lues, avant la Restauration
};

static void print_usage(FILE* fp)
{
    fprintf(fp,
            "Usage : muxiveo-rife [options]\n"
            "  -i <fichier|->          entrée y4m (défaut : stdin)\n"
            "  -o <fichier|->          sortie y4m (défaut : stdout)\n"
            "  --factor <n|p/q>        multiplicateur de cadence (défaut : 2)\n"
            "  --fps <num/den>         cadence de sortie cible (exclusif avec --factor)\n"
            "  -m, --model <nom|dir>   modèle RIFE v4 (défaut : %s, cherché dans <exe>/rife-models)\n"
            "  -g, --gpu <index>       GPU Vulkan (défaut : automatique)\n"
            "  --matrix <m>            bt709 | bt2020nc | bt601 | smpte240m | fcc\n"
            "  --range <r>             limited | full (défaut : en-tête y4m, sinon limited)\n"
            "  --chroma-loc <l>        left | center | topleft (défaut : en-tête y4m, sinon left)\n"
            "  --scene-threshold <s>   seuil de changement de scène 0-100 (défaut : 10 ; 0 = désactivé ; 100 = sans l'analyse\n"
            "                          de structure)\n"
            "  --uhd                   mode rapide : flux optique à demi-résolution (échelles x2)\n"
            "  --fp32                  calcul en float32 (plus lent, précision maximale)\n"
            "  --feature-cache         cache optionnel des têtes ncnn si la réserve de VRAM suffit\n"
            "  --feature-cache-reserve <MiB> réserve minimale de ce cache (défaut : 1024 ; au moins 20 %% du budget)\n"
            "  --tta <n>               moyenne de n variantes : 2 = + sens temporel inverse, 4 = + miroir\n"
            "                          horizontal, 8 = + miroirs vertical et double (coût x n ; défaut : 1)\n"
            "  --engine <e>            rife (défaut) | hybrid : RIFE + compensation de mouvement par blocs,\n"
            "                          robuste sur les motifs fins répétitifs | mc : compensation seule (diagnostic)\n"
            "  --trt-plugin <dossier>  plugin TensorRT (mvo-rife-trt) : inférence RIFE sur les Tensor Cores\n"
            "                          des GPU NVIDIA Turing ou plus récents ; repli Vulkan sinon\n"
            "  --trt-cache <dossier>   moteurs et caches TensorRT (défaut : cache utilisateur)\n"
            "  --backend <b>           auto (défaut) | vulkan | tensorrt (erreur si indisponible)\n"
            "  --nvof <auto|off>       moteur hybride : flux optique matériel NVIDIA si le GPU Vulkan est une\n"
            "                          carte NVIDIA compatible (défaut : auto ; sinon calcul Vulkan seul)\n"
            "  --large-motion <auto|off|px> moteur hybride : RIFE à flux demi-résolution là où le déplacement\n"
            "                          entre les sources dépasse le seuil (auto : 16 px, remplacement complet\n"
            "                          à 3x le seuil ; sans effet avec --uhd)\n"
            "  --selector <auto|off>   moteur hybride : choix appris, par bloc, entre RIFE, RIFE demi-résolution,\n"
            "                          compensation de mouvement, RIFE inversé (--ultra) et flux NVIDIA (défaut :\n"
            "                          auto ; off = ancienne règle fixe, diagnostic ; avec --uhd : modèles -mvo2)\n"
            "  --selector-weights <f>  poids du sélecteur (défaut : <exe>/rife-models/selector.txt)\n"
            "  --ultra                 moteur hybride : ajoute le candidat RIFE inversé (coût RIFE x2)\n"
            "  --padding <n>           padding du réseau (défaut : selon le modèle, x2 avec --uhd)\n"
            "  -j, --threads <n>       threads CPU ncnn (défaut : 2)\n"
            "  --allow-interlaced      accepter une entrée entrelacée\n"
            "  --restore <niveau>      Restauration (grain et bruit), avant l'interpolation : auto | leger | moyen | fort |\n"
            "                          total (grain presque entièrement retiré) ; seule avec --factor 1\n"
            "  --restore-animation     contenu animé (niveau auto : un cran vers fort)\n"
            "  --restore-fast          Restauration rapide (flux au quart de la définition)\n"
            "  --restore-model <dir>   graphes de restauration (défaut : <exe>/restore-models/r2, r2q avec --restore-fast)\n"
            "  --restore-sharpen <s>   contre-accentuage temporel de la luma après le dosage (0 : aucun, défaut ; 1 : réglage\n"
            "                          de référence) : rend un peu de la netteté retirée, seulement là où le détail est stable\n"
            "  --faces                 visages flous reconstruits, dosés selon leur flou (exige --restore)\n"
            "  --restore-check <c>     on (défaut) | off : image débruitée comparée à la source (détail inventé retiré, trame\n"
            "                          fine et traits effacés rendus)\n"
            "  --restore-dither <d>    arrondi de sortie : auto (tramé ±1 code, défaut) | off | 8 (±1 pas 8 bits, sortie\n"
            "                          10 bits destinée à un encodeur 8 bits)\n"
            "  --transfer <t>          sdr | pq | hlg : fonction de transfert de la source (Restauration ; défaut : sdr)\n"
            "  --restore-tile <n>      côté maximal des tuiles du réseau de restauration, image découpée en tuiles\n"
            "                          égales (défaut : 640)\n"
            "  --sharpen <k>           netteté de la luma de toutes les trames produites, après l'interpolation (]0 ; 4], défaut :\n"
            "                          aucune) : contours accentués, grain épargné, pic HDR jamais dépassé ; possible seule avec\n"
            "                          --factor 1\n"
            "  --relief <r>            contraste local de la luma et creux plus profonds, sans halo (]0 ; 2], défaut : aucun ;\n"
            "                          exige --sharpen)\n"
            "  --sharpen-max <k>       netteté adaptative des images interpolées : la force monte par zone, de --sharpen à <k> (≤ 4),\n"
            "                          pour rendre le détail de leurs deux images d'origine (défaut : force constante)\n"
            "  --output-depth <n>      8 : trames 10 bits 4:2:0 réduites à 8 bits une seule fois, à l'écriture, avec tramage\n"
            "  --work-depth <n>        16 : trames 10 bits 4:2:0 traitées en 16 bits d'un bout à l'autre (aucun arrondi entre\n"
            "                          Restauration, interpolation et netteté), réduites une seule fois, à l'écriture\n"
            "  --frame-statistics <f>  statistiques de chaque trame produite (MaxCLL / MaxFALL, format mvo-fel-frame-\n"
            "                          statistics) ; exige --transfer pq\n"
            "  --source-statistics <f> mêmes statistiques des trames lues, avant la Restauration ; exige --transfer pq\n"
            "  --progress-interval <s> intervalle des lignes de progression (défaut : 1)\n"
            "  --watchdog <s>          arrêt (code 3) après <s> secondes sans aucune trame traitée, hors attente de l'entrée ou\n"
            "                          de la sortie (défaut : 600 ; 0 : désactivé) ; perte du GPU toujours détectée\n"
            "  --quiet                 pas de ligne de progression\n"
            "  --scene-marks           marque les débuts de plan dans les en-têtes de trame (« FRAME XMVOCUT ») pour un\n"
            "                          moteur muxiveo-rife en aval (débruitage et interpolation dans deux processus)\n"
            "  --verbose               affiche les diagnostics Vulkan de ncnn\n"
            "  --list-gpus             liste les GPU Vulkan (JSON, disponibilité du flux NVIDIA) et quitte\n"
            "  --capabilities          capacités (JSON : contrat, options, modèles, sélecteur) et quitte\n"
            "  --version               affiche la version et quitte\n",
            DEFAULT_MODEL);
}

static bool parse_args(const std::vector<std::string>& args, Options& o, std::string& error)
{
    for (size_t i = 1; i < args.size(); i++)
    {
        const std::string& a = args[i];
        auto value = [&](std::string& dst) -> bool {
            if (i + 1 >= args.size())
            {
                error = "valeur manquante pour " + a;
                return false;
            }
            dst = args[++i];
            return true;
        };
        std::string v;

        if (a == "-i" || a == "--input") { if (!value(o.input)) return false; }
        else if (a == "-o" || a == "--output") { if (!value(o.output)) return false; }
        else if (a == "-m" || a == "--model") { if (!value(o.model)) return false; }
        else if (a == "--factor") { if (!value(o.factor)) return false; }
        else if (a == "--fps") { if (!value(o.fps)) return false; }
        else if (a == "--matrix") { if (!value(o.matrix)) return false; }
        else if (a == "--range") { if (!value(o.range)) return false; }
        else if (a == "--chroma-loc") { if (!value(o.chroma_loc)) return false; }
        else if (a == "-g" || a == "--gpu")
        {
            if (!value(v) || !parse_int_option(a, v, -1, std::numeric_limits<int>::max(), o.gpu, error)) return false;
        }
        else if (a == "-j" || a == "--threads")
        {
            if (!value(v) || !parse_int_option(a, v, 0, std::numeric_limits<int>::max(), o.threads, error)) return false;
        }
        else if (a == "--padding")
        {
            if (!value(v) || !parse_int_option(a, v, 0, std::numeric_limits<int>::max(), o.padding, error)) return false;
        }
        else if (a == "--tta")
        {
            if (!value(v)) return false;
            int64_t tta = 0;
            if (!parse_int64_strict(v, 1, 8, tta) || (tta != 1 && tta != 2 && tta != 4 && tta != 8))
            {
                error = "--tta : 1, 2, 4 ou 8 attendu (reçu : " + v + ")";
                return false;
            }
            o.tta = (int)tta;
        }
        else if (a == "--engine")
        {
            if (!value(v)) return false;
            if (v != "rife" && v != "mc" && v != "hybrid")
            {
                error = "--engine : rife, mc ou hybrid attendu (reçu : " + v + ")";
                return false;
            }
            o.engine = v;
        }
        else if (a == "--trt-plugin") { if (!value(o.trt_plugin)) return false; }
        else if (a == "--trt-cache") { if (!value(o.trt_cache)) return false; }
        else if (a == "--backend")
        {
            if (!value(v)) return false;
            if (v != "auto" && v != "vulkan" && v != "tensorrt")
            {
                error = "--backend : auto, vulkan ou tensorrt attendu (reçu : " + v + ")";
                return false;
            }
            o.backend = v;
        }
        else if (a == "--nvof")
        {
            if (!value(v)) return false;
            if (v != "auto" && v != "off")
            {
                error = "--nvof : auto ou off attendu (reçu : " + v + ")";
                return false;
            }
            o.nvof = v;
        }
        else if (a == "--selector")
        {
            if (!value(v)) return false;
            if (v != "auto" && v != "off")
            {
                error = "--selector : auto ou off attendu (reçu : " + v + ")";
                return false;
            }
            o.selector = v;
        }
        else if (a == "--selector-weights") { if (!value(o.selector_weights)) return false; }
        else if (a == "--ultra") o.ultra = true;
        else if (a == "--large-motion")
        {
            if (!value(v)) return false;
            if (v != "auto" && v != "off")
            {
                if (!parse_double_option(a, v, 1.0, 4096.0, o.large_motion_px, error))
                    return false;
                v = "auto";
            }
            o.large_motion = v;
        }
        else if (a == "--scene-threshold")
        {
            if (!value(v) || !parse_double_option(a, v, 0.0, std::numeric_limits<double>::max(), o.scene_threshold, error)) return false;
        }
        else if (a == "--watchdog")
        {
            if (!value(v) || !parse_int_option(a, v, 0, 86400, o.watchdog, error)) return false;
        }
        else if (a == "--progress-interval")
        {
            if (!value(v) || !parse_double_option(a, v, 0.0, std::numeric_limits<double>::max(), o.progress_interval, error)) return false;
        }
        else if (a == "--restore")
        {
            if (!value(v)) return false;
            if (v != "auto" && v != "leger" && v != "moyen" && v != "fort" && v != "total")
            {
                error = "--restore : auto, leger, moyen, fort ou total attendu (reçu : " + v + ")";
                return false;
            }
            o.restore = v;
        }
        else if (a == "--restore-animation") o.restore_animation = true;
        else if (a == "--faces") o.faces = true;
        else if (a == "--restore-fast") o.restore_fast = true;
        else if (a == "--restore-model") { if (!value(o.restore_model)) return false; }
        else if (a == "--restore-sharpen")
        {
            if (!value(v) || !parse_double_option(a, v, 0.0, 2.0, o.restore_sharpen, error)) return false;
        }
        else if (a == "--restore-check")
        {
            if (!value(v)) return false;
            if (v != "on" && v != "off")
            {
                error = "--restore-check : on ou off attendu (reçu : " + v + ")";
                return false;
            }
            o.restore_check = v == "on";
        }
        else if (a == "--restore-dither")
        {
            if (!value(v)) return false;
            if (v != "auto" && v != "off" && v != "8")
            {
                error = "--restore-dither : auto, off ou 8 attendu (reçu : " + v + ")";
                return false;
            }
            o.restore_dither = v;
        }
        else if (a == "--relief")
        {
            if (!value(v) || !parse_double_option(a, v, 0.0, 2.0, o.relief, error)) return false;
        }
        else if (a == "--sharpen-max")
        {
            if (!value(v) || !parse_double_option(a, v, 0.0, 4.0, o.sharpen_max, error)) return false;
        }
        else if (a == "--sharpen")
        {
            if (!value(v) || !parse_double_option(a, v, 0.0, 4.0, o.sharpen, error)) return false;
        }
        else if (a == "--output-depth")
        {
            if (!value(v) || !parse_int_option(a, v, 8, 8, o.output_depth, error)) return false;
        }
        else if (a == "--work-depth")
        {
            if (!value(v) || !parse_int_option(a, v, 16, 16, o.work_depth, error)) return false;
        }
        else if (a == "--transfer")
        {
            if (!value(v)) return false;
            if (v != "sdr" && v != "pq" && v != "hlg")
            {
                error = "--transfer : sdr, pq ou hlg attendu (reçu : " + v + ")";
                return false;
            }
            o.transfer = v;
        }
        else if (a == "--frame-statistics") { if (!value(o.frame_statistics)) return false; }
        else if (a == "--source-statistics") { if (!value(o.source_statistics)) return false; }
        else if (a == "--restore-tile")
        {
            if (!value(v) || !parse_int_option(a, v, 64, 8192, o.restore_tile, error)) return false;
        }
        else if (a == "--fp32") o.fp32 = true;
        else if (a == "--feature-cache") o.feature_cache = true;
        else if (a == "--feature-cache-reserve")
        {
            if (!value(v) || !parse_int_option(a, v, 1024, std::numeric_limits<int>::max(), o.feature_cache_reserve, error)) return false;
        }
        else if (a == "--uhd") o.uhd = true;
        else if (a == "--allow-interlaced") o.allow_interlaced = true;
        else if (a == "--debug-roundtrip") o.roundtrip = true;
        else if (a == "--quiet") o.quiet = true;
        else if (a == "--scene-marks") o.scene_marks = true;
        else if (a == "--verbose") o.verbose = true;
        else if (a == "--list-gpus") o.list_gpus = true;
        else if (a == "--capabilities") o.capabilities = true;
        else if (a == "--version") o.version = true;
        else if (a == "-h" || a == "--help")
        {
            print_usage(stdout);
            exit(EXIT_OK);
        }
        else
        {
            error = "option inconnue : " + a;
            return false;
        }
    }
    if (!o.factor.empty() && !o.fps.empty())
    {
        error = "--factor et --fps sont exclusifs";
        return false;
    }
    if (o.faces && o.restore.empty())
    {
        error = "--faces exige --restore";
        return false;
    }
    if (o.relief > 0.0 && o.sharpen <= 0.0)
    {
        error = "--relief exige --sharpen";
        return false;
    }
    if (o.sharpen_max > 0.0 && (o.sharpen <= 0.0 || o.sharpen_max < o.sharpen))
    {
        error = "--sharpen-max exige --sharpen, d'une force au plus égale";
        return false;
    }
    return true;
}

static bool validate_file_paths(const Options& o, std::string& error)
{
    // Les pipes n'ont pas de chemin de fichier à comparer. equivalent()
    // reconnaît aussi les chemins relatifs, liens symboliques et hardlinks.
    if (o.input == "-" || o.output == "-")
        return true;
    std::error_code ec;
    if (fs::equivalent(path_from_utf8(o.input), path_from_utf8(o.output), ec))
    {
        error = "l'entrée et la sortie désignent le même fichier ; choisissez une sortie distincte";
        return false;
    }
    // Une sortie inexistante est normale ; les autres erreurs d'ouverture
    // restent diagnostiquées par run(), avant le traitement des trames.
    return true;
}

static bool resolve_color(const Options& o, const FrameFormat& fmt, ColorParams& color, std::string& error)
{
    std::string m = o.matrix;
    if (m.empty())
    {
        m = fmt.height > 576 ? "bt709" : "bt601";
        fprintf(stderr, "warning: matrice non précisée, %s supposée\n", m.c_str());
    }
    if (m == "bt709") { color.kr = 0.2126f; color.kb = 0.0722f; }
    else if (m == "bt2020nc" || m == "bt2020") { color.kr = 0.2627f; color.kb = 0.0593f; }
    else if (m == "bt601" || m == "smpte170m" || m == "bt470bg") { color.kr = 0.299f; color.kb = 0.114f; }
    else if (m == "smpte240m") { color.kr = 0.212f; color.kb = 0.087f; }
    else if (m == "fcc") { color.kr = 0.30f; color.kb = 0.11f; }
    else
    {
        error = "matrice non supportée : " + m;
        return false;
    }

    if (o.range == "full" || o.range == "pc" || o.range == "jpeg")
        color.full_range = true;
    else if (o.range == "limited" || o.range == "tv" || o.range == "mpeg")
        color.full_range = false;
    else if (o.range.empty())
        color.full_range = fmt.range == ColorRange::Full;
    else
    {
        error = "plage non supportée : " + o.range;
        return false;
    }

    if (o.chroma_loc == "left")
        color.siting = ChromaSiting::Left;
    else if (o.chroma_loc == "center")
        color.siting = ChromaSiting::Center;
    else if (o.chroma_loc == "topleft")
        color.siting = ChromaSiting::TopLeft;
    else if (o.chroma_loc.empty() || o.chroma_loc == "unspecified" || o.chroma_loc == "auto")
        color.siting = fmt.siting == ChromaSiting::Unknown ? ChromaSiting::Left : fmt.siting;
    else
    {
        error = "position chroma non supportée : " + o.chroma_loc;
        return false;
    }
    return true;
}

static fs::path resolve_model_dir(const std::string& model, const fs::path& exe_dir)
{
    fs::path p = path_from_utf8(model);
    std::error_code ec;
    if (fs::is_directory(p, ec))
        return p;
    return exe_dir / "rife-models" / p;
}

static int model_padding(const std::string& name)
{
    if (name.find("rife-v4.25-lite") != std::string::npos)
        return 128;
    if (name.find("rife-v4.25") != std::string::npos || name.find("rife-v4.26") != std::string::npos)
        return 64;
    return 32;
}

static const uint32_t NVIDIA_VENDOR_ID = 0x10de;

// Rang du GPU Vulkan parmi ceux de même nom (appariement avec l'énumération CUDA).
static int same_name_rank(int gpu_index)
{
    const std::string name = ncnn::get_gpu_info(gpu_index).device_name();
    int rank = 0;
    for (int i = 0; i < gpu_index; i++)
        if (name == ncnn::get_gpu_info(i).device_name())
            rank++;
    return rank;
}

static std::string json_escape(const std::string& s)
{
    std::string out;
    for (char c : s)
    {
        if (c == '"' || c == '\\')
            out.push_back('\\');
        if ((unsigned char)c >= 0x20)
            out.push_back(c);
    }
    return out;
}

// Plates-formes du plugin TensorRT (TensorRT for RTX) : Linux et Windows x86-64.
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__APPLE__)
static const bool TRT_PLATFORM = true;
#else
static const bool TRT_PLATFORM = false;
#endif

// Cache des moteurs TensorRT par défaut (Muxiveo passe le sien avec --trt-cache).
static fs::path default_trt_cache()
{
#if _WIN32
    const char* base = getenv("LOCALAPPDATA");
    return (base && *base ? fs::path(base) : fs::temp_directory_path()) / "Muxiveo" / "cache" / "trt-engines";
#else
    const char* xdg = getenv("XDG_CACHE_HOME");
    const char* home = getenv("HOME");
    const fs::path base = xdg && *xdg ? fs::path(xdg) : (home && *home ? fs::path(home) / ".cache" : fs::temp_directory_path());
    return base / "muxiveo" / "trt-engines";
#endif
}

// Fichier de poids du sélecteur : --selector-weights, sinon <exe>/rife-models/selector.txt.
static fs::path selector_weights_path(const Options& o, const fs::path& exe_dir)
{
    return o.selector_weights.empty() ? exe_dir / "rife-models" / "selector.txt" : path_from_utf8(o.selector_weights);
}

// Capacités du binaire pour Muxiveo (sans initialiser le GPU) : contrat, options reconnues, modèles présents
// (dossiers de <exe>/rife-models avec flownet.param et flownet.bin), familles de poids du sélecteur.
static int print_capabilities(const Options& o, const fs::path& exe_dir)
{
    static const char* const OPTIONS[] = {
        "input", "output", "factor", "fps", "model", "gpu", "matrix", "range", "chroma-loc", "scene-threshold", "uhd",
        "fp32", "feature-cache", "feature-cache-reserve", "tta", "engine", "trt-plugin", "trt-cache", "backend", "nvof", "large-motion", "selector",
        "selector-weights", "ultra", "padding", "threads", "allow-interlaced", "progress-interval", "quiet", "verbose",
        "list-gpus", "capabilities", "version", "restore", "restore-animation", "restore-fast", "restore-model",
        "restore-dither", "transfer", "restore-tile", "frame-statistics", "source-statistics", "watchdog", "scene-marks", "restore-sharpen", "restore-check", "sharpen", "sharpen-max", "relief", "output-depth", "work-depth", "faces"};
    std::vector<std::string> models;
    std::error_code ec;
    for (fs::directory_iterator it(exe_dir / "rife-models", ec), end; !ec && it != end; it.increment(ec))
    {
        std::error_code fe;
        if (it->is_directory(fe) && fs::is_regular_file(it->path() / "flownet.param", fe)
                && fs::is_regular_file(it->path() / "flownet.bin", fe))
            models.push_back(path_to_utf8(it->path().filename()));
    }
    std::sort(models.begin(), models.end());
    std::vector<SelectorModel> weights;
    std::string weights_error;
    std::vector<SelectorNetwork> networks;
    const bool weights_ok = load_selector_weights(selector_weights_path(o, exe_dir), weights, networks, weights_error);

    std::string json = "{\"name\": \"muxiveo-rife\", \"version\": \"" MUXIVEO_RIFE_VERSION "\", \"contract\": "
                       + std::to_string(MUXIVEO_RIFE_CONTRACT) + ", \"ncnn\": \"" + json_escape(MUXIVEO_RIFE_NCNN_VERSION)
                       + "\", \"options\": [";
    for (size_t i = 0; i < sizeof OPTIONS / sizeof OPTIONS[0]; i++)
        json += std::string(i ? ", " : "") + "\"" + OPTIONS[i] + "\"";
    json += "], \"engines\": [\"rife\", \"hybrid\", \"mc\"], \"tta\": [1, 2, 4, 8], \"backends\": [\"vulkan\"";
    json += TRT_PLATFORM ? ", \"tensorrt\"]" : "]";
    json += ", \"trt_abi\": " + std::to_string(MVO_TRT_ABI_VERSION) + ", \"default_model\": \"" + DEFAULT_MODEL
            + "\", \"models\": [";
    for (size_t i = 0; i < models.size(); i++)
        json += std::string(i ? ", " : "") + "\"" + json_escape(models[i]) + "\"";
    json += "], \"custom_layers\": [";
    const std::vector<std::string> layers = RifeEngine::custom_layers();
    for (size_t i = 0; i < layers.size(); i++)
        json += std::string(i ? ", " : "") + "\"" + json_escape(layers[i]) + "\"";
    json += "], \"selector\": {\"format\": " + std::to_string(SELECTOR_WEIGHTS_FORMAT) + ", \"status\": \""
            + (weights_ok ? std::string("ok") : json_escape(weights_error)) + "\", \"families\": [";
    const std::vector<std::string> families = selector_families(weights);
    for (size_t i = 0; i < families.size(); i++)
        json += std::string(i ? ", " : "") + "\"" + json_escape(families[i]) + "\"";
    json += "], \"networks\": [";
    for (size_t i = 0; i < networks.size(); i++)
        json += std::string(i ? ", " : "") + "\"" + json_escape(networks[i].family) + "\"";
    json += "]}";
    // Restauration : niveaux et graphes présents (<exe>/restore-models/<nom>/r2_{flow,body}.ncnn.{param,bin})
    std::vector<std::string> restore_models;
    for (fs::directory_iterator it(exe_dir / "restore-models", ec), end; !ec && it != end; it.increment(ec))
    {
        std::error_code fe;
        bool ok = it->is_directory(fe);
        for (const char* f : {"r2_flow.ncnn.param", "r2_flow.ncnn.bin", "r2_body.ncnn.param", "r2_body.ncnn.bin"})
            ok = ok && fs::is_regular_file(it->path() / f, fe);
        if (ok)
            restore_models.push_back(path_to_utf8(it->path().filename()));
    }
    std::sort(restore_models.begin(), restore_models.end());
    json += ", \"restore\": {\"levels\": [\"auto\", \"leger\", \"moyen\", \"fort\", \"total\"], \"dither\": [\"auto\", \"off\", \"8\"], \"models\": [";
    for (size_t i = 0; i < restore_models.size(); i++)
        json += std::string(i ? ", " : "") + "\"" + json_escape(restore_models[i]) + "\"";
    json += "]}, \"faces\": {\"models\": [";
    if (face::Restorer::present(exe_dir / "face-models"))
        json += "\"yunet\", \"face-encoder\", \"face-decoder\"";
    json += "]}}\n";
    fputs(json.c_str(), stdout);
    return EXIT_OK;
}

// Périphérique que le moteur ne pilote pas : GPU Metal paravirtuel des machines virtuelles macOS (runners GitHub, UTM,
// Parallels) — MoltenVK y plante dès la création du périphérique ncnn (image factice liée par vkBindImageMemory, pilote
// AppleParavirt). Absent de --list-gpus, refusé à l'exécution (code 3) au lieu d'un plantage.
static bool gpu_unsupported(int i, std::string* why = nullptr)
{
    const std::string name = ncnn::get_gpu_info(i).device_name();
    if (name.find("Paravirtual") == std::string::npos)
        return false;
    if (why)
        *why = "GPU " + name + " non pris en charge (pilote Metal paravirtuel d'une machine virtuelle)";
    return true;
}

// Mémoire propre à la carte (Mio) : le plus grand tas local au périphérique ; 0 pour un GPU intégré, qui partage la RAM.
static unsigned long long gpu_memory_mb(const ncnn::GpuInfo& info)
{
    if (info.type() != 0)
        return 0;
    const VkPhysicalDeviceMemoryProperties& memory = info.physicalDeviceMemoryProperties();
    VkDeviceSize largest = 0;
    for (uint32_t i = 0; i < memory.memoryHeapCount; i++)
        if (memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            largest = std::max(largest, memory.memoryHeaps[i].size);
    return static_cast<unsigned long long>(largest >> 20);
}

static int list_gpus(const Options& o)
{
    const int count = ncnn::get_gpu_count();
    // Plugin TensorRT éventuel : interface vérifiée une fois pour tous les GPU.
    const MvoTrtApi* trt_api = nullptr;
    std::string trt_plugin_error;
    if (!o.trt_plugin.empty())
    {
        void* handle = nullptr;
        trt_api = TrtBackend::load_api(path_from_utf8(o.trt_plugin), handle, trt_plugin_error);
    }
    const int cuda_version = CudaDriver::get().driver_version();
    int def = count > 0 ? ncnn::get_default_gpu_index() : -1;
    if (def >= 0 && gpu_unsupported(def))
    {
        def = -1;
        for (int i = 0; i < count && def < 0; i++)
            if (!gpu_unsupported(i))
                def = i;
    }
    printf("{\"version\": \"%s\", \"default\": %d, \"gpus\": [", MUXIVEO_RIFE_VERSION, def);
    bool first = true;
    for (int i = 0; i < count; i++)
    {
        std::string why;
        if (gpu_unsupported(i, &why))
        {
            fprintf(stderr, "info: %s : ignoré\n", why.c_str());
            continue;
        }
        const ncnn::GpuInfo& info = ncnn::get_gpu_info(i);
        const char* type = "other";
        switch (info.type())
        {
        case 0: type = "discrete"; break;
        case 1: type = "integrated"; break;
        case 2: type = "virtual"; break;
        case 3: type = "cpu"; break;
        }
        // flux optique matériel (moteur hybride) : session d'essai sur ce GPU
        bool nvof_ok = false;
        std::string nvof_status = "GPU non NVIDIA";
        if (info.vendor_id() == NVIDIA_VENDOR_ID)
        {
            NvofFlow probe;
            std::string err;
            nvof_ok = probe.init(1920, 1080, info.device_name(), same_name_rank(i), err);
            nvof_status = nvof_ok ? "disponible" : err;
        }
        // inférence TensorRT : GPU compatible (Turing+, pilote récent), puis plugin réellement utilisable
        std::string trt_reason;
        int ordinal = -1;
        if (!TRT_PLATFORM)
            trt_reason = "plate-forme non prise en charge";
        else
            ordinal = TrtBackend::cuda_ordinal(info, trt_reason);
        std::string trt_fields = std::string(", \"trt_compatible\": ") + (ordinal >= 0 ? "true" : "false");
        if (!o.trt_plugin.empty())
        {
            bool trt_ok = false;
            if (ordinal >= 0 && !trt_api)
                trt_reason = trt_plugin_error;
            else if (ordinal >= 0)
            {
                char err[512] = {0};
                trt_ok = trt_api->device_supported(ordinal, err, sizeof err) != 0;
                trt_reason = trt_ok ? std::string("prêt (") + trt_api->version() + ")" : err;
            }
            trt_fields += std::string(", \"trt\": ") + (trt_ok ? "true" : "false");
        }
        else if (ordinal >= 0)
            trt_reason = "compatible";
        trt_fields += ", \"trt_status\": \"" + json_escape(trt_reason) + "\"";
        if (info.vendor_id() == NVIDIA_VENDOR_ID && cuda_version > 0)
            trt_fields += ", \"cuda_driver\": \"" + std::to_string(cuda_version / 1000) + "." + std::to_string((cuda_version % 1000) / 10) + "\"";
        printf("%s{\"index\": %d, \"name\": \"%s\", \"type\": \"%s\", \"memory_mb\": %llu, \"fp16\": %s, \"nvof\": %s, \"nvof_status\": \"%s\"%s}",
               first ? "" : ", ", i, json_escape(info.device_name()).c_str(), type, gpu_memory_mb(info),
               info.support_fp16_storage() ? "true" : "false", nvof_ok ? "true" : "false",
               json_escape(nvof_status).c_str(), trt_fields.c_str());
        first = false;
    }
    printf("]}\n");
    return EXIT_OK;
}

// ---------------------------------------------------------------------------
// Traitement
// ---------------------------------------------------------------------------

// Luma 8 bits (entrée du flux optique matériel) depuis une trame y4m brute ; T : type d'un échantillon.
template <typename T>
static void to_luma8(const uint8_t* luma, int w, int h, int shift, int scale, std::vector<uint8_t>& out)
{
    const auto at = [](const uint8_t* line, int x) {
        T v;
        memcpy(&v, line + (size_t)x * sizeof(T), sizeof(T));
        return (unsigned)v;
    };
    const int ow = (w + scale - 1) / scale;
    const int oh = (h + scale - 1) / scale;
    out.resize((size_t)ow * oh);
    for (int y = 0; y < oh; y++)
    {
        const uint8_t* a = luma + (size_t)y * scale * w * sizeof(T);
        const uint8_t* b = scale == 1 ? a : luma + (size_t)std::min(2 * y + 1, h - 1) * w * sizeof(T);
        uint8_t* to = out.data() + (size_t)y * ow;
        if (scale == 1)
        {
            for (int x = 0; x < ow; x++)
                to[x] = (uint8_t)std::min(255u, at(a, x) >> shift);
            continue;
        }
        const auto mean = [&](int x0, int x1) {
            const unsigned v = (at(a, x0) >> shift) + (at(a, x1) >> shift) + (at(b, x0) >> shift) + (at(b, x1) >> shift);
            return (uint8_t)std::min(255u, (v + 2) / 4);
        };
        const int inner = w / 2;
        for (int x = 0; x < inner; x++)
            to[x] = mean(2 * x, 2 * x + 1);
        if (inner < ow)
            to[inner] = mean(w - 1, w - 1);
    }
}

// Luma 8 bits ; scale 2 : moyenne 2×2 (flux calculé à demi-résolution).
static void to_luma8(const uint8_t* frame, const FrameFormat& fmt, std::vector<uint8_t>& out, int scale)
{
    if (fmt.bytes_per_sample == 1)
        to_luma8<uint8_t>(frame, fmt.width, fmt.height, 0, scale, out);
    else
        to_luma8<uint16_t>(frame, fmt.width, fmt.height, fmt.bit_depth - 8, scale, out);
}

// Définition du flux des graphes de restauration : <dir>/model.json (« "flow_scale": x »), sinon selon le mode.
static double restore_flow_scale(const fs::path& dir, bool fast)
{
    double fs_value = fast ? 0.25 : 0.5;
    FILE* fp = open_file(dir / "model.json", false);
    if (!fp)
        return fs_value;
    std::string text;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, fp)) > 0)
        text.append(buf, n);
    fclose(fp);
    const size_t key = text.find("\"flow_scale\"");
    const size_t colon = key == std::string::npos ? key : text.find(':', key);
    if (colon != std::string::npos)
    {
        size_t b = colon + 1;
        while (b < text.size() && (text[b] == ' ' || text[b] == '\t'))
            b++;
        size_t e = b;
        while (e < text.size() && (isdigit((unsigned char)text[e]) || text[e] == '.'))
            e++;
        double v = 0.0;
        if (parse_double_strict(text.substr(b, e - b), 0.05, 1.0, v))
            fs_value = v;
    }
    return fs_value;
}

struct SourceFrame
{
    FrameBuffer data;
    GpuFrame gpu;
    double mafd = 0.0;       // écart avec la trame précédente (luma_mafd), mesuré à la lecture
    bool repeated = false;   // identique à la trame précédente
    bool new_structure = false;  // aucun contenu commun avec elle : changement de plan (scene_cut.h)
    bool marked = false;         // début de plan annoncé par un moteur amont (--scene-marks)
    int64_t index = -1;
    int slot = -1;   // tampon de l'anneau d'entrée du moteur (copie de data), -1 : aucun
    bool cut = false;  // première trame d'un plan (coupes de la Restauration, marques d'un moteur amont)
    bool after_cut = false;  // paire qui y mène non interpolée : plan vu par l'interpolation
    int sharp = -1;   // tampon de l'anneau de sortie qui contient déjà sa luma accentuée
};

// trame lue et son tampon d'entrée
struct InFrame
{
    FrameBuffer buf;
    int slot = -1;
    bool cut = false;
    double mafd = 0.0;       // écart avec la trame lue avant elle
    bool repeated = false;   // identique à celle-ci
    bool new_structure = false;
    bool marked = false;
};

// première trame produite d'un plan : vu par l'interpolation (marque transmise en aval seulement), ou établi par la
// Restauration ou un moteur amont (marque, et statistiques groupées par plan)
enum class ShotStart : uint8_t { None, Seen, Known };

struct OutFrame
{
    FrameBuffer buf;
    ShotStart scene = ShotStart::None;
    bool sharpened = false;   // netteté déjà faite par le moteur, avant le rapatriement
};

static int run(const Options& o, const fs::path& exe_dir)
{
    FILE* in = stdin;
    FILE* out = stdout;
    if (o.input != "-")
    {
        in = open_file(path_from_utf8(o.input), false);
        if (!in)
        {
            fprintf(stderr, "error: ouverture impossible : %s\n", o.input.c_str());
            return EXIT_IO;
        }
    }
    if (o.output != "-")
    {
        out = open_file(path_from_utf8(o.output), true);
        if (!out)
        {
            fprintf(stderr, "error: création impossible : %s\n", o.output.c_str());
            return EXIT_IO;
        }
    }
    setvbuf(in, 0, _IOFBF, 1 << 20);
    setvbuf(out, 0, _IOFBF, 1 << 20);

    std::string error;
    Y4mReader reader(in);
    if (!reader.read_header(error))
    {
        fprintf(stderr, "error: %s\n", error.c_str());
        return EXIT_INPUT;
    }
    const FrameFormat input_fmt = reader.format();
    FrameFormat fmt = input_fmt;   // trames traitées
    const bool deep = o.work_depth == 16;
    if (deep)
    {
        if (fmt.bit_depth != 10 || fmt.sub_x != 2 || fmt.sub_y != 2)
        {
            fprintf(stderr, "error: --work-depth 16 exige une entrée 10 bits 4:2:0\n");
            return EXIT_USAGE;
        }
        fmt.bit_depth = 16;
    }

    if (!o.allow_interlaced && (fmt.interlace == 't' || fmt.interlace == 'b' || fmt.interlace == 'm'))
    {
        fprintf(stderr, "error: entrée entrelacée (I%c) : désentrelacer avant l'interpolation\n", fmt.interlace);
        return EXIT_INPUT;
    }

    // rapport de cadence A/B (sortie / entrée)
    int64_t ra = 2, rb = 1;
    if (!o.factor.empty() && !parse_ratio(o.factor, ra, rb))
    {
        fprintf(stderr, "error: --factor invalide : %s\n", o.factor.c_str());
        return EXIT_USAGE;
    }
    if (!o.fps.empty())
    {
        int64_t fn, fd;
        if (!parse_ratio(o.fps, fn, fd))
        {
            fprintf(stderr, "error: --fps invalide : %s\n", o.fps.c_str());
            return EXIT_USAGE;
        }
        if (!mul_int64_checked(fn, fmt.fps_den, ra) || !mul_int64_checked(fd, fmt.fps_num, rb))
        {
            fprintf(stderr, "error: --fps hors limites : %s\n", o.fps.c_str());
            return EXIT_USAGE;
        }
        reduce(ra, rb);
    }
    // Rapport sur 31 bits : les calculs de planification (indice × rapport)
    // et de cadence de sortie restent sans dépassement.
    if (ra > Y4M_MAX_RATE_TERM || rb > Y4M_MAX_RATE_TERM)
    {
        fprintf(stderr, "error: rapport de cadence hors limites (%lld/%lld)\n", (long long)ra, (long long)rb);
        return EXIT_USAGE;
    }
    if (o.roundtrip)
    {
        ra = 1;
        rb = 1;
    }
    if (ra < rb)
    {
        fprintf(stderr, "error: la cadence de sortie doit être supérieure ou égale à la cadence d'entrée\n");
        return EXIT_USAGE;
    }

    ColorParams color;
    if (!resolve_color(o, fmt, color, error))
    {
        fprintf(stderr, "error: %s\n", error.c_str());
        return EXIT_USAGE;
    }

    // Statistiques des trames produites : codes PQ (MaxCLL / MaxFALL de la sortie)
    FrameStatsWriter frame_stats, source_stats;
    const bool measuring = !o.frame_statistics.empty();
    const bool measuring_source = !o.source_statistics.empty();
    if ((measuring || measuring_source) && o.transfer != "pq")
    {
        fprintf(stderr, "error: --frame-statistics et --source-statistics exigent --transfer pq\n");
        return EXIT_USAGE;
    }
    // trames produites mesurées telles qu'elles sont écrites (8 bits après --output-depth 8)
    const bool reducing = deep || o.output_depth == 8;
    if (o.output_depth == 8 && (input_fmt.bit_depth != 10 || fmt.sub_x != 2 || fmt.sub_y != 2))
    {
        fprintf(stderr, "error: --output-depth 8 exige une entrée 10 bits 4:2:0\n");
        return EXIT_USAGE;
    }
    FrameFormat emitted_fmt = input_fmt;
    if (o.output_depth == 8)
    {
        emitted_fmt.bit_depth = 8;
        emitted_fmt.bytes_per_sample = 1;
    }
    if ((measuring && !frame_stats.open(o.frame_statistics, emitted_fmt, color, error))
        || (measuring_source && !source_stats.open(o.source_statistics, input_fmt, color, error)))
    {
        fprintf(stderr, "error: %s\n", error.c_str());
        return EXIT_IO;
    }

    // Restauration (R2) : étage en flux exécuté dans le fil de lecture, avant l'interpolation (restaurée seule si facteur 1)
    const bool restoring = !o.restore.empty();
    RestoreNet restore_net;
    RestoreStage restore_stage;
    if (restoring)
    {
        if (o.roundtrip || fmt.interlace == 't' || fmt.interlace == 'b' || fmt.interlace == 'm')
        {
            fprintf(stderr, "error: Restauration indisponible sur une entrée entrelacée\n");
            return EXIT_USAGE;
        }
        if (o.restore_dither == "8" && o.output_depth == 8)
        {
            fprintf(stderr, "error: --restore-dither 8 est incompatible avec --output-depth 8, qui trame à l'écriture\n");
            return EXIT_USAGE;
        }
        if (o.restore_dither == "8" && fmt.bit_depth != 10)
        {
            fprintf(stderr, deep ? "error: --restore-dither 8 est incompatible avec --work-depth 16 (employer --output-depth 8)\n"
                                 : "error: --restore-dither 8 exige une entrée 10 bits\n");
            return EXIT_USAGE;
        }
        const fs::path rdir = o.restore_model.empty() ? exe_dir / "restore-models" / (o.restore_fast ? "r2q" : "r2")
                                                      : path_from_utf8(o.restore_model);
        const double rfs = restore_flow_scale(rdir, o.restore_fast);
        const int gpu_count = ncnn::get_gpu_count();
        const int gpu_index = o.gpu >= 0 ? o.gpu : ncnn::get_default_gpu_index();
        if (gpu_count <= 0 || gpu_index >= gpu_count)
        {
            fprintf(stderr, "error: aucun GPU Vulkan pour la Restauration\n");
            return EXIT_GPU;
        }
        std::string why;
        if (gpu_unsupported(gpu_index, &why))
        {
            fprintf(stderr, "error: %s\n", why.c_str());
            return EXIT_GPU;
        }
        ncnn::VulkanDevice* rdev = ncnn::get_gpu_device(gpu_index);
        ncnn::Option ropt;
        ropt.num_threads = std::max(1, o.threads);
        ropt.use_vulkan_compute = true;
        ropt.use_fp16_packed = ropt.use_fp16_storage = !o.fp32 && rdev->info.support_fp16_storage();
        ropt.use_fp16_arithmetic = false;
        ropt.use_int8_storage = false;
        RestoreOptions ro;
        ro.level = restore_auto::level_of(o.restore);
        ro.animation = o.restore == "auto" && o.restore_animation;
        // une seule réduction, un seul bruit : à l'écriture si elle réduit la profondeur
        ro.dither_step = o.restore_dither == "off" || deep || o.output_depth == 8 ? 0 : (o.restore_dither == "8" ? 4 : 1);
        ro.sharpen = o.restore_sharpen;
        restore_net.set_check(o.restore_check);
        if (!restore_net.init(rdev, ropt, rdir, rfs, error)
                || !restore_net.configure(fmt, color, o.transfer == "pq", o.restore_tile, error)
                || !restore_stage.init(&restore_net, fmt, color, ro, error))
        {
            fprintf(stderr, "error: %s\n", error.c_str());
            return EXIT_GPU;
        }
        // inférence TensorRT (plugin mvo-rife-trt, interface 2) si fourni ; Vulkan sinon ou au moindre obstacle
        std::string restore_backend = "Vulkan";
        if (o.backend != "vulkan" && !o.trt_plugin.empty())
        {
            std::string reason;
            if (restore_net.enable_trt(path_from_utf8(o.trt_plugin), rdir, path_to_utf8(rdir.filename()),
                                       o.trt_cache.empty() ? default_trt_cache() : path_from_utf8(o.trt_cache), o.quiet, reason))
                restore_backend = restore_net.trt_description();
            else
                restore_backend = "Vulkan (TensorRT indisponible : " + reason + ")";
        }
        if (o.backend == "tensorrt" && !restore_net.uses_trt())
        {
            fprintf(stderr, "error: inférence TensorRT indisponible pour la Restauration : %s\n",
                    o.trt_plugin.empty() ? "aucun plugin (--trt-plugin)" : restore_backend.c_str());
            return EXIT_GPU;
        }
        if (!o.quiet)
            fprintf(stderr, "info: restauration : niveau %s%s%s | graphes %s (flux x%g) | tramage %s | %s | transfert %s | GPU %s | %s\n",
                    o.restore.c_str(), ro.animation ? " (animation)" : "",
                    ro.sharpen > 0.0 ? (" | contre-accentuage " + std::to_string(ro.sharpen).substr(0, 4)).c_str() : "",
                    path_to_utf8(rdir.filename()).c_str(), rfs,
                    ro.dither_step == 0 ? "non" : (ro.dither_step == 4 ? "±1 pas 8 bits" : "±1 code"),
                    restore_net.uses_trt() ? "image entière" : ("tuiles ≤ " + std::to_string(o.restore_tile)).c_str(),
                    o.transfer.empty() ? "sdr" : o.transfer.c_str(), rdev->info.device_name(), restore_backend.c_str());
    }

    // Visages reconstruits : modèles absents ou illisibles, le film est traité sans eux
    bool with_faces = restoring && o.faces;

    // Netteté : dernier traitement de l'image, dans un fil dédié entre l'interpolation et l'écriture
    const bool sharpening = o.sharpen > 0.0;
    SharpenStage sharpen_stage;
    if (sharpening)
    {
        if (o.roundtrip || fmt.interlace == 't' || fmt.interlace == 'b' || fmt.interlace == 'm')
        {
            fprintf(stderr, "error: --sharpen indisponible sur une entrée entrelacée\n");
            return EXIT_USAGE;
        }
        const int gpu_index = o.gpu >= 0 ? o.gpu : ncnn::get_default_gpu_index();
        if (ncnn::get_gpu_count() <= 0 || gpu_index >= ncnn::get_gpu_count())
        {
            fprintf(stderr, "error: aucun GPU Vulkan pour la netteté\n");
            return EXIT_GPU;
        }
        std::string why;
        if (gpu_unsupported(gpu_index, &why))
        {
            fprintf(stderr, "error: %s\n", why.c_str());
            return EXIT_GPU;
        }
        if (!sharpen_stage.init(ncnn::get_gpu_device(gpu_index), fmt, color, o.sharpen, o.sharpen_max, o.relief, o.transfer == "pq", error))
        {
            fprintf(stderr, "error: %s\n", error.c_str());
            return EXIT_GPU;
        }
        if (!o.quiet)
        {
            char range[48] = "";
            if (o.sharpen_max > o.sharpen)
                snprintf(range, sizeof range, " à %g sur les images interpolées", o.sharpen_max);
            fprintf(stderr, "info: netteté : force %g%s | GPU %s\n", o.sharpen, range, ncnn::get_gpu_info(gpu_index).device_name());
        }
    }

    FrameFormat out_fmt = fmt;
    if (!mul_int64_checked(fmt.fps_num, ra, out_fmt.fps_num) || !mul_int64_checked(fmt.fps_den, rb, out_fmt.fps_den))
    {
        fprintf(stderr, "error: cadence de sortie hors limites\n");
        return EXIT_USAGE;
    }
    reduce(out_fmt.fps_num, out_fmt.fps_den);

    // moteur GPU
    const fs::path model_dir = resolve_model_dir(o.model, exe_dir);
    const std::string model_name = path_to_utf8(model_dir.filename());
    if (o.ultra && (o.engine != "hybrid" || o.selector != "auto" || o.uhd))
    {
        fprintf(stderr, "error: --ultra exige --engine hybrid avec le sélecteur (sans --uhd)\n");
        return EXIT_USAGE;
    }
    if (o.ultra && o.tta > 1)
    {
        fprintf(stderr, "error: --ultra et --tta sont incompatibles (le candidat RIFE inversé remplace la moyenne TTA)\n");
        return EXIT_USAGE;
    }
    RifeEngine engine;
    engine.set_tta(o.tta);
    engine.set_feature_cache(o.feature_cache);
    engine.set_feature_cache_reserve(o.feature_cache_reserve);
    engine.set_engine(o.engine == "mc" ? InterpEngine::Mc : (o.engine == "hybrid" ? InterpEngine::Hybrid : InterpEngine::Rife));
    // jeu de poids du sélecteur selon le modèle RIFE (v4.6 ou v4.15 ; autres modèles : poids v4.15)
    // poids du sélecteur : famille du modèle RIFE (v4.6, v4.15), variante affinée Muxiveo (« -mvo ») à part
    std::string sel_family = model_name.find("v4.6") != std::string::npos ? "v46" : "v415";
    if (model_name.find("-mvo") != std::string::npos)
        sel_family += "mvo";
    // poids lus seulement quand le sélecteur sert ; illisibles : règle fixe (Ultra, qui l'exige, est refusé)
    std::vector<SelectorModel> sel_weights;
    std::vector<SelectorNetwork> sel_networks;
    std::string sel_weights_status;
    // flux demi-résolution partout (--uhd) : seulement avec un modèle doté de son réseau (« -mvo2 »), sinon règle fixe
    const bool own_network = model_name.find("-mvo2") != std::string::npos;
    const bool want_selector = o.engine == "hybrid" && o.selector == "auto" && (!o.uhd || own_network);
    if (want_selector && !load_selector_weights(selector_weights_path(o, exe_dir), sel_weights, sel_networks, sel_weights_status))
    {
        sel_weights_status = "poids indisponibles : " + sel_weights_status;
        if (o.ultra)
        {
            fprintf(stderr, "error: --ultra exige le sélecteur appris (%s)\n", sel_weights_status.c_str());
            return EXIT_GPU;
        }
    }
    // réseau correcteur des scores : propre à une variante affinée (« -mvo2 ») et à l'échelle de son flux (--uhd : « uhd »)
    SelectorNetwork sel_network;
    if (own_network)
        for (SelectorNetwork& n : sel_networks)
            if (n.family == sel_family + (o.uhd ? "2uhd" : "2"))
                sel_network = std::move(n);
    // --uhd sans son réseau : règle fixe, les poids appris sur le flux complet y choisissent mal
    const bool use_selector = want_selector && !(o.uhd && sel_network.values.empty());
    engine.set_selector(use_selector, sel_family, std::move(sel_weights), std::move(sel_network));
    engine.set_ultra(o.ultra);
    const bool needs_gpu = ra != rb || o.roundtrip;
    // moteur hybride : second réseau à flux demi-résolution (padding x2) pour les grands mouvements
    const bool large_motion = needs_gpu && !o.roundtrip && o.engine == "hybrid" && !o.uhd && o.large_motion == "auto";
    std::string large_motion_status = o.uhd ? "flux demi-résolution partout (--uhd)" : "désactivé";
    std::string extreme_status;
    // sortie différée (anneau de tampons du moteur, copie dans un fil dédié) ; sinon copie synchrone
    bool async_out = false;
    const int OUT_SLOTS = o.sharpen > 0.0 ? 4 : 3;   // un de plus : trame source accentuée d'avance
    bool async_in = false;
    const int IN_SLOTS = 8;   // file de lecture (3), trame d'avance, paire courante, trame lue, trame en attente (coupe)
    const bool want_trt = needs_gpu && !o.roundtrip && o.backend != "vulkan" && !o.trt_plugin.empty();
    engine.set_fingerprints(want_trt);
    if (needs_gpu)
    {
        const int engine_gpu = o.gpu >= 0 ? o.gpu : ncnn::get_default_gpu_index();
        if (engine_gpu >= 0 && engine_gpu < ncnn::get_gpu_count() && gpu_unsupported(engine_gpu, &error))
        {
            fprintf(stderr, "error: %s\n", error.c_str());
            return EXIT_GPU;
        }
        // réductions et agrandissements successifs du réseau : tailles exactes seulement à ce multiple
        const int padding_step = model_padding(model_name) * (o.uhd || large_motion ? 2 : 1);
        const auto fits = [&](int64_t side) { return o.padding <= 0 || (side + o.padding - 1) / o.padding * o.padding % padding_step == 0; };
        if (!fits(fmt.width) || !fits(fmt.height))
        {
            fprintf(stderr, "error: --padding %d : dimensions multiples de %d requises par le modèle et le mode choisis\n", o.padding,
                    padding_step);
            return EXIT_USAGE;
        }
        if (!engine.init(o.gpu, o.fp32, o.threads, error)
                || !engine.load_model(model_dir,
                                      o.padding > 0 ? o.padding : padding_step,
                                      o.uhd, error)
                || !engine.configure(fmt, color, error))
        {
            fprintf(stderr, "error: %s\n", error.c_str());
            return EXIT_GPU;
        }
        std::string ring_error;
        async_out = !o.roundtrip && engine.enable_output_ring(OUT_SLOTS, ring_error);
        if (sharpening && async_out)
            engine.set_sharpen(&sharpen_stage);
        else if (sharpen_stage.adaptive())
            fprintf(stderr, "warning: netteté adaptative indisponible (%s), force constante %g\n", ring_error.c_str(), o.sharpen);
        async_in = !o.roundtrip && engine.enable_input_ring(IN_SLOTS, ring_error);
        // mode rapide avec sélecteur et TTA : images réduites partout, la moyenne des variantes les suppose
        if (large_motion || (engine.halved() && o.engine == "hybrid" && o.large_motion == "auto" && !(use_selector && o.tta > 1)))
        {
            std::string lm_error;
            engine.set_large_motion_threshold((float)o.large_motion_px);
            char seuil[64];
            snprintf(seuil, sizeof seuil, "RIFE flux demi-résolution au-delà de %g px", o.large_motion_px);
            const bool loaded = engine.load_large_motion_model(model_dir, lm_error);
            if (o.uhd && !loaded)
                large_motion_status += ", mouvements extrêmes : indisponible (" + lm_error + ")";
            else if (o.uhd && use_selector)
                large_motion_status += ", images entières sur les mouvements extrêmes";
            else if (o.uhd)
            {
                snprintf(seuil, sizeof seuil, ", images entières au-delà de %g px", o.large_motion_px);
                large_motion_status += seuil;
            }
            else
                large_motion_status = loaded ? std::string(seuil) : "indisponible (" + lm_error + ")";
            // réseau des mouvements extrêmes, livré avec certains modèles : le sélecteur en règle l'emploi
            std::error_code ec;
            if (loaded && engine.selector() && o.tta <= 1 && fs::is_regular_file(model_dir / "extreme.param", ec))
                extreme_status = engine.load_extreme_motion_model(model_dir, lm_error) ? "réseau dédié" : "réseau dédié indisponible (" + lm_error + ")";
        }
    }

    // Inférence RIFE par le plugin TensorRT (GPU NVIDIA) si fourni ; repli Vulkan au moindre obstacle.
    TrtBackend trt;
    std::string backend_status;
    // L'extension exécute ses propres poids : admise seulement si le modèle chargé est celui livré sous ce nom.
    const fs::path manifest = exe_dir / "models.json";
    if (want_trt)
    {
        std::string reason;
        const int part = engine.halved() ? 2 : 1;
        if (!engine.uses_fp16())
            reason = "calcul fp32 demandé";
        else if (is_shipped_model(manifest, model_name, engine.fingerprint(RifePass::Main), reason)
                 && trt.load(path_from_utf8(o.trt_plugin), engine.device(), o.quiet, reason)
                 && trt.open(model_name + (o.uhd && !engine.halved() ? "-uhd" : ""), engine.padded_width() / part,
                             engine.padded_height() / part,
                             o.trt_cache.empty() ? default_trt_cache() : path_from_utf8(o.trt_cache), reason))
            engine.set_trt(RifePass::Main, &trt);
        backend_status = engine.uses_trt() ? trt.description() : "Vulkan (TensorRT indisponible : " + reason + ")";
    }
    // passes des grands mouvements : modèle « -uhd » du plugin sur les images entières, et modèle principal sur images
    // réduites ; ncnn Vulkan pour celle qui n'est pas disponible
    TrtBackend trt_wide, trt_reduced, trt_extreme;
    if (engine.uses_trt() && engine.large_motion())
    {
        std::string reason;
        const bool shipped = is_shipped_model(manifest, model_name, engine.fingerprint(RifePass::Wide), reason);
        if (!shipped && o.backend == "tensorrt")
        {
            fprintf(stderr, "error: inférence TensorRT indisponible (grands mouvements) : %s\n", reason.c_str());
            return EXIT_GPU;
        }
        // passes indépendantes : l'absence de l'une n'ôte pas TensorRT à l'autre
        const auto open = [&](TrtBackend& backend, RifePass pass, const std::string& name, int part) {
            if (!shipped || !backend.load(path_from_utf8(o.trt_plugin), engine.device(), o.quiet, reason)
                    || !backend.open(name, engine.padded_width() / part, engine.padded_height() / part,
                                     o.trt_cache.empty() ? default_trt_cache() : path_from_utf8(o.trt_cache), reason))
                return false;
            engine.set_trt(pass, &backend);
            return true;
        };
        const bool wide = open(trt_wide, RifePass::Wide, model_name + "-uhd", 1);
        const std::string wide_reason = reason;
        if (engine.has_reduced())
        {
            const bool reduced = open(trt_reduced, RifePass::Reduced, model_name, 2);
            large_motion_status += reduced ? " (TensorRT" : " (Vulkan : " + reason;
            large_motion_status += wide == reduced ? ")" : wide ? ", images entières : TensorRT)"
                                                                : ", images entières : Vulkan, " + wide_reason + ")";
        }
        else
            large_motion_status += wide ? " (TensorRT)" : " (Vulkan : " + wide_reason + ")";
        if (engine.extreme_motion())
        {
            std::string own_reason;
            const bool same = is_shipped_model(manifest, model_name, engine.fingerprint(RifePass::Extreme), own_reason, "extreme");
            if (same && trt_extreme.load(path_from_utf8(o.trt_plugin), engine.device(), o.quiet, own_reason)
                    && trt_extreme.open(model_name + "-extreme", engine.extreme_width(), engine.extreme_height(),
                                        o.trt_cache.empty() ? default_trt_cache() : path_from_utf8(o.trt_cache), own_reason))
                engine.set_trt(RifePass::Extreme, &trt_extreme);
            extreme_status += engine.uses_trt(RifePass::Extreme) ? " (TensorRT)" : " (Vulkan : " + own_reason + ")";
        }
    }
    if (needs_gpu && !o.roundtrip && o.backend == "tensorrt" && !engine.uses_trt())
    {
        fprintf(stderr, "error: inférence TensorRT indisponible : %s\n",
                o.trt_plugin.empty() ? "aucun plugin (--trt-plugin)" : backend_status.c_str());
        return EXIT_GPU;
    }
    if (!o.quiet && !backend_status.empty())
        fprintf(stderr, "info: inférence RIFE : %s\n", backend_status.c_str());

    // Flux optique matériel : GPU Vulkan NVIDIA + pilote compatible, moteurs hybride / MC.
    NvofFlow nvof;
    std::string nvof_status = "désactivé";
    if (needs_gpu && o.nvof == "auto" && engine.engine() != InterpEngine::Rife)
    {
        if (engine.vendor_id() != NVIDIA_VENDOR_ID)
            nvof_status = "indisponible (GPU non NVIDIA)";
        else
        {
            std::string nerr;
            nvof_status = nvof.init(fmt.width, fmt.height, engine.device_name(), same_name_rank(engine.gpu_index()), nerr)
                              ? "actif"
                              : "indisponible (" + nerr + ")";
        }
    }

    if (!o.quiet && engine.engine() != InterpEngine::Rife)
    {
        std::string extra;
        if (engine.engine() == InterpEngine::Hybrid)
        {
            extra = " | grands mouvements : " + large_motion_status;
            if (!extreme_status.empty())
                extra += " | mouvements extrêmes : " + extreme_status;
            const std::string weights = engine.selector_weights_family();
            const std::string label = std::string(weights.rfind("v46", 0) == 0 ? "v4.6" : "v4.15")
                                      + (weights.size() > 3 && weights.compare(weights.size() - 3, 3, "mvo") == 0 ? " MVO" : "")
                                      + (engine.selector_network() ? "2" : "");
            extra += engine.selector() ? std::string(" | sélecteur : appris (") + label
                                             + (weights != sel_family ? ", poids de repli" : "")
                                             + (o.ultra ? ", Ultra" : "") + ")"
                                       : std::string(" | sélecteur : règle fixe")
                                             + (sel_weights_status.empty() ? "" : " (" + sel_weights_status + ")");
        }
        fprintf(stderr, "info: moteur %s | flux optique NVIDIA : %s%s\n", o.engine.c_str(), nvof_status.c_str(), extra.c_str());
    }
    int64_t nvof_pair = -1;       // paire (indice de sa première trame) dont le flux est chargé dans le moteur
    int64_t nvof_job_pair = -1;   // paire du calcul en cours (nvof_pending)
    bool nvof_failed = false;
    std::vector<uint8_t> luma_a, luma_b;
    int64_t luma_of_b = -1;   // image source convertie dans luma_b
    std::vector<int16_t> flow_f, flow_b;
    std::vector<float> hints_next;   // médianes par bloc du flux, calculées avec lui en arrière-plan
    bool nvof_pending = false;
    std::string nvof_err;
    // déclaré après les tampons qu'il utilise : détruit (donc attendu) avant eux
    std::future<bool> nvof_job;

    if (!o.quiet && !needs_gpu)  // facteur 1 (Restauration seule, recopie) : aucun réseau d'interpolation chargé
        fprintf(stderr, "info: %dx%d %d bits sous-échantillonnage %d:%d | %lld/%lld fps | sans interpolation\n",
                fmt.width, fmt.height, fmt.bit_depth, fmt.sub_x, fmt.sub_y, (long long)fmt.fps_num, (long long)fmt.fps_den);
    else if (!o.quiet)
    {
        fprintf(stderr,
                "info: %dx%d %d bits sous-échantillonnage %d:%d | %lld/%lld -> %lld/%lld fps | modèle %s%s%s | GPU %s (%s)\n",
                fmt.width, fmt.height, fmt.bit_depth, fmt.sub_x, fmt.sub_y,
                (long long)fmt.fps_num, (long long)fmt.fps_den,
                (long long)out_fmt.fps_num, (long long)out_fmt.fps_den,
                model_name.c_str(), o.uhd ? " (uhd)" : "",
                o.tta > 1 ? (" (tta x" + std::to_string(o.tta) + ")").c_str() : "",
                engine.device_name().c_str(), engine.uses_fp16() ? "fp16" : "fp32");
    }

    Y4mWriter writer(out);
    writer.set_scene_marks(o.scene_marks);
    std::vector<std::string> out_tokens = reader.passthrough_tokens();
    // plage annoncée une fois, telle qu'employée ; ni reçue ni demandée : en-tête laissé muet
    const auto ranges = std::remove_if(out_tokens.begin(), out_tokens.end(),
                                       [](const std::string& tok) { return tok.compare(0, 12, "XCOLORRANGE=") == 0; });
    const bool announced = ranges != out_tokens.end() || !o.range.empty();
    out_tokens.erase(ranges, out_tokens.end());
    if (announced)
        out_tokens.push_back(color.full_range ? "XCOLORRANGE=FULL" : "XCOLORRANGE=LIMITED");
    if (o.output_depth == 8)
    {
        // en-tête 8 bits : position de chroma dans le jeton d'espace, comme FFmpeg
        const char* siting = color.siting == ChromaSiting::Center ? "jpeg" : (color.siting == ChromaSiting::TopLeft ? "paldv" : "mpeg2");
        const char* upper = color.siting == ChromaSiting::Center ? "JPEG" : (color.siting == ChromaSiting::TopLeft ? "PALDV" : "MPEG2");
        for (std::string& tok : out_tokens)
        {
            if (tok[0] == 'C')
                tok = std::string("C420") + siting;
            else if (tok.compare(0, 7, "XYSCSS=") == 0)
                tok = std::string("XYSCSS=420") + upper;
        }
    }
    if (!writer.write_header(out_fmt, out_tokens))
    {
        fprintf(stderr, "error: écriture de l'en-tête impossible\n");
        return EXIT_IO;
    }

    const size_t frame_bytes = fmt.frame_bytes();
    const size_t frame_words = fmt.padded_frame_bytes() / 4;
    BufferPool pool(frame_words);

    BoundedQueue<InFrame> read_queue(3);
    BoundedQueue<int> free_in(IN_SLOTS);
    for (int k = 0; k < IN_SLOTS; k++)
        free_in.push(k);
    BoundedQueue<OutFrame> write_queue(4);
    std::atomic<bool> read_failed(false);
    std::atomic<bool> write_failed(false);
    BoundedQueue<OutFrame> sharpen_queue(4);
    BoundedQueue<OutFrame>& out_queue = sharpening ? sharpen_queue : write_queue;  // trames produites, dans l'ordre
    std::atomic<bool> sharpen_failed(false);
    std::string sharpen_error;
    std::string read_error;

    std::atomic<bool> restore_failed(false);
    std::atomic<bool> stats_failed(false);
    std::string stats_error;
    std::atomic<bool> source_stats_failed(false);
    std::string source_stats_error;
    // statistiques de la source mesurées dans un fil dédié, dans l'ordre (hors du chemin critique de la lecture et de
    // l'étage de Restauration) ; trame recopiée dans un tampon de la réserve
    BoundedQueue<FrameBuffer> source_stats_queue(4);
    std::thread source_stats_thread;
    if (measuring_source)
        source_stats_thread = std::thread([&] {
            FrameBuffer b;
            while (source_stats_queue.pop(b))
            {
                if (!source_stats_failed && !source_stats.add((const uint8_t*)b->data(), false, source_stats_error))
                    source_stats_failed = true;
                b.reset();
            }
            if (!source_stats_failed && !source_stats.finish(source_stats_error))
                source_stats_failed = true;
        });
    // trame lue confiée à la mesure (fil de lecture) ; data nul : fin du flux
    auto measure_source = [&](const uint8_t* data) -> bool {
        if (!measuring_source || source_stats_failed)
            return !source_stats_failed;
        if (!data)
        {
            source_stats_queue.close();
            return true;
        }
        FrameBuffer b = pool.acquire();
        memcpy(b->data(), data, fmt.padded_frame_bytes());
        source_stats_queue.push(std::move(b));
        return !source_stats_failed;
    };
    // garde-fou : perte du GPU, blocage, sortie forcée après une erreur fatale (voir gpu_watchdog.h)
    watchdog::start(o.watchdog, EXIT_GPU);
    if (needs_gpu)
        watchdog::watch_device(engine.device());
    if (sharpening)
        watchdog::watch_device(ncnn::get_gpu_device(o.gpu >= 0 ? o.gpu : ncnn::get_default_gpu_index()));
    if (restoring)
        watchdog::watch_device(ncnn::get_gpu_device(o.gpu >= 0 ? o.gpu : ncnn::get_default_gpu_index()));
    // Écart de chaque trame avec la précédente (coupes, trames figées) : mesuré par le fil qui livre les trames, hors du
    // fil du GPU.
    FrameBuffer delivered;
    SceneCutDetector structure;
    std::optional<InFrame> undecided;  // trame dont la coupe se décide avec la suivante
    auto deliver = [&](const FrameBuffer& buf, int slot, bool cut, bool marked = false) -> bool {
        InFrame in{buf, slot, cut};
        in.marked = marked;
        if (delivered)
        {
            in.mafd = luma_mafd((const uint8_t*)delivered->data(), (const uint8_t*)buf->data(), fmt);
            in.repeated = in.mafd == 0.0 && memcmp(delivered->data(), buf->data(), frame_bytes) == 0;
        }
        CutVerdict verdict;
        if (o.scene_threshold > 0.0 && o.scene_threshold < 100.0)
            verdict = structure.push(luma_thumbnail((const uint8_t*)buf->data(), fmt.width, fmt.height, fmt.bytes_per_sample, fmt.bit_depth), in.mafd);
        in.new_structure = verdict.cut;
        delivered = buf;
        if (undecided)
        {
            undecided->new_structure = verdict.previous;
            const bool pushed = read_queue.push(*undecided);
            undecided.reset();
            if (!pushed)
                return false;
        }
        if (verdict.wait)
        {
            undecided = in;
            return true;
        }
        return read_queue.push(in);
    };
    auto deliver_last = [&]() {
        if (undecided)
            read_queue.push(*undecided);
        undecided.reset();
        read_queue.close();
    };
    std::thread reader_thread([&] {
        if (restoring)
        {
            // trames lues -> étage de Restauration -> trames restaurées, dans l'ordre, vers le pipeline ; la livraison
            // (place dans l'anneau d'entrée, file de lecture) passe par un fil dédié : l'étage continue d'alimenter le
            // réseau pendant que l'interpolation consomme
            struct Restored
            {
                FrameBuffer buf;
                bool cut = false;
                bool marked = false;   // début de plan annoncé par un moteur amont
            };
            BoundedQueue<Restored> restored_queue(4);
            // visages (--faces) : image restaurée et sa source, confiées à un fil de plus avant la livraison
            BoundedQueue<FaceStage::Frame> faces_queue(2);
            std::map<int64_t, std::shared_ptr<std::vector<uint8_t>>> sources;
            FaceStage face_stage;
            if (with_faces)
            {
                std::string why;
                const auto pass_on = [&](FaceStage::Frame&& f) {
                    return restored_queue.push(Restored{std::static_pointer_cast<Words>(f.owner), f.cut, f.marked});
                };
                face::Restorer::Accelerator accelerator;
                accelerator.quiet = o.quiet;
                if (o.backend != "vulkan" && !o.trt_plugin.empty())
                {
                    accelerator.plugin = path_from_utf8(o.trt_plugin);
                    accelerator.cache = o.trt_cache.empty() ? default_trt_cache() : path_from_utf8(o.trt_cache);
                }
                with_faces = face_stage.init(ncnn::get_gpu_device(o.gpu >= 0 ? o.gpu : ncnn::get_default_gpu_index()), !o.fp32,
                                             exe_dir / "face-models", fmt, color, o.transfer, o.restore_dither == "8" ? 4 : 1, o.restore_dither != "off", accelerator, pass_on, why);
                if (!with_faces)
                    fprintf(stderr, "warning: visages non reconstruits : %s\n", why.c_str());
            }
            std::thread delivery_thread([&] {
                Restored rf;
                while (restored_queue.pop(rf))
                {
                    int slot = -1;
                    if (async_in)
                    {
                        if (!free_in.pop(slot))
                            break;
                        memcpy(engine.input_slot(slot), rf.buf->data(), fmt.padded_frame_bytes());
                    }
                    if (!deliver(rf.buf, slot, rf.cut, rf.marked))
                        break;
                    rf = Restored();
                }
                restored_queue.close();
                deliver_last();
            });
            std::thread faces_thread;
            if (with_faces)
            {
                restore_stage.set_source_sink([&](int64_t t, std::vector<uint8_t>&& frame) {
                    sources[t] = std::make_shared<std::vector<uint8_t>>(std::move(frame));
                });
                faces_thread = std::thread([&] {
                    FaceStage::Frame f;
                    bool open = true;
                    while (open && faces_queue.pop(f))
                        open = face_stage.push(std::move(f));
                    if (open)
                        face_stage.finish();
                    faces_queue.close();
                    restored_queue.close();
                });
            }
            std::vector<uint8_t> raw(fmt.padded_frame_bytes()), restored;
            int restored_index = 0;
            std::deque<bool> marks;   // des trames lues, pas encore rendues ; transmises, obéies si le seuil n'est pas nul
            bool closed = false;
            auto send = [&](const std::vector<uint8_t>& frame) {
                FrameBuffer buf = pool.acquire();
                memcpy(buf->data(), frame.data(), fmt.padded_frame_bytes());
                const bool cut = restore_stage.shot_starts_at(restored_index);
                if (with_faces)
                {
                    const auto source = sources.find(restored_index);
                    closed = !faces_queue.push(FaceStage::Frame{std::move(source->second), buf, (uint8_t*)buf->data(), cut, marks.front()});
                    sources.erase(source);
                }
                else
                    closed = !restored_queue.push(Restored{buf, cut, marks.front()});
                restored_index++;
                marks.pop_front();
            };
            // la source peut suivre l'image restaurée de quelques images (fin de plan) : la paire attend
            auto paired = [&] { return !with_faces || sources.count(restored_index) > 0; };
            // trames livrées pendant que l'étage travaille, tant que la file a de la place ; le reste après chaque lecture
            restore_stage.set_sink([&](const std::vector<uint8_t>& frame) {
                if (closed || !paired() || !(with_faces ? faces_queue.has_room() : restored_queue.has_room()))
                    return false;
                send(frame);
                return true;
            });
            for (;;)
            {
                std::string err;
                watchdog::io_begin();
                const int r = reader.read_frame(raw.data(), err);
                watchdog::io_end();
                if (r < 0)
                {
                    read_error = err;
                    read_failed = true;
                    break;
                }
                if (!measure_source(r > 0 ? raw.data() : nullptr))
                    break;
                if (deep && r > 0)
                    raise_to_16bit(raw.data(), input_fmt, color.full_range);
                if (r > 0)
                    marks.push_back(reader.last_frame_cut());
                if (!(r > 0 ? restore_stage.push(raw.data(), marks.back() && o.scene_threshold > 0.0) : restore_stage.finish()))
                {
                    read_error = restore_stage.error();
                    restore_failed = true;
                    // fil GPU de l'étage possiblement bloqué dans le pilote : sortie forcée s'il ne rend pas la main
                    watchdog::fatal(EXIT_GPU, nullptr);
                    break;
                }
                while (!closed && paired() && restore_stage.pop(restored))
                    send(restored);
                if (r == 0 || closed)
                    break;
            }
            restore_stage.set_sink(nullptr);
            restore_stage.set_source_sink(nullptr);
            if (with_faces)
            {
                faces_queue.close();
                faces_thread.join();
                face_stage.close();
            }
            restored_queue.close();
            delivery_thread.join();
            if (with_faces && !face_stage.failure().empty())
                fprintf(stderr, "warning: visages abandonnés en cours de film : %s\n", face_stage.failure().c_str());
            if (with_faces && !o.quiet)
                fprintf(stderr, "info: visages : %lld suivi(s), %lld image(s) retouchée(s), %lld passage(s) du réseau, %zu Mo tenus au plus, %s\n",
                        (long long)face_stage.stats().tracks, (long long)face_stage.stats().frames, (long long)face_stage.stats().networks,
                        face_stage.stats().held_bytes >> 20, face_stage.stats().networks ? face_stage.stats().backend.c_str() : "réseau non chargé");
            if (face_stage.stats().drawn && !o.quiet)
                fprintf(stderr, "info: visages : %lld carré(s) de visage dessiné ou animé laissé(s) tel(s) quel(s)\n", (long long)face_stage.stats().drawn);
            return;
        }
        for (;;)
        {
            FrameBuffer buf = pool.acquire();
            std::string err;
            watchdog::io_begin();
            int r = reader.read_frame((uint8_t*)buf->data(), err);
            watchdog::io_end();
            if (r <= 0)
            {
                if (r < 0)
                {
                    read_error = err;
                    read_failed = true;
                }
                else
                    measure_source(nullptr);
                break;
            }
            if (!measure_source((const uint8_t*)buf->data()))
                break;
            if (deep)
                raise_to_16bit((uint8_t*)buf->data(), input_fmt, color.full_range);
            int slot = -1;
            if (async_in)
            {
                if (!free_in.pop(slot))
                    break;
                memcpy(engine.input_slot(slot), buf->data(), fmt.padded_frame_bytes());
            }
            // débuts de plan d'un moteur amont (--scene-marks) : jamais d'interpolation à travers, statistiques groupées
            // par plan comme en un seul moteur
            const bool marked = reader.last_frame_cut();
            if (!deliver(buf, slot, marked && o.scene_threshold > 0.0, marked))
                break;
        }
        deliver_last();
    });

    std::thread sharpen_thread;
    if (sharpening)
        sharpen_thread = std::thread([&] {
            OutFrame frame;
            while (sharpen_queue.pop(frame))
            {
                if (frame.sharpened)
                {
                    if (!write_queue.push(frame))
                    {
                        write_failed = true;
                        sharpen_queue.close();
                        break;
                    }
                    frame.buf.reset();
                    continue;
                }
                FrameBuffer sharp = pool.acquire();
                if (!sharpen_stage.process((const uint8_t*)frame.buf->data(), (uint8_t*)sharp->data(), sharpen_error))
                {
                    sharpen_failed = true;
                    write_failed = true;
                    sharpen_queue.close();
                    watchdog::fatal(EXIT_GPU, nullptr);
                    break;
                }
                if (!write_queue.push(OutFrame{sharp, frame.scene}))
                {
                    write_failed = true;
                    sharpen_queue.close();
                    break;
                }
                frame.buf.reset();
            }
        });

    std::thread writer_thread([&] {
        OutFrame frame;
        std::vector<uint8_t> reduced(reducing ? emitted_fmt.frame_bytes() : 0);
        int64_t written_frames = 0;
        while (write_queue.pop(frame))
        {
            const uint8_t* data = (const uint8_t*)frame.buf->data();
            if (reducing && !write_failed)
            {
                reduce_depth(data, reduced.data(), fmt, emitted_fmt.bit_depth, color.full_range, written_frames++);
                data = reduced.data();
            }
            if (measuring && !stats_failed && !frame_stats.add(data, frame.scene == ShotStart::Known, stats_error))
            {
                stats_failed = true;
                write_failed = true;
                write_queue.close();
            }
            watchdog::io_begin();
            const bool written = write_failed || writer.write_frame(data, emitted_fmt.frame_bytes(), frame.scene != ShotStart::None);
            watchdog::io_end();
            if (!written)
            {
                write_failed = true;
                write_queue.close();
            }
            frame.buf.reset();
        }
        if (!write_failed && !writer.flush())
            write_failed = true;
        if (measuring && !stats_failed && !frame_stats.finish(stats_error))
            stats_failed = true;
    });

    // sortie différée : images interpolées recopiées depuis l'anneau du moteur, puis toutes les trames (sources comprises)
    // transmises à l'écrivain dans l'ordre, pendant que le GPU calcule l'image suivante
    struct OutTask
    {
        FrameBuffer buf;
        int slot;   // tampon de l'anneau à recopier dans buf, -1 : trame déjà prête
        ShotStart scene = ShotStart::None;
        FrameBuffer source;   // trame source dont l'anneau ne contient que la luma accentuée
    };
    BoundedQueue<OutTask> copy_queue(OUT_SLOTS + 1);
    BoundedQueue<int> free_slots(OUT_SLOTS);
    for (int s = 0; s < OUT_SLOTS; s++)
        free_slots.push(s);
    std::thread copy_thread([&] {
        OutTask task;
        while (copy_queue.pop(task))
        {
            if (task.slot >= 0)
            {
                const size_t luma = task.source ? (size_t)fmt.luma_samples() * fmt.bytes_per_sample : fmt.padded_frame_bytes();
                memcpy(task.buf->data(), engine.output_slot(task.slot), luma);
                if (task.source)
                    memcpy((uint8_t*)task.buf->data() + luma, (const uint8_t*)task.source->data() + luma, frame_bytes - luma);
                free_slots.push(task.slot);
            }
            if (write_failed || !out_queue.push(OutFrame{task.buf, task.scene, sharpening && task.slot >= 0}))
                write_failed = true;
            task.buf.reset();
            task.source.reset();
        }
    });

    int64_t frames_in = 0;
    int64_t frames_out = 0;
    int64_t interpolated = 0;
    int64_t scene_cuts = 0;
    int64_t static_pairs = 0;
    int exit_code = EXIT_OK;

    SourceFrame cur;
    SourceFrame nxt;
    bool has_next = false;
    bool pair_cut = false;
    bool pair_static = false;
    double prev_mafd = 0.0;

    // trames lues d'avance (flux NVOF de la paire suivante lancé pendant la paire courante)
    std::deque<InFrame> ahead;
    auto fetch_next = [&]() -> bool {
        InFrame in;
        if (!ahead.empty())
        {
            in = ahead.front();
            ahead.pop_front();
        }
        else if (!read_queue.pop(in))
            return false;
        nxt.data = in.buf;
        nxt.slot = in.slot;
        nxt.cut = in.cut;
        nxt.mafd = in.mafd;
        nxt.repeated = in.repeated;
        nxt.new_structure = in.new_structure;
        nxt.marked = in.marked;
        nxt.gpu.reset();
        nxt.index = frames_in++;
        return true;
    };

    // trame qui suit nxt, sans l'avancer (nulle en fin de flux)
    auto peek_after = [&]() -> FrameBuffer {
        if (ahead.empty())
        {
            InFrame in;
            if (!read_queue.pop(in))
                return FrameBuffer();
            ahead.push_back(in);
        }
        return ahead.front().buf;
    };

    // tampon d'entrée rendu (trame envoyée au GPU, ou quittée sans l'avoir été : paire figée, coupe)
    auto release_slot = [&](SourceFrame& f) {
        if (f.slot >= 0)
            free_in.push(f.slot);
        f.slot = -1;
    };
    auto upload_frame = [&](SourceFrame& f, std::string& err) -> bool {
        if (f.gpu.ready)
            return true;
        const bool ok = f.slot >= 0 ? engine.upload_slot(f.slot, f.gpu, err, f.sharp)
                                    : engine.upload((const uint8_t*)f.data->data(), f.gpu, err, f.sharp);
        release_slot(f);
        return ok;
    };

    // calcul NVOF d'une paire en arrière-plan (moteur de flux optique dédié) ; tampons tenus par le calcul
    auto launch_nvof = [&](FrameBuffer fa, FrameBuffer fb, int64_t pair) {
        if (nvof_pending)
            nvof_job.wait();   // paire sautée (coupe, trame figée) : calcul abandonné
        nvof_job = std::async(std::launch::async, [&, fa, fb, pair]() {
            // seconde image de la paire précédente : déjà convertie
            if (luma_of_b == pair)
                luma_a.swap(luma_b);
            else
                to_luma8((const uint8_t*)fa->data(), fmt, luma_a, nvof.scale());
            to_luma8((const uint8_t*)fb->data(), fmt, luma_b, nvof.scale());
            luma_of_b = pair + 1;
            if (!nvof.compute(luma_a.data(), luma_b.data(), flow_f, flow_b, nvof_err))
                return false;
            engine.compute_flow_hints(flow_f.data(), flow_b.data(), nvof.grid_w(), nvof.grid_h(), nvof.grid() * nvof.scale(),
                                      (float)nvof.scale(), hints_next);
            return true;
        });
        nvof_pending = true;
        nvof_job_pair = pair;
    };

    auto analyse_pair = [&]() {
        const double mafd = nxt.mafd;
        const double diff = std::fabs(mafd - prev_mafd);
        const double score = std::min(100.0, std::min(mafd, diff));
        prev_mafd = mafd;
        pair_static = nxt.repeated;
        pair_cut = !pair_static && o.scene_threshold > 0.0 && (score >= o.scene_threshold || nxt.new_structure || nxt.marked);
        if (pair_static)
            static_pairs++;
        if (pair_cut)
            scene_cuts++;
        nxt.after_cut = pair_cut;
    };

    int64_t emitted_source = -1;  // trame source de la dernière trame produite
    auto emit = [&](const FrameBuffer& buf, int slot = -1, const FrameBuffer& source = FrameBuffer()) -> bool {
        const ShotStart scene = cur.index == emitted_source ? ShotStart::None
                                : cur.cut ? ShotStart::Known : cur.after_cut || cur.marked ? ShotStart::Seen : ShotStart::None;
        emitted_source = cur.index;
        if (write_failed || !(async_out ? copy_queue.push(OutTask{buf, slot, scene, source}) : out_queue.push(OutFrame{buf, scene})))
            return false;
        frames_out++;
        watchdog::progress();
        return true;
    };

    // échec GPU : mémoire vidéo insuffisante (code dédié) ou erreur d'exécution
    auto gpu_failure = [&](const std::string& err) {
        if (engine.out_of_memory())
        {
            fprintf(stderr,
                    "error: mémoire GPU insuffisante (VRAM) pour %dx%d avec le modèle %s : fermer les applications "
                    "qui utilisent le GPU%s\n",
                    fmt.width, fmt.height, model_name.c_str(),
                    o.uhd ? ", ou choisir un modèle plus léger" : ", activer le mode rapide (--uhd) ou choisir un modèle plus léger");
            exit_code = EXIT_VRAM;
        }
        else
        {
            fprintf(stderr, "error: %s\n", err.c_str());
            exit_code = EXIT_GPU;
        }
        watchdog::fatal(exit_code, nullptr);
    };

    const auto t_start = std::chrono::steady_clock::now();
    auto t_report = t_start;

    if (fetch_next())
    {
        release_slot(cur);
        cur = std::move(nxt);
        nxt = SourceFrame();
        has_next = fetch_next();
        if (has_next)
            analyse_pair();

        for (int64_t k = 0;; k++)
        {
            const int64_t num = k * rb;
            const int64_t i = num / ra;
            const int64_t rem = num % ra;

            // avance la fenêtre [cur, nxt] jusqu'à la trame source i
            bool finished = false;
            while (cur.index < i)
            {
                if (!has_next)
                {
                    finished = true;
                    break;
                }
                release_slot(cur);
                cur = std::move(nxt);
                nxt = SourceFrame();
                has_next = fetch_next();
                if (has_next)
                    analyse_pair();
            }
            if (finished)
                break;

            bool ok;
            if (o.roundtrip)
            {
                std::string err;
                FrameBuffer outbuf = pool.acquire();
                if (!upload_frame(cur, err))
                {
                    gpu_failure(err);
                    break;
                }
                if (!engine.roundtrip(cur.gpu, (uint8_t*)outbuf->data(), err))
                {
                    gpu_failure(err);
                    break;
                }
                ok = emit(outbuf);
            }
            else if (rem == 0 || !has_next || pair_cut || pair_static)
            {
                // trame d'origine, fin de flux, coupe ou trame figée : duplication exacte
                if (cur.sharp >= 0)
                {
                    ok = emit(pool.acquire(), cur.sharp, cur.data);
                    cur.sharp = -1;   // répétition éventuelle (coupe, fin de flux) : accentuée par son propre fil
                }
                else
                    ok = emit(cur.data);
            }
            else
            {
                std::string err;
                if (!upload_frame(cur, err))
                {
                    gpu_failure(err);
                    break;
                }
                // trame suivante produite telle quelle : accentuée par l'exécution qui l'envoie au GPU
                if (sharpening && async_out && !nxt.gpu.ready && nxt.index * ra % rb == 0 && !free_slots.pop(nxt.sharp))
                {
                    exit_code = EXIT_IO;
                    break;
                }
                if (!upload_frame(nxt, err))
                {
                    gpu_failure(err);
                    break;
                }
                // flux NVOF de la paire : d'ordinaire lancé pendant la paire précédente, sinon ici (recouvert par
                // l'inférence RIFE)
                if (nvof.active() && !nvof_failed && cur.index != nvof_pair && !(nvof_pending && nvof_job_pair == cur.index))
                    launch_nvof(cur.data, nxt.data, cur.index);
                auto before_mc = [&]() {
                    if (!nvof_pending || nvof_job_pair != cur.index)
                        return;
                    nvof_pending = false;
                    if (nvof_job.get())
                    {
                        nvof_pair = cur.index;
                        engine.set_flow_hints_host(hints_next);
                        engine.set_dense_flow(flow_f.data(), flow_b.data(), nvof.grid_w(), nvof.grid_h(), (float)nvof.scale());
                        // paire suivante lancée dès maintenant : son calcul recouvre toute la paire courante
                        if (has_next)
                            if (FrameBuffer n2 = peek_after())
                                launch_nvof(nxt.data, n2, nxt.index);
                    }
                    else
                    {
                        engine.clear_flow_hints();
                        engine.clear_dense_flow();
                        if (!o.quiet)
                            fprintf(stderr, "warning: flux optique NVIDIA désactivé (%s)\n", nvof_err.c_str());
                        nvof_failed = true;
                    }
                };
                FrameBuffer outbuf = pool.acquire();
                const float t = (float)((double)rem / (double)ra);
                int slot = -1;
                if (async_out)
                {
                    if (!free_slots.pop(slot))
                    {
                        exit_code = EXIT_IO;
                        break;
                    }
                    engine.set_output_slot(slot);
                }
                if (!engine.interpolate(cur.gpu, nxt.gpu, t, async_out ? nullptr : (uint8_t*)outbuf->data(), err, before_mc))
                {
                    gpu_failure(err);
                    break;
                }
                interpolated++;
                ok = emit(outbuf, slot);
            }
            if (!ok)
            {
                exit_code = EXIT_IO;
                break;
            }

            if (!o.quiet)
            {
                const auto now = std::chrono::steady_clock::now();
                const double since = std::chrono::duration<double>(now - t_report).count();
                if (since >= o.progress_interval)
                {
                    t_report = now;
                    const double elapsed = std::chrono::duration<double>(now - t_start).count();
                    fprintf(stderr, "progress in=%lld out=%lld interpolated=%lld scenes=%lld static=%lld fps=%.2f\n",
                            (long long)frames_in, (long long)frames_out, (long long)interpolated,
                            (long long)scene_cuts, (long long)static_pairs,
                            elapsed > 0 ? frames_out / elapsed : 0.0);
                    fflush(stderr);
                }
            }
        }
    }

    // libère les trames GPU avant le moteur
    if (nvof_job.valid())
        nvof_job.wait();
    cur.gpu.reset();
    nxt.gpu.reset();

    if (exit_code != EXIT_OK)
    {
        // le lecteur peut rester bloqué sur stdin : sortie immédiate ; écriture interrompue par les statistiques :
        // leur erreur (affectée avant le drapeau atomique)
        if (sharpen_failed)
        {
            fprintf(stderr, "error: %s\n", sharpen_error.c_str());
            exit_code = EXIT_GPU;
        }
        if (stats_failed || source_stats_failed)
            fprintf(stderr, "error: %s\n", (stats_failed ? stats_error : source_stats_error).c_str());
        fprintf(stderr, "done in=%lld out=%lld interpolated=%lld scenes=%lld static=%lld exit=%d\n",
                (long long)frames_in, (long long)frames_out, (long long)interpolated,
                (long long)scene_cuts, (long long)static_pairs, exit_code);
        fflush(stderr);
        std::_Exit(exit_code);
    }

    copy_queue.close();
    copy_thread.join();
    free_in.close();
    read_queue.close();
    sharpen_queue.close();
    if (sharpen_thread.joinable())
        sharpen_thread.join();
    write_queue.close();
    reader_thread.join();
    writer_thread.join();
    source_stats_queue.close();
    if (source_stats_thread.joinable())
        source_stats_thread.join();

    if (read_failed)
    {
        fprintf(stderr, "error: %s\n", read_error.c_str());
        exit_code = EXIT_INPUT;
    }
    if (restore_failed)
    {
        fprintf(stderr, "error: %s\n", read_error.c_str());
        exit_code = EXIT_GPU;
    }
    if (sharpen_failed)
    {
        fprintf(stderr, "error: %s\n", sharpen_error.c_str());
        exit_code = EXIT_GPU;
    }
    if (!o.quiet && restoring)
    {
        // un résumé par plan : rapport de grain mesuré (ou repris du plan précédent) et part du résidu réinjectée
        std::string shots;
        for (int c : restore_stage.cuts())
        {
            const auto it = restore_stage.log().find(c);
            if (it == restore_stage.log().end())
                continue;
            char one[96];
            if (it->second.ratio)
                snprintf(one, sizeof one, "%s%d: rapport %.3f part %.3f", shots.empty() ? "" : ", ", c, *it->second.ratio, it->second.part);
            else
                snprintf(one, sizeof one, "%s%d: rapport inconnu part %.3f", shots.empty() ? "" : ", ", c, it->second.part);
            shots += one;
        }
        fprintf(stderr, "info: restauration : %zu plan(s) [%s], %zu trame(s) tenues au plus\n", restore_stage.cuts().size(),
                shots.c_str(), restore_stage.max_held());
    }
    if (exit_code == EXIT_OK && (stats_failed || source_stats_failed))
    {
        fprintf(stderr, "error: %s\n", (stats_failed ? stats_error : source_stats_error).c_str());
        exit_code = EXIT_IO;
    }
    if (exit_code == EXIT_OK && write_failed)
    {
        fprintf(stderr, "error: écriture de la sortie interrompue (pipe fermé ?)\n");
        exit_code = EXIT_IO;
    }

    if (!o.quiet && engine.selector())
        fprintf(stderr, "info: sélecteur : %lld image(s) avec le candidat flux NVIDIA\n", (long long)engine.selector_frames_nv());
    if (!o.quiet && o.feature_cache)
        fprintf(stderr, "info: cache des têtes ncnn : %lld réutilisation(s)\n", (long long)engine.feature_cache_hits());
    if (engine.feature_cache_cross_hits())
        fprintf(stderr, "info: cache des têtes ncnn : %lld partage(s) entre branches\n", (long long)engine.feature_cache_cross_hits());
    if (!o.quiet && engine.large_motion())
        fprintf(stderr, "info: grands mouvements : %lld paire(s) sur %lld\n", (long long)engine.large_motion_pairs_active(),
                (long long)engine.large_motion_pairs_total());
    // Chemin réellement suivi par chaque réseau : une bascule en cours de route n'est pas visible au démarrage.
    if (!o.quiet && want_trt)
        for (const RifePass pass : {RifePass::Main, RifePass::Wide, RifePass::Reduced, RifePass::Extreme})
        {
            const RifeEngine::NetworkTrace& trace = engine.network_trace(pass);
            if (!trace.trt && !trace.vulkan)
                continue;
            fprintf(stderr, "info: réseau %s : %lld inférence(s) TensorRT, %lld Vulkan",
                    pass == RifePass::Main ? "principal" : pass == RifePass::Wide ? "des grands mouvements"
                    : pass == RifePass::Reduced ? "sur images réduites" : "des mouvements extrêmes",
                    (long long)trace.trt, (long long)trace.vulkan);
            if (trace.trt)
                fprintf(stderr, " | première %.1f ms", trace.first_ms);
            if (trace.switched_at >= 0)
                fprintf(stderr, " | bascule après %lld", (long long)trace.switched_at);
            fputc('\n', stderr);
        }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    fprintf(stderr, "done in=%lld out=%lld interpolated=%lld scenes=%lld static=%lld seconds=%.2f exit=%d\n",
            (long long)frames_in, (long long)frames_out, (long long)interpolated,
            (long long)scene_cuts, (long long)static_pairs, elapsed, exit_code);

    if (in != stdin)
        fclose(in);
    if (out != stdout)
        fclose(out);
    if (watchdog::failed())
    {
        // fils GPU possiblement bloqués : pas de destructeurs (attente sans fin), sortie immédiate
        fflush(stderr);
        std::_Exit(exit_code != EXIT_OK ? exit_code : EXIT_GPU);
    }
    watchdog::stop();
    return exit_code;
}

// ncnn liste les GPU sur stderr à l'initialisation : masqué hors --verbose.
static int create_gpu_instance_quiet(bool verbose, const char* driver_path)
{
    if (verbose)
        return ncnn::create_gpu_instance(driver_path);

    fflush(stderr);
#if _WIN32
    int saved = _dup(_fileno(stderr));
    FILE* null_fp = _wfopen(L"NUL", L"w");
    if (null_fp)
        _dup2(_fileno(null_fp), _fileno(stderr));
#else
    int saved = dup(fileno(stderr));
    FILE* null_fp = fopen("/dev/null", "w");
    if (null_fp)
        dup2(fileno(null_fp), fileno(stderr));
#endif
    const int ret = ncnn::create_gpu_instance(driver_path);
    fflush(stderr);
#if _WIN32
    if (saved >= 0)
    {
        _dup2(saved, _fileno(stderr));
        _close(saved);
    }
#else
    if (saved >= 0)
    {
        dup2(saved, fileno(stderr));
        close(saved);
    }
#endif
    if (null_fp)
        fclose(null_fp);
    return ret;
}

static std::vector<std::string> utf8_args(int argc, char** argv)
{
    std::vector<std::string> args;
#if _WIN32
    (void)argc;
    (void)argv;
    int wargc = 0;
    wchar_t** wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    for (int i = 0; i < wargc; i++)
    {
        int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, 0, 0, 0, 0);
        std::string s(n > 0 ? n - 1 : 0, '\0');
        if (n > 1)
            WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, &s[0], n, 0, 0);
        args.push_back(s);
    }
    LocalFree(wargv);
#else
    for (int i = 0; i < argc; i++)
        args.push_back(argv[i]);
#endif
    return args;
}

int main(int argc, char** argv)
{
#ifdef __GLIBC__
    // une arène par fil (plus de cent) gardait près d'un gigaoctet déjà libéré en 4K ; seuil de projection fixé, sinon
    // la glibc le relève à la taille des tampons rendus. Réglages de l'environnement prioritaires
    const char* tunables = getenv("GLIBC_TUNABLES");
    const auto tuned = [&](const char* name) { return tunables && strstr(tunables, name); };
    if (!getenv("MALLOC_ARENA_MAX") && !tuned("glibc.malloc.arena_max"))
        mallopt(M_ARENA_MAX, 8);
    if (!getenv("MALLOC_MMAP_THRESHOLD_") && !tuned("glibc.malloc.mmap_threshold"))
        mallopt(M_MMAP_THRESHOLD, 4 << 20);
#endif
#if _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#else
    signal(SIGPIPE, SIG_IGN);
#endif

    Options o;
    std::string error;
    if (!parse_args(utf8_args(argc, argv), o, error))
    {
        fprintf(stderr, "error: %s\n", error.c_str());
        print_usage(stderr);
        return EXIT_USAGE;
    }

    if (o.version)
    {
        printf("muxiveo-rife %s (ncnn %s)\n", MUXIVEO_RIFE_VERSION, MUXIVEO_RIFE_NCNN_VERSION);
        return EXIT_OK;
    }

    const fs::path exe_dir = executable_dir(argc > 0 ? argv[0] : 0);
    if (o.capabilities)
        return print_capabilities(o, exe_dir);

    // Refus avant toute ouverture en écriture et avant l'initialisation GPU.
    if (!o.list_gpus && !validate_file_paths(o, error))
    {
        fprintf(stderr, "error: %s\n", error.c_str());
        return EXIT_USAGE;
    }

    // macOS : MoltenVK livré à côté de l'exécutable (sinon chargeur Vulkan système).
    const char* driver_path = nullptr;
#if __APPLE__
    std::string driver_storage;
    {
        std::error_code ec;
        const fs::path moltenvk = exe_dir / "libMoltenVK.dylib";
        if (fs::is_regular_file(moltenvk, ec))
        {
            driver_storage = moltenvk.string();
            driver_path = driver_storage.c_str();
        }
    }
#endif

    if (create_gpu_instance_quiet(o.verbose, driver_path) != 0 && !o.list_gpus)
    {
        fprintf(stderr, "error: Vulkan indisponible (pilote ou chargeur libvulkan absent)\n");
        return EXIT_GPU;
    }

    int ret;
    if (o.list_gpus)
        ret = list_gpus(o);
    else
        ret = run(o, exe_dir);

    ncnn::destroy_gpu_instance();
    return ret;
}
