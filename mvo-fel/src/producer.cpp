// SPDX-License-Identifier: LGPL-2.1-or-later
#include "fel_abi.h"
#include "fel_direct_abi.h"
#include "reconstruction.hpp"
#include "output_format.h"
#include "frame_stats.h"
#include "hw_compare.h"
#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <iomanip>
#include <map>
#include <locale>
#include <sstream>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <pthread.h>
#include <unistd.h>
#endif
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/bsf.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
// Préfixe stable de RpuDataHeader de la révision libdovi épinglée.
struct DoviHeader { uint8_t profile; const char *el_type; };
void *dovi_parse_unspec62_nalu(const uint8_t *, size_t);
const char *dovi_rpu_get_error(const void *);
const DoviHeader *dovi_rpu_get_header(const void *);
void dovi_rpu_free_header(const DoviHeader *);
void dovi_rpu_free(void *);
#ifdef MVO_FEL_VULKAN_PROTOTYPE
void *fel_gpu_create(int, int, const char *);
void fel_gpu_destroy(void *);
size_t fel_gpu_devices(char *, size_t, int);
int fel_gpu_device_name(void *, char *, size_t);
int fel_gpu_render(void *, const AVDOVIMetadata *, const AVFrame *, const AVFrame *, uint16_t *);
int fel_gpu_render_planar(void *, const AVDOVIMetadata *, const AVFrame *, const AVFrame *, AVFrame *);
int fel_gpu_render_target_only(void *, const AVDOVIMetadata *, const AVFrame *, const AVFrame *);
void *fel_gpu_import(const void *, int, int);
int fel_gpu_render_vulkan(void *, const AVDOVIMetadata *, const AVFrame *, const AVFrame *, AVFrame *);
int fel_gpu_render_yuv(void *, const AVDOVIMetadata *, const AVFrame *, const AVFrame *, const fel_output *, AVFrame *);
void fel_gpu_configure(void *, const fel_output *);
void fel_gpu_timings(void *, double *);
int fel_gpu_set_precision(void *, int);
int fel_gpu_fixed_variant(const void *);
int fel_gpu_inherit(void *, const void *);
void fel_gpu_certified(void *, long long *, long long *);
int fel_gpu_take_overflow(void *);
int fel_gpu_frame_statistics(void *, int, int, int, int, fel_frame_stats *);
void fel_gpu_set_cpu_threads(void *, int);
int fel_gpu_failed(const void *);
#include "gpu_video.h"
#endif
}

namespace {
using Clock = std::chrono::steady_clock;
struct Timer {
    double &elapsed;
    Clock::time_point start=Clock::now();
    explicit Timer(double &counter) : elapsed(counter) {}
    ~Timer() { elapsed+=std::chrono::duration<double>(Clock::now()-start).count(); }
};
struct Failure : std::runtime_error {
    int status;
    explicit Failure(const std::string &message, int code=MVO_FEL_ERROR)
        : std::runtime_error(message), status(code) {}
};
// Contenu de la source en cause (RPU, horodatages, lus hors du décodeur) : identique en décodage CPU.
struct SourceFailure : Failure { using Failure::Failure; };
void check(int code, const char *operation, int status=MVO_FEL_ERROR) {
    if (code >= 0) return;
    char error[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(code, error, sizeof(error));
    throw Failure(std::string(operation) + " : " + error, status);
}
struct FrameFree { void operator()(AVFrame *p) const { av_frame_free(&p); } };
struct PacketFree { void operator()(AVPacket *p) const { av_packet_free(&p); } };
using Frame = std::unique_ptr<AVFrame, FrameFree>;
using Packet = std::unique_ptr<AVPacket, PacketFree>;
Frame frame() { Frame f(av_frame_alloc()); if (!f) throw std::bad_alloc(); return f; }
Packet packet() { Packet p(av_packet_alloc()); if (!p) throw std::bad_alloc(); return p; }
// Statut interne d'un échec dû au décodage GPU ou à la perte du périphérique : rendu tel quel à l'appelant
// qui l'a demandé (mvo_fel_set_decode_failure_status), MVO_FEL_ERROR sinon.
constexpr int DECODE_FAILED = MVO_FEL_DECODE_FAILED;
// Décodeur matériel : capacités du pilote comparées aux paramètres codés de la couche (SPS), avant toute
// création de session vidéo. opaque : std::string recevant le motif d'un refus.
AVPixelFormat vulkan_format(AVCodecContext *decoder, const AVPixelFormat *formats) {
    auto &refusal = *static_cast<std::string *>(decoder->opaque);
    refusal.clear();
    for (; *formats != AV_PIX_FMT_NONE; ++formats)
        if (*formats == AV_PIX_FMT_VULKAN) break;
    if (*formats == AV_PIX_FMT_NONE) {
        refusal = "flux non décodable en Vulkan Video";
        return AV_PIX_FMT_NONE;
    }
#ifdef MVO_FEL_VULKAN_PROTOTYPE
    const fel_video_layer layer{decoder->profile, decoder->level, decoder->coded_width, decoder->coded_height,
                                decoder->sw_pix_fmt};
    char reason[256];
    if (!fel_video_supported(decoder->hw_device_ctx->data, &layer, reason, sizeof(reason))) {
        refusal = reason;
        return AV_PIX_FMT_NONE;
    }
#endif
    return AV_PIX_FMT_VULKAN;
}
struct Layer {
    AVBSFContext *split = nullptr;
    AVCodecContext *decoder = nullptr;
    std::deque<Frame> ready;
    std::string refusal;  // motif du pilote ou du flux si le décodage matériel est refusé
    Layer() = default;
    Layer(const Layer &) = delete;
    Layer &operator=(const Layer &) = delete;
    ~Layer() { reset(); }
    // Libère décodeur et images (références au périphérique Vulkan comprises).
    void reset() { ready.clear(); av_bsf_free(&split); avcodec_free_context(&decoder); }
    // hardware : périphérique Vulkan FFmpeg ; images décodées sur ce GPU (Vulkan Video).
    void init(AVStream *stream, const char *mode, int threads, AVBufferRef *hardware = nullptr) {
        const auto *bsf = av_bsf_get_by_name("dovi_split");
        if (!bsf) throw Failure("FFmpeg privé sans dovi_split");
        check(av_bsf_alloc(bsf, &split), "Allocation séparateur");
        check(avcodec_parameters_copy(split->par_in, stream->codecpar), "Paramètres source");
        split->time_base_in = stream->time_base;
        check(av_opt_set(split->priv_data, "mode", mode, 0), "Mode séparateur");
        check(av_bsf_init(split), "Initialisation séparateur");
        const auto *codec = avcodec_find_decoder(AV_CODEC_ID_HEVC);
        decoder = avcodec_alloc_context3(codec);
        if (!decoder) throw std::bad_alloc();
        check(avcodec_parameters_to_context(decoder, split->par_out), "Paramètres décodeur");
        decoder->pkt_timebase = stream->time_base;
        decoder->thread_count = threads;
        decoder->err_recognition = AV_EF_EXPLODE;
        if (hardware) {
            decoder->hw_device_ctx = av_buffer_ref(hardware);
            if (!decoder->hw_device_ctx) throw std::bad_alloc();
            // Surfaces allouées à la demande par FFmpeg (réserve Vulkan non bornée) : voir video_memory.
            decoder->get_format = vulkan_format;
            decoder->opaque = &refusal;
            decoder->thread_count = 1;
        }
        check(avcodec_open2(decoder, codec, nullptr), "Ouverture décodeur HEVC");
    }
    void check_decoder(int code, const char *operation) const {
        if (code < 0 && !refusal.empty()) throw Failure(refusal);
        check(code, operation);
    }
    void receive() {
        for (;;) {
            auto f = frame();
            const int ret = avcodec_receive_frame(decoder, f.get());
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) return;
            check_decoder(ret, "Décodage HEVC");
            if (f->decode_error_flags || (f->flags & AV_FRAME_FLAG_CORRUPT))
                throw Failure("Image HEVC corrompue");
            ready.push_back(std::move(f));
            if (ready.size() > 32) throw Failure("Désalignement BL/EL : file de décodage saturée");
        }
    }
    void send(AVPacket *input) {
        auto copy = packet();
        if (input) check(av_packet_ref(copy.get(), input), "Référence paquet");
        check(av_bsf_send_packet(split, input ? copy.get() : nullptr), "Séparation BL/EL");
        for (;;) {
            const int ret = av_bsf_receive_packet(split, copy.get());
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
            check(ret, "Lecture couche");
            int sent = avcodec_send_packet(decoder, copy.get());
            if (sent == AVERROR(EAGAIN)) { receive(); sent = avcodec_send_packet(decoder, copy.get()); }
            check_decoder(sent, "Envoi couche au décodeur");
            receive();
            av_packet_unref(copy.get());
        }
        if (!input) { check_decoder(avcodec_send_packet(decoder, nullptr), "Vidange HEVC"); receive(); }
    }
};
// Type NAL de la première tranche de chaque couche d'une unité d'accès (-1 : couche absente) ; l'EL est
// encapsulée dans des NAL 63 (en-tête de la NAL EL deux octets plus loin), le RPU dans une NAL 62.
// parsed faux : découpage illisible, aucun filtrage par couche. picture faux : paquet lisible sans image
// décodable (NAL invalides ou en-têtes seuls) : ne démarre aucune couche et ne compte pas comme unité d'accès.
struct AccessUnitLayers { bool parsed = false, picture = false; int bl = -1, el = -1; };
AccessUnitLayers access_unit_layers(const AVPacket &packet, int nal_length_size) {
    AccessUnitLayers au;
    const uint8_t *data = packet.data;
    const size_t size = packet.data ? size_t(packet.size) : 0;
    // En-tête NAL invalide (forbidden_zero_bit à 1 ou nuh_temporal_id_plus1 nul) : ignoré par le décodeur
    // (FFmpeg, comme H.265 § 7.4.2.2), donc jamais pris pour l'image de la couche (rip DVDFab : NAL de
    // type 31 à bit interdit devant l'IDR, premier GOP perdu). Types VCL réservés : pas décodés non plus.
    const auto valid_header = [](const uint8_t *header) { return !(header[0] & 0x80) && (header[1] & 0x07); };
    const auto decoded_vcl = [](int type) { return type <= 9 || (type >= 16 && type <= 21); };
    const auto visit = [&](const uint8_t *nal, size_t length) {
        if (length < 2 || !valid_header(nal)) return;
        const int type = (nal[0] >> 1) & 0x3F;
        if (type == 63) {
            if (length < 4 || au.el >= 0 || !valid_header(nal + 2)) return;
            const int inner = (nal[2] >> 1) & 0x3F;
            if (decoded_vcl(inner)) au.el = inner;
        } else if (decoded_vcl(type) && au.bl < 0) {
            au.bl = type;
        }
    };
    if (nal_length_size > 0) {  // hvcC (Matroska, MP4) : NAL préfixées par leur longueur
        for (size_t pos = 0; pos < size;) {
            if (size - pos < size_t(nal_length_size)) return {};
            size_t length = 0;
            for (int i = 0; i < nal_length_size; ++i) length = (length << 8) | data[pos + i];
            pos += size_t(nal_length_size);
            if (length > size - pos) return {};
            visit(data + pos, length);
            pos += length;
        }
    } else {  // Annex B : codes de début 00 00 01 (zéros de tête retirés de la NAL précédente)
        size_t start = SIZE_MAX;
        for (size_t pos = 0; pos + 3 <= size;) {
            if (data[pos] == 0 && data[pos + 1] == 0 && data[pos + 2] == 1) {
                if (start != SIZE_MAX) {
                    size_t end = pos;
                    while (end > start && data[end - 1] == 0) --end;
                    visit(data + start, end - start);
                }
                pos += 3;
                start = pos;
            } else {
                ++pos;
            }
        }
        if (start == SIZE_MAX) return {};
        visit(data + start, size - start);
    }
    au.parsed = true;
    au.picture = au.bl >= 0 || au.el >= 0;
    return au;
}
// Début du décodage d'une couche : jamais avant sa propre image IRAP (une EL dont les images clés ne
// suivent pas celles de la BL ne reçoit aucune image privée de ses références). Les images de tête
// RASL de cette IRAP, ignorées par le décodeur, sont comptées : elles décalent le rang des images
// produites. Index : unités d'accès lues depuis le dernier positionnement.
struct LayerStart {
    bool started = false, settled = false;  // IRAP reçue ; images de tête toutes lues
    int64_t index = 0, rasl = 0, pts = AV_NOPTS_VALUE;
    // false : image de la couche à ne pas transmettre au décodeur.
    bool admit(int type, int64_t at, int64_t packet_pts) {
        if (!started) {
            if (type < 16 || type > 23) return false;
            started = true; index = at; pts = packet_pts;
            return true;
        }
        if (!settled) {
            if (type == 8 || type == 9) ++rasl;            // RASL
            else if (type != 6 && type != 7) settled = true;  // première image hors RADL / RASL
        }
        return type >= 0;
    }
    // Découpage illisible : couche transmise telle quelle depuis cette unité d'accès.
    void accept_all(int64_t at, int64_t packet_pts) {
        if (!started) { started = settled = true; index = at; pts = packet_pts; }
    }
};
// Interruption d'un étage par l'aval (file abandonnée) : pas une erreur en soi.
struct Stopped {};
// File bornée, un producteur et un consommateur ; l'annulation interrompt les attentes.
template <typename T> class Channel {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<T> items;
    size_t capacity;
    bool closed = false, aborted = false;
    static void wait(std::unique_lock<std::mutex> &lock, std::condition_variable &cv, double &waited) {
        const auto start = Clock::now();
        cv.wait_for(lock, std::chrono::milliseconds(50));
        waited += std::chrono::duration<double>(Clock::now()-start).count();
    }
public:
    explicit Channel(size_t size) : capacity(size) {}
    bool push(T value, const std::atomic<bool> &cancelled, double &waited) {
        std::unique_lock lock(mutex);
        while (!aborted && items.size() >= capacity && !cancelled.load()) wait(lock, changed, waited);
        if (aborted || cancelled.load()) return false;
        items.push_back(std::move(value));
        changed.notify_all();
        return true;
    }
    // Fin normale : les éléments restants sont rendus avant false.
    bool pop(T &value, const std::atomic<bool> &cancelled, double &waited) {
        std::unique_lock lock(mutex);
        while (!aborted && items.empty() && !closed && !cancelled.load()) wait(lock, changed, waited);
        if (aborted || cancelled.load() || items.empty()) return false;
        value = std::move(items.front());
        items.pop_front();
        changed.notify_all();
        return true;
    }
    void close() { std::lock_guard lock(mutex); closed = true; changed.notify_all(); }
    void abort() { std::lock_guard lock(mutex); aborted = true; items.clear(); changed.notify_all(); }
};
// Threads persistants de la reconstruction CPU, par blocs de lignes.
class RowPool {
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable work, done;
    std::function<void(int)> task;
    int next = 0, rows = 0, active = 0;
    uint64_t generation = 0;
    bool stop = false;
    std::exception_ptr failure;
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock lock(mutex);
                work.wait(lock, [&] { return stop || generation != seen; });
                if (stop) return;
                seen = generation;
            }
            for (;;) {
                int row;
                {
                    std::lock_guard lock(mutex);
                    if (failure || next >= rows) break;
                    row = next++;
                }
                try { task(row); }
                catch (...) { std::lock_guard lock(mutex); if (!failure) failure = std::current_exception(); }
            }
            std::lock_guard lock(mutex);
            if (--active == 0) done.notify_all();
        }
    }
public:
    explicit RowPool(int count) {
        for (int i = 0; i < std::max(1, count); ++i) workers.emplace_back([this] { loop(); });
    }
    ~RowPool() {
        { std::lock_guard lock(mutex); stop = true; }
        work.notify_all();
        for (auto &worker : workers) worker.join();
    }
    void run(int count, std::function<void(int)> function) {
        std::unique_lock lock(mutex);
        task = std::move(function); rows = count; next = 0; failure = nullptr;
        active = static_cast<int>(workers.size()); ++generation;
        work.notify_all();
        done.wait(lock, [&] { return active == 0; });
        if (failure) std::rethrow_exception(failure);
    }
};
// Image appariée et validée, prête pour la reconstruction ; possède BL et EL.
struct Job {
    Frame base, enhancement;
    const AVDOVIMetadata *metadata;
    muxiveo::fel::Mapping mapping;
    int64_t pts, duration;
    AVRational timebase;
    bool scene_start = false;  // drapeau de changement de plan du RPU propre de l'image
    std::array<int, 4> active{};  // zone active L5 du RPU (marges gauche, haut, droite, bas)
    int64_t rank = 0;             // rang de l'image parmi celles livrées
};
struct Rendered {
    Packet packet;
    int width, height;
    AVRational timebase;
    std::unique_ptr<fel_frame_stats> stats;  // statistiques de l'image (mvo_fel_set_frame_statistics)
    bool scene_start = false;
    std::array<int, 4> window{};  // fenêtre mesurée (x, y, largeur, hauteur), coordonnées de la source
    double time_s = 0;  // horodatage de présentation de l'image (secondes)
};
}

struct mvo_fel_context {
    std::string source, error;
    int stream_index, threads;
    AVRational fps;
    std::atomic<bool> own_cancelled{false};
    std::atomic<bool> &cancelled;  // celui du contexte hôte pour une session de référence
    mvo_fel_write write = nullptr;
    intptr_t fd = -1;
    mvo_fel_progress progress = nullptr;
    void *opaque = nullptr;
    AVFormatContext *input = nullptr, *output = nullptr;
    AVIOContext *io = nullptr;
    AVStream *stream = nullptr, *out_stream = nullptr;
    Layer bl, el;
    Frame scratch;   // RGB intermédiaire du rendu CPU (un seul fil de rendu)
    AVBufferPool *pool = nullptr;
    // Format produit : RGB PQ 16 bits par défaut, Y'CbCr 4:2:0 final ou 16 bits sur demande.
    fel_output output_format{FEL_OUT_GBRP16, FEL_DITHER_BLUE, AVCHROMA_LOC_LEFT, 0, 0, 0, 0};
    // Marges retirées des images Y'CbCr (gauche, haut, droite, bas), paires.
    std::array<int, 4> crop{};
    int width = 0, height = 0, packet_size = 0;
    std::unique_ptr<RowPool> rows;
    std::unique_ptr<muxiveo::fel::FastReconstruction> fast;
    int render_threads = 1;
    // Images refaites sur le CPU certifié après saturation de la liste des indécises du GPU
    // (mêmes octets) ; le verrou sérialise ce chemin entre les fils de rendu GPU.
    std::mutex cpu_mutex;
    std::atomic<long long> cpu_rescue_frames{0};
    // Statistiques de l'image finale (JSON Lines, mvo_fel_set_frame_statistics) : fichier, image
    // suivante, histogramme de maxRGB du plan en cours (écrit à la fin du plan).
    std::string stats_path;
    AVIOContext *stats_io = nullptr;
    int64_t stats_frame = 0, scene_first = -1, scene_frames = 0;
    std::array<uint64_t, FEL_STATS_BINS> scene_hist{};
#ifdef MVO_FEL_VULKAN_PROTOTYPE
    void *gpu_prototype = nullptr;
    bool gpu_attempted = false;
    // Contextes de rendu supplémentaires (lot P) : plusieurs images en vol, une par fil de rendu.
    std::vector<void *> gpu_extra;
    int render_workers = 2;      // images en vol (mvo_fel_set_render_workers, 1 à 4)
#endif
    // Fil de rendu : contexte GPU (ou nul : CPU), cadre des plans du paquet, mesures propres.
    struct Worker {
        void *gpu = nullptr;
        Frame frame;
        double pixels = 0, starved = 0, blocked = 0;
    };
    std::mutex render_mutex;
    // Périphérique Vulkan FFmpeg partagé par les décodeurs et le rendu (Vulkan Video).
    AVBufferRef *hw_device = nullptr;
    bool hw_decode = false;
    std::string decode_note;
    // Rendu Vulkan sans périphérique FFmpeg (création ou import refusés) : motif du décodage CPU.
    std::string decode_unavailable;
    // Politique de décodage. Décodage CPU impératif : garantie G0, décodeur « cpu » ou MVO_FEL_DECODE=cpu.
    // G1 (défaut) : décodeur GPU sondé à l'ouverture ; G1+ : en plus, chaque demande de capture comparée à
    // une session de référence décodée sur CPU.
    enum Guarantee { G0, G1, G1_PLUS };
    Guarantee guarantee = G1;
    std::string decoder_choice = "auto";
    bool cpu_decode = false;             // décodage CPU impératif, résolu à l'ouverture
    bool decode_failure_status = false;  // MVO_FEL_DECODE_FAILED compris de l'appelant
    int last_status = MVO_FEL_OK;
    bool opened = false;
    std::atomic<bool> device_lost{false};  // écrit par chaque fil de rendu
    // Pannes simulées des tests (MVO_FEL_TEST_FAULT=nature[:rang]), sans effet en décodage CPU impératif :
    // decode, flush, device (rendu), diverge (capture G1+), memory. Le décodage CPU d'une machine sans
    // Vulkan Video est alors traité comme un décodage GPU.
    std::string fault;
    int64_t fault_rank = 0;
    bool simulated(const char *kind, int64_t rank) const { return !cpu_decode && fault == kind && rank >= fault_rank; }
    bool accelerated() const { return hw_decode || (!cpu_decode && !fault.empty()); }
    // Session de référence d'une capture G1+ ; seule utilisée après un écart.
    bool decode_only = false, reference_only = false;
    std::unique_ptr<mvo_fel_context> reference;
    // Identité du fichier source à l'ouverture (taille, date de modification ; vide : illisible).
    std::string source_identity;
    static std::string file_identity(const std::string &path) {
        try {
            const auto file = std::filesystem::u8path(path);
            // Compteur de la date : entier 128 bits sous libc++ (macOS), ramené en 64 bits.
            return std::to_string(static_cast<unsigned long long>(std::filesystem::file_size(file))) + ":"
                 + std::to_string(static_cast<long long>(std::filesystem::last_write_time(file).time_since_epoch().count()));
        } catch (const std::exception &) {
            return {};
        }
    }
    // emitted : images appariées (décodage) ; frames : images écrites ou rendues à l'appelant.
    int64_t frames = 0, emitted = 0, last_pts = AV_NOPTS_VALUE;
    bool output_closed = false, raw = false, started = false;
    // Couche produite (mvo_fel_set_layer) : LAYER_RECONSTRUCTED, image reconstruite par le RPU et l'EL
    // (défaut) ; LAYER_BASE, couche de base lue comme un signal HDR10 (RPU identité synthétisé) ;
    // LAYER_MAPPED, couche de base passée par les courbes du RPU sans résiduel (lecture Dolby Vision
    // sans EL : P8.1, MEL). measure_only (mvo_fel_set_measure) : statistiques seules, aucune image.
    enum { LAYER_RECONSTRUCTED, LAYER_BASE, LAYER_MAPPED };
    int layer = LAYER_RECONSTRUCTED;
    bool measure_only = false;
    // Mesure par images clés (mvo_fel_set_measure_sampling) : seules les images IRAP sont décodées.
    bool keyframes_only = false;
    AVBufferRef *identity = nullptr;  // RPU identité partagé par les images (couche de base)
    std::array<double,7> timing{}; // ouverture, lecture, BL, EL, pixels, NUT, pipe.
    // Attentes des files : décodage bloqué, rendu affamé, rendu bloqué, écriture affamée.
    std::array<double,4> waits{};
    // Rendu certifié CPU : composantes reprises en double-double et indécises (aucune attendue).
    std::atomic<long long> certified_rescued{0}, certified_undecided{0};
    Clock::time_point began{}, ended{};
    std::string statistics;
    mvo_fel_layers layers = nullptr;
    bool pulling = false;
    // Seek : cible en base de temps de la piste, ou nombre d'images ignorées (HEVC brut).
    int64_t start_us = 0, target = AV_NOPTS_VALUE, skip = 0, skipped = 0;
    // Taille des préfixes de longueur des NAL (hvcC), 0 : Annex B.
    int nal_length_size = 0;
    // Début de chaque couche depuis le dernier positionnement, unités d'accès lues depuis celui-ci.
    LayerStart bl_start, el_start;
    int64_t au_index = 0;
    // Repositionnement plus tôt (EL commencée après la cible) : image clé BL de la lecture précédente,
    // aucune image clé antérieure (exhausted), demande en attente (traitée par decode_all).
    int64_t reseek_floor = AV_NOPTS_VALUE;
    bool seek_exhausted = false, reseek_requested = false;
    // Horodatages relatifs à la première image produite (comme FFmpeg en entrée d'un NUT).
    bool rebase_first = false;
    int64_t first_pts = AV_NOPTS_VALUE;
    // Mode pull : décodage anticipé sur un thread, une image rendue par appel.
    std::unique_ptr<Channel<std::unique_ptr<Job>>> prefetched;
    std::thread prefetcher;
    std::mutex failure_mutex;
    std::exception_ptr prefetch_failure;

    mvo_fel_context(const char *path, int index, int count, AVRational rate, std::atomic<bool> *host = nullptr)
        : source(path), stream_index(index), threads(std::clamp(count, 1, 16)), fps(rate),
          cancelled(host ? *host : own_cancelled) {}
    ~mvo_fel_context() {
        stop_prefetch();
        rows.reset();
#ifdef MVO_FEL_VULKAN_PROTOTYPE
        for (void *gpu : gpu_extra) fel_gpu_destroy(gpu);
        fel_gpu_destroy(gpu_prototype);
#endif
        bl.reset(); el.reset();
        av_buffer_unref(&hw_device);
        avformat_close_input(&input);
        if (output) { output->pb = nullptr; avformat_free_context(output); }
        if (io) { av_freep(&io->buffer); avio_context_free(&io); }
        avio_closep(&stats_io);
        av_buffer_pool_uninit(&pool);
        av_buffer_unref(&identity);
    }
    void check_cancelled() {
        if (cancelled.load()) throw Failure("Reconstruction annulée", MVO_FEL_CANCELLED);
    }
    static int interrupt(void *p) { return static_cast<mvo_fel_context *>(p)->cancelled.load(); }
    // Écriture complète sur le pipe ; false si l'aval est fermé ou en erreur.
    bool write_fd(const uint8_t *data, size_t size) {
        while (size) {
#ifdef _WIN32
            DWORD written = 0;
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(size, 1u << 30));
            if (!WriteFile(reinterpret_cast<HANDLE>(fd), data, chunk, &written, nullptr) || !written) return false;
#else
            const ssize_t written = ::write(static_cast<int>(fd), data, size);
            if (written < 0 && errno == EINTR) continue;
            if (written <= 0) return false;
#endif
            data += written; size -= static_cast<size_t>(written);
        }
        return true;
    }
    static int write_packet(void *p, const uint8_t *data, int size) {
        auto &self = *static_cast<mvo_fel_context *>(p);
        if (self.cancelled.load()) return AVERROR_EXIT;
        Timer timer(self.timing[6]);
        if (self.fd >= 0 ? !self.write_fd(data, static_cast<size_t>(size)) : self.write(self.opaque, data, size) != 0) {
            self.output_closed = true;
            return AVERROR(EPIPE);
        }
        return size;
    }
    void open() {
        input = avformat_alloc_context();
        if (!input) throw std::bad_alloc();
        input->interrupt_callback = {interrupt, this};
        // Identité relevée avant et après l'ouverture : un remplacement pendant l'ouverture la rend inconnue.
        const std::string before = file_identity(source);
        check(avformat_open_input(&input, source.c_str(), nullptr, nullptr), "Ouverture source", MVO_FEL_INPUT_ERROR);
        source_identity = file_identity(source) == before ? before : std::string();
        if (stream_index < 0 || static_cast<unsigned>(stream_index) >= input->nb_streams)
            throw Failure("Piste source absente");
        // Seule la piste reconstruite est analysée puis lue : ni audio ni sous-titres décodés.
        for (unsigned i = 0; i < input->nb_streams; ++i)
            if (static_cast<int>(i) != stream_index) input->streams[i]->discard = AVDISCARD_ALL;
        check(avformat_find_stream_info(input, nullptr), "Inspection source", MVO_FEL_INPUT_ERROR);
        stream = input->streams[stream_index];
        if (stream->codecpar->codec_id != AV_CODEC_ID_HEVC) throw Failure("La source FEL doit être HEVC");
        const auto *extra = stream->codecpar->extradata;
        nal_length_size = stream->codecpar->extradata_size >= 23 && extra[0] == 1 ? (extra[21] & 3) + 1 : 0;
        raw = std::string(input->iformat->name) == "hevc";
        if (keyframes_only && raw) throw Failure("Échantillonnage par images clés : conteneur requis (horodatages)");
        if (fps.num <= 0 || fps.den <= 0) fps = av_guess_frame_rate(input, stream, nullptr);
        if (raw && (fps.num <= 0 || fps.den <= 0)) throw Failure("Cadence du flux brut inconnue");
        if (start_us > 0) seek();
        const char *forced = getenv("MVO_FEL_DECODE");
        cpu_decode = guarantee == G0 || decoder_choice == "cpu" || (forced && std::string(forced) == "cpu");
        if (const char *text = getenv("MVO_FEL_TEST_FAULT")) {
            fault = text;
            if (const auto colon = fault.find(':'); colon != std::string::npos) {
                fault_rank = std::atoll(fault.c_str() + colon + 1);
                fault.resize(colon);
            }
        }
#ifdef MVO_FEL_VULKAN_PROTOTYPE
        if (sequential()) render_workers = 1;
        if (!pulling && !decode_only && device != "cpu") prepare_gpu();
#endif
        if (hw_device) {
            // Sonde à chaque contexte (mesure, production, session de capture), jamais réutilisée : un
            // résultat mis en cache ne prouverait rien pour un autre fichier, ni après un changement.
            if (cpu_decode) decode_note = "décodage CPU (demandé)";
            else hw_decode = video_memory() && verify_hw_decode();
        }
#ifdef MVO_FEL_VULKAN_PROTOTYPE
        else if (gpu_prototype && cpu_decode) {
            decode_note = "décodage CPU (demandé)";
        } else if (gpu_prototype && !decode_unavailable.empty()) {
            decode_note = "décodage CPU (Vulkan Video indisponible : " + decode_unavailable + ")";
        }
#endif
        if (!decode_note.empty()) backend += (backend.empty() ? "" : ", ") + decode_note;
        opened = true;
        // Décodeurs et reconstruction partagent le budget, jamais chacun le total.
        const bool base_only = layer != LAYER_RECONSTRUCTED;
        bool cpu_render = !pulling && !decode_only;
#ifdef MVO_FEL_VULKAN_PROTOTYPE
        cpu_render = cpu_render && gpu_prototype == nullptr;
#endif
        int bl_threads = 1, el_threads = base_only ? 0 : 1;
        if (cpu_render) {
            // ~2–6 i/s UHD : décodage au plus juste, le reste des threads à la reconstruction.
            bl_threads = std::max(1, threads / (base_only ? 2 : 4));
            render_threads = std::max(1, threads - bl_threads - el_threads);
        } else if (hw_decode) {
            // Décodage GPU : tout le budget aux reprises du CPU certifié.
            render_threads = threads;
        } else {
            // Rendu GPU : le CPU ne fait que décoder, sauf un quart pour les reprises du mode exact.
            render_threads = !pulling && !decode_only && precision == FEL_PRECISION_EXACT ? std::max(1, threads/4) : 1;
            const int decoding = std::max(1, threads - render_threads);
            if (!base_only) el_threads = std::max(1, decoding/3);
            bl_threads = std::max(1, decoding - el_threads);
        }
#ifdef MVO_FEL_VULKAN_PROTOTYPE
        // Indécises reprises par le CPU certifié : fils de rendu CPU (inactifs en mode GPU) répartis
        // entre les contextes, jamais au-delà du budget donné par l'appelant.
        if (gpu_prototype) {
            const int share = std::max(1, render_threads / int(1 + gpu_extra.size()));
            fel_gpu_set_cpu_threads(gpu_prototype, share);
            for (void *extra : gpu_extra) fel_gpu_set_cpu_threads(extra, share);
        }
#endif
        bl.init(stream, "bl_rpu", bl_threads, hw_decode ? hw_device : nullptr);
        // Mesure rapide : images non clés ignorées par le décodeur (aucun décodage inter-images).
        if (keyframes_only) bl.decoder->skip_frame = AVDISCARD_NONKEY;
        if (layer == LAYER_BASE) identity = identity_metadata();
        if (!base_only) el.init(stream, "el", el_threads, hw_decode ? hw_device : nullptr);
    }
    // Budget d'un ou deux fils : décodage, rendu et écriture l'un après l'autre dans le fil appelant.
    bool sequential() const { return threads <= 2; }
    // Mémoire vidéo libre face au besoin du décodage GPU : par couche, références et réordonnancement
    // (16 au plus) et images en vol (files, rendu), soit 24 surfaces P010 ; la sonde (deux décodeurs par
    // couche, sans file) reste en dessous. Pas assez : une seule image en vol, puis décodage CPU.
    bool video_memory() {
#ifdef MVO_FEL_VULKAN_PROTOTYPE
        constexpr int64_t surfaces = 24, margin = int64_t(256) << 20;
        const int64_t base = int64_t(stream->codecpar->width) * stream->codecpar->height * 3;
        const int64_t need = surfaces * (base + (layer == LAYER_RECONSTRUCTED ? base/4 : 0)) + margin;
        const auto available = [&] { return simulated("memory", 0) ? 0 : fel_video_free_memory(hw_device->data); };
        int64_t free = available();
        if (free >= 0 && free < need && !gpu_extra.empty()) {
            for (void *extra : gpu_extra) fel_gpu_destroy(extra);
            gpu_extra.clear();
            free = available();
        }
        if (free >= 0 && free < need) {
            decode_note = "décodage CPU (mémoire vidéo libre insuffisante : " + std::to_string(free >> 20) + " Mio sur "
                        + std::to_string(need >> 20) + ")";
            return false;
        }
#endif
        return true;
    }
    // Décodeur et garantie effectifs, une fois la source ouverte.
    const char *decode_level() const {
        return !accelerated() || reference_only ? "g0" : reference ? "g1+" : "g1";
    }
    // Statut rendu à l'appelant : l'échec de décodage GPU n'est nommé que s'il l'a demandé.
    int public_status(int status) {
        last_status = status == DECODE_FAILED && !decode_failure_status ? int(MVO_FEL_ERROR) : status;
        return last_status;
    }
    // Après un échec, fils arrêtés : périphérique partagé perdu (l'appelant en choisit un autre).
    void note_device_state(int status) {
#ifdef MVO_FEL_VULKAN_PROTOTYPE
        if (status == DECODE_FAILED && !device_lost)
            device_lost = simulated("device", INT64_MAX) || (hw_device && !pulling && fel_video_device_lost(hw_device->data));
#endif
        (void)status;
    }
#ifdef MVO_FEL_VULKAN_PROTOTYPE
    // Choix automatique selon la précision. Rapide : premier GPU dédié, sinon le premier.
    // Standard : GPU dédié calculant en double, sinon intégré en double. Exact : GPU dédié
    // en double uniquement (sur iGPU, le double natif partout est plus lent que le CPU).
    // Chaîne vide : rendu CPU.
    std::string automatic_uuid() const {
        std::vector<char> json(mvo_fel_devices_features(nullptr, 0) + 1);
        if (json.size() < 3 || !mvo_fel_devices_features(json.data(), json.size())) return "";
        const std::string text(json.data());
        std::string candidates[2];   // dédié, intégré
        for (size_t at = text.find("{\"uuid\":\""); at != std::string::npos; at = text.find("{\"uuid\":\"", at + 1)) {
            const std::string uuid = text.substr(at + 9, 32), entry = text.substr(at, text.find('}', at) - at);
            const bool discrete = entry.find("\"kind\":\"discrete\"") != std::string::npos;
            const bool float64 = entry.find("\"float64\":true") != std::string::npos;
            if (precision != FEL_PRECISION_FAST && !float64) continue;
            std::string &slot = candidates[discrete ? 0 : 1];
            if (slot.empty()) slot = uuid;
        }
        if (!candidates[0].empty()) return candidates[0];
        return precision == FEL_PRECISION_EXACT ? "" : candidates[1];
    }
    // Rendu sur le périphérique Vulkan de FFmpeg (décodage Vulkan Video possible) ;
    // à défaut, renderer libplacebo autonome et décodage CPU, comme en 0.1.0.
    void prepare_gpu() {
        gpu_attempted = true;
        const int w = stream->codecpar->width, h = stream->codecpar->height;
        const std::string uuid = device == "auto" ? automatic_uuid() : device;
        // Aucun GPU éligible pour cette précision : rendu CPU (toujours en double).
        if (device == "auto" && precision != FEL_PRECISION_FAST && uuid.empty()) return;
        if (uuid.size() == 32) {
            const std::string dashed = uuid.substr(0, 8) + "-" + uuid.substr(8, 4) + "-" + uuid.substr(12, 4) + "-" +
                                       uuid.substr(16, 4) + "-" + uuid.substr(20);
            if (av_hwdevice_ctx_create(&hw_device, AV_HWDEVICE_TYPE_VULKAN, dashed.c_str(), nullptr, 0) >= 0) {
                gpu_prototype = fel_gpu_import(hw_device->data, w, h);
                if (!gpu_prototype) {
                    av_buffer_unref(&hw_device);
                    decode_unavailable = "périphérique Vulkan de FFmpeg refusé par le rendu";
                }
            } else {
                decode_unavailable = "périphérique Vulkan de FFmpeg non créé";
            }
        }
        if (!gpu_prototype) gpu_prototype = fel_gpu_create(w, h, uuid.size() == 32 ? uuid.c_str() : device.c_str());
        if (!gpu_prototype && device != "auto") throw Failure("Initialisation du GPU FEL sélectionné impossible");
        if (gpu_prototype) {
            char name[256];
            fel_gpu_device_name(gpu_prototype, name, sizeof(name));
            if (!fel_gpu_set_precision(gpu_prototype, precision)) {
                // Précision demandée impossible (double natif absent, image non stockable ou
                // auto-test exact refusé) : rendu CPU certifié.
                fel_gpu_destroy(gpu_prototype);
                gpu_prototype = nullptr;
                av_buffer_unref(&hw_device);
                backend = std::string("cpu (") + name + " : précision " + precision_label(precision) + " indisponible)";
                return;
            }
            backend = std::string("vulkan: ") + name + ", " + precision_label(precision);
            // Mode exact : variante retenue par l'auto-test (lot A2').
            if (precision == FEL_PRECISION_EXACT)
                backend += fel_gpu_fixed_variant(gpu_prototype) ? ", virgule fixe" : ", double";
            // Lot P : contextes supplémentaires sur le même périphérique (render_workers, 2 par défaut),
            // précision et auto-test hérités ; un échec réduit simplement le parallélisme.
            for (int i = 1; i < render_workers; ++i) {
                void *extra = hw_device ? fel_gpu_import(hw_device->data, w, h)
                                        : fel_gpu_create(w, h, uuid.size() == 32 ? uuid.c_str() : device.c_str());
                if (!extra || !fel_gpu_inherit(extra, gpu_prototype)) { fel_gpu_destroy(extra); break; }
                gpu_extra.push_back(extra);
            }
            if (!gpu_extra.empty()) backend += ", " + std::to_string(gpu_extra.size() + 1) + " images en vol";
        }
    }
#endif
    // Contrôle du décodage Vulkan Video sur les images que le job livrera (même départ, même
    // échantillonnage) : deux décodages Vulkan indépendants comparés au logiciel, pixels, RPU propre,
    // métadonnées Dolby effectives (héritées comprises), horodatages, durée et position chroma. Les
    // images de tête (avant la cible, RASL d'un GOP ouvert, rang demandé d'un flux brut) sont comparées
    // sans compter. Reconstruction : si l'EL commence après la cible, la sonde recule à l'image clé BL
    // précédente comme la production (reseek), et ne compte l'EL qu'aux rangs livrés. Un extrait plus
    // court est comparé jusqu'au bout, longueurs égales exigées. Un décodeur instable (ex. Pascal sous
    // Windows) diverge d'un passage à l'autre : décodage CPU pour tout le job.
    bool verify_hw_decode() {
        constexpr int needed = 48;  // environ deux GOP UHD
        AVFormatContext *probe = avformat_alloc_context();
        if (!probe) throw std::bad_alloc();
        probe->interrupt_callback = {interrupt, this};
        struct Close { AVFormatContext *&p; ~Close() { avformat_close_input(&p); } } close{probe};
        const auto unreadable = [&](const char *what) {
            decode_note = std::string("décodage CPU (sonde Vulkan Video : ") + what + ")";
            return false;
        };
        // Fichier remplacé pendant l'ouverture du job, entre les deux ouvertures ou pendant celle de la
        // sonde (identité relevée avant et après) : la sonde ne vaudrait pas pour le fichier du job.
        // Limite acceptée (hors modèle de menace) : un remplacement par un fichier de même taille et de même
        // date, ou un échange A → B → A pendant les quelques millisecondes de l'ouverture de la sonde.
        const bool same_before = !source_identity.empty() && file_identity(source) == source_identity;
        if (avformat_open_input(&probe, source.c_str(), nullptr, nullptr) < 0)
            return unreadable("ouverture de la source impossible");
        if (!same_before || file_identity(source) != source_identity)
            return unreadable("source modifiée ou illisible pendant l'ouverture");
        for (unsigned i = 0; i < probe->nb_streams; ++i)
            if (static_cast<int>(i) != stream_index) probe->streams[i]->discard = AVDISCARD_ALL;
        if (avformat_find_stream_info(probe, nullptr) < 0) return unreadable("inspection de la source impossible");
        AVStream *track = probe->streams[stream_index];
        if (target != AV_NOPTS_VALUE) av_seek_frame(probe, stream_index, target, AVSEEK_FLAG_BACKWARD);
        // Par couche : logiciel, Vulkan, Vulkan (second décodage indépendant). Mesure de la BL :
        // couche de base seule (flux sans EL : P8, HDR10).
        const int layer_count = layer != LAYER_RECONSTRUCTED ? 1 : 2;
        // Mode « base » : flux sans Dolby Vision admis ; sinon les métadonnées Dolby sont exigées.
        const auto base_kind = layer == LAYER_BASE ? muxiveo::fel::DecodedLayer::Base
                                                   : muxiveo::fel::DecodedLayer::Mapped;
        std::array<Layer, 6> layers;
        std::array<LayerStart, 2> starts;  // chaque couche à partir de sa propre IRAP
        int64_t index = 0;                 // unités d'accès lues depuis le dernier positionnement
        int compared[2] = {0, 0};          // images comparées par couche
        int64_t admitted[2] = {0, 0};      // dont images que le job livrera
        int64_t bl_rank = 0;               // rang de présentation des images BL comparées
        // Images BL avant la première image livrée (production : leading) ; inconnu (-1) tant que la
        // première image livrable n'est pas comparée. Flux brut : rang demandé.
        int64_t leading_probe = raw ? skip : target == AV_NOPTS_VALUE ? 0 : -1;
        int64_t reseek_floor_probe = AV_NOPTS_VALUE;
        bool exhausted = raw || target == AV_NOPTS_VALUE;
        std::string difference, failure_reason;
        int difference_layer = 0, current_layer = 0;
        bool eof = false, transient = false, failure_started = false;
        // Rang de la première image EL moins celui de la première image BL (production : rank_offset).
        const auto offset = [&] {
            return ((starts[1].started ? starts[1].index : index) - starts[0].index) + starts[1].rasl - starts[0].rasl;
        };
        const auto admissible = [&](const AVFrame &f) {
            if (raw) return bl_rank >= skip;
            return target == AV_NOPTS_VALUE || (f.pts != AV_NOPTS_VALUE && f.pts >= target);
        };
        try {
            for (int layer = 0; layer < layer_count; ++layer) {
                current_layer = layer;
                const char *mode = layer ? "el" : "bl_rpu";
                layers[3*layer].init(track, mode, std::max(1, threads/3));
                layers[3*layer + 1].init(track, mode, 1, hw_device);
                layers[3*layer + 2].init(track, mode, 1, hw_device);
            }
            // Mesure rapide : mêmes images que le décodeur de production (images clés seules).
            if (keyframes_only)
                for (int i = 0; i < 3; ++i) layers[i].decoder->skip_frame = AVDISCARD_NONKEY;
            auto p = packet();
            auto drain = [&] {
                for (int layer = 0; layer < layer_count && difference.empty(); ++layer) {
                    auto &sw = layers[3*layer], &first = layers[3*layer + 1], &second = layers[3*layer + 2];
                    const auto kind = layer ? muxiveo::fel::DecodedLayer::Enhancement : base_kind;
                    while (difference.empty() && !sw.ready.empty() && !first.ready.empty() && !second.ready.empty()) {
                        const AVFrame &reference = *sw.ready.front();
                        bool fault = false;
                        difference = compare_hw(reference, *first.ready.front(), kind, fault);
                        if (difference.empty()) difference = compare_hw(reference, *second.ready.front(), kind, fault);
                        if (!difference.empty()) { difference_layer = layer; transient = fault; break; }
                        if (layer == 0) {
                            if (admissible(reference)) {
                                if (leading_probe < 0) leading_probe = bl_rank;
                                ++admitted[0];
                            }
                            ++bl_rank;
                        } else if (leading_probe >= 0 && starts[1].settled &&
                                   compared[1] + offset() >= leading_probe) {
                            ++admitted[1];  // EL d'un rang livré
                        }
                        sw.ready.pop_front(); first.ready.pop_front(); second.ready.pop_front();
                        ++compared[layer];
                    }
                }
            };
            // EL commencée après la première image livrée : lecture reprise à l'image clé BL précédente
            // (production : pair → reseek), files et décodeurs vidés, rangs repris à zéro.
            const auto reseek_probe = [&] {
                const int64_t from = starts[0].pts;
                for (auto &item : layers) {
                    item.ready.clear();
                    if (item.decoder) { avcodec_flush_buffers(item.decoder); av_bsf_flush(item.split); }
                }
                starts = {};
                index = bl_rank = 0;
                compared[0] = compared[1] = 0;
                admitted[0] = admitted[1] = 0;
                leading_probe = -1;
                reseek_floor_probe = from;
                if (av_seek_frame(probe, stream_index, from - 1, AVSEEK_FLAG_BACKWARD) < 0) {
                    exhausted = true;
                    av_seek_frame(probe, stream_index, from, AVSEEK_FLAG_BACKWARD);
                }
            };
            while (difference.empty() && (admitted[0] < needed || (layer_count > 1 && admitted[1] < needed)) && !eof) {
                check_cancelled();
                const int ret = av_read_frame(probe, p.get());
                if (ret == AVERROR_EOF) {
                    for (int i = 0; i < 3*layer_count; ++i) { current_layer = i / 3; layers[i].send(nullptr); }
                    eof = true;
                    // Fin du flux : images de tête des couches commencées toutes lues (decode_all).
                    for (auto &start : starts) start.settled = start.settled || start.started;
                } else if (ret < 0) {
                    return unreadable("lecture de la source impossible");
                } else if (p->stream_index == stream_index) {
                    const auto au = access_unit_layers(*p, nal_length_size);
                    const bool bl_was_started = starts[0].started;
                    for (int layer = 0; layer < layer_count; ++layer) {
                        if (!au.parsed) starts[layer].accept_all(index, p->pts);
                        else if (!au.picture ? !starts[layer].started
                                 : !starts[layer].admit(layer ? au.el : au.bl, index, p->pts)) continue;
                        current_layer = layer;
                        for (int i = 3*layer; i < 3*layer + 3; ++i) layers[i].send(p.get());
                    }
                    // Reprise retombée sur la même image clé BL : aucune image clé antérieure.
                    if (!bl_was_started && starts[0].started && reseek_floor_probe != AV_NOPTS_VALUE &&
                        p->pts >= reseek_floor_probe)
                        exhausted = true;
                    if (!au.parsed || au.picture) ++index;
                }
                av_packet_unref(p.get());
                drain();
                // Recul aussi après la vidange de fin de flux, comme la production (images BL livrables
                // parfois rendues seulement à la vidange).
                if (difference.empty() && layer_count > 1 && !exhausted && leading_probe >= 0 &&
                    starts[0].settled && starts[0].pts != AV_NOPTS_VALUE && offset() > leading_probe) {
                    reseek_probe();
                    eof = false;
                }
            }
            // Fin du flux atteinte : mêmes longueurs exigées (images restantes d'un seul côté).
            for (int layer = 0; layer < layer_count && eof && difference.empty(); ++layer) {
                const size_t left[3] = {layers[3*layer].ready.size(), layers[3*layer + 1].ready.size(),
                                        layers[3*layer + 2].ready.size()};
                if (left[0] || left[1] || left[2]) {
                    difference = "nombre d'images différent (" + std::to_string(left[0]) + " logicielle(s), " +
                                 std::to_string(left[1]) + " et " + std::to_string(left[2]) +
                                 " matérielle(s) en trop)";
                    difference_layer = layer;
                }
            }
        } catch (const Failure &failure) {
            if (failure.status == MVO_FEL_CANCELLED) throw;
            // Avant toute image comparée de la couche : décodeur refusé (profil, dimensions, extension),
            // « indisponible » ; après : erreur du décodage en cours de sonde.
            failure_reason = std::string("couche ") + (current_layer ? "EL" : "BL") + " : " + failure.what();
            failure_started = compared[current_layer] > 0;
            transient = true;
        }
        // Aucune EL commencée (extrait sans IRAP de l'EL) : la production livre la BL sans résiduel, la BL
        // vérifiée suffit.
        const bool layers_compared = admitted[0] > 0 && (layer_count == 1 || compared[1] > 0 || !starts[1].started);
        const bool ok = difference.empty() && failure_reason.empty() && layers_compared;
        if (ok) {
            decode_note = "décodage Vulkan Video vérifié (2 × " + std::to_string(admitted[0])
                        + (admitted[0] > 1 ? " images)" : " image)");
        } else if (!difference.empty() && transient) {
            decode_note = "décodage CPU (" + difference + ", couche " + (difference_layer ? "EL" : "BL") + ")";
        } else if (!difference.empty()) {
            decode_note = "décodage CPU (Vulkan Video différent du logiciel : " + difference + ", couche "
                        + (difference_layer ? "EL" : "BL") + ", image " + std::to_string(compared[difference_layer] + 1)
                        + ")";
        } else if (!failure_reason.empty()) {
            decode_note = (failure_started ? "décodage CPU (erreur du décodage Vulkan Video, "
                                           : "décodage CPU (Vulkan Video indisponible, ") + failure_reason + ")";
        } else {
            decode_note = std::string("décodage CPU (sonde Vulkan Video : ")
                        + (compared[0] ? "aucune image livrable avant la fin du flux" : "aucune image comparée") + ")";
        }
        return ok;
    }
    // Image matérielle rapatriée (P010) avec ses propriétés (horodatages, données Dolby), puis comparée
    // à l'image logicielle. Chaîne vide : identiques.
    // fault : échec du rapatriement (mémoire, transfert), pas un écart de décodage.
    static std::string compare_hw(const AVFrame &sw, const AVFrame &hw, muxiveo::fel::DecodedLayer kind, bool &fault) {
        if (hw.format != AV_PIX_FMT_VULKAN) return "image matérielle hors Vulkan";
        Frame host = frame();
        if (av_hwframe_transfer_data(host.get(), &hw, 0) < 0) {
            fault = true;
            return "rapatriement de l'image matérielle impossible";
        }
        if (av_frame_copy_props(host.get(), &hw) < 0) {
            fault = true;
            return "propriétés de l'image matérielle illisibles";
        }
        return muxiveo::fel::compare_decoded(sw, *host, kind);
    }
    void seek() {
        if (raw) {
            // Flux brut sans index : décodage depuis le début, images antérieures ignorées.
            skip = av_rescale_q_rnd(start_us, AV_TIME_BASE_Q, av_inv_q(fps),
                static_cast<AVRounding>(AV_ROUND_UP | AV_ROUND_PASS_MINMAX));
            return;
        }
        const int64_t origin = input->start_time != AV_NOPTS_VALUE ? input->start_time : 0;
        target = av_rescale_q(origin + start_us, AV_TIME_BASE_Q, stream->time_base);
        seek_exhausted = false;
        reseek_floor = AV_NOPTS_VALUE;
        // Image clé antérieure ; un échec garde la lecture depuis le début (même résultat).
        av_seek_frame(input, stream_index, target, AVSEEK_FLAG_BACKWARD);
    }
    // Images antérieures à la cible, dont les RASL/RADL d'un GOP ouvert : leurs PTS précèdent
    // l'image clé atteinte. Écartées sur la BL ; sur l'EL, les images de même rang de présentation
    // (les PTS de l'EL ne sont pas fiables si sa structure de GOP diffère), voir pair.
    int64_t leading = 0;
    bool leading_done = false;
    // Images EL écartées (leur image BL précède la cible) ; images BL gardées depuis la cible.
    int64_t el_dropped = 0, kept = 0;
    void drop_leading() {
        while (!leading_done && !bl.ready.empty()) {
            const auto pts = bl.ready.front()->pts;
            if (target == AV_NOPTS_VALUE || (pts != AV_NOPTS_VALUE && pts >= target)) { leading_done = true; break; }
            bl.ready.pop_front();
            ++leading;
        }
    }
    // Rang de la première image EL produite moins celui de la première image BL produite. Une couche
    // commencée à l'unité d'accès i, dont le décodeur ignore les r images RASL, produit d'abord le rang
    // D + i + r (D : unités d'accès antérieures au positionnement ; les images qui précèdent une IRAP
    // dans l'ordre de décodage la précèdent à l'affichage, et ses RADL suivent ses RASL). Minimum tant
    // que l'EL n'a pas commencé (IRAP à l'unité d'accès suivante) ou que ses RASL ne sont pas toutes lues.
    int64_t rank_offset() const {
        return ((el_start.started ? el_start.index : au_index) - bl_start.index) + el_start.rasl - bl_start.rasl;
    }
    // Décodage repris de zéro (positionnement, session de capture) : files, décodeurs, couches, rangs.
    void reset_decoding() {
        bl.ready.clear(); el.ready.clear();
        if (bl.decoder) { avcodec_flush_buffers(bl.decoder); av_bsf_flush(bl.split); }
        if (el.decoder) { avcodec_flush_buffers(el.decoder); av_bsf_flush(el.split); }
        leading = el_dropped = kept = 0;
        leading_done = reseek_requested = false;
        bl_start = el_start = LayerStart{};
        au_index = 0;
        last_el.reset();
    }
    // EL commencée après la cible : lecture reprise à l'image clé BL précédente. Chaque reprise recule
    // strictement ; sans image clé antérieure (début du flux), les images sans EL sont recomposées sans
    // résiduel (pair).
    void reseek() {
        const int64_t from = bl_start.pts;
        reset_decoding();
        reseek_floor = from;
        if (av_seek_frame(input, stream_index, from - 1, AVSEEK_FLAG_BACKWARD) < 0) {
            seek_exhausted = true;
            check(av_seek_frame(input, stream_index, from, AVSEEK_FLAG_BACKWARD), "Repositionnement", MVO_FEL_INPUT_ERROR);
        }
    }
    bool can_seek_earlier() const {
        return target != AV_NOPTS_VALUE && !raw && !seek_exhausted && bl_start.pts != AV_NOPTS_VALUE;
    }
    // Unité d'accès lue : chaque couche transmise à son décodeur à partir de sa propre IRAP.
    void send_access_unit(AVPacket *p) {
        const auto au = access_unit_layers(*p, nal_length_size);
        const bool reconstructed = layer == LAYER_RECONSTRUCTED;
        const bool bl_was_started = bl_start.started;
        bool send_bl = true, send_el = reconstructed;
        if (!au.parsed) {
            bl_start.accept_all(au_index, p->pts);
            el_start.accept_all(au_index, p->pts);
        } else if (!au.picture) {
            // Sans image décodable : transmis aux seules couches commencées, rangs inchangés.
            send_bl = bl_start.started;
            send_el = reconstructed && el_start.started;
            if (send_bl) { Timer timer(timing[2]); bl.send(p); }
            if (send_el) { Timer timer(timing[3]); el.send(p); }
            return;
        } else {
            send_bl = bl_start.admit(au.bl, au_index, p->pts);
            send_el = reconstructed && el_start.admit(au.el, au_index, p->pts);
        }
        // Reprise retombée sur la même image clé BL : aucune image clé antérieure.
        if (!bl_was_started && bl_start.started && reseek_floor != AV_NOPTS_VALUE && p->pts >= reseek_floor)
            seek_exhausted = true;
        ++au_index;
        if (send_bl) { Timer timer(timing[2]); bl.send(p); }
        if (send_el) { Timer timer(timing[3]); el.send(p); }
    }
    int64_t output_pts(const AVFrame &base) const {
        if (raw) return emitted;
        return target == AV_NOPTS_VALUE ? base.pts : base.pts - target;
    }
    AVPixelFormat pixel_format() const {
        switch (output_format.format) {
        case FEL_OUT_YUV420P16: return AV_PIX_FMT_YUV420P16LE;
        case FEL_OUT_YUV420P10: return AV_PIX_FMT_YUV420P10LE;
        case FEL_OUT_YUV420P8: return AV_PIX_FMT_YUV420P;
        default: return AV_PIX_FMT_GBRP16LE;
        }
    }
    void open_output(int w, int h) {
        check(avformat_alloc_output_context2(&output, nullptr, "nut", nullptr), "Création NUT");
        auto *buffer = static_cast<uint8_t *>(av_malloc(65536));
        if (!buffer) throw std::bad_alloc();
        io = avio_alloc_context(buffer, 65536, 1, this, nullptr, write_packet, nullptr);
        if (!io) { av_free(buffer); throw std::bad_alloc(); }
        io->seekable = 0;
        // Charge utile d'une image écrite d'un bloc : une écriture par image, pas 760.
        io->direct = 1;
        output->pb = io;
        output->flags |= AVFMT_FLAG_CUSTOM_IO;
        out_stream = avformat_new_stream(output, nullptr);
        if (!out_stream) throw std::bad_alloc();
        out_stream->time_base = raw ? av_inv_q(fps) : stream->time_base;
        out_stream->avg_frame_rate = fps;
        auto *p = out_stream->codecpar;
        const bool yuv = output_format.format != FEL_OUT_GBRP16;
        p->codec_type = AVMEDIA_TYPE_VIDEO;
        p->codec_id = AV_CODEC_ID_RAWVIDEO;
        p->format = pixel_format();
        p->codec_tag = avcodec_pix_fmt_to_codec_tag(pixel_format());
        p->width = w; p->height = h;
        p->color_range = yuv ? AVCOL_RANGE_MPEG : AVCOL_RANGE_JPEG;
        p->color_primaries = AVCOL_PRI_BT2020;
        p->color_trc = AVCOL_TRC_SMPTE2084;
        p->color_space = yuv ? AVCOL_SPC_BT2020_NCL : AVCOL_SPC_RGB;
        if (yuv) p->chroma_location = static_cast<AVChromaLocation>(output_format.chroma);
        // NUT conserve ces tags ; le consommateur pose aussi setparams sur les images.
        av_dict_set(&out_stream->metadata, "color_primaries", "bt2020", 0);
        av_dict_set(&out_stream->metadata, "color_transfer", "smpte2084", 0);
        av_dict_set(&out_stream->metadata, "color_space", yuv ? "bt2020nc" : "gbr", 0);
        av_dict_set(&out_stream->metadata, "color_range", yuv ? "tv" : "pc", 0);
        check(avformat_write_header(output, nullptr), "En-tête NUT");
    }
    std::string device = "auto", backend = "cpu";
    // Précision du rendu GPU (fel_precision) ; défaut rapide pour les appelants antérieurs.
    int precision = FEL_PRECISION_FAST;
    static const char *precision_label(int value) {
        return value == FEL_PRECISION_EXACT ? "précision exacte (certifiée)"
             : value == FEL_PRECISION_STANDARD ? "précision standard (hybride borné)" : "précision rapide (float32)";
    }
    using Emit = std::function<bool(std::unique_ptr<Job>)>;
    // Image BL sans RPU propre (AU sans RPU ni EL, images finales de certains disques) : courbe
    // persistante de FFmpeg (dernier RPU reçu), résiduel désactivé, EL précédent comme plan
    // neutre (non lu). Aucune EL de ce rang n'est consommée.
    Frame last_el;
    std::atomic<long long> bl_only_frames{0};
    // Images gardées d'un flux commençant avant la première IRAP de l'EL (extrait coupé en milieu de
    // GOP EL, sans image clé antérieure) : RPU de l'image appliqué, résiduel désactivé, comme un lecteur
    // Dolby Vision qui n'a pas encore pu décoder l'EL.
    std::atomic<long long> el_unavailable_frames{0};
    static bool own_rpu(const AVFrame &f) { return av_frame_get_side_data(&f, AV_FRAME_DATA_DOVI_RPU_BUFFER); }
    static void disable_residual(AVFrame &base) {
        const auto *sd = av_frame_get_side_data(&base, AV_FRAME_DATA_DOVI_METADATA);
        if (!sd) throw SourceFailure("RPU absent de l'image BL");
        AVBufferRef *copy = av_buffer_alloc(sd->size);
        if (!copy) throw std::bad_alloc();
        std::memcpy(copy->data, sd->data, sd->size);
        av_dovi_get_header(reinterpret_cast<AVDOVIMetadata *>(copy->data))->disable_residual_flag = 1;
        av_frame_remove_side_data(&base, AV_FRAME_DATA_DOVI_METADATA);
        if (!av_frame_new_side_data_from_buf(&base, AV_FRAME_DATA_DOVI_METADATA, copy)) {
            av_buffer_unref(&copy);
            throw std::bad_alloc();
        }
    }
    // Apparie BL/EL/RPU par rang de présentation (n-ième image BL avec la n-ième image EL), quelle
    // que soit la structure de GOP de chaque couche ; false si emit demande l'arrêt. Une EL manquante
    // ou en trop décale les rangs suivants : couche orpheline en fin de flux, refusée. Chaque couche
    // commence à sa propre IRAP : rank_offset aligne leurs premières images produites.
    bool pair(const Emit &emit) {
        if (layer != LAYER_RECONSTRUCTED) return pair_base(emit);
        drop_leading();
        if (!bl_start.settled) return true;
        const int64_t offset = rank_offset();
        // EL dont l'image BL de même rang précède la cible.
        if (el_start.settled)
            while (!el.ready.empty() && el_dropped + offset < leading) { el.ready.pop_front(); ++el_dropped; }
        if (!leading_done) return true;
        // Images gardées sans EL de même rang (EL commencée après la cible) : lecture reprise plus tôt.
        if (offset > leading && can_seek_earlier()) { reseek_requested = true; return true; }
        while (!bl.ready.empty()) {
            check_cancelled();
            // Rang sans EL décodable (début du flux) ; au-delà du minimum connu, décalage exact attendu.
            const bool unavailable = kept < offset - leading;
            if (!unavailable && !el_start.settled) break;
            const bool base_only = unavailable || !own_rpu(*bl.ready.front());
            if (!base_only && el.ready.empty()) break;  // EL de même rang encore en décodage
            auto base = std::move(bl.ready.front()); bl.ready.pop_front();
            ++kept;
            Frame enhancement;
            if (base_only) {
                // Plan EL neutre, non lu (résiduel désactivé) : EL précédente, sinon l'image BL.
                enhancement.reset(av_frame_clone(last_el ? last_el.get() : base.get()));
                if (!enhancement) throw std::bad_alloc();
                disable_residual(*base);
            } else {
                enhancement = std::move(el.ready.front()); el.ready.pop_front();
                last_el.reset(av_frame_clone(enhancement.get()));
                if (!last_el) throw std::bad_alloc();
            }
            if (!raw && base->pts == AV_NOPTS_VALUE) throw SourceFailure("Horodatage BL absent");
            const auto *sd = av_frame_get_side_data(base.get(), AV_FRAME_DATA_DOVI_METADATA);
            if (!sd) throw SourceFailure("RPU absent de l'image BL");
            if (!base_only) {
                const auto *original = av_frame_get_side_data(base.get(), AV_FRAME_DATA_DOVI_RPU_BUFFER);
                if (!original) throw SourceFailure("RPU original absent de l'image BL");
                const int kind = mvo_fel_classify(original->data, original->size);
                if (kind != 1 && kind != 3) throw SourceFailure("RPU original invalide ou sans FEL pendant le décodage");
            }
            const auto *metadata = reinterpret_cast<const AVDOVIMetadata *>(sd->data);
            muxiveo::fel::Mapping mapping(*metadata);
            if (!base_only && !mapping.residual) throw SourceFailure("Résiduel désactivé pendant la reconstruction FEL");
            if (skipped < skip) { ++skipped; continue; }
            if (unavailable) ++el_unavailable_frames;
            else if (base_only) ++bl_only_frames;
            // Changement de plan : RPU propre seulement (une courbe héritée ne commence pas de plan).
            const bool scene_start = own_rpu(*base) && av_dovi_get_color(metadata)->scene_refresh_flag;
            if (!emit_job(std::move(base), std::move(enhancement), metadata, std::move(mapping), scene_start,
                          active_area(metadata), emit))
                return false;
        }
        return true;
    }
    // Zone active (L5) : bandes noires exclues des statistiques de l'image.
    static std::array<int, 4> active_area(const AVDOVIMetadata *metadata) {
        if (const AVDOVIDmData *l5 = metadata ? av_dovi_find_level(metadata, 5) : nullptr)
            return {l5->l5.left_offset, l5->l5.top_offset, l5->l5.right_offset, l5->l5.bottom_offset};
        return {};
    }
    // Horodatage, contrôles et transmission d'une image appariée ; false si emit demande l'arrêt.
    bool emit_job(Frame base, Frame enhancement, const AVDOVIMetadata *metadata, muxiveo::fel::Mapping mapping,
                  bool scene_start, std::array<int, 4> active, const Emit &emit) {
        if (base->width <= 0 || base->height <= 0 || base->width > 8192 || base->height > 8192)
            throw SourceFailure("Dimensions source invalides");
        const auto timebase = raw ? av_inv_q(fps) : stream->time_base;
        auto pts = output_pts(*base);
        if (rebase_first) {
            if (first_pts == AV_NOPTS_VALUE) first_pts = pts;
            pts -= first_pts;
        }
        if (last_pts != AV_NOPTS_VALUE && pts <= last_pts)
            throw SourceFailure("Horodatages de présentation non croissants");
        last_pts = pts;
        const int64_t duration = raw ? 1 : base->duration;
        ++emitted;
        return emit(std::unique_ptr<Job>(new Job{std::move(base), std::move(enhancement), metadata,
                                                 std::move(mapping), pts, duration, timebase, scene_start, active,
                                                 emitted - 1}));
    }
    // RPU identité : courbes polynomiales d'ordre 1 (pente 1), sans résiduel, matrices Y'CbCr → RGB
    // BT.2020 plage limitée et RGB → LMS des RPU de profil 8.1 : conversion HDR10 standard de la BL,
    // calculée par les mêmes chemins que la reconstruction (CPU certifié, GPU, statistiques).
    AVBufferRef *identity_metadata() const {
        const auto *desc = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(stream->codecpar->format));
        const int depth = desc ? desc->comp[0].depth : 10;
        if (depth < 8 || depth > 16) throw Failure("Profondeur de la couche de base non prise en charge");
        size_t size = 0;
        AVDOVIMetadata *metadata = av_dovi_metadata_alloc(&size);
        if (!metadata) throw std::bad_alloc();
        AVBufferRef *buffer = av_buffer_create(reinterpret_cast<uint8_t *>(metadata), size, av_buffer_default_free,
                                               nullptr, 0);
        if (!buffer) { av_free(metadata); throw std::bad_alloc(); }
        auto *h = av_dovi_get_header(metadata);
        auto *m = av_dovi_get_mapping(metadata);
        auto *c = av_dovi_get_color(metadata);
        h->rpu_type = 2; h->rpu_format = 18; h->vdr_rpu_profile = 1; h->vdr_rpu_normalized_idc = 1;
        h->coef_data_type = 0; h->coef_log2_denom = 23;
        h->bl_bit_depth = h->el_bit_depth = depth; h->vdr_bit_depth = 12;
        h->disable_residual_flag = 1;
        m->nlq_method_idc = AV_DOVI_NLQ_NONE;
        m->num_x_partitions = m->num_y_partitions = 1;
        for (int i = 0; i < 3; ++i) {
            auto &curve = m->curves[i];
            curve.num_pivots = 2; curve.pivots[0] = 0; curve.pivots[1] = (1 << depth) - 1;
            curve.mapping_idc[0] = AV_DOVI_MAPPING_POLYNOMIAL;
            curve.poly_order[0] = 1; curve.poly_coef[0][1] = int64_t(1) << 23;
        }
        static constexpr int ycc[9] = {9574, 0, 13802, 9574, -1540, -5348, 9574, 17610, 0};
        static constexpr int lms[9] = {7222, 8771, 390, 2654, 12430, 1300, 0, 422, 15962};
        static constexpr int offsets[3] = {16777216, 134217728, 134217728};
        for (int i = 0; i < 9; ++i) {
            c->ycc_to_rgb_matrix[i] = av_make_q(ycc[i], 1 << 13);
            c->rgb_to_lms_matrix[i] = av_make_q(lms[i], 1 << 14);
        }
        for (int i = 0; i < 3; ++i) c->ycc_to_rgb_offset[i] = av_make_q(offsets[i], 1 << 28);
        c->signal_eotf = 65535; c->signal_bit_depth = 12; c->signal_full_range_flag = 1;
        c->source_min_pq = 62; c->source_max_pq = 3696; c->source_diagonal = 42;
        return buffer;
    }
    // Couches sans EL : base (RPU identité ; le RPU éventuel ne sert qu'à la zone active L5 et aux
    // changements de plan) ou mapped (courbes du RPU de l'image, résiduel désactivé). L'EL n'est ni
    // décodée ni lue (plan neutre : l'image de base elle-même).
    bool pair_base(const Emit &emit) {
        drop_leading();
        if (!leading_done) return true;
        while (!bl.ready.empty()) {
            check_cancelled();
            auto base = std::move(bl.ready.front()); bl.ready.pop_front();
            if (!raw && base->pts == AV_NOPTS_VALUE) throw SourceFailure("Horodatage absent");
            bool scene_start = false;
            std::array<int, 4> active{};
            if (const auto *sd = av_frame_get_side_data(base.get(), AV_FRAME_DATA_DOVI_METADATA)) {
                const auto *source = reinterpret_cast<const AVDOVIMetadata *>(sd->data);
                scene_start = own_rpu(*base) && av_dovi_get_color(source)->scene_refresh_flag;
                active = active_area(source);
            } else if (layer == LAYER_MAPPED) {
                throw SourceFailure("RPU absent : couche « mapped » réservée aux sources Dolby Vision");
            }
            if (layer == LAYER_MAPPED) {
                disable_residual(*base);  // copie du RPU de l'image, résiduel désactivé
            } else {
                av_frame_remove_side_data(base.get(), AV_FRAME_DATA_DOVI_METADATA);
                AVBufferRef *shared = av_buffer_ref(identity);
                if (!shared) throw std::bad_alloc();
                if (!av_frame_new_side_data_from_buf(base.get(), AV_FRAME_DATA_DOVI_METADATA, shared)) {
                    av_buffer_unref(&shared);
                    throw std::bad_alloc();
                }
            }
            const auto *sd = av_frame_get_side_data(base.get(), AV_FRAME_DATA_DOVI_METADATA);
            const auto *metadata = reinterpret_cast<const AVDOVIMetadata *>(sd->data);
            if (skipped < skip) { ++skipped; continue; }
            Frame enhancement(av_frame_clone(base.get()));
            if (!enhancement) throw std::bad_alloc();
            muxiveo::fel::Mapping mapping(*metadata);
            if (!emit_job(std::move(base), std::move(enhancement), metadata, std::move(mapping), scene_start, active,
                          emit))
                return false;
        }
        return true;
    }
    // Lecture, décodage BL/EL et appariement jusqu'à la fin du flux.
    void decode_all(const Emit &emit) {
        auto p = packet();
        for (;;) {
            for (;;) {
                check_cancelled();
                int ret;
                { Timer timer(timing[1]); ret = av_read_frame(input, p.get()); }
                if (ret == AVERROR_EOF) break;
                check(ret, "Lecture source", MVO_FEL_INPUT_ERROR);
                if (p->stream_index == stream_index) {
                    send_access_unit(p.get());
                    if (!pair(emit)) return;
                }
                av_packet_unref(p.get());
                if (reseek_requested) reseek();
            }
            { Timer timer(timing[2]); bl.send(nullptr); }
            if (layer == LAYER_RECONSTRUCTED) { Timer timer(timing[3]); el.send(nullptr); }
            // Fin du flux : images de tête des couches commencées toutes lues.
            bl_start.settled = bl_start.settled || bl_start.started;
            el_start.settled = el_start.settled || el_start.started;
            if (!pair(emit)) return;
            if (!reseek_requested) break;
            reseek();
        }
        if (!leading_done) el.ready.clear();  // cible au-delà de la dernière image
        if (!bl.ready.empty() || !el.ready.empty())
            throw Failure("Fin de flux BL/EL désalignée : nombre d'images EL différent des images BL avec RPU");
    }
    // decode_all, échecs du décodage GPU distingués : le même travail aboutit en décodage CPU, ou y échoue
    // avec sa vraie cause (flux abîmé). Les erreurs de l'aval (rendu, écriture) et du contenu de la source
    // (SourceFailure) gardent leur statut.
    void decode_layers(const Emit &emit) {
        if (!accelerated()) { decode_all(emit); return; }
        std::exception_ptr downstream;
        try {
            decode_all([&](std::unique_ptr<Job> job) {
                if (simulated("decode", emitted)) throw Failure("panne simulée");
                try { return emit(std::move(job)); }
                catch (...) { downstream = std::current_exception(); throw; }
            });
            if (simulated("flush", 0)) throw Failure("panne simulée en fin de flux");
        } catch (const SourceFailure &) {
            throw;
        } catch (const Failure &failure) {
            if (downstream || failure.status != MVO_FEL_ERROR) throw;
            throw Failure(std::string("Décodage GPU interrompu : ") + failure.what(), DECODE_FAILED);
        }
    }
    // Échec du rendu GPU : périphérique perdu, ou image d'un décodeur GPU (le rendu partage sa mémoire vidéo
    // avec les surfaces du décodeur) ; le travail peut aboutir en décodage CPU.
    [[noreturn]] void render_failure(const Job &job, void *gpu, const char *message) {
#ifdef MVO_FEL_VULKAN_PROTOTYPE
        if (fel_gpu_failed(gpu) || simulated("device", INT64_MAX)) {
            device_lost = true;
            throw Failure("Périphérique Vulkan perdu pendant le rendu", DECODE_FAILED);
        }
#endif
        (void)gpu;
        throw Failure(message, job.base && job.base->format == AV_PIX_FMT_VULKAN ? DECODE_FAILED : int(MVO_FEL_ERROR));
    }
    // Fenêtre mesurée (coordonnées de la source) : fenêtre encodée (recadrage des sorties Y'CbCr)
    // limitée à la zone active L5 ; fenêtre encodée entière si l'intersection est vide.
    std::array<int, 4> statistics_window(const Job &job, bool yuv) const {
        const int x0 = yuv ? output_format.crop_x : 0, y0 = yuv ? output_format.crop_y : 0;
        const int x1 = x0 + output_format.width, y1 = y0 + output_format.height;
        const int ax0 = std::max(x0, job.active[0]), ay0 = std::max(y0, job.active[1]);
        const int ax1 = std::min(x1, width - job.active[2]), ay1 = std::min(y1, height - job.active[3]);
        if (ax1 <= ax0 || ay1 <= ay0) return {x0, y0, x1 - x0, y1 - y0};
        return {ax0, ay0, ax1 - ax0, ay1 - ay0};
    }
    // Statistiques CPU (frame_stats.h) sur la fenêtre d'une image GBRP16 pleine taille (plans G, B, R) :
    // lignes par blocs parallèles, histogrammes fusionnés sous verrou ; même résultat que le GPU.
    void cpu_statistics(const AVFrame &image, const std::array<int, 4> &window, fel_frame_stats &stats) {
        const int x0 = window[0], y0 = window[1], w = window[2], h = window[3];
        constexpr int block = 8;
        std::vector<uint32_t> row_words(size_t(FEL_STATS_ROW_WORDS)*h);
        fel_stats_reset(&stats);
        std::mutex merge;
        rows->run((h + block - 1) / block, [&](int index) {
            check_cancelled();
            std::array<uint32_t, FEL_STATS_BINS> hm{}, hy{};
            for (int j = index*block; j < std::min(h, (index + 1)*block); ++j) {
                const auto line = [&](int plane) {
                    return reinterpret_cast<const uint16_t *>(image.data[plane] + (y0 + j)*image.linesize[plane]) + x0;
                };
                fel_stats_row(line(2), line(0), line(1), w, hm.data(), hy.data(), row_words.data() + size_t(FEL_STATS_ROW_WORDS)*j);
            }
            std::lock_guard lock(merge);
            for (int k = 0; k < FEL_STATS_BINS; ++k) { stats.hist_maxrgb[k] += hm[k]; stats.hist_y[k] += hy[k]; }
        });
        fel_stats_add_rows(&stats, row_words.data(), h, w);
    }
    // Ligne JSON des statistiques d'une image, puis histogramme du plan à sa fin (écriture ordonnée).
    void write_statistics(const Rendered &item) {
        if (!stats_io) {
            check(avio_open(&stats_io, stats_path.c_str(), AVIO_FLAG_WRITE), "Fichier de statistiques");
            std::ostringstream head;
            head.imbue(std::locale::classic());
            head << "{\"format\":\"mvo-fel-frame-statistics\",\"version\":1,\"bins\":" << FEL_STATS_BINS
                 << ",\"width\":" << item.width << ",\"height\":" << item.height
                 << (keyframes_only ? ",\"sampling\":\"keyframes\"" : "") << "}\n";
            avio_write(stats_io, reinterpret_cast<const unsigned char *>(head.str().data()), int(head.str().size()));
        }
        const fel_frame_stats &s = *item.stats;
        if (item.scene_start || scene_first < 0) flush_scene();
        if (scene_first < 0) scene_first = stats_frame;
        ++scene_frames;
        for (int k = 0; k < FEL_STATS_BINS; ++k) scene_hist[k] += s.hist_maxrgb[k];
        const float *eotf = fel_stats_eotf(), *edges = fel_stats_edges();
        // Percentile 99,99 % de Y : borne haute de la case atteinte (valeur sous laquelle tombe 99,99 %).
        const uint64_t target = s.pixels - s.pixels/10000;
        uint64_t total = 0;
        int bin = FEL_STATS_BINS - 1;
        for (int k = 0; k < FEL_STATS_BINS; ++k) {
            total += s.hist_y[k];
            if (total >= target) { bin = k; break; }
        }
        // Percentiles de maxRGB de l'image (1, 25, 50, 75, 90, 95, 99,98 %) : centre de la case atteinte.
        // Agrégés par plan dans Muxiveo (moyenne ; maximum pour 99,98 %), comme l'analyseur de référence.
        static constexpr double quantiles[] = {0.01, 0.25, 0.50, 0.75, 0.90, 0.95, 0.9998};
        std::array<float, 7> percentiles{};
        for (size_t q = 0; q < percentiles.size(); ++q) {
            const double wanted = quantiles[q]*double(s.pixels);
            uint64_t cumulative = 0;
            int index = FEL_STATS_BINS - 1;
            for (int k = 0; k < FEL_STATS_BINS; ++k) {
                cumulative += s.hist_maxrgb[k];
                if (double(cumulative) >= wanted) { index = k; break; }
            }
            percentiles[q] = eotf[index*64 + 32];
        }
        std::ostringstream line;
        line.imbue(std::locale::classic());
        line << std::setprecision(9) << "{\"frame\":" << stats_frame << ",\"scene_start\":" << (item.scene_start ? "true" : "false")
             << ",\"max_nits\":[" << eotf[s.max_code[0]] << ',' << eotf[s.max_code[1]] << ',' << eotf[s.max_code[2]] << ']'
             << ",\"avg_nits\":" << (s.pixels ? s.sum_maxrgb/double(s.pixels) : 0.0)
             << ",\"y9999_nits\":" << edges[bin + 1]
             << ",\"y100\":" << (s.pixels ? double(s.y_le_100)/double(s.pixels) : 0.0)
             << ",\"maxrgb_percentiles\":[";
        for (size_t q = 0; q < percentiles.size(); ++q) line << (q ? "," : "") << percentiles[q];
        line << "],\"window\":[" << item.window[0] << ',' << item.window[1] << ',' << item.window[2] << ','
             << item.window[3] << "],\"time_s\":" << item.time_s << "}\n";
        avio_write(stats_io, reinterpret_cast<const unsigned char *>(line.str().data()), int(line.str().size()));
        ++stats_frame;
    }
    // Histogramme de maxRGB du plan terminé (cases non vides : [case, nombre]).
    void flush_scene() {
        if (scene_first < 0 || !scene_frames) return;
        std::ostringstream line;
        line.imbue(std::locale::classic());
        line << "{\"scene_first\":" << scene_first << ",\"frames\":" << scene_frames << ",\"maxrgb_hist\":[";
        bool first = true;
        for (int k = 0; k < FEL_STATS_BINS; ++k)
            if (scene_hist[k]) { line << (first ? "" : ",") << '[' << k << ',' << scene_hist[k] << ']'; first = false; }
        line << "]}\n";
        avio_write(stats_io, reinterpret_cast<const unsigned char *>(line.str().data()), int(line.str().size()));
        scene_hist.fill(0);
        scene_first = -1;
        scene_frames = 0;
    }
    // Copie logicielle yuv420p10le d'une image décodée par Vulkan Video (P010), pour le CPU certifié.
    static Frame software_copy(const AVFrame &hw) {
        Frame host = frame(), out = frame();
        check(av_hwframe_transfer_data(host.get(), &hw, 0), "Copie de l'image GPU");
        if (host->format != AV_PIX_FMT_P010LE) throw Failure("Image GPU non P010");
        out->format = AV_PIX_FMT_YUV420P10LE; out->width = hw.width; out->height = hw.height;
        check(av_frame_get_buffer(out.get(), 0), "Image logicielle");
        check(av_frame_copy_props(out.get(), &hw), "Propriétés de l'image");
        for (int y = 0; y < hw.height; ++y) {
            const auto *a = reinterpret_cast<const uint16_t *>(host->data[0] + y*host->linesize[0]);
            auto *b = reinterpret_cast<uint16_t *>(out->data[0] + y*out->linesize[0]);
            for (int x = 0; x < hw.width; ++x) b[x] = a[x] >> 6;
        }
        for (int y = 0; y < (hw.height + 1)/2; ++y) {
            const auto *a = reinterpret_cast<const uint16_t *>(host->data[1] + y*host->linesize[1]);
            auto *u = reinterpret_cast<uint16_t *>(out->data[1] + y*out->linesize[1]);
            auto *v = reinterpret_cast<uint16_t *>(out->data[2] + y*out->linesize[2]);
            for (int x = 0; x < (hw.width + 1)/2; ++x) { u[x] = a[2*x] >> 6; v[x] = a[2*x + 1] >> 6; }
        }
        return out;
    }
    // Reconstruction d'une image dans un paquet du pool (thread de rendu uniquement).
    // Plusieurs fils de rendu en mode GPU (lot P) : initialisation sous verrou, cadre et contexte par fil.
    std::unique_ptr<Rendered> render(Job &job, Worker &w) {
        check_cancelled();
        const AVFrame &base = *job.base;
        const bool yuv = output_format.format != FEL_OUT_GBRP16;
        if (!yuv && (crop[0] | crop[1] | crop[2] | crop[3])) throw Failure("Recadrage réservé aux sorties Y'CbCr");
        std::unique_lock init(render_mutex);
        if (!width) {
            width = base.width; height = base.height;
            if (yuv && (width % 2 || height % 2)) throw Failure("Dimensions impaires incompatibles avec le 4:2:0");
            output_format.crop_x = crop[0]; output_format.crop_y = crop[1];
            output_format.width = width - crop[0] - crop[2]; output_format.height = height - crop[1] - crop[3];
            if (output_format.width <= 0 || output_format.height <= 0) throw Failure("Recadrage plus grand que l'image");
            packet_size = av_image_get_buffer_size(pixel_format(), output_format.width, output_format.height, 1);
            check(packet_size, "Taille image");
            // Tampons réutilisés : ni allocation ni défauts de page de 49,8 Mo par image UHD.
            pool = av_buffer_pool_init(static_cast<size_t>(packet_size), nullptr);
            if (!pool) throw std::bad_alloc();
        }
        init.unlock();
        if (base.width != width || base.height != height)
            throw Failure("Changement de dimensions pendant la reconstruction");
        if (!w.frame) {
            w.frame = frame();
            w.frame->format = pixel_format(); w.frame->width = output_format.width; w.frame->height = output_format.height;
        }
        AVFrame *rgb = w.frame.get();
        auto out = std::unique_ptr<Rendered>(new Rendered{packet(), output_format.width, output_format.height,
                                                          job.timebase, nullptr, job.scene_start});
        out->time_s = double(job.pts) * av_q2d(job.timebase);
        if (!stats_path.empty()) out->stats = std::make_unique<fel_frame_stats>();
        out->packet->buf = av_buffer_pool_get(pool);
        if (!out->packet->buf) throw std::bad_alloc();
        out->packet->data = out->packet->buf->data;
        out->packet->size = packet_size;
        check(av_image_fill_arrays(rgb->data, rgb->linesize, out->packet->data,
            pixel_format(), output_format.width, output_format.height, 1), "Plans du paquet");
        {
            Timer pixels(w.pixels);
            bool on_cpu = true;
            std::unique_lock<std::mutex> cpu_lock;
            Frame held_base, held_el;  // images GPU d'origine : job.metadata pointe dans leurs données
#ifdef MVO_FEL_VULKAN_PROTOTYPE
            if (w.gpu) {
                // Mesure seule : statistiques lues sur la cible du GPU, aucune image rapatriée.
                const bool ok = measure_only
                    ? fel_gpu_render_target_only(w.gpu, job.metadata, job.base.get(), job.enhancement.get())
                    : yuv
                    ? fel_gpu_render_yuv(w.gpu, job.metadata, job.base.get(), job.enhancement.get(),
                                         &output_format, rgb)
                    : fel_gpu_render_planar(w.gpu, job.metadata, job.base.get(), job.enhancement.get(), rgb);
                if ((!ok && !fel_gpu_take_overflow(w.gpu)) || simulated("device", job.rank))
                    render_failure(job, w.gpu, "Échec de reconstruction du prototype Vulkan");
                on_cpu = !ok;
                // Statistiques sur la cible RGB du GPU (fenêtre encodée ∩ zone active L5).
                if (ok && out->stats) {
                    const auto window = out->window = statistics_window(job, yuv);
                    if (!fel_gpu_frame_statistics(w.gpu, window[0], window[1], window[2], window[3], out->stats.get()))
                        render_failure(job, w.gpu, "Statistiques de l'image impossibles sur le GPU");
                }
                if (on_cpu) {
                    cpu_lock = std::unique_lock(cpu_mutex);
                    ++cpu_rescue_frames;
                    if (job.base->format == AV_PIX_FMT_VULKAN) {
                        held_base = std::move(job.base); held_el = std::move(job.enhancement);
                        job.base = software_copy(*held_base);
                        job.enhancement = software_copy(*held_el);
                    }
                }
            }
#endif
            if (on_cpu) {
                const AVFrame &base = *job.base;  // copie logicielle après un repli GPU
                if (base.format == AV_PIX_FMT_VULKAN) throw Failure("Image Vulkan sans rendu GPU");
                if (!rows) rows = std::make_unique<RowPool>(render_threads);
                // Y'CbCr : reconstruction RGB 16 bits intermédiaire, puis conversion par lignes chroma.
                AVFrame *target = rgb;
                if (yuv) {
                    if (!scratch) {
                        scratch = frame();
                        scratch->format = AV_PIX_FMT_GBRP16LE; scratch->width = width; scratch->height = height;
                        check(av_frame_get_buffer(scratch.get(), 0), "Image RGB intermédiaire");
                    }
                    target = scratch.get();
                }
                constexpr int block = 8;
                // Entiers exacts séparables si la géométrie s'y prête, sinon échantillonneurs en double.
                // MVO_FEL_CPU_REFERENCE : échantillonneurs en double (comparaisons de validation).
                static const bool reference = getenv("MVO_FEL_CPU_REFERENCE") != nullptr;
                if (reference) fast.reset();
                else if (!fast || !fast->bind(base, *job.enhancement, *job.metadata)) {
                    fast = std::make_unique<muxiveo::fel::FastReconstruction>(base, *job.enhancement);
                    if (fast->valid()) fast->bind(base, *job.enhancement, *job.metadata);
                }
                if (fast && fast->valid()) {
                    rows->run((height + block - 1) / block, [&](int index) {
                        check_cancelled();
                        const auto stats = fast->rows(job.mapping, *target, index*block, std::min(height, (index+1)*block));
                        certified_rescued += stats.rescued;
                        certified_undecided += stats.undecided;
                    });
                } else {
                    const muxiveo::fel::FrameSampler bs(base, width, height, false);
                    const muxiveo::fel::FrameSampler es(*job.enhancement, width, height, true);
                    rows->run((height + block - 1) / block, [&](int index) {
                        check_cancelled();
                        muxiveo::fel::reconstruct_rows(bs, es, job.mapping, *target, index*block,
                                                       std::min(height, (index+1)*block));
                    });
                }
                const int chroma_rows = output_format.height/2;
                if (yuv) rows->run((chroma_rows + block - 1) / block, [&](int index) {
                    check_cancelled();
                    muxiveo::fel::convert_rows(*scratch, *rgb, output_format, index*block,
                                               std::min(chroma_rows, (index+1)*block));
                });
                if (out->stats) cpu_statistics(yuv ? *scratch : *rgb, out->window = statistics_window(job, yuv), *out->stats);
            }
        }
        auto &p = *out->packet;
        p.pts = p.dts = job.pts;
        p.duration = job.duration;
        p.stream_index = 0; p.flags |= AV_PKT_FLAG_KEY;
        return out;
    }
    void write_rendered(Rendered &item) {
        if (!measure_only) {
            if (!output) open_output(item.width, item.height);
            Timer nut(timing[5]);
            av_packet_rescale_ts(item.packet.get(), item.timebase, out_stream->time_base);
            check(av_interleaved_write_frame(output, item.packet.get()), "Écriture NUT");
        }
        if (item.stats) write_statistics(item);
        ++frames;
        // Images clés : position dans le flux (images) ; sinon nombre d'images produites.
        if (progress) progress(opaque, keyframes_only ? int64_t(std::llround(item.time_s * av_q2d(fps))) : frames);
    }
    // Session de capture (mvo_fel_capture_pair, FEL Analyzer) : source, décodeurs et contexte GPU ouverts
    // une fois ; chaque appel se repositionne et livre les deux couches d'un seul décodage.
    bool capturing = false;
    std::string capture_failure;  // échec d'ouverture, renvoyé aux appels suivants
    int capture_status = MVO_FEL_ERROR;
    Worker capture_worker;
    void capture_open() {
        if (capturing) return;
        if (!capture_failure.empty()) throw Failure(capture_failure, capture_status);
        if (started) throw Failure("Contexte déjà exécuté");
        if (layer != LAYER_RECONSTRUCTED || measure_only || !stats_path.empty())
            throw Failure("Capture : couche reconstruite, sans mesure ni statistiques");
        if (output_format.format == FEL_OUT_GBRP16) throw Failure("Capture : sortie Y'CbCr requise");
        started = true; began = Clock::now();
        try {
            { Timer timer(timing[0]); open(); }
            if (raw) throw Failure("Capture : conteneur requis (positionnement)");
            if (guarantee == G1_PLUS && accelerated()) open_reference();
        } catch (const Failure &failure) {
            capture_failure = failure.what(); capture_status = failure.status;
            throw;
        } catch (const std::exception &failure) {
            capture_failure = failure.what();
            throw;
        }
#ifdef MVO_FEL_VULKAN_PROTOTYPE
        capture_worker.gpu = gpu_prototype;
#endif
        capturing = true;
    }
    size_t capture_frame_size() {
        capture_open();
        const int w = stream->codecpar->width - crop[0] - crop[2], h = stream->codecpar->height - crop[1] - crop[3];
        const int size = w > 0 && h > 0 ? av_image_get_buffer_size(pixel_format(), w, h, 1) : -1;
        if (size <= 0) throw Failure("Capture : dimensions invalides");
        return size_t(size);
    }
    // Couche « mapped » de la même image : RPU de l'image, résiduel désactivé, plan EL neutre (non lu),
    // comme pair_base en couche mapped.
    std::unique_ptr<Job> mapped_job(const Job &job) {
        Frame base(av_frame_clone(job.base.get()));
        if (!base) throw std::bad_alloc();
        disable_residual(*base);
        Frame enhancement(av_frame_clone(base.get()));
        if (!enhancement) throw std::bad_alloc();
        const auto *sd = av_frame_get_side_data(base.get(), AV_FRAME_DATA_DOVI_METADATA);
        const auto *metadata = reinterpret_cast<const AVDOVIMetadata *>(sd->data);
        muxiveo::fel::Mapping mapping(*metadata);
        return std::unique_ptr<Job>(new Job{std::move(base), std::move(enhancement), metadata, std::move(mapping),
                                            job.pts, job.duration, job.timebase, job.scene_start, job.active, job.rank});
    }
    // Session de référence (G1+) : même source, mêmes demandes, décodage CPU, aucun rendu. Elle reçoit le
    // budget de fils, que le décodage GPU n'utilise pas.
    void open_reference() {
        auto other = std::make_unique<mvo_fel_context>(source.c_str(), stream_index, threads, fps, &cancelled);
        other->guarantee = G0;
        other->decode_only = other->started = true;
        other->rebase_first = rebase_first;  // mêmes horodatages que la session comparée
        other->open();
        if (other->source_identity != source_identity || source_identity.empty())
            throw Failure("Source modifiée pendant l'ouverture", MVO_FEL_INPUT_ERROR);
        reference = std::move(other);
    }
    // Images demandées : files et décodeurs vidés, appariement et horodatages repris à zéro.
    std::vector<std::unique_ptr<Job>> collect(int64_t at_us, int count) {
        reset_decoding();
        last_pts = first_pts = AV_NOPTS_VALUE;
        start_us = std::max<int64_t>(0, at_us);
        seek();
        std::vector<std::unique_ptr<Job>> jobs;
        decode_layers([&](std::unique_ptr<Job> job) {
            jobs.push_back(std::move(job));
            return int(jobs.size()) < count;
        });
        if (int(jobs.size()) < count) throw Failure("Capture : images manquantes après la position demandée");
        return jobs;
    }
    // Premier écart entre une demande décodée sur GPU et la référence ; vide : identiques.
    std::string divergence(const std::vector<std::unique_ptr<Job>> &expected, const std::vector<std::unique_ptr<Job>> &jobs) {
        if (simulated("diverge", captures)) return "écart simulé";
        for (size_t i = 0; i < expected.size(); ++i) {
            const Job &a = *expected[i], &b = *jobs[i];
            if (a.pts != b.pts || a.duration != b.duration) return "horodatages différents";
            if (a.scene_start != b.scene_start || a.active != b.active) return "métadonnées Dolby différentes";
            if (b.base->format != AV_PIX_FMT_VULKAN) continue;  // panne simulée sans décodeur GPU
            bool fault = false;
            std::string text = compare_hw(*a.base, *b.base, muxiveo::fel::DecodedLayer::Mapped, fault);
            if (text.empty())
                text = compare_hw(*a.enhancement, *b.enhancement, muxiveo::fel::DecodedLayer::Enhancement, fault);
            if (!text.empty()) return text;
        }
        return {};
    }
    // Demande d'une capture G1+ : décodée des deux côtés. Écart ou échec du GPU : le résultat du CPU est
    // livré et le décodage GPU n'est plus utilisé jusqu'à la fermeture. Un échec de la référence est la
    // vraie cause (position hors du flux, source illisible).
    std::vector<std::unique_ptr<Job>> collect_verified(int64_t at_us, int count) {
        std::vector<std::unique_ptr<Job>> expected, jobs;
        std::exception_ptr failure;
        const auto decode_reference = [&] {
            try { expected = reference->collect(at_us, count); }
            catch (...) { failure = std::current_exception(); }
        };
        std::string difference;
        const auto decode_gpu = [&] {
            try { jobs = collect(at_us, count); }
            catch (const std::exception &exc) { difference = exc.what(); }
        };
        if (sequential()) {
            decode_reference();
            decode_gpu();
        } else {
            std::thread worker(decode_reference);
            decode_gpu();
            worker.join();
        }
        check_cancelled();
        if (failure) std::rethrow_exception(failure);
        if (difference.empty()) difference = divergence(expected, jobs);
        ++captures;
        if (difference.empty()) return jobs;
        jobs.clear();
        last_el.reset();
        bl.reset(); el.reset();
        hw_decode = false;
        reference_only = true;
        decode_note = "décodage CPU (capture différente de la référence : " + difference + ")";
        backend += ", puis " + decode_note;
        return expected;
    }
    int64_t captures = 0;  // demandes comparées à la référence
    void capture_pair(int64_t at_us, int count, uint8_t *buffer, size_t capacity) {
        const size_t frame_size = capture_frame_size();
        if (count <= 0 || !buffer || capacity / 2 / frame_size < size_t(count))
            throw Failure("Capture : tampon trop petit");
        check_cancelled();
        const auto jobs = reference_only ? reference->collect(at_us, count)
                        : reference ? collect_verified(at_us, count) : collect(at_us, count);
        uint8_t *out = buffer;
        for (auto &job : jobs) {
            auto mapped = mapped_job(*job);
            for (Job *item : {job.get(), mapped.get()}) {
                const auto rendered = render(*item, capture_worker);
                std::memcpy(out, rendered->packet->data, frame_size);
                out += frame_size;
            }
            ++frames;
        }
    }
    // Trois étages bornés : décodage/appariement, rendu, écriture sur le thread appelant
    // (contrat ABI des callbacks). Une erreur ou l'annulation abandonne les files. Budget d'un ou deux
    // fils : les trois étages l'un après l'autre.
    void run() {
        if (started) throw Failure("Contexte déjà exécuté");
        if (measure_only && stats_path.empty()) throw Failure("Mesure sans fichier de statistiques");
        if (keyframes_only && (!measure_only || layer == LAYER_RECONSTRUCTED))
            throw Failure("Échantillonnage par images clés réservé à la mesure de la couche de base");
        started = true;
        began = Clock::now();
        { Timer timer(timing[0]); open(); }
        if (sequential()) { run_sequential(); finish_run(); return; }
        Channel<std::unique_ptr<Job>> jobs(3);
        Channel<std::unique_ptr<Rendered>> rendered(2);
        std::exception_ptr failure;
        auto fail = [&] {
            { std::lock_guard lock(failure_mutex); if (!failure) failure = std::current_exception(); }
            jobs.abort(); rendered.abort();
        };
        std::thread decoder([&] {
            try {
                decode_layers([&](std::unique_ptr<Job> job) {
                    if (!jobs.push(std::move(job), cancelled, waits[0])) throw Stopped{};
                    return true;
                });
                jobs.close();
            } catch (const Stopped &) {
            } catch (...) { fail(); }
        });
        // Fils de rendu : un par contexte GPU (lot P), un seul en CPU (lignes déjà parallèles). Les
        // tickets, attribués à la prise du job sous verrou, rétablissent l'ordre avant l'écriture.
        std::vector<Worker> workers(1);
#ifdef MVO_FEL_VULKAN_PROTOTYPE
        workers[0].gpu = gpu_prototype;
        if (gpu_prototype) for (void *extra : gpu_extra) { workers.emplace_back(); workers.back().gpu = extra; }
#endif
        std::mutex pop_mutex, order_mutex;
        std::condition_variable order;
        int64_t next_ticket = 0, next_write = 0;
        std::atomic<int> active{static_cast<int>(workers.size())};
        std::atomic<bool> stopping{false};
        auto render_loop = [&](Worker &w) {
            try {
                for (;;) {
                    std::unique_ptr<Job> job;
                    int64_t ticket;
                    {
                        std::lock_guard lock(pop_mutex);
                        if (!jobs.pop(job, cancelled, w.starved)) break;
                        ticket = next_ticket++;
                    }
                    auto out = render(*job, w);
                    job.reset();
                    {
                        std::unique_lock lock(order_mutex);
                        order.wait(lock, [&] { return next_write == ticket || stopping.load() || cancelled.load(); });
                        if (stopping.load() || cancelled.load()) break;
                    }
                    const bool pushed = rendered.push(std::move(out), cancelled, w.blocked);
                    { std::lock_guard lock(order_mutex); ++next_write; }
                    order.notify_all();
                    if (!pushed) break;
                }
            } catch (...) { stopping = true; order.notify_all(); fail(); }
            if (--active == 0) rendered.close();
        };
        std::vector<std::thread> renderers;
        for (auto &w : workers) renderers.emplace_back(render_loop, std::ref(w));
        try {
            std::unique_ptr<Rendered> item;
            while (rendered.pop(item, cancelled, waits[3])) write_rendered(*item);
        } catch (...) { fail(); }
        stopping = true;
        order.notify_all();
        decoder.join();
        for (auto &t : renderers) t.join();
        for (const auto &w : workers) { timing[4] += w.pixels; waits[1] += w.starved; waits[2] += w.blocked; }
        if (failure) { rows.reset(); std::rethrow_exception(failure); }
        finish_run();
    }
    void run_sequential() {
        Worker worker;
#ifdef MVO_FEL_VULKAN_PROTOTYPE
        worker.gpu = gpu_prototype;
#endif
        decode_layers([&](std::unique_ptr<Job> job) {
            write_rendered(*render(*job, worker));
            return true;
        });
        timing[4] += worker.pixels;
    }
    // Fin commune : aucune image, clôture du NUT et des statistiques.
    void finish_run() {
        rows.reset();
        check_cancelled();
        if (!frames) throw Failure(layer == LAYER_RECONSTRUCTED ? "Aucune image FEL reconstruite" : "Aucune image produite");
        if (!measure_only) {
            check(av_write_trailer(output), "Fin NUT");
            avio_flush(io); check(io->error, "Vidange NUT");
        }
        if (stats_io) {
            flush_scene();
            avio_flush(stats_io); check(stats_io->error, "Écriture des statistiques");
            avio_closep(&stats_io);
        }
    }
    void stop_prefetch() {
        if (!prefetcher.joinable()) return;
        prefetched->abort();
        prefetcher.join();
    }
    int next() {
        if (!started) {
            if (!stats_path.empty()) throw Failure("Statistiques de l'image indisponibles en transport direct");
            if (measure_only || layer != LAYER_RECONSTRUCTED)
                throw Failure("Mesure et couches base/mapped indisponibles en transport direct");
            started = true; pulling = true; began = Clock::now();
            { Timer timer(timing[0]); open(); }
            // Décodage de l'image suivante pendant le rendu de la précédente par l'appelant.
            prefetched = std::make_unique<Channel<std::unique_ptr<Job>>>(3);
            prefetcher = std::thread([this] {
                try {
                    decode_layers([this](std::unique_ptr<Job> job) {
                        if (!prefetched->push(std::move(job), cancelled, waits[0])) throw Stopped{};
                        return true;
                    });
                    prefetched->close();
                } catch (const Stopped &) {
                } catch (...) {
                    { std::lock_guard lock(failure_mutex); prefetch_failure = std::current_exception(); }
                    prefetched->abort();
                }
            });
        }
        if (!pulling) throw Failure("Contexte NUT déjà exécuté");
        std::unique_ptr<Job> job;
        if (prefetched->pop(job, cancelled, waits[3])) {
            if (layers(opaque, job->base.get(), job->enhancement.get(), job->metadata, job->pts,
                       job->duration, job->timebase.num, job->timebase.den))
                throw Failure("Consommateur de couches FEL arrêté", MVO_FEL_OUTPUT_CLOSED);
            ++frames;
            return MVO_FEL_OK;
        }
        if (prefetcher.joinable()) prefetcher.join();
        { std::lock_guard lock(failure_mutex); if (prefetch_failure) std::rethrow_exception(prefetch_failure); }
        check_cancelled();
        if (!frames) throw Failure("Aucune image FEL reconstruite");
        return 5;
    }
};

uint32_t mvo_fel_abi_version() { return MVO_FEL_ABI; }
const char *mvo_fel_capabilities() {
#ifdef MVO_FEL_VULKAN_PROTOTYPE
    return "{\"abi\":1,\"version\":\"" MVO_FEL_VERSION "\",\"transport\":\"nut\",\"pixel_format\":\"gbrp16le\",\"cpu\":true,\"backend\":\"vulkan-prototype\",\"statistics\":1,\"device_selection\":1,\"seek\":1,\"fd_output\":1,\"timestamps\":[\"source\",\"zero\"],\"crop\":1,\"output_formats\":[\"gbrp16le\",\"yuv420p16le\",\"yuv420p10le\",\"yuv420p\"],\"dithers\":[\"none\",\"ordered\",\"blue\"],\"direct_formats\":[\"p010\"],\"precision\":[\"exact\",\"standard\",\"fast\"],\"device_features\":[\"float64\"],\"render_workers\":[1,4],\"frame_statistics\":1,\"measure\":[\"base\",\"mapped\",\"reconstructed\"],\"layers\":[\"base\",\"mapped\",\"reconstructed\"],\"measure_sampling\":[\"all\",\"keyframes\"],\"capture\":[\"pair\"],\"decoders\":[\"cpu\",\"vulkan\"],\"decode_guarantees\":[\"g0\",\"g1\",\"g1+\"],\"decode_failure_status\":6,\"experimental\":true}";
#else
    return "{\"abi\":1,\"version\":\"" MVO_FEL_VERSION "\",\"transport\":\"nut\",\"pixel_format\":\"gbrp16le\",\"cpu\":true,\"statistics\":1,\"device_selection\":1,\"seek\":1,\"fd_output\":1,\"timestamps\":[\"source\",\"zero\"],\"crop\":1,\"output_formats\":[\"gbrp16le\",\"yuv420p16le\",\"yuv420p10le\",\"yuv420p\"],\"dithers\":[\"none\",\"ordered\",\"blue\"],\"precision\":[\"exact\",\"standard\",\"fast\"],\"device_features\":[\"float64\"],\"frame_statistics\":1,\"measure\":[\"base\",\"mapped\",\"reconstructed\"],\"layers\":[\"base\",\"mapped\",\"reconstructed\"],\"measure_sampling\":[\"all\",\"keyframes\"],\"capture\":[\"pair\"],\"decoders\":[\"cpu\"],\"decode_guarantees\":[\"g0\",\"g1\",\"g1+\"],\"decode_failure_status\":6}";
#endif
}
int mvo_fel_classify(const uint8_t *nal, size_t size) {
    if (!nal || size < 3 || size > (1u << 20)) return -1;
    void *rpu = dovi_parse_unspec62_nalu(nal, size);
    if (!rpu) return -1;
    const auto *h = dovi_rpu_get_header(rpu);
    int result = -1;
    if (h && !dovi_rpu_get_error(rpu)) {
        result = h->profile == 7 ? 3 : 0;
        if (h->el_type) result = std::strcmp(h->el_type, "FEL") == 0 ? 1 :
            std::strcmp(h->el_type, "MEL") == 0 ? 2 : -1;
    }
    if (h) dovi_rpu_free_header(h);
    dovi_rpu_free(rpu);
    return result;
}
mvo_fel_context *mvo_fel_create(const char *source, int stream, int threads, int num, int den) {
    if (!source || !*source || stream < 0) return nullptr;
    // FFmpeg privé muet (pistes ignorées, zlib absent) : les erreurs passent par mvo_fel_error.
    static const bool quiet = [] { av_log_set_level(AV_LOG_FATAL); return true; }();
    (void)quiet;
    try { return new mvo_fel_context(source, stream, threads, {num, den}); } catch (...) { return nullptr; }
}
size_t mvo_fel_devices(char *buffer, size_t capacity) {
#ifdef MVO_FEL_VULKAN_PROTOTYPE
    return fel_gpu_devices(buffer, capacity, 0);
#else
    if (buffer && capacity >= 3) std::memcpy(buffer, "[]", 3);
    return 3;
#endif
}
size_t mvo_fel_devices_features(char *buffer, size_t capacity) {
#ifdef MVO_FEL_VULKAN_PROTOTYPE
    return fel_gpu_devices(buffer, capacity, 1);
#else
    if (buffer && capacity >= 3) std::memcpy(buffer, "[]", 3);
    return 3;
#endif
}
int mvo_fel_set_device(mvo_fel_context *p, const char *device) {
    if (!p || p->started || !device) return -1;
    const std::string value(device);
    if (value != "cpu" && value != "auto") {
        if (value.size() != 32 || value.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) return -1;
#ifndef MVO_FEL_VULKAN_PROTOTYPE
        return -1;
#endif
    }
    p->device = value;
    return 0;
}
const char *mvo_fel_backend(const mvo_fel_context *p) { return p ? p->backend.c_str() : ""; }
namespace {
int chroma_from_name(const char *name) {
    const int value = name ? av_chroma_location_from_name(name) : -1;
    return value >= AVCHROMA_LOC_LEFT && value <= AVCHROMA_LOC_BOTTOM ? value : -1;
}
int dither_from_name(const char *name) {
    const std::string value(name ? name : "");
    return value == "none" ? FEL_DITHER_NONE : value == "ordered" ? FEL_DITHER_ORDERED
         : value == "blue" ? FEL_DITHER_BLUE : -1;
}
}
int mvo_fel_set_output(mvo_fel_context *p, const char *format, const char *chroma, const char *dither) {
    if (!p || p->started || !format) return -1;
    const std::string name(format);
    const int value = name == "gbrp16le" ? FEL_OUT_GBRP16 : name == "yuv420p16le" ? FEL_OUT_YUV420P16
                    : name == "yuv420p10le" ? FEL_OUT_YUV420P10 : name == "yuv420p" ? FEL_OUT_YUV420P8 : -1;
    const int location = chroma_from_name(chroma), mode = dither_from_name(dither);
    if (value < 0 || location < 0 || mode < 0) return -1;
    if (p->measure_only && value != FEL_OUT_GBRP16) return -1;
    p->output_format.format = value; p->output_format.chroma = location; p->output_format.dither = mode;
    return 0;
}
int mvo_fel_set_decoder_device(mvo_fel_context *p, const void *device) {
    const auto *reference = static_cast<const AVBufferRef *>(device);
    if (!p || p->started || !reference || !reference->data ||
        reinterpret_cast<const AVHWDeviceContext *>(reference->data)->type != AV_HWDEVICE_TYPE_VULKAN) return -1;
    av_buffer_unref(&p->hw_device);
    p->hw_device = av_buffer_ref(const_cast<AVBufferRef *>(reference));
    return p->hw_device ? 0 : -1;
}
int mvo_fel_set_decoder(mvo_fel_context *p, const char *decoder) {
    const std::string value(decoder ? decoder : "");
    if (!p || p->started || (value != "auto" && value != "cpu" && value != "vulkan")) return -1;
#ifndef MVO_FEL_VULKAN_PROTOTYPE
    if (value == "vulkan") return -1;
#endif
    p->decoder_choice = value;
    return 0;
}
int mvo_fel_set_decode_guarantee(mvo_fel_context *p, const char *level) {
    const std::string value(level ? level : "");
    if (!p || p->started || (value != "g0" && value != "g1" && value != "g1+")) return -1;
    p->guarantee = value == "g0" ? mvo_fel_context::G0 : value == "g1" ? mvo_fel_context::G1 : mvo_fel_context::G1_PLUS;
    return 0;
}
int mvo_fel_set_decode_failure_status(mvo_fel_context *p, int enabled) {
    if (!p || p->started) return -1;
    p->decode_failure_status = enabled != 0;
    return 0;
}
int mvo_fel_last_status(const mvo_fel_context *p) { return p ? p->last_status : int(MVO_FEL_ERROR); }
int mvo_fel_set_crop(mvo_fel_context *p, int left, int top, int right, int bottom) {
    if (!p || p->started || left < 0 || top < 0 || right < 0 || bottom < 0 ||
        (left | top | right | bottom) & 1 || std::max({left, top, right, bottom}) > 8192) return -1;
    if (p->measure_only && (left | top | right | bottom)) return -1;
    p->crop = {left, top, right, bottom};
    return 0;
}
int mvo_fel_set_precision(mvo_fel_context *p, const char *mode) {
    if (!p || p->started || !mode) return -1;
    const std::string value(mode);
    if (value != "exact" && value != "standard" && value != "fast") return -1;
    p->precision = value == "exact" ? FEL_PRECISION_EXACT : value == "standard" ? FEL_PRECISION_STANDARD
                                                                                  : FEL_PRECISION_FAST;
    return 0;
}
int mvo_fel_set_frame_statistics(mvo_fel_context *p, const char *path) {
    if (!p || p->started || !path || !*path) return -1;
    fel_stats_eotf();  // tables communes initialisées avant tout fil de rendu
    p->stats_path = path;
    return 0;
}
namespace {
int layer_from_name(const char *name) {
    const std::string value(name ? name : "");
    return value == "base" ? mvo_fel_context::LAYER_BASE : value == "mapped" ? mvo_fel_context::LAYER_MAPPED
         : value == "reconstructed" ? mvo_fel_context::LAYER_RECONSTRUCTED : -1;
}
}
int mvo_fel_set_layer(mvo_fel_context *p, const char *layer) {
    const int value = layer_from_name(layer);
    if (!p || p->started || value < 0) return -1;
    p->layer = value;
    return 0;
}
int mvo_fel_set_measure_sampling(mvo_fel_context *p, const char *mode) {
    const std::string value(mode ? mode : "");
    if (!p || p->started || (value != "all" && value != "keyframes")) return -1;
    p->keyframes_only = value == "keyframes";
    return 0;
}
int mvo_fel_set_measure(mvo_fel_context *p, const char *layer) {
    const int value = layer_from_name(layer);
    if (!p || p->started || value < 0) return -1;
    // Statistiques sur le RGB PQ pleine image : sortie Y'CbCr et recadrage sans objet.
    if (p->output_format.format != FEL_OUT_GBRP16 || (p->crop[0] | p->crop[1] | p->crop[2] | p->crop[3])) return -1;
    p->layer = value;
    p->measure_only = true;
    return 0;
}
int mvo_fel_set_render_workers(mvo_fel_context *p, int count) {
    if (!p || p->started || count < 1 || count > 4) return -1;
#ifdef MVO_FEL_VULKAN_PROTOTYPE
    p->render_workers = count;
#endif
    return 0;
}
int mvo_fel_set_timestamps(mvo_fel_context *p, const char *mode) {
    if (!p || p->started || !mode) return -1;
    const std::string value(mode);
    if (value != "source" && value != "zero") return -1;
    p->rebase_first = value == "zero";
    return 0;
}
int mvo_fel_set_start(mvo_fel_context *p, int64_t start_us) {
    if (!p || p->started || start_us < 0) return -1;
    p->start_us = start_us;
    return 0;
}
const char *mvo_fel_statistics(mvo_fel_context *p) {
    if (!p) return "{}";
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::fixed << std::setprecision(6) << "{\"frames\":" << p->frames;
    const char *names[]={"open_s","read_s","decode_bl_s","decode_el_s","pixels_s","nut_s","pipe_s"};
    for(size_t i=0;i<p->timing.size();++i)text << ",\"" << names[i] << "\":" << p->timing[i];
    // Durée murale du thread producteur : base du débit réel, étages superposés compris.
    const auto end = p->ended.time_since_epoch().count() ? p->ended : Clock::now();
    const double wall = p->began.time_since_epoch().count() ? std::chrono::duration<double>(end-p->began).count() : 0;
    text << ",\"wall_s\":" << wall << ",\"fps\":" << (wall > 0 ? p->frames/wall : 0);
    // Reprises du rendu certifié (CPU, et GPU en mode exact) ; indécises : aucune attendue.
    long long rescued = p->certified_rescued, undecided = p->certified_undecided;
#ifdef MVO_FEL_VULKAN_PROTOTYPE
    if (p->gpu_prototype) {
        // Tous les contextes de rendu (lot P).
        std::vector<void *> contexts{p->gpu_prototype};
        contexts.insert(contexts.end(), p->gpu_extra.begin(), p->gpu_extra.end());
        for (void *gpu : contexts) {
            long long gpu_rescued = 0, gpu_undecided = 0;
            fel_gpu_certified(gpu, &gpu_rescued, &gpu_undecided);
            rescued += gpu_rescued; undecided += gpu_undecided;
        }
    }
#endif
    text << ",\"certified_rescued\":" << rescued << ",\"certified_undecided\":" << undecided;
    // Images sans RPU ni EL recomposées sans résiduel (courbe du RPU précédent).
    text << ",\"bl_only_frames\":" << p->bl_only_frames.load();
    // Images d'un flux commençant avant la première IRAP de l'EL, recomposées sans résiduel.
    text << ",\"el_unavailable_frames\":" << p->el_unavailable_frames.load();
    // Images refaites sur le CPU certifié (liste des indécises du GPU saturée).
    text << ",\"cpu_rescue_frames\":" << p->cpu_rescue_frames.load();
    // Attentes des files : l'étage le plus attendu par les autres est le goulot.
    const char *waits[]={"decode_blocked_s","render_starved_s","render_blocked_s","output_starved_s"};
    for(size_t i=0;i<p->waits.size();++i)text << ",\"" << waits[i] << "\":" << p->waits[i];
#ifdef MVO_FEL_VULKAN_PROTOTYPE
    if (p->gpu_prototype) {
        // Temps GPU mesurés par étape (pl_timer), en millisecondes cumulées sur tous les contextes.
        double gpu[5] = {};
        std::vector<void *> contexts{p->gpu_prototype};
        contexts.insert(contexts.end(), p->gpu_extra.begin(), p->gpu_extra.end());
        for (void *context : contexts) {
            double part[5];
            fel_gpu_timings(context, part);
            for (int i = 0; i < 5; ++i) gpu[i] += part[i];
        }
        const char *stages[]={"gpu_import_ms","gpu_bl_ms","gpu_el_ms","gpu_compose_ms","gpu_output_ms"};
        for(int i=0;i<5;++i)text << ",\"" << stages[i] << "\":" << gpu[i];
    }
#endif
    // Décodage effectif : décodeur, niveau de garantie, motif, périphérique perdu.
    if (p->opened) {
        text << ",\"decoder\":\"" << (p->hw_decode ? "vulkan" : "cpu") << "\",\"decode_level\":\"" << p->decode_level()
             << "\",\"decode_note\":\"";
        for (const char value : p->decode_note) {
            if (static_cast<unsigned char>(value) < 32) continue;
            if (value == '"' || value == '\\') text << '\\';
            text << value;
        }
        text << "\",\"device_lost\":" << (p->device_lost ? "true" : "false");
    }
    text << '}';
    p->statistics=text.str();
    return p->statistics.c_str();
}
namespace {
#ifndef _WIN32
// SIGPIPE bloqué sur ce thread : l'écriture rend EPIPE, le signal éventuel est consommé.
struct SigpipeGuard {
    sigset_t set{}, previous{};
    bool blocked = false;
    SigpipeGuard() {
        sigemptyset(&set); sigaddset(&set, SIGPIPE);
        blocked = pthread_sigmask(SIG_BLOCK, &set, &previous) == 0;
    }
    ~SigpipeGuard() {
        if (!blocked) return;
        sigset_t pending;
        if (!sigismember(&previous, SIGPIPE) && sigpending(&pending) == 0 && sigismember(&pending, SIGPIPE)) {
            int signal = 0;
            sigwait(&set, &signal);
        }
        pthread_sigmask(SIG_SETMASK, &previous, nullptr);
    }
};
#endif
int run_context(mvo_fel_context *p) {
    int result = MVO_FEL_OK;
    try { p->run(); }
    catch (const Failure &exc) { p->error = exc.what(); result = exc.status; }
    catch (const std::exception &exc) { p->error = exc.what(); result = MVO_FEL_ERROR; }
    catch (...) { p->error = "Erreur native inconnue"; result = MVO_FEL_ERROR; }
    p->ended = Clock::now();
    if (p->cancelled.load()) return p->public_status(MVO_FEL_CANCELLED);
    if (p->output_closed) return p->public_status(MVO_FEL_OUTPUT_CLOSED);
    p->note_device_state(result);
    return p->public_status(result);
}
}
int mvo_fel_run_fd(mvo_fel_context *p, intptr_t fd, mvo_fel_progress progress, void *opaque) {
#ifdef _WIN32
    if (!p) return MVO_FEL_ERROR;
    if (fd == -1 || fd == 0) return p->public_status(MVO_FEL_ERROR);
#else
    if (!p) return MVO_FEL_ERROR;
    if (fd < 0) return p->public_status(MVO_FEL_ERROR);
    SigpipeGuard guard;
#endif
    p->fd = fd; p->progress = progress; p->opaque = opaque;
    return run_context(p);
}
int mvo_fel_run(mvo_fel_context *p, mvo_fel_write write, mvo_fel_progress progress, void *opaque) {
    if (!p) return MVO_FEL_ERROR;
    if (!write && !p->measure_only) return p->public_status(MVO_FEL_ERROR);
    p->write = write; p->progress = progress; p->opaque = opaque;
    return run_context(p);
}
size_t mvo_fel_capture_frame_size(mvo_fel_context *p) {
    if (!p) return 0;
    int status = MVO_FEL_ERROR;
    try {
        const size_t size = p->capture_frame_size();
        p->public_status(MVO_FEL_OK);
        return size;
    }
    catch (const Failure &failure) { p->error = failure.what(); status = failure.status; }
    catch (const std::exception &failure) { p->error = failure.what(); }
    catch (...) { p->error = "Erreur native inconnue"; }
    p->note_device_state(status);
    p->public_status(p->cancelled.load() ? int(MVO_FEL_CANCELLED) : status);
    return 0;
}
int mvo_fel_capture_pair(mvo_fel_context *p, int64_t start_us, int count, uint8_t *buffer, size_t capacity) {
    if (!p) return MVO_FEL_ERROR;
    int result = MVO_FEL_OK;
    try { p->capture_pair(start_us, count, buffer, capacity); }
    catch (const Failure &failure) { p->error = failure.what(); result = failure.status; }
    catch (const std::exception &failure) { p->error = failure.what(); result = MVO_FEL_ERROR; }
    catch (...) { p->error = "Erreur native inconnue"; result = MVO_FEL_ERROR; }
    p->note_device_state(result);
    return p->public_status(p->cancelled.load() ? int(MVO_FEL_CANCELLED) : result);
}
void mvo_fel_cancel(mvo_fel_context *p) { if (p) p->cancelled.store(true); }
const char *mvo_fel_error(const mvo_fel_context *p) { return p ? p->error.c_str() : "Contexte absent"; }
void mvo_fel_destroy(mvo_fel_context *p) { delete p; }
unsigned mvo_fel_libavutil_version() { return avutil_version(); }
int mvo_fel_next_layers(mvo_fel_context *p,mvo_fel_layers callback,void *opaque) {
    if(!p)return MVO_FEL_ERROR;
    if(!callback)return p->public_status(MVO_FEL_ERROR);
    p->layers=callback;p->opaque=opaque;
    try {p->check_cancelled();return p->last_status=p->next();}
    catch(const Failure &e){p->error=e.what();return p->public_status(p->cancelled.load() ? int(MVO_FEL_CANCELLED) : e.status);}
    catch(const std::exception &e){p->error=e.what();return p->public_status(MVO_FEL_ERROR);}
    catch(...){p->error="Erreur native inconnue";return p->public_status(MVO_FEL_ERROR);}
}
void *mvo_fel_vulkan_create(const void *device,int w,int h) {
#ifdef MVO_FEL_VULKAN_PROTOTYPE
    if(!device || w<=0 || h<=0 || w>8192 || h>8192)return nullptr;
    return fel_gpu_import(device,w,h);
#else
    return nullptr;
#endif
}
int mvo_fel_vulkan_render(void *gpu,const void *md,const void *bl,const void *el,void *output) {
#ifdef MVO_FEL_VULKAN_PROTOTYPE
    if(!gpu || !md || !bl || !el || !output)return -1;
    return fel_gpu_render_vulkan(gpu,static_cast<const AVDOVIMetadata*>(md),
        static_cast<const AVFrame*>(bl),static_cast<const AVFrame*>(el),static_cast<AVFrame*>(output)) ? 0 : -1;
#else
    return -1;
#endif
}
int mvo_fel_vulkan_precision(void *gpu, const char *mode) {
#ifdef MVO_FEL_VULKAN_PROTOTYPE
    const std::string value(mode ? mode : "");
    const int precision = value == "exact" ? FEL_PRECISION_EXACT : value == "standard" ? FEL_PRECISION_STANDARD
                        : value == "fast" ? FEL_PRECISION_FAST : -1;
    return gpu && precision >= 0 && fel_gpu_set_precision(gpu, precision) ? 0 : -1;
#else
    (void)gpu; (void)mode;
    return -1;
#endif
}
int mvo_fel_vulkan_configure(void *gpu, const char *chroma, const char *dither, int crop_x, int crop_y,
                             int width, int height) {
#ifdef MVO_FEL_VULKAN_PROTOTYPE
    const int location = chroma_from_name(chroma), mode = dither_from_name(dither);
    if (!gpu || location < 0 || mode < 0 || crop_x < 0 || crop_y < 0 || width <= 0 || height <= 0 ||
        (crop_x | crop_y | width | height) & 1) return -1;
    const fel_output output{FEL_OUT_P010, mode, location, crop_x, crop_y, width, height};
    fel_gpu_configure(gpu, &output);
    return 0;
#else
    (void)gpu; (void)chroma; (void)dither; (void)crop_x; (void)crop_y; (void)width; (void)height;
    return -1;
#endif
}
void mvo_fel_vulkan_destroy(void *gpu) {
#ifdef MVO_FEL_VULKAN_PROTOTYPE
    fel_gpu_destroy(gpu);
#endif
}
