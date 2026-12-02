// Comparateur du décodage matériel (src/hw_compare.h) : images logicielle et matérielle rapatriée
// fabriquées en mémoire, sans GPU.
#include "hw_compare.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

extern "C" {
#include <libavutil/dovi_meta.h>
#include <libavutil/frame.h>
#include <libavutil/mem.h>
}

using muxiveo::fel::DecodedLayer;
using muxiveo::fel::compare_decoded;

static int failures = 0;

static void expect(bool condition, const char *what, const std::string &detail = {}) {
    if (!condition) {
        std::fprintf(stderr, "ÉCHEC : %s %s\n", what, detail.c_str());
        ++failures;
    }
}

static AVFrame *make(AVPixelFormat format, int w, int h) {
    AVFrame *f = av_frame_alloc();
    f->format = format; f->width = w; f->height = h;
    if (av_frame_get_buffer(f, 0) < 0) std::abort();
    f->pts = 1001; f->duration = 1001; f->chroma_location = AVCHROMA_LOC_TOPLEFT;
    return f;
}

// Même image : logiciel yuv420p10le, matériel P010 (codes en poids fort).
static void fill(AVFrame *sw, AVFrame *hw) {
    const int cw = (sw->width + 1) / 2, ch = (sw->height + 1) / 2;
    for (int y = 0; y < sw->height; ++y)
        for (int x = 0; x < sw->width; ++x) {
            const uint16_t v = uint16_t((x * 37 + y * 11) & 0x3FF);
            reinterpret_cast<uint16_t *>(sw->data[0] + y * sw->linesize[0])[x] = v;
            reinterpret_cast<uint16_t *>(hw->data[0] + y * hw->linesize[0])[x] = uint16_t(v << 6);
        }
    for (int y = 0; y < ch; ++y)
        for (int x = 0; x < cw; ++x) {
            const uint16_t u = uint16_t((x * 5 + y * 3 + 64) & 0x3FF), v = uint16_t((x * 7 + y + 512) & 0x3FF);
            reinterpret_cast<uint16_t *>(sw->data[1] + y * sw->linesize[1])[x] = u;
            reinterpret_cast<uint16_t *>(sw->data[2] + y * sw->linesize[2])[x] = v;
            auto *b = reinterpret_cast<uint16_t *>(hw->data[1] + y * hw->linesize[1]);
            b[2 * x] = uint16_t(u << 6); b[2 * x + 1] = uint16_t(v << 6);
        }
}

static void side(AVFrame *f, AVFrameSideDataType type, const char *bytes) {
    AVFrameSideData *sd = av_frame_new_side_data(f, type, std::strlen(bytes));
    std::memcpy(sd->data, bytes, std::strlen(bytes));
}

// Métadonnées Dolby effectives : courbe polynomiale à un segment, NLQ, matrices, L5 ; edit les modifie.
template <typename Edit>
static void metadata(AVFrame *f, Edit edit) {
    size_t size = 0;
    AVDOVIMetadata *m = av_dovi_metadata_alloc(&size);
    auto *h = av_dovi_get_header(m);
    auto *map = av_dovi_get_mapping(m);
    auto *c = av_dovi_get_color(m);
    h->bl_bit_depth = h->el_bit_depth = 10; h->coef_log2_denom = 23; h->disable_residual_flag = 0;
    map->num_x_partitions = map->num_y_partitions = 1; map->nlq_method_idc = AV_DOVI_NLQ_LINEAR_DZ;
    for (int i = 0; i < 3; ++i) {
        auto &curve = map->curves[i];
        curve.num_pivots = 2; curve.pivots[0] = 0; curve.pivots[1] = 1023;
        curve.mapping_idc[0] = AV_DOVI_MAPPING_POLYNOMIAL; curve.poly_order[0] = 1; curve.poly_coef[0][1] = 1 << 23;
        map->nlq[i].nlq_offset = 512; map->nlq[i].linear_deadzone_slope = 7; map->nlq[i].linear_deadzone_threshold = 3;
    }
    for (int i = 0; i < 9; ++i) { c->ycc_to_rgb_matrix[i] = av_make_q(i + 1, 8192); c->rgb_to_lms_matrix[i] = av_make_q(i, 16384); }
    for (int i = 0; i < 3; ++i) c->ycc_to_rgb_offset[i] = av_make_q(1 << 24, 1 << 28);
    m->num_ext_blocks = 1;
    AVDOVIDmData *l5 = av_dovi_get_ext(m, 0);
    l5->level = 5; l5->l5.left_offset = 0; l5->l5.top_offset = 276; l5->l5.right_offset = 0; l5->l5.bottom_offset = 276;
    edit(*m);
    AVBufferRef *buffer = av_buffer_create(reinterpret_cast<uint8_t *>(m), size, av_buffer_default_free, nullptr, 0);
    av_frame_new_side_data_from_buf(f, AV_FRAME_DATA_DOVI_METADATA, buffer);
}
static void metadata(AVFrame *f) { metadata(f, [](AVDOVIMetadata &) {}); }

struct Pair {
    AVFrame *sw, *hw;
    explicit Pair(int w = 7, int h = 5) : sw(make(AV_PIX_FMT_YUV420P10LE, w, h)), hw(make(AV_PIX_FMT_P010LE, w, h)) {
        fill(sw, hw);
    }
    ~Pair() { av_frame_free(&sw); av_frame_free(&hw); }
    std::string compare(DecodedLayer layer = DecodedLayer::Base) const { return compare_decoded(*sw, *hw, layer); }
};

int main() {
    { Pair p; expect(p.compare().empty(), "images identiques (HDR10, sans RPU)", p.compare()); }
    { Pair p; expect(p.compare(DecodedLayer::Enhancement).empty(), "EL identique"); }
    { Pair p; expect(p.compare(DecodedLayer::Mapped) == "métadonnées Dolby absentes", "mapped sans métadonnées"); }
    {
        Pair p;  // RPU propre et métadonnées identiques des deux côtés
        for (AVFrame *f : {p.sw, p.hw}) { side(f, AV_FRAME_DATA_DOVI_RPU_BUFFER, "rpu"); metadata(f); }
        expect(p.compare().empty() && p.compare(DecodedLayer::Mapped).empty(), "DV identique", p.compare());
    }
    {
        Pair p;  // image sans RPU propre : métadonnées héritées identiques
        for (AVFrame *f : {p.sw, p.hw}) metadata(f);
        expect(p.compare(DecodedLayer::Mapped).empty(), "métadonnées héritées identiques");
    }
    {
        Pair p;  // coefficients d'un segment non utilisé et bloc L1 : sans effet sur l'image, ignorés
        metadata(p.sw);
        metadata(p.hw, [](AVDOVIMetadata &m) {
            av_dovi_get_mapping(&m)->curves[0].poly_coef[3][2] = 99;
            av_dovi_get_mapping(&m)->curves[1].mmr_coef[0][2][6] = 5;
            av_dovi_get_color(&m)->source_max_pq = 1234;
        });
        expect(p.compare(DecodedLayer::Mapped).empty(), "champs non lus ignorés", p.compare(DecodedLayer::Mapped));
    }
    {
        Pair p;  // résiduel désactivé : NLQ non lu
        metadata(p.sw, [](AVDOVIMetadata &m) { av_dovi_get_header(&m)->disable_residual_flag = 1; });
        metadata(p.hw, [](AVDOVIMetadata &m) {
            av_dovi_get_header(&m)->disable_residual_flag = 1;
            av_dovi_get_mapping(&m)->nlq[1].nlq_offset = 7;
        });
        expect(p.compare(DecodedLayer::Mapped).empty(), "NLQ ignoré sans résiduel");
    }
    {
        struct Case { const char *label, *reason; void (*edit)(AVDOVIMetadata &); };
        const Case cases[] = {
            {"pente", "(courbe 0)", [](AVDOVIMetadata &m) { av_dovi_get_mapping(&m)->curves[0].poly_coef[0][1] += 1; }},
            {"pivot", "(courbe 2)", [](AVDOVIMetadata &m) { av_dovi_get_mapping(&m)->curves[2].pivots[1] = 1000; }},
            {"NLQ", "(NLQ)", [](AVDOVIMetadata &m) { av_dovi_get_mapping(&m)->nlq[2].linear_deadzone_slope = 8; }},
            {"matrice", "(matrices)", [](AVDOVIMetadata &m) { av_dovi_get_color(&m)->rgb_to_lms_matrix[4] = av_make_q(1, 3); }},
            {"plan", "(changement de plan)", [](AVDOVIMetadata &m) { av_dovi_get_color(&m)->scene_refresh_flag = 1; }},
            {"L5", "(zone active L5)", [](AVDOVIMetadata &m) { av_dovi_get_ext(&m, 0)->l5.top_offset = 140; }},
            {"en-tête", "(en-tête)", [](AVDOVIMetadata &m) { av_dovi_get_header(&m)->coef_log2_denom = 22; }},
        };
        for (const Case &item : cases) {
            Pair p;
            metadata(p.sw);
            metadata(p.hw, item.edit);
            const std::string reason = p.compare(DecodedLayer::Mapped);
            expect(reason == std::string("métadonnées Dolby différentes ") + item.reason, item.label, reason);
        }
    }
    {
        Pair p;
        side(p.sw, AV_FRAME_DATA_DOVI_RPU_BUFFER, "rpu");
        expect(p.compare() == "RPU présent d'un seul côté (logiciel)", "RPU d'un seul côté", p.compare());
    }
    {
        Pair p;
        side(p.sw, AV_FRAME_DATA_DOVI_RPU_BUFFER, "rpu1"); side(p.hw, AV_FRAME_DATA_DOVI_RPU_BUFFER, "rpu2");
        expect(p.compare() == "RPU différent", "RPU différent", p.compare());
    }
    {
        Pair p;
        metadata(p.sw);
        expect(p.compare() == "métadonnées Dolby présent d'un seul côté (logiciel)", "métadonnées d'un seul côté",
               p.compare());
        expect(p.compare(DecodedLayer::Enhancement).empty(), "EL : données Dolby ignorées");
    }
    {
        Pair p;
        reinterpret_cast<uint16_t *>(p.hw->data[0] + 2 * p.hw->linesize[0])[3] += 1 << 6;
        expect(p.compare().find("écart de pixels (plan Y, x 3, y 2") == 0, "écart Y", p.compare());
    }
    {
        Pair p;
        reinterpret_cast<uint16_t *>(p.hw->data[0])[0] |= 1;  // bits faibles du P010
        expect(p.compare().find("bits faibles non nuls") != std::string::npos, "bits faibles", p.compare());
    }
    {
        Pair p;
        reinterpret_cast<uint16_t *>(p.hw->data[1] + p.hw->linesize[1])[2 * 1 + 1] ^= 1 << 6;
        expect(p.compare().find("écart de pixels (plan Cr, x 1, y 1") == 0, "écart Cr", p.compare());
    }
    { Pair p; p.hw->pts += 1; expect(p.compare() == "PTS différents", "PTS"); }
    { Pair p; p.hw->duration = 0; expect(p.compare() == "durées différentes", "durée"); }
    { Pair p; p.hw->chroma_location = AVCHROMA_LOC_LEFT; expect(p.compare() == "position chroma différente", "chroma"); }
    { Pair p; p.hw->width = 6; expect(p.compare().find("dimensions différentes") == 0, "dimensions", p.compare()); }
    { Pair p; p.hw->linesize[1] = 2; expect(p.compare() == "plans ou pas de ligne invalides", "pas de ligne", p.compare()); }
    { Pair p; p.hw->format = AV_PIX_FMT_NV12; expect(p.compare() == "format matériel rapatrié inattendu", "format"); }
    if (failures) return 1;
    std::puts("Comparateur du décodage matériel : OK");
    return 0;
}
