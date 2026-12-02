// Comparaison d'une image décodée en logiciel et de la même image décodée par un décodeur matériel,
// rapatriée en mémoire (P010) avec ses propriétés (av_frame_copy_props). Fonctions pures sur libavutil,
// testées sans GPU (tests/compare_test.cpp).
#pragma once

#include <cstdint>
#include <cstring>
#include <string>

extern "C" {
#include <libavutil/dovi_meta.h>
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
#include <libavutil/rational.h>
}

namespace muxiveo::fel {

enum class DecodedLayer {
    Base,         // couche de base, mode « base » : flux sans Dolby Vision admis (mapping identité)
    Mapped,       // couche de base appliquant le RPU (« mapped », reconstruction) : métadonnées Dolby exigées
    Enhancement,  // couche d'amélioration : pixels seuls
};

namespace detail {
inline std::string presence_difference(const AVFrameSideData *a, const AVFrameSideData *b, const char *label) {
    if (!a == !b) return {};
    return std::string(label) + " présent d'un seul côté (" + (a ? "logiciel" : "matériel") + ")";
}

// Champs des métadonnées Dolby effectives lus par le rendu (CPU : reconstruction.cpp, Mapping ; GPU :
// gpu_backend.c) et par l'appariement (changement de plan, zone active L5). Les coefficients des segments
// non utilisés, et les blocs d'extension autres que L5, n'entrent pas dans la comparaison : leur valeur en
// mémoire peut dépendre de l'historique du parseur sans changer l'image.
inline std::string dovi_difference(const AVDOVIMetadata &a, const AVDOVIMetadata &b) {
    const AVDOVIRpuDataHeader &ha = *av_dovi_get_header(&a), &hb = *av_dovi_get_header(&b);
    const AVDOVIDataMapping &ma = *av_dovi_get_mapping(&a), &mb = *av_dovi_get_mapping(&b);
    const AVDOVIColorMetadata &ca = *av_dovi_get_color(&a), &cb = *av_dovi_get_color(&b);
    if (ha.bl_bit_depth != hb.bl_bit_depth || ha.el_bit_depth != hb.el_bit_depth ||
        ha.coef_log2_denom != hb.coef_log2_denom || ha.disable_residual_flag != hb.disable_residual_flag)
        return "en-tête";
    if (ma.num_x_partitions != mb.num_x_partitions || ma.num_y_partitions != mb.num_y_partitions)
        return "partitions";
    for (int c = 0; c < 3; ++c) {
        const AVDOVIReshapingCurve &x = ma.curves[c], &y = mb.curves[c];
        if (x.num_pivots != y.num_pivots) return "courbe " + std::to_string(c);
        const int pivots = x.num_pivots < AV_DOVI_MAX_PIECES + 1 ? x.num_pivots : AV_DOVI_MAX_PIECES + 1;
        for (int p = 0; p < pivots; ++p)
            if (x.pivots[p] != y.pivots[p]) return "courbe " + std::to_string(c);
        for (int p = 0; p + 1 < pivots; ++p) {
            if (x.mapping_idc[p] != y.mapping_idc[p]) return "courbe " + std::to_string(c);
            if (x.mapping_idc[p] == AV_DOVI_MAPPING_POLYNOMIAL) {
                if (x.poly_order[p] != y.poly_order[p]) return "courbe " + std::to_string(c);
                for (int k = 0; k <= int(x.poly_order[p]) && k < 3; ++k)
                    if (x.poly_coef[p][k] != y.poly_coef[p][k]) return "courbe " + std::to_string(c);
            } else if (x.mapping_idc[p] == AV_DOVI_MAPPING_MMR) {
                if (x.mmr_order[p] != y.mmr_order[p] || x.mmr_constant[p] != y.mmr_constant[p])
                    return "courbe " + std::to_string(c);
                for (int k = 0; k < int(x.mmr_order[p]) && k < 3; ++k)
                    for (int j = 0; j < 7; ++j)
                        if (x.mmr_coef[p][k][j] != y.mmr_coef[p][k][j]) return "courbe " + std::to_string(c);
            }
        }
    }
    if (!ha.disable_residual_flag) {
        if (ma.nlq_method_idc != mb.nlq_method_idc) return "NLQ";
        for (int c = 0; c < 3; ++c)
            if (ma.nlq[c].nlq_offset != mb.nlq[c].nlq_offset ||
                ma.nlq[c].linear_deadzone_slope != mb.nlq[c].linear_deadzone_slope ||
                ma.nlq[c].linear_deadzone_threshold != mb.nlq[c].linear_deadzone_threshold)
                return "NLQ";
    }
    for (int i = 0; i < 9; ++i)
        if (av_cmp_q(ca.ycc_to_rgb_matrix[i], cb.ycc_to_rgb_matrix[i]) ||
            av_cmp_q(ca.rgb_to_lms_matrix[i], cb.rgb_to_lms_matrix[i]))
            return "matrices";
    for (int i = 0; i < 3; ++i)
        if (av_cmp_q(ca.ycc_to_rgb_offset[i], cb.ycc_to_rgb_offset[i])) return "matrices";
    if (ca.scene_refresh_flag != cb.scene_refresh_flag) return "changement de plan";
    const AVDOVIDmData *la = av_dovi_find_level(&a, 5), *lb = av_dovi_find_level(&b, 5);
    if (!la != !lb) return "zone active L5";
    if (la && (la->l5.left_offset != lb->l5.left_offset || la->l5.right_offset != lb->l5.right_offset ||
               la->l5.top_offset != lb->l5.top_offset || la->l5.bottom_offset != lb->l5.bottom_offset))
        return "zone active L5";
    return {};
}
}  // namespace detail

// Chaîne vide : images identiques pour le rendu. Sinon motif lisible (premier écart trouvé).
// sw : yuv420p10le ; hw : p010le (10 bits utiles en poids fort, 6 bits faibles nuls).
inline std::string compare_decoded(const AVFrame &sw, const AVFrame &hw, DecodedLayer layer) {
    if (sw.format != AV_PIX_FMT_YUV420P10LE) return "format logiciel inattendu";
    if (hw.format != AV_PIX_FMT_P010LE) return "format matériel rapatrié inattendu";
    if (sw.width <= 0 || sw.height <= 0 || sw.width != hw.width || sw.height != hw.height)
        return "dimensions différentes (" + std::to_string(sw.width) + "×" + std::to_string(sw.height) + " / " +
               std::to_string(hw.width) + "×" + std::to_string(hw.height) + ")";
    const int w = sw.width, h = sw.height, cw = (w + 1) / 2, ch = (h + 1) / 2;
    if (!sw.data[0] || !sw.data[1] || !sw.data[2] || !hw.data[0] || !hw.data[1] ||
        sw.linesize[0] < 2 * w || sw.linesize[1] < 2 * cw || sw.linesize[2] < 2 * cw ||
        hw.linesize[0] < 2 * w || hw.linesize[1] < 4 * cw)
        return "plans ou pas de ligne invalides";
    if (sw.pts != hw.pts) return "PTS différents";
    if (sw.duration != hw.duration) return "durées différentes";
    if (sw.chroma_location != hw.chroma_location) return "position chroma différente";
    if (layer != DecodedLayer::Enhancement) {
        if (layer == DecodedLayer::Mapped && (!av_frame_get_side_data(&sw, AV_FRAME_DATA_DOVI_METADATA) ||
                                              !av_frame_get_side_data(&hw, AV_FRAME_DATA_DOVI_METADATA)))
            return "métadonnées Dolby absentes";
        // RPU propre de l'image (changement de plan, classement FEL / MEL) : présence et octets identiques.
        const AVFrameSideData *ra = av_frame_get_side_data(&sw, AV_FRAME_DATA_DOVI_RPU_BUFFER);
        const AVFrameSideData *rb = av_frame_get_side_data(&hw, AV_FRAME_DATA_DOVI_RPU_BUFFER);
        std::string difference = detail::presence_difference(ra, rb, "RPU");
        if (difference.empty() && ra && (ra->size != rb->size || std::memcmp(ra->data, rb->data, ra->size)))
            difference = "RPU différent";
        // Métadonnées effectives, héritées comprises : présence identique, champs lus par le rendu identiques.
        const AVFrameSideData *da = av_frame_get_side_data(&sw, AV_FRAME_DATA_DOVI_METADATA);
        const AVFrameSideData *db = av_frame_get_side_data(&hw, AV_FRAME_DATA_DOVI_METADATA);
        if (difference.empty()) difference = detail::presence_difference(da, db, "métadonnées Dolby");
        if (difference.empty() && da) {
            if (da->size < sizeof(AVDOVIMetadata) || db->size < sizeof(AVDOVIMetadata))
                return "métadonnées Dolby tronquées";
            const std::string field = detail::dovi_difference(*reinterpret_cast<const AVDOVIMetadata *>(da->data),
                                                              *reinterpret_cast<const AVDOVIMetadata *>(db->data));
            if (!field.empty()) difference = "métadonnées Dolby différentes (" + field + ")";
        }
        if (!difference.empty()) return difference;
    }
    const auto pixel = [](const char *plane, int x, int y, unsigned a, unsigned b) {
        return std::string("écart de pixels (plan ") + plane + ", x " + std::to_string(x) + ", y " +
               std::to_string(y) + " : logiciel " + std::to_string(a) + ", matériel " + std::to_string(b >> 6) +
               ((b & 0x3F) ? " avec bits faibles non nuls" : "") + ")";
    };
    for (int y = 0; y < h; ++y) {
        const auto *a = reinterpret_cast<const uint16_t *>(sw.data[0] + y * sw.linesize[0]);
        const auto *b = reinterpret_cast<const uint16_t *>(hw.data[0] + y * hw.linesize[0]);
        for (int x = 0; x < w; ++x)
            if (b[x] != uint16_t(a[x] << 6)) return pixel("Y", x, y, a[x], b[x]);
    }
    for (int y = 0; y < ch; ++y) {
        const auto *u = reinterpret_cast<const uint16_t *>(sw.data[1] + y * sw.linesize[1]);
        const auto *v = reinterpret_cast<const uint16_t *>(sw.data[2] + y * sw.linesize[2]);
        const auto *b = reinterpret_cast<const uint16_t *>(hw.data[1] + y * hw.linesize[1]);
        for (int x = 0; x < cw; ++x) {
            if (b[2 * x] != uint16_t(u[x] << 6)) return pixel("Cb", x, y, u[x], b[2 * x]);
            if (b[2 * x + 1] != uint16_t(v[x] << 6)) return pixel("Cr", x, y, v[x], b[2 * x + 1]);
        }
    }
    return {};
}

}  // namespace muxiveo::fel
