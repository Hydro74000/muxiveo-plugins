// Muxiveo — moteur d'interpolation RIFE v4 sur Vulkan (ncnn).
// Dérivé du chemin `process_v4` de rife-ncnn-vulkan (nihui, TNTwise — MIT),
// réécrit pour des trames YUV haute profondeur (8 à 16 bits) sans passage par
// des pixels RGB 8 bits côté CPU.

#include "engine.h"
#include "head_sharing.h"
#include "graph_fusion.h"
#include "flow_pruning.h"
#include "residual_add.h"
#include "warp_blend.h"
#include "datareader.h"
#include "modelbin.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <vector>

#include "rife_ops.h"
#include "sharpen.h"
#include "uhd.h"

#include "pack_samples.comp.hex.h"
#include "rgb_to_yuv.comp.hex.h"
#include "rife_v4_timestep.comp.hex.h"
#include "tta_accumulate.comp.hex.h"
#include "tta_flip.comp.hex.h"
#include "tta_resolve.comp.hex.h"
#include "yuv_to_rgb.comp.hex.h"
#include "net_input.comp.hex.h"
#include "trt_backend.h"
#include "mc_blend.comp.hex.h"
#include "mc_down.comp.hex.h"
#include "mc_blur.comp.hex.h"
#include "mc_filter.comp.hex.h"
#include "mc_luma.comp.hex.h"
#include "mc_median.comp.hex.h"
#include "mc_island.comp.hex.h"
#include "mc_wide_median.comp.hex.h"
#include "mc_motion.comp.hex.h"
#include "nv_flow.comp.hex.h"
#include "nv_warp.comp.hex.h"
#include "nv_splat.comp.hex.h"
#include "sel_blend.comp.hex.h"
#include "sel_firm.comp.hex.h"
#include "sel_net.comp.hex.h"
#include "zone_cells.comp.hex.h"
#include "zone_index.comp.hex.h"
#include "zone_blend.comp.hex.h"
#include "sel_pairs.comp.hex.h"
#include "sel_stats.comp.hex.h"
#include "sel_weights.comp.hex.h"
#include "mc_recon.comp.hex.h"
#include "mc_region.comp.hex.h"
#include "mc_search.comp.hex.h"

// Luminance des noyaux MC en unités de code 10 bits (plage limitée) : seuils indépendants
// de la profondeur réelle du flux.
static const float MC_LUM_SCALE = 876.f;

// Réglages de la compensation de mouvement (valeurs validées sur les bancs de motifs répétitifs).
static const float MC_LAMBDA_COARSE = 0.05f;   // pénalité de longueur, niveau 1/8 exhaustif
static const float MC_LAMBDA = 0.5f;           // cohérence avec le prédicteur, niveaux 1/4 à 1/1
static const float MC_LAMBDA_PROP = 2.f;       // passes de propagation
static const int MC_PROP_PASSES = 2;           // propagation aux niveaux grossiers (repliement de période)
static const int MC_MARGIN_FINE = 8;           // fenêtre 32×32 aux niveaux 1/1 et 1/2
static const int MC_MARGIN_COARSE = 16;        // fenêtre 48×48 aux niveaux 1/4 et 1/8
static const int MC_COARSE_RADIUS = 8;         // recherche exhaustive ±8 px au niveau 1/8
static const float MC_Q_THRESHOLD = 20.f;      // erreur bilatérale d'un pixel mal expliqué
// Motifs répétitifs (grilles de fenêtres, barreaux) : un vecteur décalé d'une période y coûte autant que le vrai.
static const int MC_COARSE_BLUR_TAPS = 7;       // lissage binomial du niveau 1/8 avant la recherche exhaustive (σ ≈ 1,2)
static const float MC_COARSE_STEP = 0.5f;       // niveau 1/8 : demi-pixel (4 px) autour des 3 meilleurs minima entiers
static const int MC_SMALL_RADIUS = 1;           // hypothèse « petit mouvement » : ±1 px au niveau 1/8 (±8 px)...
static const float MC_SMALL_REL = 0.3f;         // ...retenue si son coût ne dépasse le principal que de 30 %...
static const float MC_SMALL_ABS = 1.f;          // ...et 1 code...
static const float MC_SMALL_TEX = 15.f;         // ...sur structure contrastée (|dx| + |dy| moyen, codes)
static const float MC_SMALL_SKIP = 8.f;         // blocs dont le champ principal reste sous 8 px : hypothèse inutile
static const float MC_FINE_REL = 0.05f;         // cohérence pleine résolution : médiane 3×3 si coût +5 %...
static const float MC_FINE_ABS = 0.5f;          // ...et +0,5 code au plus
static const float MC_ISLAND_GAP = 3.f;          // îlot de période : bloc à plus de 3 px du mouvement dominant voisin...
static const float MC_ISLAND_REL[2] = {0.05f, 0.3f};   // ...ramené à celui-ci (affiné) si son coût ne dépasse le sien que de 5 %
static const float MC_ISLAND_ABS[2] = {0.5f, 1.f};     // et 0,5 code (reste d'îlot, 5 × 5 blocs : 30 % et 1 code)...
static const float MC_ISLAND_STILL = 0.175f;    // titre incrusté : jamais ramené si cette part de ses contours, immobile, s'efface
static const float MC_ISLAND_FIT = 0.4f;        // ...et reste sous 40 % de la texture (bien expliqué), sur structure contrastée
static const float MC_OUTSIDE_COST = MC_Q_THRESHOLD;   // échantillon hors de l'image : pixel mal expliqué
static const float MC_DENSITY = 0.25f;         // densité au-delà de laquelle RIFE prend la main
static const float MC_AGREE = 20.f;            // écart MC / RIFE sous lequel les deux sont moyennés
// Grands mouvements : RIFE à flux demi-résolution remplace l'hybride entre le seuil (lm_lo, px entre
// les deux sources) et 3x le seuil ; champ dilaté (vecteurs faux du flou entourés de grands vecteurs).
static const float LARGE_MOTION_SPAN = 3.f;
static const int LARGE_MOTION_RADIUS = 4;      // dilatation du champ, en blocs de 16
// Mouvement d'ensemble (médiane de la paire, en multiples du seuil) : la compensation sous-estime
// les vecteurs dans le flou d'un panoramique rapide ; RIFE demi-résolution s'impose alors partout.
static const float LARGE_MOTION_TRIGGER = 1.5f;  // amplitude (x seuil) des blocs qui déclenchent la passe
static const float LARGE_MOTION_GLOBAL_LO = 1.5f;
static const float LARGE_MOTION_GLOBAL_HI = 2.5f;
// Mouvement extrême (part des blocs, amplitude rapportée à la largeur) : le réseau sur images réduites s'y perd plus
// souvent ; passe étendue (images entières) à sa place.
static const float EXTREME_MOTION_WIDTH = 1.f / 48.f;
static const float EXTREME_MOTION_SHARE = 0.05f;
static const float EXTREME_MOTION_MIN_PX = 64.f;   // choix par zone : plancher du déplacement extrême d'un bloc (1080p et moins)

DEFINE_LAYER_CREATOR(Warp)

static FILE* open_binary(const std::filesystem::path& path)
{
#if _WIN32
    return _wfopen(path.c_str(), L"rb");
#else
    return fopen(path.c_str(), "rb");
#endif
}

RifeEngine::RifeEngine()
    : vkdev(0), blob_vkallocator(0), staging_vkallocator(0),
      pipeline_yuv_to_rgb(0), pipeline_rgb_to_yuv(0), pipeline_pack(0), pipeline_timestep(0),
      pipeline_tta_flip(0), pipeline_tta_accumulate(0), pipeline_tta_resolve(0),
      pipeline_mc_luma(0), pipeline_mc_down(0), pipeline_mc_search(0), pipeline_mc_median(0),
      pipeline_mc_recon(0), pipeline_mc_filter(0), pipeline_mc_region(0), pipeline_mc_blend(0), pipeline_mc_motion(0),
      pipeline_net_input(0),
      engine_mode(InterpEngine::Rife), lw{0, 0, 0, 0}, lh{0, 0, 0, 0},
      padding(32), w_padded(0), h_padded(0), words(0), pack_dispatch_w(0), tta(1)
{

}

RifeEngine::~RifeEngine()
{
    delete pipeline_yuv_to_rgb;
    delete pipeline_rgb_to_yuv;
    delete pipeline_pack;
    delete pipeline_timestep;
    delete pipeline_tta_flip;
    delete pipeline_tta_accumulate;
    delete pipeline_tta_resolve;
    delete pipeline_mc_luma;
    delete pipeline_mc_down;
    delete pipeline_mc_blur;
    delete pipeline_mc_search;
    delete pipeline_mc_median;
    delete pipeline_mc_wide_median;
    delete pipeline_mc_island;
    delete pipeline_mc_recon;
    delete pipeline_mc_filter;
    delete pipeline_mc_region;
    delete pipeline_mc_blend;
    delete pipeline_mc_motion;
    delete pipeline_nv_flow;
    delete pipeline_nv_warp;
    delete pipeline_nv_splat;
    delete pipeline_sel_stats;
    delete pipeline_sel_pairs;
    delete pipeline_sel_net;
    delete pipeline_zone_cells;
    delete pipeline_zone_index;
    delete pipeline_zone_blend;
    zone_net.clear();
    delete pipeline_sel_firm;
    delete pipeline_sel_weights;
    delete pipeline_sel_blend;
    delete pipeline_net_input;
    dummy.release();
    hints_gpu.release();
    cached_field.release();
    sel_models.release();
    sel_net_values.release();
    dense_f_gpu.release();
    dense_b_gpu.release();
    dense_inc_cache.release();
    dense_maps_cache.release();
    sel_source_stats.release();
    sel_source_pairs.release();
    head_cache[0].release();
    head_cache[1].release();
    head_cache[2].release();

    flownet.clear();
    flownet_lm.clear();
    flownet_extreme.clear();

    out_ring.clear();
    delete out_alloc;
    in_ring.clear();
    delete in_alloc;
    if (vkdev)
    {
        delete blob_vkallocator;
        if (staging_vkallocator)
            vkdev->reclaim_staging_allocator(staging_vkallocator);
    }
}

bool RifeEngine::enable_input_ring(int slots, std::string& error)
{
    in_ring.clear();
    delete in_alloc;
    in_alloc = new ncnn::VkStagingAllocator(vkdev);
    for (int i = 0; i < slots; i++)
    {
        ncnn::VkMat m;
        m.create(words, (size_t)4u, 1, in_alloc);
        if (m.empty() || !m.mapped_ptr())
        {
            in_ring.clear();
            delete in_alloc;
            in_alloc = nullptr;
            error = "allocation de l'anneau d'entrée impossible";
            return false;
        }
        in_ring.push_back(m);
    }
    return true;
}

bool RifeEngine::upload_slot(int slot, GpuFrame& out, std::string& error, int sharp_slot)
{
    return upload_impl(nullptr, slot, out, error, sharp_slot);
}

bool RifeEngine::enable_output_ring(int slots, std::string& error)
{
    out_ring.clear();
    delete out_alloc;
    out_alloc = new ncnn::VkStagingAllocator(vkdev);
    for (int i = 0; i < slots; i++)
    {
        ncnn::VkMat m;
        m.create(words, (size_t)4u, 1, out_alloc);
        if (m.empty() || !m.mapped_ptr())
        {
            out_ring.clear();
            delete out_alloc;
            out_alloc = nullptr;
            error = "allocation de l'anneau de sortie impossible";
            return false;
        }
        out_ring.push_back(m);
    }
    return true;
}

bool RifeEngine::init(int gpu_index, bool fp32, int num_threads, std::string& error)
{
    const int gpu_count = ncnn::get_gpu_count();
    if (gpu_count <= 0)
    {
        error = "aucun périphérique Vulkan disponible";
        return false;
    }
    if (gpu_index < 0)
        gpu_index = ncnn::get_default_gpu_index();
    if (gpu_index >= gpu_count)
    {
        error = "index GPU hors limites (" + std::to_string(gpu_index) + " / " + std::to_string(gpu_count) + ")";
        return false;
    }

    gpu = gpu_index;
    vkdev = ncnn::get_gpu_device(gpu_index);
    if (!vkdev)
    {
        error = "initialisation du périphérique Vulkan impossible";
        return false;
    }

    const bool fp16 = !fp32 && vkdev->info.support_fp16_storage();

    opt = ncnn::Option();
    opt.num_threads = std::max(1, num_threads);
    opt.use_vulkan_compute = true;
    opt.use_fp16_packed = fp16;
    opt.use_fp16_storage = fp16;
    opt.use_fp16_arithmetic = false;
    opt.use_int8_storage = false;

    blob_vkallocator = new TrackedBlobAllocator(vkdev);
    staging_vkallocator = vkdev->acquire_staging_allocator();
    return true;
}

// Deux décodages du même instantané, sans seconde lecture disque. Pas de référence
// vers ces octets : les tenseurs natifs conservent leurs propres allocations.
class HeadModelReader : public ncnn::DataReader
{
public:
    explicit HeadModelReader(const std::vector<unsigned char>& bytes) : bytes(bytes) {}
    size_t read(void* output, size_t size) const override
    {
        const size_t available = std::min(size, bytes.size() - cursor);
        if (available) std::memcpy(output, bytes.data() + cursor, available);
        cursor += available;
        return available;
    }
private:
    const std::vector<unsigned char>& bytes;
    mutable size_t cursor = 0;
};

// Couches propres au moteur : même table pour les réseaux et pour --capabilities.
struct CustomLayer { const char* name; ncnn::layer_creator_func create; };
static const CustomLayer CUSTOM_LAYERS[] = {
    {"rife.Warp", Warp_layer_creator}, {"rife.AddRelu", AddRelu_layer_creator}, {"mvo.WarpBlend", WarpBlend_layer_creator},
    {"mvo.Clamp", Clamp_layer_creator}};

std::vector<std::string> RifeEngine::custom_layers()
{
    std::vector<std::string> names;
    for (const CustomLayer& layer : CUSTOM_LAYERS)
        names.push_back(layer.name);
    return names;
}

static const ncnn::Layer* find_warp_blend(const ncnn::Net& net)
{
    for (const ncnn::Layer* layer : net.layers())
        if (layer->type == "mvo.WarpBlend")
            return layer;
    return nullptr;
}

// Fin séparable du réseau chargé (flux et masque lus à part, appliqués à d'autres images), nulle sinon : modèle sans
// mvo.WarpBlend, dont flux et masque ne font qu'un tenseur, ou qui retouche encore l'image ensuite.
static const ncnn::Layer* final_blend(const ncnn::Net& net)
{
    const ncnn::Layer* layer = find_warp_blend(net);
    return layer && layer->bottoms.size() == 4 && net.blobs()[layer->tops[0]].name == "out0" ? layer : nullptr;
}

// Même question sur le texte du graphe, avant chargement.
static bool has_separable_ending(const std::string& param)
{
    const size_t at = param.find("\nmvo.WarpBlend ");
    if (at == std::string::npos)
        return false;
    std::istringstream line(param.substr(at + 1, param.find('\n', at + 1) - at - 1));
    std::string type, name, blob;
    int bottoms = 0, tops = 0;
    if (!(line >> type >> name >> bottoms >> tops) || bottoms != 4 || tops != 1)
        return false;
    for (int i = 0; i < bottoms + tops; i++)
        line >> blob;
    return blob == "out0";
}

// Réseau RIFE v4 (param + poids) ; uhd : flux à demi-résolution, graphe réécrit, sauf si `halved` est fourni et le
// modèle à fin séparée (vrai : graphe d'origine, à exécuter sur des images réduites).
static bool load_flownet(ncnn::Net& net, const ncnn::Option& opt, ncnn::VulkanDevice* vkdev,
                         const std::filesystem::path& dir, bool uhd, bool check_shared,
                         bool& shared_heads, bool* halved, ModelFingerprint* fingerprint, std::string& error,
                         const std::string& stem = "flownet")
{
    shared_heads = false;
    net.opt = opt;
    net.set_vulkan_device(vkdev);
    for (const CustomLayer& layer : CUSTOM_LAYERS)
        net.register_custom_layer(layer.name, layer.create);

    const std::filesystem::path param_path = dir / (stem + ".param");
    const std::filesystem::path model_path = dir / (stem + ".bin");

    FILE* fp = open_binary(param_path);
    if (!fp)
    {
        error = "modèle introuvable : " + param_path.u8string();
        return false;
    }
    std::string param;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0)
        param.append(buf, n);
    fclose(fp);
    fp = open_binary(model_path);
    if (!fp)
    {
        error = "poids introuvables : " + model_path.u8string();
        return false;
    }
    std::vector<unsigned char> bytes;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0)
        bytes.insert(bytes.end(), buf, buf + n);
    const bool read_failed = ferror(fp) != 0;
    fclose(fp);
    if (read_failed)
    {
        error = "lecture des poids impossible : " + model_path.u8string();
        return false;
    }
    if (fingerprint)
        *fingerprint = {sha256_hex(param.data(), param.size()), sha256_hex(bytes.data(), bytes.size())};
    // Le graphe et les poids restent ceux du fichier si la preuve de non-usage,
    // la disposition des poids ou la consommation complète du binaire échouent.
    std::string pruned_param;
    std::vector<unsigned char> pruned_weights;
    if (prune_unused_flow(param, bytes, pruned_param, pruned_weights) > 0)
    {
        param.swap(pruned_param);
        bytes.swap(pruned_weights);
    }
    if (halved)
        *halved = uhd && has_separable_ending(param);
    if (uhd && !(halved && *halved))
    {
        std::string rewritten;
        if (!make_uhd_param(param, rewritten, error))
        {
            error = "mode UHD : " + error + " (" + param_path.u8string() + ")";
            return false;
        }
        param.swap(rewritten);
    }
    std::string reordered, fused;
    if (reorder_copies(param, reordered) > 0)
        param.swap(reordered);
    if (fuse_residual_activations(param, fused) > 0)
        param.swap(fused);
    int ret = net.load_param_mem(param.c_str());
    if (ret != 0)
    {
        error = stem + ".param invalide : " + param_path.u8string();
        return false;
    }

    HeadSharingProof proof(param);
    int count, type;
    if (check_shared && proof.next_load(count, type))
    {
        HeadModelReader observed(bytes);
        ncnn::ModelBinFromDataReader weights(observed);
        do
        {
            const ncnn::Mat tensor = weights.load(count, type);
            proof.observe(count, type, tensor.data, tensor.total() * tensor.elemsize);
        } while (proof.next_load(count, type));
        HeadModelReader native(bytes);
        ret = net.load_model(native);
        shared_heads = ret == 0 && proof.equivalent();
    }
    else
    {
        HeadModelReader native(bytes);
        ret = net.load_model(native);
    }
    if (ret != 0)
    {
        error = stem + ".bin invalide : " + model_path.u8string();
        return false;
    }

    const std::vector<const char*>& inputs = net.input_names();
    const bool has_timestep = std::any_of(inputs.begin(), inputs.end(), [](const char* n) { return strcmp(n, "in2") == 0; });
    if (!has_timestep)
    {
        error = "modèle RIFE v4 requis (entrée in2 absente) : " + dir.u8string();
        return false;
    }
    return true;
}

bool RifeEngine::load_model(const std::filesystem::path& dir, int _padding, bool uhd, std::string& error)
{
    padding = std::max(1, _padding);
    half_flow = uhd;
    bool shared = false;
    if (!load_flownet(flownet, opt, vkdev, dir, uhd, feature_cache_on, shared, &halved_input,
                       fingerprints_on ? &fingerprints[0] : nullptr, error))
        return false;
    fine_warp = find_warp_blend(flownet) != nullptr;
    separable_ending = final_blend(flownet) != nullptr;
    identify_head_blobs(flownet, 0);
    head_cache[0].shared = shared && head_cache[0].blob[0] >= 0 && head_cache[0].blob[1] >= 0;
    // même graphe sur images réduites : têtes d'une autre taille, gardées à part
    std::copy(head_cache[0].blob, head_cache[0].blob + 2, head_cache[2].blob);
    head_cache[2].shared = head_cache[0].shared;
    return true;
}

bool RifeEngine::load_large_motion_model(const std::filesystem::path& dir, std::string& error)
{
    bool shared = false;
    lm_loaded = load_flownet(flownet_lm, opt, vkdev, dir, true, feature_cache_on, shared, nullptr,
                             fingerprints_on ? &fingerprints[1] : nullptr, error);
    if (!lm_loaded)
        flownet_lm.clear();
    else
    {
        identify_head_blobs(flownet_lm, 1);
        head_cache[1].shared = shared && head_cache[1].blob[0] >= 0 && head_cache[1].blob[1] >= 0;
    }
    return lm_loaded;
}

bool RifeEngine::load_extreme_motion_model(const std::filesystem::path& dir, std::string& error)
{
    bool shared = false, halved = false;
    if (w_padded <= 64)
    {
        // Images réduites aussi larges que l'original une fois complétées : la fin de réseau ne les distinguerait plus.
        error = "image trop étroite";
        return false;
    }
    zoned = load_flownet(flownet_extreme, opt, vkdev, dir, true, false, shared, &halved, fingerprints_on ? &fingerprints[2] : nullptr,
                         error, "extreme");
    if (zoned && !(halved && final_blend(flownet_lm)))
    {
        error = "fin de réseau séparée requise";
        zoned = false;
    }
    if (zoned)
    {
        zone_net.opt = opt;
        zone_net.set_vulkan_device(vkdev);
        FILE* param = open_binary(dir / "zone.param");
        FILE* weights = param ? open_binary(dir / "zone.bin") : nullptr;
        zoned = weights && zone_net.load_param(param) == 0 && zone_net.load_model(weights) == 0;
        if (param)
            fclose(param);
        if (weights)
            fclose(weights);
        if (!zoned)
            error = "réseau de choix par zone illisible";
    }
    if (zoned)
    {
        pipeline_zone_cells = make_pipeline(zone_cells_comp_data, sizeof(zone_cells_comp_data), 8, 8, 1);
        pipeline_zone_index = make_pipeline(zone_index_comp_data, sizeof(zone_index_comp_data), 8, 8, 1);
        pipeline_zone_blend = make_pipeline(zone_blend_comp_data, sizeof(zone_blend_comp_data), 8, 8, 1);
        zoned = pipeline_zone_cells && pipeline_zone_index && pipeline_zone_blend;
        if (!zoned)
            error = "compilation des shaders du choix par zone impossible";
    }
    if (!zoned)
    {
        flownet_extreme.clear();
        zone_net.clear();
    }
    return zoned;
}

void RifeEngine::identify_head_blobs(ncnn::Net& net, int role)
{
    HeadCache& cached = head_cache[role];
    cached.release();
    cached.blob[0] = cached.blob[1] = -1;
    cached.warmed = false;
    cached.shared = false;
    const auto& blobs = net.blobs();
    const auto& layers = net.layers();
    // Vérifier les dépendances du graphe, pas seulement le nom du modèle : ces deux
    // sorties ne doivent dépendre que de leur source, jamais de in2 ou de l'autre image.
    for (int side = 0; side < 2; side++)
    {
        const char* name = side == 0 ? "154" : "166";
        const char* source = side == 0 ? "in0" : "in1";
        int found = -1;
        for (size_t i = 0; i < blobs.size(); i++)
            if (blobs[i].name == name)
                found = (int)i;
        if (found < 0)
            return;
        std::vector<int> pending{found};
        std::vector<bool> visited(blobs.size(), false);
        int conv = 0, deconv = 0;
        bool reached_source = false;
        while (!pending.empty())
        {
            const int i = pending.back();
            pending.pop_back();
            if (i < 0 || i >= (int)blobs.size())
                return;
            if (visited[i])
                continue;
            visited[i] = true;
            if (blobs[i].name == source)
            {
                reached_source = true;
                continue;
            }
            const int producer = blobs[i].producer;
            if (producer < 0 || producer >= (int)layers.size())
                return;
            const ncnn::Layer* layer = layers[producer];
            if (layer->type == "Convolution")
                conv++;
            else if (layer->type == "Deconvolution")
                deconv++;
            else if (layer->type != "Crop" && layer->type != "Split" && layer->type != "mvo.Clamp")
                return;
            pending.insert(pending.end(), layer->bottoms.begin(), layer->bottoms.end());
        }
        if (!reached_source || conv != 3 || deconv != 1)
            return;
        cached.blob[side] = found;
    }
}

ncnn::Pipeline* RifeEngine::make_pipeline(const char* comp_data, int comp_size, int lx, int ly, int lz)
{
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(comp_data, comp_size, opt, spirv) != 0)
        return 0;

    ncnn::Pipeline* pipeline = new ncnn::Pipeline(vkdev);
    pipeline->set_optimal_local_size_xyz(lx, ly, lz);
    if (pipeline->create(spirv.data(), spirv.size() * 4, std::vector<ncnn::vk_specialization_type>()) != 0)
    {
        delete pipeline;
        return 0;
    }
    return pipeline;
}

bool RifeEngine::configure(const FrameFormat& _fmt, const ColorParams& _color, std::string& error)
{
    fmt = _fmt;
    color = _color;
    head_cache[0].release();
    head_cache[1].release();
    head_cache[2].release();
    head_cache[0].warmed = head_cache[1].warmed = head_cache[2].warmed = false;
    trt_inputs[0] = {};
    trt_inputs[1] = {};
    trt_inputs[2] = {};
    dense_inc_cache.release();
    dense_maps_cache.release();
    sel_source_stats.release();
    sel_source_pairs.release();

    // Padding fourni par l'utilisateur : calcul en 64 bits avant conversion
    // vers les dimensions int de ncnn et les index des shaders.
    const int64_t padded_w = ((int64_t)fmt.width + padding - 1) / padding * padding;
    const int64_t padded_h = ((int64_t)fmt.height + padding - 1) / padding * padding;
    if (padded_w > INT32_MAX || padded_h > INT32_MAX
            || padded_w * padded_h > Y4M_MAX_LUMA_SAMPLES)
    {
        error = "dimensions après padding hors limites du moteur";
        return false;
    }
    w_padded = (int)padded_w;
    h_padded = (int)padded_h;
    words = (int)(fmt.padded_frame_bytes() / 4);
    pack_dispatch_w = std::min(words, 8192);

    pipeline_yuv_to_rgb = make_pipeline(yuv_to_rgb_comp_data, sizeof(yuv_to_rgb_comp_data), 8, 8, 1);
    pipeline_rgb_to_yuv = make_pipeline(rgb_to_yuv_comp_data, sizeof(rgb_to_yuv_comp_data), 8, 8, 1);
    pipeline_pack = make_pipeline(pack_samples_comp_data, sizeof(pack_samples_comp_data), 64, 4, 1);
    pipeline_timestep = make_pipeline(rife_v4_timestep_comp_data, sizeof(rife_v4_timestep_comp_data), 8, 8, 1);

    if (!pipeline_yuv_to_rgb || !pipeline_rgb_to_yuv || !pipeline_pack || !pipeline_timestep)
    {
        error = "compilation des shaders de conversion impossible";
        return false;
    }
    if (tta > 1)
    {
        pipeline_tta_flip = make_pipeline(tta_flip_comp_data, sizeof(tta_flip_comp_data), 8, 8, 1);
        pipeline_tta_accumulate = make_pipeline(tta_accumulate_comp_data, sizeof(tta_accumulate_comp_data), 8, 8, 1);
        pipeline_tta_resolve = make_pipeline(tta_resolve_comp_data, sizeof(tta_resolve_comp_data), 8, 8, 1);
    }
    if (tta > 1 && (!pipeline_tta_flip || !pipeline_tta_accumulate || !pipeline_tta_resolve))
    {
        error = "compilation des shaders TTA impossible";
        return false;
    }
    // copie vers les tampons partagés du plugin TensorRT (utilisée seulement s'il est actif)
    pipeline_net_input = make_pipeline(net_input_comp_data, sizeof(net_input_comp_data), 8, 8, 1);
    if (!pipeline_net_input)
    {
        error = "compilation du shader de copie TensorRT impossible";
        return false;
    }
    if (engine_mode != InterpEngine::Rife)
    {
        pipeline_mc_luma = make_pipeline(mc_luma_comp_data, sizeof(mc_luma_comp_data), 8, 8, 1);
        pipeline_mc_down = make_pipeline(mc_down_comp_data, sizeof(mc_down_comp_data), 8, 8, 1);
        pipeline_mc_blur = make_pipeline(mc_blur_comp_data, sizeof(mc_blur_comp_data), 8, 8, 1);
        pipeline_mc_search = make_pipeline(mc_search_comp_data, sizeof(mc_search_comp_data), 16, 16, 1);
        pipeline_mc_median = make_pipeline(mc_median_comp_data, sizeof(mc_median_comp_data), 8, 8, 1);
        pipeline_mc_wide_median = make_pipeline(mc_wide_median_comp_data, sizeof(mc_wide_median_comp_data), 8, 8, 1);
        pipeline_mc_island = make_pipeline(mc_island_comp_data, sizeof(mc_island_comp_data), 16, 16, 1);
        pipeline_mc_recon = make_pipeline(mc_recon_comp_data, sizeof(mc_recon_comp_data), 8, 8, 1);
        pipeline_mc_filter = make_pipeline(mc_filter_comp_data, sizeof(mc_filter_comp_data), 8, 8, 1);
        pipeline_mc_region = make_pipeline(mc_region_comp_data, sizeof(mc_region_comp_data), 64, 1, 1);
        pipeline_mc_blend = make_pipeline(mc_blend_comp_data, sizeof(mc_blend_comp_data), 8, 8, 1);
        pipeline_mc_motion = make_pipeline(mc_motion_comp_data, sizeof(mc_motion_comp_data), 8, 8, 1);
        pipeline_nv_flow = make_pipeline(nv_flow_comp_data, sizeof(nv_flow_comp_data), 8, 8, 1);
        pipeline_nv_warp = make_pipeline(nv_warp_comp_data, sizeof(nv_warp_comp_data), 8, 8, 1);
        pipeline_nv_splat = make_pipeline(nv_splat_comp_data, sizeof(nv_splat_comp_data), 16, 16, 1);
        pipeline_sel_stats = make_pipeline(sel_stats_comp_data, sizeof(sel_stats_comp_data), 16, 16, 1);
        pipeline_sel_weights = make_pipeline(sel_weights_comp_data, sizeof(sel_weights_comp_data), 8, 8, 1);
        if (!sel_network.values.empty())
        {
            pipeline_sel_pairs = make_pipeline(sel_pairs_comp_data, sizeof(sel_pairs_comp_data), 16, 16, 1);
            pipeline_sel_net = make_pipeline(sel_net_comp_data, sizeof(sel_net_comp_data), 8, 8, 1);
            pipeline_sel_firm = make_pipeline(sel_firm_comp_data, sizeof(sel_firm_comp_data), 8, 8, 1);
        }
        pipeline_sel_blend = make_pipeline(sel_blend_comp_data, sizeof(sel_blend_comp_data), 8, 8, 1);
        if (!pipeline_mc_luma || !pipeline_mc_down || !pipeline_mc_blur || !pipeline_mc_search || !pipeline_mc_median || !pipeline_mc_wide_median
                || !pipeline_mc_island
                || !pipeline_mc_recon || !pipeline_mc_filter || !pipeline_mc_region || !pipeline_mc_blend
                || !pipeline_mc_motion || !pipeline_nv_flow || !pipeline_nv_warp || !pipeline_nv_splat || !pipeline_sel_stats
                || !pipeline_sel_weights || !pipeline_sel_blend
                || (!sel_network.values.empty() && (!pipeline_sel_pairs || !pipeline_sel_net || !pipeline_sel_firm)))
        {
            error = "compilation des shaders de compensation de mouvement impossible";
            return false;
        }
        lw[0] = w_padded;
        lh[0] = h_padded;
        for (int l = 1; l < 4; l++)
        {
            lw[l] = (lw[l - 1] + 1) / 2;
            lh[l] = (lh[l - 1] + 1) / 2;
        }
        dummy.create(4, (size_t)4u, 1, blob_vkallocator);
        if (dummy.empty())
        {
            error = "allocation mémoire GPU impossible (MC)";
            return false;
        }
        if (selector() && !upload_selector_models(error))
            return false;
    }
    return true;
}

uint32_t RifeEngine::vendor_id() const
{
    return vkdev ? vkdev->info.vendor_id() : 0;
}

static int median_of(int* v, int n, int rank)
{
    std::nth_element(v, v + rank, v + n);
    return v[rank];
}

// Huit médianes de seize valeurs à la fois (une par colonne) : réseau de tri de Batcher, vectorisé par le compilateur.
static void sort16x8(int16_t v[16][8])
{
    static const std::vector<std::pair<int, int>> exchanges = [] {
        std::vector<std::pair<int, int>> e;
        for (int p = 1; p < 16; p *= 2)
            for (int k = p; k >= 1; k /= 2)
                for (int j = k % p; j + k < 16; j += 2 * k)
                    for (int i = 0; i < k && i + j + k < 16; i++)
                        if ((i + j) / (2 * p) == (i + j + k) / (2 * p))
                            e.emplace_back(i + j, i + j + k);
        return e;
    }();
    for (const auto& [a, b] : exchanges)
        for (int l = 0; l < 8; l++)
        {
            const int16_t lo = std::min(v[a][l], v[b][l]);
            const int16_t hi = std::max(v[a][l], v[b][l]);
            v[a][l] = lo;
            v[b][l] = hi;
        }
}

void RifeEngine::set_flow_hints(const int16_t* fwd, const int16_t* bwd, int gw, int gh, int grid, float vscale)
{
    compute_flow_hints(fwd, bwd, gw, gh, grid, vscale, hints_host);
    hints_dirty = true;
}

void RifeEngine::compute_flow_hints(const int16_t* fwd, const int16_t* bwd, int gw, int gh, int grid, float vscale,
                                    std::vector<float>& out) const
{
    // grid : taille de cellule en pixels pleine résolution ; vscale : facteur des vecteurs
    const int bw = (lw[0] + 15) / 16;
    const int bh = (lh[0] + 15) / 16;
    const int cells = std::max(1, 16 / grid);
    out.assign((size_t)bw * bh * 4, 0.f);
    // Médiane supérieure (rang n / 2) des vecteurs du bloc ; sens retour pris en opposé, donc rang symétrique.
    const auto store = [&](int bx, int by, int channel, int value) {
        out[((size_t)by * bw + bx) * 4 + channel] = (channel < 2 ? vscale : -vscale) * (float)value / 32.f;
    };
    std::vector<int> v((size_t)cells * cells);
    for (int by = 0; by < bh; by++)
    {
        int bx = 0;
        if (cells == 4 && (by + 1) * 4 <= gh)
            for (; bx + 8 <= bw && (bx + 8) * 4 <= gw; bx += 8)
                for (int channel = 0; channel < 4; channel++)
                {
                    const int16_t* from = (channel < 2 ? fwd : bwd) + ((size_t)by * 4 * gw + bx * 4) * 2 + channel % 2;
                    int16_t m[16][8];
                    for (int j = 0; j < 4; j++)
                        for (int l = 0; l < 8; l++)
                            for (int i = 0; i < 4; i++)
                                m[4 * j + i][l] = from[((size_t)j * gw + 4 * l + i) * 2];
                    sort16x8(m);
                    for (int l = 0; l < 8; l++)
                        store(bx + l, by, channel, m[channel < 2 ? 8 : 7][l]);
                }
        for (; bx < bw; bx++)
        {
            const int y0 = by * cells, y1 = std::min(gh, y0 + cells), x0 = bx * cells, x1 = std::min(gw, x0 + cells);
            const int n = std::max(0, y1 - y0) * std::max(0, x1 - x0);
            for (int channel = 0; n > 0 && channel < 4; channel++)   // bloc entièrement dans le padding : vecteur nul
            {
                const int16_t* from = (channel < 2 ? fwd : bwd) + channel % 2;
                int k = 0;
                for (int y = y0; y < y1; y++)
                    for (int x = x0; x < x1; x++)
                        v[k++] = from[((size_t)y * gw + x) * 2];
                store(bx, by, channel, median_of(v.data(), n, channel < 2 ? n / 2 : n - 1 - n / 2));
            }
        }
    }
}

ncnn::VkMat RifeEngine::float_mat(int n)
{
    ncnn::VkMat m;
    m.create(n, (size_t)4u, 1, blob_vkallocator);
    return m;
}

void RifeEngine::record_filter(ncnn::VkCompute& cmd, const ncnn::VkMat& src, ncnn::VkMat& dst, int r, int axis, int op,
                               int threshold, float thr)
{
    std::vector<ncnn::VkMat> bindings(2);
    bindings[0] = src;
    bindings[1] = dst;
    std::vector<ncnn::vk_constant_type> constants(7);
    constants[0].i = w_padded;
    constants[1].i = h_padded;
    constants[2].i = r;
    constants[3].i = axis;
    constants[4].i = op;
    constants[5].i = threshold;
    constants[6].f = thr;
    ncnn::VkMat dispatcher;
    dispatcher.w = w_padded;
    dispatcher.h = h_padded;
    dispatcher.c = 1;
    cmd.record_pipeline(pipeline_mc_filter, bindings, constants, dispatcher);
}

// Compensation de mouvement : pyramide bilatérale par blocs de 16 (1/8 → 1/1), reconstruction
// recouvrante, puis, en mode hybride, choix par région entre MC et RIFE (rife non vide).
bool RifeEngine::record_mc(ncnn::VkCompute& cmd, const GpuFrame& a, const GpuFrame& b, float t, const ncnn::VkMat& rife,
                           ncnn::VkMat& out, std::string& error, const ncnn::VkMat* ref)
{
    const int plane = w_padded * h_padded;
    // Champ unique par paire : recherche au milieu de la paire (t = 0,5), réutilisée pour toutes
    // les positions t (un tiers des recherches évité en 24 → 60, qualité égale aux bancs).
    const bool reuse = !cached_field.empty() && a.id == cache_a && b.id == cache_b;
    ncnn::VkMat field[4];
    ncnn::VkMat main_field;
    ncnn::VkMat main_fields[4];   // champ principal de chaque niveau (passe 1 : blocs déjà en petit mouvement recopiés)
    // constantes communes des passes de recherche : erreur d'un échantillon hors image, texture minimale de l'autre
    // hypothèse (arbitrage)
    auto set_search_constants = [&](std::vector<ncnn::vk_constant_type>& c, float alt_tex) {
        c[17].f = MC_OUTSIDE_COST;
        c[18].f = alt_tex;
        c[19].f = 0.f;
    };
    if (reuse)
        field[0] = cached_field;
    // passe 0 : champ principal (recherche ±MC_COARSE_RADIUS, vecteurs NVOF) ; passe 1 : hypothèse « petit
    // mouvement » (±MC_SMALL_RADIUS au niveau 1/8), arbitrée bloc par bloc plus bas
    for (int pass = 0; pass < 2 && !reuse; pass++)
    for (int l = 3; l >= 0; l--)
    {
        const int bw = (lw[l] + 15) / 16;
        const int bh = (lh[l] + 15) / 16;
        const int iw = (fmt.width + (1 << l) - 1) >> l;
        const int ih = (fmt.height + (1 << l) - 1) >> l;
        ncnn::VkMat raw = float_mat(bw * bh * 2);
        if (raw.empty())
        {
            error = "allocation mémoire GPU impossible (vecteurs)";
            return false;
        }
        const bool coarse = l == 3;
        std::vector<ncnn::VkMat> bindings(5);
        bindings[0] = a.lum[l];
        bindings[1] = b.lum[l];
        bindings[2] = coarse ? dummy : field[l + 1];
        bindings[3] = raw;
        const bool hinted = pass == 0 && l == 0 && !hints_host.empty() && (int)hints_host.size() == bw * bh * 4;
        if (hinted && hints_dirty)
        {
            ncnn::Option o = opt;
            o.blob_vkallocator = blob_vkallocator;
            o.workspace_vkallocator = blob_vkallocator;
            o.staging_vkallocator = staging_vkallocator;
            ncnn::Mat host((int)hints_host.size(), (void*)hints_host.data(), (size_t)4u, 1);
            cmd.record_clone(host, hints_gpu, o);
            hints_dirty = false;
        }
        bindings[4] = hinted ? hints_gpu : (pass == 1 ? main_fields[l] : dummy);
        std::vector<ncnn::vk_constant_type> constants(20);
        constants[0].i = lw[l];
        constants[1].i = lh[l];
        constants[2].i = iw;
        constants[3].i = ih;
        constants[4].i = bw;
        constants[5].i = bh;
        constants[6].i = coarse ? 1 : (lw[l + 1] + 15) / 16;
        constants[7].i = coarse ? 1 : (lh[l + 1] + 15) / 16;
        constants[8].i = coarse ? 0 : 1;
        constants[9].i = pass == 0 ? MC_COARSE_RADIUS : MC_SMALL_RADIUS;
        constants[10].i = l == 0 ? 1 : 0;
        constants[11].i = hinted ? 2 : 0;
        constants[12].f = coarse ? MC_LAMBDA_COARSE : MC_LAMBDA;
        constants[13].f = 0.5f;
        constants[14].i = l <= 1 ? MC_MARGIN_FINE : MC_MARGIN_COARSE;
        constants[15].f = mc_hint_penalty;
        constants[16].f = MC_COARSE_STEP;
        set_search_constants(constants, 0.f);
        if (pass == 1)
        {
            constants[18].f = l == 0 ? MC_SMALL_TEX : 0.f;   // blocs que l'arbitrage écartera de toute façon
            constants[19].f = MC_SMALL_SKIP / (float)(1 << l);
        }
        ncnn::VkMat dispatcher;
        dispatcher.w = bw * 16;
        dispatcher.h = bh * 16;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_mc_search, bindings, constants, dispatcher);

        if (l == 0)
        {
            field[l] = raw;
            if (pass == 0)
            {
                main_field = raw;
                main_fields[l] = raw;
            }
            continue;
        }
        // niveaux grossiers : médiane 3×3, puis passes de propagation (voisins du même niveau,
        // prédicteur = médiane) qui corrigent les régions prises sur une mauvaise période d'un
        // motif répétitif
        field[l] = float_mat(bw * bh * 2);
        {
            std::vector<ncnn::VkMat> mb(2);
            mb[0] = raw;
            mb[1] = field[l];
            std::vector<ncnn::vk_constant_type> mc(2);
            mc[0].i = bw;
            mc[1].i = bh;
            ncnn::VkMat md;
            md.w = bw;
            md.h = bh;
            md.c = 1;
            cmd.record_pipeline(pipeline_mc_median, mb, mc, md);
        }
        for (int it = 0; it < MC_PROP_PASSES; it++)
        {
            ncnn::VkMat next = float_mat(bw * bh * 2);
            if (field[l].empty() || next.empty())
            {
                error = "allocation mémoire GPU impossible (vecteurs)";
                return false;
            }
            std::vector<ncnn::VkMat> pb(5);
            pb[0] = a.lum[l];
            pb[1] = b.lum[l];
            pb[2] = field[l];
            pb[3] = next;
            pb[4] = pass == 1 ? main_fields[l] : dummy;
            std::vector<ncnn::vk_constant_type> pc = constants;
            pc[6].i = bw;
            pc[7].i = bh;
            pc[8].i = 2;
            pc[11].i = 0;
            pc[12].f = MC_LAMBDA_PROP;
            cmd.record_pipeline(pipeline_mc_search, pb, pc, dispatcher);
            field[l] = next;
        }
        if (pass == 0)
            main_fields[l] = field[l];
    }

    if (!reuse)
    {
        // Motif répétitif : un vecteur décalé d'une période coûte autant que le vrai. Hypothèse « petit mouvement »
        // retenue si son coût bilatéral ne dépasse celui du champ principal que de MC_SMALL_REL (relatif) et
        // MC_SMALL_ABS (codes) ; sinon champ principal.
        const int bw = (lw[0] + 15) / 16;
        const int bh = (lh[0] + 15) / 16;
        ncnn::VkMat chosen = float_mat(bw * bh * 2);
        if (chosen.empty())
        {
            error = "allocation mémoire GPU impossible (vecteurs)";
            return false;
        }
        std::vector<ncnn::VkMat> ab(5);
        ab[0] = a.lum[0];
        ab[1] = b.lum[0];
        ab[2] = main_field;
        ab[3] = chosen;
        ab[4] = field[0];
        std::vector<ncnn::vk_constant_type> ac(20);
        ac[0].i = lw[0];
        ac[1].i = lh[0];
        ac[2].i = fmt.width;
        ac[3].i = fmt.height;
        ac[4].i = bw;
        ac[5].i = bh;
        ac[6].i = bw;
        ac[7].i = bh;
        ac[8].i = 3;
        ac[9].i = 0;
        ac[10].i = 1;
        ac[11].i = 1;
        ac[12].f = MC_SMALL_REL;
        ac[13].f = 0.5f;
        ac[14].i = MC_MARGIN_FINE;
        ac[15].f = MC_SMALL_ABS;
        ac[16].f = MC_COARSE_STEP;
        set_search_constants(ac, MC_SMALL_TEX);
        ncnn::VkMat ad;
        ad.w = bw * 16;
        ad.h = bh * 16;
        ad.c = 1;
        cmd.record_pipeline(pipeline_mc_search, ab, ac, ad);
        field[0] = chosen;
    }
    if (!reuse)
    {
        // pleine résolution : bloc isolé resté sur une autre période que ses voisins, à coût quasi égal, ramené à la
        // médiane 3×3 (retenue seulement si son coût ne dépasse le sien que de MC_FINE_REL et MC_FINE_ABS)
        const int bw = (lw[0] + 15) / 16;
        const int bh = (lh[0] + 15) / 16;
        ncnn::VkMat med = float_mat(bw * bh * 2);
        ncnn::VkMat next = float_mat(bw * bh * 2);
        if (med.empty() || next.empty())
        {
            error = "allocation mémoire GPU impossible (vecteurs)";
            return false;
        }
        {
            std::vector<ncnn::VkMat> mb(2);
            mb[0] = field[0];
            mb[1] = med;
            std::vector<ncnn::vk_constant_type> mc(2);
            mc[0].i = bw;
            mc[1].i = bh;
            ncnn::VkMat md;
            md.w = bw;
            md.h = bh;
            md.c = 1;
            cmd.record_pipeline(pipeline_mc_median, mb, mc, md);
        }
        std::vector<ncnn::VkMat> fb(5);
        fb[0] = a.lum[0];
        fb[1] = b.lum[0];
        fb[2] = field[0];
        fb[3] = next;
        fb[4] = med;
        std::vector<ncnn::vk_constant_type> fc(20);
        fc[0].i = lw[0];
        fc[1].i = lh[0];
        fc[2].i = fmt.width;
        fc[3].i = fmt.height;
        fc[4].i = bw;
        fc[5].i = bh;
        fc[6].i = bw;
        fc[7].i = bh;
        fc[8].i = 3;
        fc[9].i = 0;
        fc[10].i = 1;
        fc[11].i = 1;
        fc[12].f = MC_FINE_REL;
        fc[13].f = 0.5f;
        fc[14].i = MC_MARGIN_FINE;
        fc[15].f = MC_FINE_ABS;
        fc[16].f = MC_COARSE_STEP;
        set_search_constants(fc, 0.f);
        ncnn::VkMat fd;
        fd.w = bw * 16;
        fd.h = bh * 16;
        fd.c = 1;
        cmd.record_pipeline(pipeline_mc_search, fb, fc, fd);
        field[0] = next;

        // îlot entier resté sur la période voisine (la médiane 3 × 3 y est aveugle) : mouvement dominant du voisinage
        // (17 × 17 blocs, puis 5 × 5 pour les restes, plus tolérant), affiné, à coût quasi égal ou meilleur
        for (int it = 0; it < 2; it++)
        {
            ncnn::VkMat wide = float_mat(bw * bh * 2);
            ncnn::VkMat repaired = float_mat(bw * bh * 2);
            if (wide.empty() || repaired.empty())
            {
                error = "allocation mémoire GPU impossible (vecteurs)";
                return false;
            }
            std::vector<ncnn::VkMat> wb(2);
            wb[0] = field[0];
            wb[1] = wide;
            std::vector<ncnn::vk_constant_type> wc(3);
            wc[0].i = bw;
            wc[1].i = bh;
            wc[2].i = it == 0 ? 4 : 1;
            ncnn::VkMat wd;
            wd.w = bw;
            wd.h = bh;
            wd.c = 1;
            cmd.record_pipeline(pipeline_mc_wide_median, wb, wc, wd);
            fb[2] = field[0];
            fb[3] = repaired;
            fb[4] = wide;
            std::vector<ncnn::vk_constant_type> ic(13);
            ic[0].i = lw[0];
            ic[1].i = fmt.width;
            ic[2].i = fmt.height;
            ic[3].i = bw;
            ic[4].i = MC_MARGIN_FINE;
            ic[5].f = 0.5f;
            ic[6].f = MC_ISLAND_GAP;
            ic[7].f = MC_ISLAND_REL[it];
            ic[8].f = MC_ISLAND_ABS[it];
            ic[9].f = MC_ISLAND_FIT;
            ic[10].f = MC_SMALL_TEX;
            ic[11].f = MC_OUTSIDE_COST;
            ic[12].f = MC_ISLAND_STILL;
            cmd.record_pipeline(pipeline_mc_island, fb, ic, fd);
            field[0] = repaired;
        }
    }
    if (!reuse)
    {
        cached_field = field[0];
        cache_a = a.id;
        cache_b = b.id;
    }
    const bool hybrid = !rife.empty();
    // Le sélecteur demande le candidat MC seul : les cartes de l'ancienne règle hybride
    // et le tampon RGB intermédiaire ne lui servent pas. Conserver le même calcul fp32,
    // puis le même arrondi dans le format du réseau, directement dans sa sortie.
    ncnn::VkMat mc = hybrid ? float_mat(plane * 3) : dummy;
    ncnn::VkMat q = hybrid ? float_mat(plane) : dummy;
    ncnn::VkMat edge = hybrid ? float_mat(plane) : dummy;
    out.create(w_padded, h_padded, 3, a.rgb.elemsize, 1, blob_vkallocator);
    if (mc.empty() || q.empty() || edge.empty() || out.empty() || out.cstep != a.rgb.cstep)
    {
        error = "allocation mémoire GPU impossible (reconstruction MC)";
        return false;
    }
    {
        const bool use_ref = !hybrid && ref && !ref->empty();
        std::vector<ncnn::VkMat> bindings(8);
        bindings[0] = a.rgb;
        bindings[1] = b.rgb;
        bindings[2] = field[0];
        bindings[3] = mc;
        bindings[4] = q;
        bindings[5] = edge;
        bindings[6] = hybrid ? dummy : out;
        bindings[7] = use_ref ? *ref : dummy;
        std::vector<ncnn::vk_constant_type> constants(16);
        constants[15].i = fine_warp ? 1 : 0;
        constants[0].i = w_padded;
        constants[1].i = h_padded;
        constants[2].i = (int)a.rgb.cstep;
        constants[3].i = fmt.width;
        constants[4].i = fmt.height;
        constants[5].i = (lw[0] + 15) / 16;
        constants[6].i = (lh[0] + 15) / 16;
        constants[7].f = t;
        constants[8].f = color.kr;
        constants[9].f = color.kb;
        constants[10].f = MC_LUM_SCALE;
        constants[11].i = hybrid ? 0 : 1;
        constants[12].i = use_ref ? 1 : 0;
        constants[13].f = mc_conflict_tau;
        constants[14].i = use_ref ? (int)ref->cstep : 0;
        ncnn::VkMat dispatcher;
        dispatcher.w = w_padded;
        dispatcher.h = h_padded;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_mc_recon, bindings, constants, dispatcher);
    }

    if (!hybrid)
        return true;
    ncnn::VkMat u = dummy;
    ncnn::VkMat diffs = dummy;
    if (hybrid)
    {
        if (rife.w != w_padded || rife.h != h_padded || rife.c != 3 || rife.cstep != out.cstep || rife.elemsize != out.elemsize)
        {
            error = "sortie RIFE incompatible avec le mode hybride";
            return false;
        }
        ncnn::VkMat t1 = float_mat(plane), qs = float_mat(plane), dens = float_mat(plane), edged = float_mat(plane);
        ncnn::VkMat u0 = float_mat(plane);
        u = float_mat(plane);
        ncnn::VkMat diff = float_mat(plane);
        diffs = float_mat(plane);
        if (t1.empty() || qs.empty() || dens.empty() || edged.empty() || u0.empty() || u.empty() || diff.empty() || diffs.empty())
        {
            error = "allocation mémoire GPU impossible (hybride)";
            return false;
        }
        record_filter(cmd, q, t1, 4, 0, 0, 0, 0.f);        // erreur lissée 9×9
        record_filter(cmd, t1, qs, 4, 1, 0, 0, 0.f);
        record_filter(cmd, qs, t1, 15, 0, 0, 1, MC_Q_THRESHOLD);  // densité de pixels non fiables, 31×31
        record_filter(cmd, t1, dens, 15, 1, 0, 0, 0.f);
        record_filter(cmd, edge, t1, 16, 0, 1, 0, 0.f);    // bord de cadre dilaté 33×33
        record_filter(cmd, t1, edged, 16, 1, 1, 0, 0.f);
        {
            std::vector<ncnn::VkMat> bindings(3);
            bindings[0] = dens;
            bindings[1] = edged;
            bindings[2] = u0;
            std::vector<ncnn::vk_constant_type> constants(2);
            constants[0].i = plane;
            constants[1].f = MC_DENSITY;
            ncnn::VkMat dispatcher;
            dispatcher.w = plane;
            dispatcher.h = 1;
            dispatcher.c = 1;
            cmd.record_pipeline(pipeline_mc_region, bindings, constants, dispatcher);
        }
        record_filter(cmd, u0, t1, 7, 0, 0, 0, 0.f);       // transition adoucie 15×15
        record_filter(cmd, t1, u, 7, 1, 0, 0, 0.f);
        {
            std::vector<ncnn::VkMat> bindings(5);
            bindings[0] = mc;
            bindings[1] = rife;
            bindings[2] = dummy;
            bindings[3] = diff;
            bindings[4] = out;
            std::vector<ncnn::vk_constant_type> constants(8);
            constants[0].i = w_padded;
            constants[1].i = h_padded;
            constants[2].i = (int)out.cstep;
            constants[3].i = 1;
            constants[4].f = color.kr;
            constants[5].f = color.kb;
            constants[6].f = MC_LUM_SCALE;
            constants[7].f = MC_AGREE;
            ncnn::VkMat dispatcher;
            dispatcher.w = w_padded;
            dispatcher.h = h_padded;
            dispatcher.c = 1;
            cmd.record_pipeline(pipeline_mc_blend, bindings, constants, dispatcher);
        }
        record_filter(cmd, diff, t1, 2, 0, 0, 0, 0.f);     // écart MC / RIFE lissé 5×5
        record_filter(cmd, t1, diffs, 2, 1, 0, 0, 0.f);
    }
    {
        std::vector<ncnn::VkMat> bindings(5);
        bindings[0] = mc;
        bindings[1] = hybrid ? rife : out;
        bindings[2] = u;
        bindings[3] = diffs;
        bindings[4] = out;
        std::vector<ncnn::vk_constant_type> constants(8);
        constants[0].i = w_padded;
        constants[1].i = h_padded;
        constants[2].i = (int)out.cstep;
        constants[3].i = hybrid ? 2 : 0;
        constants[4].f = color.kr;
        constants[5].f = color.kb;
        constants[6].f = MC_LUM_SCALE;
        constants[7].f = MC_AGREE;
        ncnn::VkMat dispatcher;
        dispatcher.w = w_padded;
        dispatcher.h = h_padded;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_mc_blend, bindings, constants, dispatcher);
    }
    return true;
}

// Paramètres de normalisation des codes YUV selon la plage et la profondeur.
struct CodeScale
{
    float y_off;
    float y_range;
    float c_off;
    float c_range;
};

static CodeScale code_scale(const FrameFormat& fmt, bool full_range)
{
    const float shift = (float)(1 << (fmt.bit_depth - 8));
    CodeScale s;
    if (full_range)
    {
        const float maxcode = (float)((1 << fmt.bit_depth) - 1);
        s.y_off = 0.f;
        s.y_range = maxcode;
        s.c_off = (float)(1 << (fmt.bit_depth - 1));
        s.c_range = maxcode;
    }
    else
    {
        s.y_off = 16.f * shift;
        s.y_range = 219.f * shift;
        s.c_off = 128.f * shift;
        s.c_range = 224.f * shift;
    }
    return s;
}

bool RifeEngine::upload(const uint8_t* frame, GpuFrame& out, std::string& error, int sharp_slot)
{
    return upload_impl(frame, -1, out, error, sharp_slot);
}

bool RifeEngine::upload_impl(const uint8_t* frame, int slot, GpuFrame& out, std::string& error, int sharp_slot)
{
    const size_t elemsize = opt.use_fp16_storage ? 2u : 4u;

    ncnn::Option o = opt;
    o.blob_vkallocator = blob_vkallocator;
    o.workspace_vkallocator = blob_vkallocator;
    o.staging_vkallocator = staging_vkallocator;

    ncnn::VkCompute cmd(vkdev);

    ncnn::VkMat raw_gpu;
    if (slot >= 0)
    {
        // tampon de l'anneau rempli par le fil de lecture : copie côté GPU
        in_alloc->flush(in_ring[slot].data);
        cmd.record_clone(in_ring[slot], raw_gpu, o);
    }
    else
    {
        ncnn::Mat raw(words, (void*)frame, (size_t)4u, 1);
        cmd.record_clone(raw, raw_gpu, o);
    }

    out.rgb.create(w_padded, h_padded, 3, elemsize, 1, blob_vkallocator);
    if (raw_gpu.empty() || out.rgb.empty())
    {
        error = "allocation mémoire GPU impossible (upload)";
        return false;
    }

    const CodeScale s = code_scale(fmt, color.full_range);

    std::vector<ncnn::vk_constant_type> constants(18);
    constants[0].i = fmt.width;
    constants[1].i = fmt.height;
    constants[2].i = fmt.chroma_width();
    constants[3].i = fmt.chroma_height();
    constants[4].i = (int)fmt.luma_samples();
    constants[5].i = (int)(fmt.luma_samples() + fmt.chroma_samples());
    constants[6].i = fmt.bytes_per_sample;
    constants[7].i = out.rgb.w;
    constants[8].i = out.rgb.h;
    constants[9].i = (int)out.rgb.cstep;
    constants[10].i = chroma_mode_x();
    constants[11].i = chroma_mode_y();
    constants[12].f = s.y_off;
    constants[13].f = 1.f / s.y_range;
    constants[14].f = s.c_off;
    constants[15].f = 1.f / s.c_range;
    constants[16].f = color.kr;
    constants[17].f = color.kb;

    std::vector<ncnn::VkMat> bindings(2);
    bindings[0] = raw_gpu;
    bindings[1] = out.rgb;

    ncnn::VkMat dispatcher;
    dispatcher.w = out.rgb.w;
    dispatcher.h = out.rgb.h;
    dispatcher.c = 1;
    cmd.record_pipeline(pipeline_yuv_to_rgb, bindings, constants, dispatcher);

    if (engine_mode != InterpEngine::Rife)
    {
        // pyramide de luminance, calculée une fois par trame source (réutilisée par deux paires)
        for (int l = 0; l < 4; l++)
        {
            out.lum[l] = float_mat(lw[l] * lh[l]);
            if (out.lum[l].empty())
            {
                error = "allocation mémoire GPU impossible (pyramide)";
                return false;
            }
        }
        {
            std::vector<ncnn::VkMat> lb(2);
            lb[0] = out.rgb;
            lb[1] = out.lum[0];
            std::vector<ncnn::vk_constant_type> lc(6);
            lc[0].i = w_padded;
            lc[1].i = h_padded;
            lc[2].i = (int)out.rgb.cstep;
            lc[3].f = color.kr;
            lc[4].f = color.kb;
            lc[5].f = MC_LUM_SCALE;
            ncnn::VkMat ld;
            ld.w = w_padded;
            ld.h = h_padded;
            ld.c = 1;
            cmd.record_pipeline(pipeline_mc_luma, lb, lc, ld);
        }
        for (int l = 1; l < 4; l++)
        {
            std::vector<ncnn::VkMat> db(2);
            db[0] = out.lum[l - 1];
            db[1] = out.lum[l];
            std::vector<ncnn::vk_constant_type> dc(4);
            dc[0].i = lw[l - 1];
            dc[1].i = lh[l - 1];
            dc[2].i = lw[l];
            dc[3].i = lh[l];
            ncnn::VkMat dd;
            dd.w = lw[l];
            dd.h = lh[l];
            dd.c = 1;
            cmd.record_pipeline(pipeline_mc_down, db, dc, dd);
        }
        {
            // niveau 1/8 lissé sur place (seule la recherche MC le lit)
            ncnn::VkMat tmp = float_mat(lw[3] * lh[3]);
            if (tmp.empty())
            {
                error = "allocation mémoire GPU impossible (pyramide)";
                return false;
            }
            for (int dir = 0; dir < 2; dir++)
            {
                std::vector<ncnn::VkMat> bb(2);
                bb[0] = dir == 0 ? out.lum[3] : tmp;
                bb[1] = dir == 0 ? tmp : out.lum[3];
                std::vector<ncnn::vk_constant_type> bc(5);
                bc[0].i = lw[3];
                bc[1].i = (fmt.width + 7) >> 3;
                bc[2].i = (fmt.height + 7) >> 3;
                bc[3].i = dir;
                bc[4].i = MC_COARSE_BLUR_TAPS;
                ncnn::VkMat bd;
                bd.w = lw[3];
                bd.h = lh[3];
                bd.c = 1;
                cmd.record_pipeline(pipeline_mc_blur, bb, bc, bd);
            }
        }
    }

    std::unique_lock<std::mutex> held;   // tampons de la netteté : jusqu'à la fin de l'exécution
    const bool sharpening = sharpen && sharp_slot >= 0;
    const bool detailing = sharpen && sharpen->adaptive();
    if (detailing)
    {
        out.detail.create(sharpen->detail_words(), (size_t)4u, 1, blob_vkallocator);
        if (out.detail.empty())
        {
            error = "allocation mémoire GPU impossible (netteté)";
            return false;
        }
    }
    if (sharpening || detailing)
    {
        held = sharpen->lock();
        ncnn::VkMat luma;
        if (sharpening)
        {
            luma.create((int)((fmt.luma_samples() * fmt.bytes_per_sample + 3) / 4), (size_t)4u, 1, blob_vkallocator);
            if (luma.empty())
            {
                error = "allocation mémoire GPU impossible (netteté)";
                return false;
            }
        }
        sharpen->record(cmd, raw_gpu, luma, detailing ? &out.detail : nullptr);
        if (sharpening)
            record_output(cmd, luma, sharp_slot);
    }

    if (cmd.submit_and_wait() != 0)
    {
        error = "échec d'exécution GPU (conversion YUV -> RGB)";
        return false;
    }
    if (sharpening)
        out_alloc->invalidate(out_ring[sharp_slot].data);
    out.id = ++upload_seq;
    out.ready = true;
    return true;
}

bool RifeEngine::record_timestep(ncnn::VkCompute& cmd, float t, int w, int h, ncnn::VkMat& timestep, std::string& error)
{
    // carte de temps constante (entrée in2 du réseau v4)
    timestep.create(w, h, 1, opt.use_fp16_storage ? 2u : 4u, 1, blob_vkallocator);
    if (timestep.empty())
    {
        error = "allocation mémoire GPU impossible (timestep)";
        return false;
    }
    std::vector<ncnn::VkMat> bindings(1);
    bindings[0] = timestep;

    std::vector<ncnn::vk_constant_type> constants(4);
    constants[0].i = timestep.w;
    constants[1].i = timestep.h;
    constants[2].i = (int)timestep.cstep;
    constants[3].f = t;

    cmd.record_pipeline(pipeline_timestep, bindings, constants, timestep);
    return true;
}

bool RifeEngine::record_network(ncnn::Net& net, ncnn::VkCompute& cmd, const ncnn::VkMat& in0, const ncnn::VkMat& in1,
                                const ncnn::VkMat& timestep, ncnn::VkMat& out, std::string& error,
                                uint64_t a_id, uint64_t b_id, int flip, int role, ncnn::VkMat* motion)
{
    ncnn::Extractor ex = net.create_extractor();
    ex.set_blob_vkallocator(blob_vkallocator);
    ex.set_workspace_vkallocator(blob_vkallocator);
    ex.set_staging_vkallocator(staging_vkallocator);

    ex.input("in0", in0);
    ex.input("in1", in1);
    ex.input("in2", timestep);
    HeadCache& cached = head_cache[role];
    const uint64_t ids[2] = {a_id, b_id};
    HeadCache::Entry* selected[2] = {nullptr, nullptr};
    int missing = 0;
    for (int side = 0; side < 2; side++)
    {
        auto& entries = cached.entries[cached.shared ? 0 : side];
        for (HeadCache::Entry& e : entries)
            if (e.id == ids[side] && e.flip == flip && !e.head.empty())
                selected[side] = &e;
        if (!selected[side])
        {
            missing++;
            for (HeadCache::Entry& e : entries)
                if (e.head.empty() && &e != selected[0]) { selected[side] = &e; break; }
        }
    }
    // Borne prudente pour v4.15 (8 canaux) et lite (4 canaux). Le budget tient déjà
    // compte des têtes conservées ; ajouter seulement le coût de celles qui manquent.
    const size_t head_bytes = (size_t)in0.w * in0.h * 8 * (opt.use_fp16_storage ? 2u : 4u);
    const bool use_cache = feature_cache_on && a_id && b_id && flip >= 0 && flip < 4 && cached.warmed
                           && cached.blob[0] >= 0 && cached.blob[1] >= 0
                           && selected[0] && selected[1]
                           && cache_headroom(head_bytes * missing, head_reserve);
    if (!use_cache)
        cached.release();
    else
    {
        for (int side = 0; side < 2; side++)
        {
            HeadCache::Entry& entry = *selected[side];
            if (!entry.head.empty())
            {
                ex.input(cached.blob[side], entry.head);
                head_hits++;
                if (entry.side != side) head_cross_hits++;
            }
            else
            {
                if (ex.extract(cached.blob[side], entry.head, cmd) != 0 || entry.head.empty())
                {
                    error = "échec d'extraction des têtes RIFE";
                    return false;
                }
                const int channels = entry.head.c * entry.head.elempack;
                if (entry.head.w != in0.w || entry.head.h != in0.h
                    || (channels != 4 && channels != 8))
                {
                    // Un autre graphe peut réemployer ces noms : ne pas retenir une
                    // forme dont le coût mémoire n'est pas celui estimé ci-dessus.
                    cached.release();
                    cached.blob[0] = cached.blob[1] = -1;
                    break;
                }
                entry.id = ids[side];
                entry.flip = flip;
                entry.side = side;
            }
        }
    }
    if (motion)
    {
        // images réduites : flux et masque seuls, la fin du réseau est appliquée aux images entières
        const ncnn::Layer* ending = final_blend(net);
        if (ex.extract(ending->bottoms[2], motion[0], cmd) != 0 || ex.extract(ending->bottoms[3], motion[1], cmd) != 0
            || motion[0].empty() || motion[1].empty())
        {
            error = "échec d'inférence RIFE";
            return false;
        }
    }
    else if (ex.extract("out0", out, cmd) != 0 || out.empty())
    {
        error = "échec d'inférence RIFE";
        return false;
    }
    cached.warmed = true; // le premier passage laisse l'allocateur atteindre son pic normal
    return true;
}

bool RifeEngine::infer_rife(ncnn::VkCompute& cmd, const ncnn::VkMat& in0, const ncnn::VkMat& in1, float t,
                            ncnn::VkMat& out, std::string& error, RifePass pass, uint64_t a_id, uint64_t b_id, int flip,
                            ncnn::VkMat* motion_only)
{
    // Passe inversée (Ultra, TTA) : instant et images inversés ensemble. Miroir : le remplissage change de bord.
    const int left = flip & 1 ? w_padded - fmt.width : 0, top = flip & 2 ? h_padded - fmt.height : 0;
    const int visible[4] = {left, left + fmt.width - 1, top, top + fmt.height - 1};
    set_warp_blend_time(t, visible);
    const int role = (int)pass;
    ncnn::Net& net = pass == RifePass::Extreme ? flownet_extreme : pass == RifePass::Wide ? flownet_lm : flownet;
    TrtBackend*& backend = trt[role];
    NetworkTrace& trace = traces[role];
    if (backend)
    {
        const auto started = std::chrono::steady_clock::now();
        // Les entrées d'une même paire ne changent pas avec t. Une variante transformée
        // sans identité explicite invalide le cache avant toute réutilisation ultérieure.
        TrtInputs& cached = trt_inputs[role];
        const uint64_t ids[2] = {a_id, b_id};
        // Ultra et TTA temporel : les mêmes deux tampons peuvent être reliés dans
        // l'ordre inverse au plugin, sans recopier les sources ni changer son ABI.
        auto matches = [&](int i, int slot) {
            return ids[i] && cached.flip == flip && ids[i] == cached.id[slot];
        };
        // Préserver aussi l'image commune aux deux paires consécutives : retenir
        // l'affectation des tampons qui demande le moins de copies.
        const int direct_matches = (int)matches(0, 0) + (int)matches(1, 1);
        const int reverse_matches = (int)matches(0, 1) + (int)matches(1, 0);
        const bool reverse = reverse_matches > direct_matches;
        for (int i = 0; i < 2; i++)
        {
            const int slot = reverse ? 1 - i : i;
            if (matches(i, slot))
                continue;
            const ncnn::VkMat& src = i == 0 ? in0 : in1;
            record_input(cmd, src, backend->input(slot));
        }
        // Les commandes précédentes (MC, copie de sortie…) doivent aussi avoir terminé,
        // même si aucune entrée n'a été recopiée, avant l'accès CUDA aux tampons partagés.
        if (cmd.submit_and_wait() != 0)
        {
            error = "échec d'exécution GPU (entrées TensorRT)";
            return false;
        }
        cmd.reset();
        cached.id[reverse ? 1 : 0] = a_id;
        cached.id[reverse ? 0 : 1] = b_id;
        cached.flip = flip;
        std::string trt_error;
        // identités des images (caractéristiques réutilisées par le plugin) ; variantes en miroir : contenu transformé
        const ncnn::Layer* ending = backend->flow_output() ? final_blend(net) : nullptr;
        if (backend->flow_output() && !ending)
            trt_error = "fin de réseau absente du modèle";
        else if (backend->infer(t, trt_error, reverse, flip == 0 ? a_id : 0, flip == 0 ? b_id : 0))
        {
            out = backend->output();
            if (motion_only)
                motion_only[0] = out;
            else if (ending)
            {
                // même couche et mêmes images que l'inférence Vulkan : seuls le flux et le masque viennent de TensorRT
                if (!record_ending(ending, cmd, {in0, in1, backend->output()}, out, error))
                    return false;
            }
            if (trace.trt++ == 0)
                trace.first_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
            return true;
        }
        // Jamais d'échec d'encodage à cause du plugin : inférence ncnn pour la suite.
        fprintf(stderr, "warning: inférence TensorRT désactivée (%s) : inférence Vulkan pour la suite\n", trt_error.c_str());
        backend->release();   // commandes précédentes terminées ci-dessus : plus rien ne lit ses tampons
        backend = nullptr;
        trace.switched_at = trace.trt;
    }
    trace.vulkan++;
    ncnn::VkMat timestep;
    if (pass == RifePass::Wide || (pass == RifePass::Main && !halved_input))
        return record_timestep(cmd, t, w_padded, h_padded, timestep, error)
               && record_network(net, cmd, in0, in1, timestep, out, error, a_id, b_id, flip, role, motion_only);
    ncnn::VkMat small[2], motion[2];
    const int sw = pass == RifePass::Extreme ? extreme_width() : w_padded / 2;
    const int sh = pass == RifePass::Extreme ? extreme_height() : h_padded / 2;
    for (int i = 0; i < 2; i++)
    {
        small[i].create(sw, sh, 3, in0.elemsize, 1, blob_vkallocator);
        if (small[i].empty())
        {
            error = "allocation mémoire GPU impossible (images réduites)";
            return false;
        }
        record_input(cmd, i == 0 ? in0 : in1, small[i]);
    }
    return record_timestep(cmd, t, sw, sh, timestep, error)
           && record_network(net, cmd, small[0], small[1], timestep, out, error, a_id, b_id, flip, role, motion_only ? motion_only : motion)
           && (motion_only || record_ending(final_blend(net), cmd, {in0, in1, motion[0], motion[1]}, out, error));
}

bool RifeEngine::infer_zoned(ncnn::VkCompute& cmd, const ncnn::VkMat& in0, const ncnn::VkMat& in1, float t, ncnn::VkMat& out,
                             std::string& error, uint64_t a_id, uint64_t b_id)
{
    ncnn::VkMat whole[2], cascade[2], other, unused, small[2];
    if (!infer_rife(cmd, in0, in1, t, unused, error, RifePass::Wide, a_id, b_id, 0, whole)
            || !infer_rife(cmd, in0, in1, t, unused, error, RifePass::Extreme, a_id, b_id, 0, cascade))
        return false;
    // flux et masque : deux tenseurs (ncnn) ou un seul de cinq canaux (TensorRT)
    const auto inputs = [&](const ncnn::VkMat* m) {
        std::vector<ncnn::VkMat> v = {in0, in1, m[0]};
        if (!m[1].empty())
            v.push_back(m[1]);
        return v;
    };
    if (!record_ending(final_blend(flownet_lm), cmd, inputs(whole), out, error))
        return false;
    // Graphe abîmé, lisible mais dont une sortie n'a pas la forme attendue : `out` porte déjà la passe ordinaire, gardée
    // pour la suite. Une erreur du GPU, elle, arrête comme partout ailleurs.
    const auto give_up = [&](const char* reason) {
        fprintf(stderr, "warning: réseau des mouvements extrêmes désactivé (%s) : passe ordinaire pour la suite\n", reason);
        zoned = false;
        return true;
    };
    for (const ncnn::VkMat& m : cascade)
        if (!m.empty() && (m.w != extreme_width() || m.h != extreme_height() || m.elemsize != in0.elemsize * m.elempack))
            return give_up("flux ou masque inattendu");
    if (!record_ending(final_blend(flownet_extreme), cmd, inputs(cascade), other, error))
        return false;
    const int sw = w_padded / 2, sh = h_padded / 2, cw = (sw + 3) / 4, ch = (sh + 3) / 4;
    ncnn::VkMat cells = float_mat(cw * ch * 42), part = float_mat(cw * ch), index;
    index.create(cw, ch, 44, in0.elemsize, 1, blob_vkallocator);
    for (int i = 0; i < 2; i++)
        small[i].create(sw, sh, 3, in0.elemsize, 1, blob_vkallocator);
    if (cells.empty() || part.empty() || index.empty() || small[0].empty() || small[1].empty())
    {
        error = "allocation mémoire GPU impossible (choix par zone)";
        return false;
    }
    record_input(cmd, in0, small[0]);
    record_input(cmd, in1, small[1]);
    ncnn::VkMat grid;
    grid.w = cw;
    grid.h = ch;
    grid.c = 1;
    {
        const bool joined_e = whole[1].empty(), joined_c = cascade[1].empty();
        std::vector<ncnn::vk_constant_type> c(17);
        c[0].i = sw;
        c[1].i = sh;
        c[2].i = sw;
        c[3].i = (int)small[0].cstep;
        c[4].i = cw;
        c[5].i = ch;
        c[6].f = 0.5f * (float)fmt.width;
        c[7].f = 0.5f * (float)fmt.height;
        c[8].i = whole[0].w;
        c[9].i = whole[0].h;
        c[10].i = whole[0].elempack;
        c[11].i = whole[0].elempack == 4 ? 1 : (int)whole[0].cstep;
        c[12].i = joined_e ? 4 * (int)whole[0].cstep : 0;
        c[13].i = cascade[0].w;
        c[14].i = cascade[0].elempack;
        c[15].i = cascade[0].elempack == 4 ? 1 : (int)cascade[0].cstep;
        c[16].i = joined_c ? 4 * (int)cascade[0].cstep : 0;
        cmd.record_pipeline(pipeline_zone_cells, {small[0], small[1], whole[0], joined_e ? whole[0] : whole[1], cascade[0],
                                                  joined_c ? cascade[0] : cascade[1], cells}, c, grid);
    }
    {
        std::vector<ncnn::vk_constant_type> c(3);
        c[0].i = cw;
        c[1].i = ch;
        c[2].i = (int)index.cstep;
        cmd.record_pipeline(pipeline_zone_index, {cells, index}, c, grid);
    }
    ncnn::VkMat score;
    {
        ncnn::Extractor ex = zone_net.create_extractor();
        ex.set_blob_vkallocator(blob_vkallocator);
        ex.set_workspace_vkallocator(blob_vkallocator);
        ex.set_staging_vkallocator(staging_vkallocator);
        ex.input("in0", index);
        if (ex.extract("out0", score, cmd) != 0 || score.empty())
        {
            error = "échec du réseau de choix par zone";
            return false;
        }
        if (score.elempack != 1 || score.elemsize != in0.elemsize || score.w != cw || score.h != ch || score.c != 1)
            return give_up("grille de choix inattendue");
    }
    for (int mode = 0; mode < 2; mode++)
    {
        std::vector<ncnn::vk_constant_type> c(7);
        c[0].i = mode;
        c[1].i = cw;
        c[2].i = ch;
        c[3].i = w_padded;
        c[4].i = h_padded;
        c[5].i = (int)other.cstep;
        c[6].i = (int)out.cstep;
        ncnn::VkMat size;
        size.w = mode == 0 ? cw : w_padded;
        size.h = mode == 0 ? ch : h_padded;
        size.c = 1;
        cmd.record_pipeline(pipeline_zone_blend, {score, part, other, out}, c, size);
    }
    return true;
}

// Image d'entrée d'un réseau : copiée, ou réduite de moitié si `dst` l'est.
void RifeEngine::record_input(ncnn::VkCompute& cmd, const ncnn::VkMat& src, const ncnn::VkMat& dst)
{
    std::vector<ncnn::VkMat> bindings(2);
    bindings[0] = src;
    bindings[1] = dst;
    std::vector<ncnn::vk_constant_type> constants(7);
    constants[6].i = src.h;
    constants[0].i = dst.w;
    constants[1].i = dst.h;
    constants[2].i = (int)src.cstep;
    constants[3].i = (int)dst.cstep;
    constants[4].i = src.w;
    constants[5].i = dst.w == src.w ? 0 : 1;
    ncnn::VkMat dispatcher;
    dispatcher.w = dst.w;
    dispatcher.h = dst.h;
    dispatcher.c = 3;
    cmd.record_pipeline(pipeline_net_input, bindings, constants, dispatcher);
}

// Fin de réseau mvo.WarpBlend sur les images entières : même couche que dans le graphe.
bool RifeEngine::record_ending(const ncnn::Layer* ending, ncnn::VkCompute& cmd, const std::vector<ncnn::VkMat>& in,
                               ncnn::VkMat& out, std::string& error)
{
    ncnn::Option o = opt;
    o.blob_vkallocator = o.workspace_vkallocator = blob_vkallocator;
    o.staging_vkallocator = staging_vkallocator;
    std::vector<ncnn::VkMat> tops(1);
    if (ending->forward(in, tops, cmd, o) != 0)
    {
        error = "échec de la fin de réseau";
        return false;
    }
    out = tops[0];
    return true;
}

bool RifeEngine::interpolate(const GpuFrame& a, const GpuFrame& b, float t, uint8_t* dst, std::string& error,
                             const std::function<void()>& before_mc)
{
    struct Pair   // trames connues de la netteté le temps de cette interpolation seulement
    {
        RifeEngine& e;
        ~Pair() { e.pair_a = e.pair_b = nullptr; }
    } pair{*this};
    pair_a = &a;
    pair_b = &b;
    pair_t = t;
    if (sel_stats_a != a.id || sel_stats_b != b.id)
    {
        // La paire précédente ne doit pas retenir ses grandes cartes pendant le réseau suivant.
        dense_inc_cache.release();
        dense_maps_cache.release();
        sel_source_stats.release();
        sel_source_pairs.release();
    }
    for (HeadCache& cached : head_cache)
        cached.keep_sources(a.id, b.id);
    if (selector())
        return interpolate_selector(a, b, t, dst, error, before_mc);
    if (engine_mode != InterpEngine::Rife)
    {
        ncnn::VkMat rife_rgb;
        if (engine_mode == InterpEngine::Hybrid && tta > 1 && !rife_tta_rgb(a, b, t, rife_rgb, error))
            return false;
        ncnn::VkCompute cmd(vkdev);
        if (engine_mode == InterpEngine::Hybrid && tta <= 1)
        {
            if (!infer_rife(cmd, a.rgb, b.rgb, t, rife_rgb, error, RifePass::Main, a.id, b.id))
                return false;
        }
        if (before_mc)
        {
            // RIFE exécuté pendant que l'appelant termine ses candidats (flux NVOF)
            if (cmd.submit_and_wait() != 0)
            {
                error = "échec d'exécution GPU (RIFE)";
                return false;
            }
            cmd.reset();
            before_mc();
        }
        ncnn::VkMat out_rgb;
        if (!record_mc(cmd, a, b, t, rife_rgb, out_rgb, error))
            return false;
        if (engine_mode == InterpEngine::Hybrid && lm_loaded && !record_large_motion(cmd, a, b, t, out_rgb, error))
            return false;
        return convert_and_download(cmd, out_rgb, dst, error);
    }
    if (tta > 1)
        return interpolate_tta(a, b, t, dst, error);

    ncnn::VkCompute cmd(vkdev);
    ncnn::VkMat out_rgb;
    if (!infer_rife(cmd, a.rgb, b.rgb, t, out_rgb, error, RifePass::Main, a.id, b.id))
        return false;
    return convert_and_download(cmd, out_rgb, dst, error);
}

// Grands mouvements (moteur hybride) : là où le déplacement entre les deux sources dépasse
// lm_lo, RIFE à flux demi-résolution remplace progressivement l'image hybride (la
// compensation par blocs déforme le flou et les occultations, RIFE pleine résolution suit mal les
// grands déplacements). Décision par paire : sans grand mouvement, aucun calcul supplémentaire.
// Décision « grands mouvements » une fois par paire : champ de vecteurs relu ; active si >= 1 % des blocs dépassent
// 1,5 × le seuil ou si le mouvement médian dépasse 1,5 × le seuil (plancher de l'ancienne règle).
bool RifeEngine::decide_large_motion(ncnn::VkCompute& cmd, const GpuFrame& a, const GpuFrame& b, std::string& error)
{
    if (a.id == lm_a && b.id == lm_b)
        return true;
    const int bw = (lw[0] + 15) / 16;
    const int bh = (lh[0] + 15) / 16;
    ncnn::Option o = opt;
    o.blob_vkallocator = blob_vkallocator;
    o.workspace_vkallocator = blob_vkallocator;
    o.staging_vkallocator = staging_vkallocator;
    ncnn::Mat field_host;
    cmd.record_clone(cached_field, field_host, o);
    if (cmd.submit_and_wait() != 0 || field_host.empty())
    {
        error = "échec d'exécution GPU (champ de vecteurs)";
        return false;
    }
    cmd.reset();
    const float* v = (const float*)field_host.data;
    std::vector<float> mags(bw * bh);
    for (int i = 0; i < bw * bh; i++)
        mags[i] = std::hypot(v[2 * i], v[2 * i + 1]);
    const float fast = LARGE_MOTION_TRIGGER * lm_lo;
    const size_t fast_blocks = (size_t)std::count_if(mags.begin(), mags.end(), [fast](float m) { return m > fast; });
    const float extreme = EXTREME_MOTION_WIDTH * (float)fmt.width;
    lm_extreme = (float)std::count_if(mags.begin(), mags.end(), [extreme](float m) { return m >= extreme; })
                 >= EXTREME_MOTION_SHARE * (float)mags.size();
    std::nth_element(mags.begin(), mags.begin() + mags.size() / 2, mags.end());
    const float median = mags[mags.size() / 2];
    lm_floor = std::clamp((median - LARGE_MOTION_GLOBAL_LO * lm_lo) / ((LARGE_MOTION_GLOBAL_HI - LARGE_MOTION_GLOBAL_LO) * lm_lo),
                          0.f, 1.f);
    lm_a = a.id;
    lm_b = b.id;
    lm_active = lm_floor > 0.f || fast_blocks * 100 >= mags.size();
    lm_pairs_total++;
    if (halved_input && selector() ? lm_extreme : lm_active)
        lm_pairs_active++;
    return true;
}

bool RifeEngine::record_large_motion(ncnn::VkCompute& cmd, const GpuFrame& a, const GpuFrame& b, float t,
                                     ncnn::VkMat& out, std::string& error)
{
    const int bw = (lw[0] + 15) / 16;
    const int bh = (lh[0] + 15) / 16;
    if (!decide_large_motion(cmd, a, b, error))
        return false;
    if (!lm_active)
        return true;

    ncnn::VkMat r05;
    if (!infer_rife(cmd, a.rgb, b.rgb, t, r05, error, RifePass::Wide, a.id, b.id))
        return false;
    if (r05.w != w_padded || r05.h != h_padded || r05.c != 3 || r05.elemsize != out.elemsize)
    {
        error = "sortie RIFE demi-résolution incompatible avec le mode hybride";
        return false;
    }
    ncnn::VkMat mag = float_mat(bw * bh);
    if (mag.empty())
    {
        error = "allocation mémoire GPU impossible (grands mouvements)";
        return false;
    }
    for (int mode = 0; mode < 2; mode++)
    {
        std::vector<ncnn::VkMat> bindings(4);
        bindings[0] = mode == 0 ? cached_field : dummy;
        bindings[1] = mag;
        bindings[2] = mode == 0 ? dummy : r05;
        bindings[3] = mode == 0 ? dummy : out;
        std::vector<ncnn::vk_constant_type> constants(11);
        constants[0].i = mode;
        constants[1].i = w_padded;
        constants[2].i = h_padded;
        constants[3].i = bw;
        constants[4].i = bh;
        constants[5].i = LARGE_MOTION_RADIUS;
        constants[6].i = (int)out.cstep;
        constants[7].i = (int)r05.cstep;
        constants[8].f = lm_lo;
        constants[9].f = lm_lo * LARGE_MOTION_SPAN;
        constants[10].f = lm_floor;
        ncnn::VkMat dispatcher;
        dispatcher.w = mode == 0 ? bw : w_padded;
        dispatcher.h = mode == 0 ? bh : h_padded;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_mc_motion, bindings, constants, dispatcher);
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
std::string RifeEngine::selector_weights_family() const
{
    for (const SelectorModel& sm : sel_weights)
        if (sel_family == sm.family)
            return sel_family;
    return "v415";
}

// Sélecteur (moteur hybride) : choix appris, par bloc, entre les candidats R1 (RIFE), R05 (RIFE à flux
// demi-résolution, paires à grands mouvements), MC (compensation par blocs), Rbwd (RIFE inversé, mode Ultra) et
// NV (déformation par le flux NVIDIA dense). Poids : rife-models/selector.txt (banc de scènes natives SD → 4K).
// ---------------------------------------------------------------------------------------------------------------

static ncnn::Option staging_option(const ncnn::Option& base, ncnn::VkAllocator* blob, ncnn::VkAllocator* staging)
{
    ncnn::Option o = base;
    o.blob_vkallocator = blob;
    o.workspace_vkallocator = blob;
    o.staging_vkallocator = staging;
    return o;
}

bool RifeEngine::upload_selector_models(std::string& error)
{
    if (sel_weights.empty())
    {
        error = "poids du sélecteur absents";
        return false;
    }
    std::vector<float> host(sel_weights.size() * 128, 0.f);
    for (size_t m = 0; m < sel_weights.size(); m++)
    {
        const SelectorModel& sm = sel_weights[m];
        float* d = host.data() + (size_t)m * 128;
        for (int i = 0; i < 16; i++)
        {
            d[i] = sm.mu[i];
            d[16 + i] = sm.sd[i] != 0.f ? sm.sd[i] : 1.f;
        }
        for (int i = 0; i < 80; i++)
            d[32 + i] = sm.weight[i];
        for (int i = 0; i < 5; i++)
            d[112 + i] = sm.bias[i];
    }
    ncnn::Mat m((int)host.size(), host.data(), (size_t)4u, 1);   // 128 flottants par modèle : multiple de 16 octets
    ncnn::VkCompute cmd(vkdev);
    cmd.record_clone(m, sel_models, staging_option(opt, blob_vkallocator, staging_vkallocator));
    // sel_net.comp lit des vec4 : chaque ligne (mu, sd, poids d'un neurone, biais) complétée à un multiple de 4
    std::vector<float> values;
    if (!sel_network.values.empty())
    {
        const float* from = sel_network.values.data();
        auto rows = [&](int count, int width) {
            for (int r = 0; r < count; r++, from += width)
            {
                values.insert(values.end(), from, from + width);
                values.resize((values.size() + 3) / 4 * 4, 0.f);
            }
        };
        const int nin = sel_network.nin;
        const int nh = sel_network.nh;
        rows(2, nin);
        rows(nh, nin);
        rows(1, nh);
        rows(nh, nh);
        rows(1, nh);
        rows(5, nh);
        rows(1, 5);
    }
    ncnn::Mat nm((int)values.size(), values.data(), (size_t)4u, 1);
    if (!values.empty())
        cmd.record_clone(nm, sel_net_values, staging_option(opt, blob_vkallocator, staging_vkallocator));
    if (cmd.submit_and_wait() != 0 || sel_models.empty() || (!values.empty() && sel_net_values.empty()))
    {
        error = "chargement des poids du sélecteur impossible";
        return false;
    }
    return true;
}

void RifeEngine::set_dense_flow(const int16_t* fwd, const int16_t* bwd, int gw, int gh, float vscale)
{
    dense_inc_cache.release();
    dense_maps_cache.release();
    sel_source_stats.release();
    sel_source_pairs.release();
    const size_t n = (size_t)gw * gh * 2;
    const size_t padded = (n + 3) / 4 * 4;   // copie hôte -> GPU alignée sur 16 octets (ncnn)
    dense_f.assign(padded, 0.f);
    dense_b.assign(padded, 0.f);
    for (size_t i = 0; i < n; i++)
    {
        dense_f[i] = fwd[i] / 32.f * vscale;   // S10.5 à la résolution analysée -> px pleine résolution
        dense_b[i] = bwd[i] / 32.f * vscale;
    }
    dense_gw = gw;
    dense_gh = gh;
    dense_valid = true;
    dense_dirty = true;
}

bool RifeEngine::record_nv(ncnn::VkCompute& cmd, const GpuFrame& a, const GpuFrame& b, float t, ncnn::VkMat& nv,
                           ncnn::VkMat& maps, std::string& error)
{
    const int w = fmt.width;
    const int h = fmt.height;
    const bool refresh = dense_dirty || dense_inc_cache.empty() || dense_maps_cache.empty();
    if (dense_dirty)
    {
        const ncnn::Option o = staging_option(opt, blob_vkallocator, staging_vkallocator);
        ncnn::Mat f((int)dense_f.size(), dense_f.data(), (size_t)4u, 1);
        ncnn::Mat bk((int)dense_b.size(), dense_b.data(), (size_t)4u, 1);
        cmd.record_clone(f, dense_f_gpu, o);
        cmd.record_clone(bk, dense_b_gpu, o);
        dense_dirty = false;
    }
    if (refresh)
    {
        dense_inc_cache = float_mat(2 * w * h);
        dense_maps_cache = float_mat(2 * w * h);
    }
    maps = dense_maps_cache;
    nv.create(w_padded, h_padded, 3, a.rgb.elemsize, 1, blob_vkallocator);
    if (dense_inc_cache.empty() || maps.empty() || nv.empty() || dense_f_gpu.empty() || dense_b_gpu.empty())
    {
        error = "allocation mémoire GPU impossible (candidat NV)";
        return false;
    }
    if (refresh)
    {
        std::vector<ncnn::VkMat> bindings(3);
        bindings[0] = dense_f_gpu;
        bindings[1] = dense_b_gpu;
        bindings[2] = dense_inc_cache;
        std::vector<ncnn::vk_constant_type> constants(4);
        constants[0].i = w;
        constants[1].i = h;
        constants[2].i = dense_gw;
        constants[3].i = dense_gh;
        ncnn::VkMat dispatcher;
        dispatcher.w = w;
        dispatcher.h = h;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_nv_flow, bindings, constants, dispatcher);
    }
    // flux vers t par projection avant : remise à zéro puis dépôt (accumulateur entier, 6 plans)
    ncnn::VkMat splat = float_mat(6 * w * h);
    if (splat.empty())
    {
        error = "allocation mémoire GPU impossible (candidat NV)";
        return false;
    }
    for (int mode = 0; mode < 2; mode++)
    {
        std::vector<ncnn::VkMat> bindings(4);
        bindings[0] = dense_f_gpu;
        bindings[1] = dense_b_gpu;
        bindings[2] = dense_inc_cache;
        bindings[3] = splat;
        std::vector<ncnn::vk_constant_type> constants(6);
        constants[0].i = w;
        constants[1].i = h;
        constants[2].i = dense_gw;
        constants[3].i = dense_gh;
        constants[4].f = t;
        constants[5].i = mode;
        ncnn::VkMat dispatcher;
        dispatcher.w = w;
        dispatcher.h = h;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_nv_splat, bindings, constants, dispatcher);
    }
    {
        std::vector<ncnn::VkMat> bindings(8);
        bindings[0] = dense_f_gpu;
        bindings[1] = dense_b_gpu;
        bindings[2] = dense_inc_cache;
        bindings[3] = a.rgb;
        bindings[4] = b.rgb;
        bindings[5] = nv;
        bindings[6] = maps;
        bindings[7] = splat;
        std::vector<ncnn::vk_constant_type> constants(11);
        constants[0].i = w;
        constants[1].i = h;
        constants[2].i = w_padded;
        constants[3].i = h_padded;
        constants[4].i = (int)a.rgb.cstep;
        constants[5].i = (int)nv.cstep;
        constants[6].i = dense_gw;
        constants[7].i = dense_gh;
        constants[8].f = t;
        constants[9].i = refresh ? 1 : 0;
        constants[10].i = fine_warp ? 1 : 0;
        ncnn::VkMat dispatcher;
        dispatcher.w = w_padded;
        dispatcher.h = h_padded;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_nv_warp, bindings, constants, dispatcher);
    }
    return true;
}

bool RifeEngine::record_selector(ncnn::VkCompute& cmd, const GpuFrame& a, const GpuFrame& b, float t, const ncnn::VkMat* cand[5],
                                 const ncnn::VkMat& maps, ncnn::VkMat& out, std::string& error)
{
    const int w = fmt.width;
    const int h = fmt.height;
    // bloc proportionnel à la largeur du contenu : 8 px en SD, 16 en 1080p, 32 en 4K, 64 en 8K
    const int block = std::clamp((int)std::lround(w / 120.0 / 4.0) * 4, 8, 64);
    const int nbx = (w + block - 1) / block;
    const int nby = (h + block - 1) / block;
    const bool use_nv = cand[4] != nullptr;
    const bool reuse_sources = !sel_source_stats.empty() && sel_stats_a == a.id && sel_stats_b == b.id
                               && sel_stats_nv == use_nv;
    const uint32_t bits = 1u | 4u | (cand[1] ? 2u : 0u) | (cand[3] ? 8u : 0u) | (cand[4] ? 16u : 0u);
    // poids de la famille du modèle RIFE (sinon v4.15, selector_weights_family) : modèle de la bande de taille de
    // bloc (SD/720p, 1080p…) s'il existe, sinon modèle global de la famille (bmin = 0)
    int mi = -1;
    const std::string families[2] = {sel_family, "v415"};
    for (int pass = 0; pass < 4 && mi < 0; pass++)
        for (int m = 0; m < (int)sel_weights.size() && mi < 0; m++)
        {
            const SelectorModel& sm = sel_weights[m];
            const bool band = pass % 2 == 0 ? sm.bmin > 0 && sm.bmin <= block && block <= sm.bmax : sm.bmin == 0;
            if (sm.candidates == bits && families[pass / 2] == sm.family && band)
                mi = m;
        }
    if (mi < 0)
    {
        error = "aucun poids de sélecteur pour ces candidats";
        return false;
    }
    const int nd = 1 + (cand[1] ? 1 : 0) + (cand[3] ? 1 : 0) + (cand[4] ? 1 : 0);
    const int nfeat = 2 * nd + 3 + (cand[4] ? 2 : 0) + 2;   // + bord, échelle
    if (sel_weights[mi].nfeat != nfeat)
    {
        error = "poids du sélecteur incohérents avec les candidats";
        return false;
    }
    // périodicité des sources (garde-fou « priorité MC ») : niveau de la pyramide MC où le bloc mesure 8 px (au plus 1/4)
    int plevel = 0;
    while (plevel < 2 && (block >> (plevel + 1)) >= 8)
        plevel++;
    ncnn::VkMat stats = float_mat(nbx * nby * 14);
    ncnn::VkMat weights = float_mat(nbx * nby * 6);
    out.create(w_padded, h_padded, 3, cand[0]->elemsize, 1, blob_vkallocator);
    const bool use_net = !sel_net_values.empty();
    const bool reuse_pairs = reuse_sources && !sel_source_pairs.empty();
    const float lum_range = color.full_range ? 1.f : 876.f / 1023.f;   // luminance d'apprentissage : codes 10 bits / 1023
    ncnn::VkMat pairs, delta, mixed;
    if (use_net)
    {
        pairs = float_mat(nbx * nby * 45);
        delta = float_mat(nbx * nby * 6);
        mixed = float_mat(nbx * nby * 6);
    }
    if (stats.empty() || weights.empty() || out.empty() || (use_net && (pairs.empty() || delta.empty() || mixed.empty())))
    {
        error = "allocation mémoire GPU impossible (sélecteur)";
        return false;
    }
    auto cs = [](const ncnn::VkMat* m) { return m ? (int)m->cstep : 0; };
    auto bind = [this](const ncnn::VkMat* m) { return m ? *m : dummy; };
    if (use_net)
    {
        std::vector<ncnn::VkMat> bindings(9);
        bindings[0] = *cand[0];
        bindings[1] = bind(cand[1]);
        bindings[2] = *cand[2];
        bindings[3] = bind(cand[3]);
        bindings[4] = bind(cand[4]);
        bindings[5] = a.lum[0];
        bindings[6] = b.lum[0];
        bindings[7] = pairs;
        bindings[8] = reuse_pairs ? sel_source_pairs : dummy;
        std::vector<ncnn::vk_constant_type> constants(18);
        constants[0].i = w;
        constants[1].i = h;
        constants[2].i = w_padded;
        constants[3].i = nbx;
        constants[4].i = nby;
        constants[5].i = block;
        constants[6].i = (int)bits;
        for (int c = 0; c < 5; c++)
            constants[7 + c].i = cs(cand[c]);
        constants[12].i = reuse_pairs ? 1 : 0;
        constants[13].f = lum_range / MC_LUM_SCALE;
        constants[14].f = color.kr;
        constants[15].f = color.kb;
        constants[16].f = lum_range;
        constants[17].f = color.full_range ? 0.f : 64.f / 1023.f;
        ncnn::VkMat dispatcher;
        dispatcher.w = nbx * 16;   // un groupe de 16 × 16 par bloc
        dispatcher.h = nby * 16;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_sel_pairs, bindings, constants, dispatcher);
        sel_source_pairs = pairs;
    }
    {
        std::vector<ncnn::VkMat> bindings(13);
        bindings[0] = *cand[0];
        bindings[1] = bind(cand[1]);
        bindings[2] = *cand[2];
        bindings[3] = bind(cand[3]);
        bindings[4] = bind(cand[4]);
        bindings[5] = a.lum[0];
        bindings[6] = b.lum[0];
        bindings[7] = cand[4] ? maps : dummy;
        bindings[8] = stats;
        bindings[9] = reuse_sources ? sel_source_stats : dummy;
        bindings[10] = a.lum[plevel].empty() ? dummy : a.lum[plevel];
        bindings[11] = cached_field.empty() ? dummy : cached_field;
        bindings[12] = use_net ? pairs : dummy;
        std::vector<ncnn::vk_constant_type> constants(29);
        constants[0].i = w;
        constants[1].i = h;
        constants[2].i = w_padded;
        constants[3].i = nbx;
        constants[4].i = nby;
        constants[5].i = block;
        constants[6].i = (int)bits;
        constants[7].i = cs(cand[0]);
        constants[8].i = cs(cand[1]);
        constants[9].i = cs(cand[2]);
        constants[10].i = cs(cand[3]);
        constants[11].i = cs(cand[4]);
        constants[12].f = lum_range / MC_LUM_SCALE;
        constants[13].f = color.kr;
        constants[14].f = color.kb;
        constants[15].f = color.full_range ? 0.f : 64.f / 1023.f;   // luminance d'apprentissage : codes 10 bits / 1023
        constants[16].f = lum_range;
        constants[17].i = reuse_sources ? 1 : 0;
        constants[18].i = a.lum[plevel].empty() ? 0 : 1;
        constants[19].i = plevel;
        constants[20].i = lw[plevel];
        constants[21].i = (w + (1 << plevel) - 1) >> plevel;
        constants[22].i = (h + (1 << plevel) - 1) >> plevel;
        constants[23].f = t;
        constants[24].i = cached_field.empty() ? 0 : (lw[0] + 15) / 16;
        constants[25].i = cached_field.empty() ? 0 : (lh[0] + 15) / 16;
        constants[26].f = mc_prio_perio;
        constants[27].f = std::min(mc_prio_dis, mc_prio_dis_ext);
        constants[28].i = use_net ? 1 : 0;
        ncnn::VkMat dispatcher;
        dispatcher.w = nbx * 16;   // un groupe de 16 × 16 par bloc
        dispatcher.h = nby * 16;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_sel_stats, bindings, constants, dispatcher);
    }
    sel_source_stats = stats;
    sel_stats_a = a.id;
    sel_stats_b = b.id;
    sel_stats_nv = use_nv;
    if (use_net)
    {
        std::vector<ncnn::VkMat> net_bindings(4);
        net_bindings[0] = stats;
        net_bindings[1] = pairs;
        net_bindings[2] = sel_net_values;
        net_bindings[3] = delta;
        std::vector<ncnn::vk_constant_type> net_constants(8);
        net_constants[0].i = nbx;
        net_constants[1].i = nby;
        net_constants[2].i = w;
        net_constants[3].i = h;
        net_constants[4].i = block;
        net_constants[5].i = (int)bits;
        net_constants[6].f = std::log2((float)block / 16.f);
        net_constants[7].i = sel_network.nh;
        ncnn::VkMat dispatcher;
        dispatcher.c = 1;
        dispatcher.w = nbx * 8;   // un groupe de 8 × 8 par bloc
        dispatcher.h = nby * 8;
        cmd.record_pipeline(pipeline_sel_net, net_bindings, net_constants, dispatcher);
    }
    {
        std::vector<ncnn::VkMat> bindings(6);
        bindings[0] = stats;
        bindings[1] = sel_models;
        bindings[2] = use_net ? mixed : weights;
        bindings[3] = cached_field.empty() ? dummy : cached_field;
        bindings[4] = use_net ? delta : dummy;
        bindings[5] = use_net ? pairs : dummy;
        std::vector<ncnn::vk_constant_type> constants(60);
        constants[0].i = nbx;
        constants[1].i = nby;
        constants[2].i = mi * 128;
        constants[3].i = nfeat;
        constants[4].i = (int)bits;
        constants[5].f = std::log2((float)block / 16.f);
        constants[6].i = w;
        constants[7].i = h;
        constants[8].i = block;
        constants[9].f = nv_guard_abs;
        constants[10].f = nv_guard_ratio;
        constants[11].f = nv_guard_mc_max;
        constants[12].f = nv_guard_inc_max;
        constants[13].f = r05_guard_abs;
        constants[14].f = r05_guard_ratio;
        constants[15].f = r05_guard_mc_max;
        constants[16].f = nv_guard_mc_max_slow;
        constants[17].f = nv_guard_slow_blocks * (float)block / 64.f;
        constants[18].i = cached_field.empty() ? 0 : (lw[0] + 15) / 16;
        constants[19].i = cached_field.empty() ? 0 : (lh[0] + 15) / 16;
        constants[20].f = r05_guard_mc_max_slow;
        // seuil des grands mouvements ramené à la largeur de l'image (défini pour la 4K)
        constants[21].f = lm_lo * (float)w / 3840.f;
        constants[22].f = r05_guard_slow_tex;
        constants[23].f = r05_guard_slow_ratio;
        constants[24].f = cached_field.empty() || a.lum[plevel].empty() ? 0.f : use_net ? net_prio_perio : mc_prio_perio;
        constants[25].f = mc_prio_q;
        constants[26].f = mc_prio_dis;
        constants[27].i = mc_prio_nmin;
        constants[28].f = mc_prio_obmc;
        constants[29].f = mc_prio_dis_ext;
        constants[30].i = mc_prio_dil;
        constants[31].f = iso_guard_px * (float)w / 3840.f;
        constants[32].f = iso_guard_frac;
        constants[33].f = iso_guard_perio;
        constants[34].f = r05_guard_iso_ratio;
        constants[35].f = nv_guard_iso_ratio;
        constants[36].f = r05_guard_lone_ratio;
        constants[37].f = r05_guard_iso_cons;
        constants[38].f = r05_guard_clamp;
        constants[39].f = r05_guard_clamp_spread;
        constants[40].f = r05_guard_clamp_conc;
        constants[41].f = r05_guard_clamp_tex;
        constants[42].f = r05_guard_clamp_cons;
        constants[43].f = r05_guard_clamp_iso;
        constants[44].f = r05_guard_clamp_iso_perio;
        constants[45].i = use_net ? 1 : 0;
        constants[46].f = net_guard_abs;
        constants[47].f = net_guard_rb_ratio;
        constants[48].f = net_guard_rb_mc;
        constants[49].f = net_guard_r05_ratio;
        constants[50].f = net_guard_r05_mc;
        constants[51].f = net_guard_r05_nv;
        constants[52].f = use_net ? net_prio_q_rel : 0.f;
        constants[53].f = use_net && half_flow ? half_flow_apart : 0.f;
        constants[54].f = half_flow_q;
        constants[55].f = half_flow_perio;
        constants[56].f = half_flow_nv;
        const bool extreme = lm_loaded && lm_extreme && tta <= 1;
        // petites images : mouvement extrême possible sous le seuil des grands mouvements, donc sans la passe R05
        const bool replaced = extreme && (halved_input || (zoned && (bits & 2)));
        constants[57].f = replaced ? wide_apart : 0.f;
        constants[58].i = !replaced || !zoned ? 0 : halved_input ? 1 : 2;
        constants[59].f = std::max(EXTREME_MOTION_MIN_PX, EXTREME_MOTION_WIDTH * (float)fmt.width);
        ncnn::VkMat dispatcher;
        dispatcher.w = nbx;
        dispatcher.h = nby;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_sel_weights, bindings, constants, dispatcher);
    }
    if (use_net && half_flow)
        weights = mixed;
    else if (use_net)
    {
        std::vector<ncnn::VkMat> bindings(5);
        bindings[0] = mixed;
        bindings[1] = pairs;
        bindings[2] = stats;
        bindings[3] = weights;
        bindings[4] = cached_field.empty() ? dummy : cached_field;
        std::vector<ncnn::vk_constant_type> constants(14);
        constants[0].i = nbx;
        constants[1].i = nby;
        constants[2].i = net_firm_radius;
        constants[3].f = net_firm_lo;
        constants[4].f = net_firm_hi;
        constants[5].f = net_firm_tex;
        constants[6].f = net_firm_mc;
        constants[7].f = mc_prio_obmc;
        constants[8].i = block;
        constants[9].i = cached_field.empty() ? 0 : (lw[0] + 15) / 16;
        constants[10].i = cached_field.empty() ? 0 : (lh[0] + 15) / 16;
        constants[11].f = net_firm_seam;
        constants[12].f = net_firm_q_rel;
        constants[13].f = net_firm_q_lone;
        ncnn::VkMat dispatcher;
        dispatcher.w = nbx;
        dispatcher.h = nby;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_sel_firm, bindings, constants, dispatcher);
        std::swap(bindings[0], bindings[3]);   // seconde passe : frontières nées de la première
        cmd.record_pipeline(pipeline_sel_firm, bindings, constants, dispatcher);
        weights = mixed;
    }
    {
        std::vector<ncnn::VkMat> bindings(7);
        bindings[0] = *cand[0];
        bindings[1] = bind(cand[1]);
        bindings[2] = *cand[2];
        bindings[3] = bind(cand[3]);
        bindings[4] = bind(cand[4]);
        bindings[5] = weights;
        bindings[6] = out;
        std::vector<ncnn::vk_constant_type> constants(15);
        constants[0].i = w;
        constants[1].i = h;
        constants[2].i = w_padded;
        constants[3].i = h_padded;
        constants[4].i = nbx;
        constants[5].i = nby;
        constants[6].i = block;
        constants[7].i = (int)bits;
        constants[8].i = cs(cand[0]);
        constants[9].i = cs(cand[1]);
        constants[10].i = cs(cand[2]);
        constants[11].i = cs(cand[3]);
        constants[12].i = cs(cand[4]);
        constants[13].i = (int)out.cstep;
        // écrêtage en codes 10 bits de luminance ramené aux composantes RGB (échelle de la luminance d'apprentissage)
        constants[14].f = r05_guard_clamp / (color.full_range ? 1023.f : 876.f);
        ncnn::VkMat dispatcher;
        dispatcher.w = w_padded;
        dispatcher.h = h_padded;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_sel_blend, bindings, constants, dispatcher);
    }
    return true;
}

bool RifeEngine::interpolate_selector(const GpuFrame& a, const GpuFrame& b, float t, uint8_t* dst, std::string& error,
                                      const std::function<void()>& before_mc)
{
    // Mode rapide : passe étendue sur les mouvements extrêmes, connus après la compensation par blocs ; le réseau est
    // lancé d'avance tant que la paire précédente ne l'était pas.
    const bool may_widen = halved_input && lm_loaded && tta <= 1;
    ncnn::VkMat r1;
    if (tta > 1 && !rife_tta_rgb(a, b, t, r1, error))
        return false;
    ncnn::VkCompute cmd(vkdev);
    if (tta <= 1 && !(may_widen && lm_extreme) && !infer_rife(cmd, a.rgb, b.rgb, t, r1, error, RifePass::Main, a.id, b.id))
        return false;
    if (trt[0] && !trt[0]->flow_output() && ultra)
    {
        // sortie TensorRT : tampon unique de l'instance, écrasé par l'inférence inversée
        ncnn::VkMat own;
        cmd.record_clone(r1, own, staging_option(opt, blob_vkallocator, staging_vkallocator));
        r1 = own;
    }
    if (before_mc)
    {
        // RIFE exécuté pendant que l'appelant termine le flux NVOF (candidats MC et flux denses du candidat NV)
        if (cmd.submit_and_wait() != 0)
        {
            error = "échec d'exécution GPU (RIFE)";
            return false;
        }
        cmd.reset();
        before_mc();
    }
    ncnn::VkMat mc;
    if (!record_mc(cmd, a, b, t, ncnn::VkMat(), mc, error, halved_input ? nullptr : &r1))
        return false;
    if (lm_loaded && !decide_large_motion(cmd, a, b, error))
        return false;
    if (may_widen && (lm_extreme || r1.empty())
            && !(lm_extreme ? infer_extreme(cmd, a, b, t, r1, error)
                            : infer_rife(cmd, a.rgb, b.rgb, t, r1, error, RifePass::Main, a.id, b.id)))
        return false;
    // Second réseau : images réduites (quatre fois moins de calcul), passe étendue sur les mouvements extrêmes
    const bool reduced = lm_loaded && has_reduced() && !lm_extreme;
    ncnn::VkMat r05;
    if (lm_loaded && !halved_input && lm_active
            && !(lm_extreme && tta <= 1 ? infer_extreme(cmd, a, b, t, r05, error)
                                        : infer_rife(cmd, a.rgb, b.rgb, t, r05, error, reduced ? RifePass::Reduced : RifePass::Wide,
                                                     a.id, b.id)))
        return false;
    ncnn::VkMat rb;
    if (ultra && !infer_rife(cmd, b.rgb, a.rgb, 1.f - t, rb, error, reduced ? RifePass::Reduced : RifePass::Main, b.id, a.id))
        return false;
    ncnn::VkMat nv;
    ncnn::VkMat maps;
    const bool use_nv = dense_valid;
    if (use_nv)
    {
        if (!record_nv(cmd, a, b, t, nv, maps, error))
            return false;
        sel_frames_nv++;
    }
    const ncnn::VkMat* cand[5] = {&r1, r05.empty() ? nullptr : &r05, &mc, rb.empty() ? nullptr : &rb, use_nv ? &nv : nullptr};
    ncnn::VkMat out;
    const bool ok = record_selector(cmd, a, b, t, cand, maps, out, error) && convert_and_download(cmd, out, dst, error);
    if (use_nv && !cache_headroom())
    {
        // Sans mesure fiable ou sans réserve, conserver le chemin de recalcul initial.
        dense_inc_cache.release();
        dense_maps_cache.release();
    }
    return ok;
}

bool RifeEngine::cache_headroom(size_t extra, uint64_t minimum_reserve) const
{
    const ncnn::GpuInfo& info = vkdev->info;
    if (!info.support_VK_EXT_memory_budget() || !ncnn::vkGetPhysicalDeviceMemoryProperties2KHR)
        return false;
    const uint32_t type = blob_vkallocator->buffer_memory_type_index;
    if (type >= info.physicalDeviceMemoryProperties().memoryTypeCount)
        return false;
    const uint32_t heap = info.physicalDeviceMemoryProperties().memoryTypes[type].heapIndex;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2KHR props{};
    props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2_KHR;
    props.pNext = &budget;
    ncnn::vkGetPhysicalDeviceMemoryProperties2KHR(info.physicalDevice(), &props);
    const VkDeviceSize total = budget.heapBudget[heap];
    const VkDeviceSize used = budget.heapUsage[heap];
    // Réserve d'au moins 1 Gio et 20 % du budget annoncé (qui n'est pas la VRAM libre).
    const VkDeviceSize reserve = std::max<VkDeviceSize>(minimum_reserve, total / 5);
    return total > used && total - used >= reserve && total - used - reserve >= extra;
}

bool RifeEngine::record_flip(ncnn::VkCompute& cmd, const ncnn::VkMat& src, int flip, ncnn::VkMat& dst, std::string& error)
{
    // nouveau tampon : create() réutiliserait celui d'une matrice de mêmes dimensions (écriture sur la source)
    dst.release();
    dst.create(src.w, src.h, src.c, src.elemsize, 1, blob_vkallocator);
    if (dst.empty())
    {
        error = "allocation mémoire GPU impossible (TTA)";
        return false;
    }
    std::vector<ncnn::VkMat> bindings(2);
    bindings[0] = src;
    bindings[1] = dst;

    std::vector<ncnn::vk_constant_type> constants(8);
    constants[0].i = src.w;
    constants[1].i = src.h;
    constants[2].i = src.c;
    constants[3].i = src.w;
    constants[4].i = (int)src.cstep;
    constants[5].i = dst.w;
    constants[6].i = (int)dst.cstep;
    constants[7].i = flip;

    cmd.record_pipeline(pipeline_tta_flip, bindings, constants, dst);
    return true;
}

// Moyenne des variantes (retournement x sens temporel). Une soumission par
// variante : la VRAM reste celle d'une seule inférence (+ accumulateur fp32).
bool RifeEngine::interpolate_tta(const GpuFrame& a, const GpuFrame& b, float t, uint8_t* dst, std::string& error)
{
    ncnn::VkMat merged;
    if (!rife_tta_rgb(a, b, t, merged, error))
        return false;
    ncnn::VkCompute cmd(vkdev);
    return convert_and_download(cmd, merged, dst, error);
}

bool RifeEngine::rife_tta_rgb(const GpuFrame& a, const GpuFrame& b, float t, ncnn::VkMat& merged, std::string& error)
{
    const int nflips = tta >= 8 ? 4 : (tta >= 4 ? 2 : 1);
    const int variants = nflips * 2;

    ncnn::VkMat acc;
    acc.create(w_padded, h_padded, 3, 4u, 1, blob_vkallocator);
    if (acc.empty())
    {
        error = "allocation mémoire GPU impossible (TTA)";
        return false;
    }

    for (int i = 0; i < variants; i++)
    {
        const int flip = i / 2;        // 0 : aucun, 1 : horizontal, 2 : vertical, 3 : les deux
        const bool reverse = (i % 2) == 1;

        ncnn::VkCompute cmd(vkdev);
        ncnn::VkMat in0;
        ncnn::VkMat in1;
        if (!flip)
        {
            in0 = a.rgb;
            in1 = b.rgb;
        }
        else if (!record_flip(cmd, a.rgb, flip, in0, error) || !record_flip(cmd, b.rgb, flip, in1, error))
            return false;
        if (reverse)
            std::swap(in0, in1);

        ncnn::VkMat out;
        if (!infer_rife(cmd, in0, in1, reverse ? 1.f - t : t, out, error,
                        RifePass::Main, reverse ? b.id : a.id, reverse ? a.id : b.id, flip))
            return false;
        if (out.w != w_padded || out.h != h_padded || out.c != 3)
        {
            error = "sortie RIFE de dimensions inattendues (TTA)";
            return false;
        }

        std::vector<ncnn::VkMat> bindings(2);
        bindings[0] = out;
        bindings[1] = acc;

        std::vector<ncnn::vk_constant_type> constants(9);
        constants[0].i = out.w;
        constants[1].i = out.h;
        constants[2].i = 3;
        constants[3].i = out.w;
        constants[4].i = (int)out.cstep;
        constants[5].i = acc.w;
        constants[6].i = (int)acc.cstep;
        constants[7].i = flip;
        constants[8].i = i == 0 ? 1 : 0;

        cmd.record_pipeline(pipeline_tta_accumulate, bindings, constants, acc);
        if (cmd.submit_and_wait() != 0)
        {
            error = "échec d'exécution GPU (TTA)";
            return false;
        }
    }

    ncnn::VkCompute cmd(vkdev);
    merged.create(w_padded, h_padded, 3, opt.use_fp16_storage ? 2u : 4u, 1, blob_vkallocator);
    if (merged.empty())
    {
        error = "allocation mémoire GPU impossible (TTA)";
        return false;
    }
    {
        std::vector<ncnn::VkMat> bindings(2);
        bindings[0] = acc;
        bindings[1] = merged;

        std::vector<ncnn::vk_constant_type> constants(8);
        constants[0].i = acc.w;
        constants[1].i = acc.h;
        constants[2].i = 3;
        constants[3].i = acc.w;
        constants[4].i = (int)acc.cstep;
        constants[5].i = merged.w;
        constants[6].i = (int)merged.cstep;
        constants[7].f = 1.f / (float)variants;

        cmd.record_pipeline(pipeline_tta_resolve, bindings, constants, merged);
    }
    if (cmd.submit_and_wait() != 0)
    {
        error = "échec d'exécution GPU (TTA)";
        return false;
    }
    return true;
}

bool RifeEngine::roundtrip(const GpuFrame& a, uint8_t* dst, std::string& error)
{
    ncnn::VkCompute cmd(vkdev);
    return convert_and_download(cmd, a.rgb, dst, error);
}

// Trame (ou luma seule) vers l'anneau de sortie, d'un bloc : l'écriture directe par un shader coûtait jusqu'à 1 ms en 4K.
void RifeEngine::record_output(ncnn::VkCompute& cmd, const ncnn::VkMat& src, int slot)
{
    ncnn::VkMat dst = out_ring[slot];
    dst.w = src.w;
    dst.cstep = src.cstep;
    ncnn::Option o = opt;
    o.blob_vkallocator = out_alloc;
    cmd.record_clone(src, dst, o);
}

bool RifeEngine::convert_and_download(ncnn::VkCompute& cmd, const ncnn::VkMat& out_rgb, uint8_t* dst, std::string& error)
{
    ncnn::Option o = opt;
    o.blob_vkallocator = blob_vkallocator;
    o.workspace_vkallocator = blob_vkallocator;
    o.staging_vkallocator = staging_vkallocator;

    const CodeScale s = code_scale(fmt, color.full_range);

    ncnn::VkMat yuvf;
    yuvf.create((int)fmt.total_samples(), (size_t)4u, 1, blob_vkallocator);
    ncnn::VkMat packed, sharp;
    const bool sharpening = sharpen && out_slot >= 0;
    packed.create(words, (size_t)4u, 1, blob_vkallocator);
    if (sharpening)
        sharp.create(words, (size_t)4u, 1, blob_vkallocator);
    const bool direct = packed.empty() && !sharpening && out_slot >= 0;   // mémoire GPU juste : écrit dans l'anneau
    if (yuvf.empty() || (packed.empty() && !direct) || (sharpening && sharp.empty()))
    {
        error = "allocation mémoire GPU impossible (download)";
        return false;
    }
    {
        std::vector<ncnn::VkMat> bindings(2);
        bindings[0] = out_rgb;
        bindings[1] = yuvf;

        std::vector<ncnn::vk_constant_type> constants(16);
        constants[0].i = fmt.width;
        constants[1].i = fmt.height;
        constants[2].i = fmt.chroma_width();
        constants[3].i = fmt.chroma_height();
        constants[4].i = (int)fmt.luma_samples();
        constants[5].i = (int)(fmt.luma_samples() + fmt.chroma_samples());
        constants[6].i = out_rgb.w;
        constants[7].i = (int)out_rgb.cstep;
        constants[8].i = chroma_mode_x();
        constants[9].i = chroma_mode_y();
        constants[10].f = s.y_off;
        constants[11].f = s.y_range;
        constants[12].f = s.c_off;
        constants[13].f = s.c_range;
        constants[14].f = color.kr;
        constants[15].f = color.kb;

        ncnn::VkMat dispatcher;
        dispatcher.w = fmt.width;
        dispatcher.h = fmt.height;
        dispatcher.c = 2;
        cmd.record_pipeline(pipeline_rgb_to_yuv, bindings, constants, dispatcher);
    }

    // sortie différée : image empaquetée puis copiée dans le tampon de l'anneau (mémoire visible du CPU)
    const int slot = out_slot;
    out_slot = -1;
    auto pack = [&](const ncnn::VkMat& target, int first_word) {
        std::vector<ncnn::VkMat> bindings(2);
        bindings[0] = yuvf;
        bindings[1] = target;

        std::vector<ncnn::vk_constant_type> constants(6);
        constants[0].i = (int)fmt.total_samples();
        constants[1].i = words;
        constants[2].i = fmt.bytes_per_sample;
        constants[3].i = pack_dispatch_w;
        constants[4].f = (float)((1 << fmt.bit_depth) - 1);
        constants[5].i = first_word;

        ncnn::VkMat dispatcher;
        dispatcher.w = pack_dispatch_w;
        dispatcher.h = (words - first_word + pack_dispatch_w - 1) / pack_dispatch_w;
        dispatcher.c = 1;
        cmd.record_pipeline(pipeline_pack, bindings, constants, dispatcher);
    };
    std::unique_lock<std::mutex> held;   // tampons de la netteté : jusqu'à la fin de l'exécution
    if (sharpening)
    {
        // luma accentuée écrite dans l'anneau par la netteté (dernier mot commun avec la chroma compris), chroma à part
        const int per_word = 4 / fmt.bytes_per_sample;
        const int luma_words = (int)((fmt.luma_samples() + per_word - 1) / per_word);
        held = sharpen->lock();
        pack(packed, 0);
        const bool adaptive = sharpen->adaptive() && pair_a && !pair_a->detail.empty() && !pair_b->detail.empty();
        sharpen->record(cmd, packed, sharp, nullptr, adaptive ? &pair_a->detail : nullptr,
                        adaptive ? &pair_b->detail : nullptr, pair_t);
        if (luma_words < words)
            pack(sharp, luma_words);
    }
    else
        pack(direct ? out_ring[slot] : packed, 0);
    if (slot >= 0 && !direct)
        record_output(cmd, sharpening ? sharp : packed, slot);

    if (slot >= 0)
    {
        if (cmd.submit_and_wait() != 0)
        {
            error = "échec d'exécution GPU (conversion RGB -> YUV)";
            return false;
        }
        out_alloc->invalidate(out_ring[slot].data);
        return true;
    }
    ncnn::Mat out(words, (void*)dst, (size_t)4u, 1);
    cmd.record_clone(packed, out, o);

    if (cmd.submit_and_wait() != 0)
    {
        error = "échec d'exécution GPU (conversion RGB -> YUV)";
        return false;
    }
    if (out.data != (void*)dst)
    {
        // dst contient padded_frame_bytes() octets (contrat du pool de trames).
        const size_t frame_bytes = fmt.padded_frame_bytes();
        if (out.empty() || out.total() * out.elemsize < frame_bytes)
        {
            error = "buffer de sortie GPU incomplet";
            return false;
        }
        // ncnn a réalloué la destination : copie bornée à la taille de la trame.
        std::copy_n(static_cast<const uint8_t*>(out.data), frame_bytes, dst);
    }
    return true;
}

// Mode de rééchantillonnage chroma par axe (0 : aucun, 1 : co-situé, 2 : centré).
int RifeEngine::chroma_mode_x() const
{
    if (fmt.sub_x == 1)
        return 0;
    return color.siting == ChromaSiting::Center ? 2 : 1;
}

int RifeEngine::chroma_mode_y() const
{
    if (fmt.sub_y == 1)
        return 0;
    return color.siting == ChromaSiting::TopLeft ? 1 : 2;
}

std::string RifeEngine::device_name() const
{
    return vkdev ? std::string(vkdev->info.device_name()) : std::string();
}
