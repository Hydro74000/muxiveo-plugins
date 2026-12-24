#include "graph_fusion.h"

#include <cmath>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <vector>

namespace {
struct Layer
{
    std::string kind, name;
    std::vector<std::string> in, out;
    std::map<std::string, std::string> params;
};

bool value_is(const Layer& layer, const char* key, const char* expected)
{
    const auto found = layer.params.find(key);
    return found == layer.params.end() || found->second == expected;
}

bool valid_slope(const Layer& layer)
{
    if (layer.params.empty()) return true;
    if (layer.params.size() != 1 || !layer.params.count("0")) return false;
    std::istringstream stream(layer.params.at("0"));
    stream.imbue(std::locale::classic());
    float slope;
    if (!(stream >> slope) || !std::isfinite(slope)) return false;
    stream >> std::ws;
    return stream.eof();
}

// Graphe lu en entier, ou refusé : noms uniques, entrées déjà produites, nombres annoncés exacts.
bool parse(const std::string& param, std::vector<Layer>& layers)
{
    std::istringstream stream(param);
    int magic, layer_count, blob_count;
    if (!(stream >> magic >> layer_count >> blob_count) || magic != 7767517 || layer_count <= 0) return false;
    std::string line, token;
    std::getline(stream, line);
    std::set<std::string> names, blobs;
    while (std::getline(stream, line))
    {
        std::istringstream row(line);
        Layer layer;
        int ni, no;
        if (!(row >> layer.kind)) continue;
        if (!(row >> layer.name >> ni >> no) || ni < 0 || no <= 0 || !names.insert(layer.name).second) return false;
        for (int i = 0; i < ni; i++)
        {
            if (!(row >> token) || !blobs.count(token)) return false;
            layer.in.push_back(token);
        }
        for (int i = 0; i < no; i++)
        {
            if (!(row >> token) || !blobs.insert(token).second) return false;
            layer.out.push_back(token);
        }
        while (row >> token)
        {
            const auto eq = token.find('=');
            if (eq == std::string::npos || !layer.params.emplace(token.substr(0, eq), token.substr(eq + 1)).second) return false;
        }
        layers.push_back(std::move(layer));
    }
    return layers.size() == (size_t)layer_count && blobs.size() == (size_t)blob_count;
}

std::string print(const std::vector<Layer>& layers)
{
    size_t blobs = 0;
    for (const Layer& layer : layers) blobs += layer.out.size();
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << "7767517\n" << layers.size() << " " << blobs << "\n";
    for (const Layer& layer : layers)
    {
        text << layer.kind << " " << layer.name << " " << layer.in.size() << " " << layer.out.size();
        for (const auto& value : layer.in) text << " " << value;
        for (const auto& value : layer.out) text << " " << value;
        for (const auto& item : layer.params) text << " " << item.first << "=" << item.second;
        text << "\n";
    }
    return text.str();
}

std::map<std::string, int> count_uses(const std::vector<Layer>& layers)
{
    std::map<std::string, int> uses;
    for (const Layer& layer : layers)
        for (const auto& blob : layer.in) uses[blob]++;
    return uses;
}

// Réécriture des copies, sur un graphe sans Split.
class Copies
{
public:
    std::vector<Layer> layers;
    std::set<std::string> names;   // couches et tenseurs du graphe d'origine, puis créés ici

    bool step()
    {
        uses = count_uses(layers);
        producers.clear();
        for (size_t i = 0; i < layers.size(); i++)
            for (const auto& blob : layers[i].out) producers[blob] = i;
        for (size_t i = 0; i < layers.size(); i++)
            if (drop_identity(i) || resize_first(i) || join(i) || crop_first(i) || share(i)) return true;
        return false;
    }

private:
    std::map<std::string, int> uses;
    std::map<std::string, size_t> producers;

    std::string fresh(std::string name)
    {
        while (!names.insert(name).second) name += "_";
        return name;
    }
    const Layer* source(const std::string& blob, const char* kind) const
    {
        const auto found = producers.find(blob);
        return found != producers.end() && layers[found->second].kind == kind ? &layers[found->second] : nullptr;
    }
    static bool bilinear(const Layer& l)
    {
        // agrandissement ou réduction par des facteurs seuls : la taille de sortie ne dépend que de celle de l'entrée
        for (const auto& item : l.params)
            if (item.first != "0" && item.first != "1" && item.first != "2") return false;
        return l.kind == "Interp" && l.in.size() == 1 && l.out.size() == 1 && l.params.count("0") && l.params.at("0") == "2";
    }
    static bool channel_concat(const Layer& l) { return l.kind == "Concat" && value_is(l, "0", "0") && l.params.size() <= 1; }
    // tranche de canaux [début, fin[
    static bool channel_crop(const Layer& l, int& first, int& last)
    {
        const auto single = [&](const char* key, int& value) {
            const auto found = l.params.find(key);
            if (found == l.params.end()) return false;
            std::istringstream row(found->second);
            int count;
            char comma;
            return (row >> count >> comma >> value) && count == 1 && comma == ',' && (row >> std::ws).eof();
        };
        int axis;
        return l.kind == "Crop" && l.in.size() == 1 && l.out.size() == 1 && l.params.size() == 3 && single("-23309", first)
               && single("-23310", last) && single("-23311", axis) && axis == 0 && first >= 0 && last > first;
    }
    void replace(const std::string& old, const std::string& blob)
    {
        for (Layer& layer : layers)
            for (auto& in : layer.in)
                if (in == old) in = blob;
    }

    // rééchantillonnage sans facteur : copie
    bool drop_identity(size_t i)
    {
        const Layer l = layers[i];
        if (!bilinear(l) || l.params.size() != 1 || !uses[l.out[0]]) return false;
        // une image, pas un vecteur, que la couche mettrait en trois dimensions
        if (!source(l.in[0], "Concat") && !source(l.in[0], "Eltwise") && !source(l.in[0], "PixelShuffle") && !source(l.in[0], "Interp"))
            return false;
        layers.erase(layers.begin() + i);
        replace(l.out[0], l.in[0]);
        return true;
    }
    // assembler des tenseurs déjà réduits, au lieu de réduire leur assemblage
    bool resize_first(size_t i)
    {
        const Layer l = layers[i];
        const Layer* found = bilinear(l) ? source(l.in[0], "Concat") : nullptr;
        if (!found || !channel_concat(*found) || uses[l.in[0]] != 1) return false;
        Layer concat = *found;
        const size_t at = producers[l.in[0]];
        std::vector<Layer> parts;
        for (size_t k = 0; k < concat.in.size(); k++)
        {
            Layer part = l;
            part.name = fresh(l.name + "_" + std::to_string(k));
            part.in = {concat.in[k]};
            part.out = {fresh(l.out[0] + "_" + std::to_string(k))};
            concat.in[k] = part.out[0];
            parts.push_back(part);
        }
        concat.out = l.out;
        parts.push_back(concat);
        layers.erase(layers.begin() + i);
        layers.insert(layers.begin() + i, parts.begin(), parts.end());
        layers.erase(layers.begin() + at);
        return true;
    }
    // deux assemblages à la suite : un seul
    bool join(size_t i)
    {
        if (!channel_concat(layers[i])) return false;
        for (size_t k = 0; k < layers[i].in.size(); k++)
        {
            const std::string blob = layers[i].in[k];
            const Layer* inner = source(blob, "Concat");
            if (!inner || !channel_concat(*inner) || uses[blob] != 1) continue;
            const std::vector<std::string> in = inner->in;
            std::vector<std::string>& target = layers[i].in;
            target.erase(target.begin() + k);
            target.insert(target.begin() + k, in.begin(), in.end());
            layers.erase(layers.begin() + producers[blob]);
            return true;
        }
        return false;
    }
    // découper avant d'agrandir, si rien ne lit le tenseur agrandi entier ; canaux de la première image assemblée
    bool crop_first(size_t i)
    {
        int first, last;
        const Layer crop = layers[i];
        if (!channel_crop(crop, first, last)) return false;
        const Layer* concat = source(crop.in[0], "Concat");
        if (concat && channel_concat(*concat) && last <= 3 && source(concat->in[0], "mvo.Clamp"))
        {
            layers[i].in = {concat->in[0]};
            if (uses[crop.in[0]] == 1) layers.erase(layers.begin() + producers[crop.in[0]]);
            return true;
        }
        const Layer* found = source(crop.in[0], "Interp");
        if (!found || !bilinear(*found)) return false;
        for (const Layer& reader : layers)
            for (const auto& blob : reader.in)
                if (blob == crop.in[0] && !channel_crop(reader, first, last)) return false;
        const Layer resize = *found;
        layers[i].in = resize.in;
        layers[i].out = {fresh(crop.out[0] + "_low")};
        Layer after = resize;
        after.name = fresh(resize.name + "_" + crop.name);
        after.in = layers[i].out;
        after.out = crop.out;
        layers.insert(layers.begin() + i + 1, after);
        if (uses[crop.in[0]] == 1) layers.erase(layers.begin() + producers[crop.in[0]]);
        return true;
    }
    // même découpe ou même rééchantillonnage déjà faits
    bool share(size_t i)
    {
        const Layer l = layers[i];
        int first, last;
        if (!bilinear(l) && !channel_crop(l, first, last)) return false;
        for (size_t k = 0; k < i; k++)
            if (layers[k].kind == l.kind && layers[k].in == l.in && layers[k].params == l.params && uses[l.out[0]])
            {
                const std::string kept = layers[k].out[0];
                layers.erase(layers.begin() + i);
                replace(l.out[0], kept);
                return true;
            }
        return false;
    }
};
}

int reorder_copies(const std::string& param, std::string& result)
{
    result = param;
    Copies graph;
    std::vector<Layer> parsed;
    if (!parse(param, parsed)) return 0;
    std::map<std::string, std::string> origin;
    for (Layer& layer : parsed)
    {
        graph.names.insert(layer.name);
        graph.names.insert(layer.out.begin(), layer.out.end());
        for (auto& blob : layer.in)
        {
            const auto found = origin.find(blob);
            if (found != origin.end()) blob = found->second;
        }
        if (layer.kind != "Split") graph.layers.push_back(std::move(layer));
        else
            for (const auto& blob : layer.out)
            {
                // tenseurs que le moteur lit par leur nom
                if (blob == "out0" || blob == "154" || blob == "166") return 0;
                origin[blob] = layer.in[0];
            }
    }
    int steps = 0;
    while (steps < 1000 && graph.step()) steps++;
    if (!steps) return 0;
    // ncnn exige un Split par tenseur lu plusieurs fois
    std::map<std::string, int> uses = count_uses(graph.layers), read;
    std::vector<Layer> output;
    for (Layer& layer : graph.layers)
    {
        for (auto& blob : layer.in)
            if (uses[blob] > 1) blob += "_splitncnn_" + std::to_string(read[blob]++);
        const std::vector<std::string> made = layer.out;
        output.push_back(std::move(layer));
        for (const auto& blob : made)
        {
            if (uses[blob] < 2) continue;
            Layer split;
            split.kind = "Split";
            split.name = "splitncnn_" + blob;
            split.in = {blob};
            for (int k = 0; k < uses[blob]; k++) split.out.push_back(blob + "_splitncnn_" + std::to_string(k));
            output.push_back(std::move(split));
        }
    }
    std::vector<Layer> checked;
    const std::string rewritten = print(output);
    if (!parse(rewritten, checked)) return 0;
    result = rewritten;
    return steps;
}

int fuse_residual_activations(const std::string& param, std::string& result)
{
    result = param;
    std::vector<Layer> layers;
    if (!parse(param, layers)) return 0;
    std::map<std::string, int> consumers = count_uses(layers);
    std::set<std::string> gains;   // facteurs par canal, constants
    for (const Layer& layer : layers)
        if (layer.kind == "MemoryData" && layer.out.size() == 1
            && layer.params.count("0") && layer.params.at("0") == "1" && layer.params.count("1") && layer.params.at("1") == "1"
            && layer.params.count("2") && layer.params.size() == 3)
            gains.insert(layer.out[0]);
    const auto plain = [](const Layer& layer, const char* op) {
        for (const auto& item : layer.params)
            if (item.first != "0" && item.first != "1" && item.first != "2") return false;
        return layer.kind == "BinaryOp" && value_is(layer, "0", op) && value_is(layer, "1", "0") && layer.in.size() == 2 && layer.out.size() == 1;
    };
    int fused = 0;
    std::vector<Layer> output;
    for (size_t i = 0; i < layers.size(); i++)
    {
        Layer& a = layers[i];
        if (i + 1 < layers.size())
        {
            const Layer& b = layers[i + 1];
            if (plain(a, "0") && a.out[0] != "out0" && consumers[a.out[0]] == 1 && b.kind == "ReLU" && b.in == a.out
                && b.out.size() == 1 && valid_slope(b))
            {
                // Le nom de l'addition reste unique ; aucune couche pondérée ne change.
                a.kind = "rife.AddRelu";
                a.out = b.out;
                a.params = b.params;
                i++;
                fused++;
                // facteur par canal du premier terme : troisième entrée
                if (!output.empty() && plain(output.back(), "2") && output.back().params.count("0") && output.back().out[0] == a.in[0]
                    && consumers[a.in[0]] == 1 && gains.count(output.back().in[1]) && output.back().out[0] != "out0")
                {
                    const Layer scaled = output.back();
                    output.pop_back();
                    a.in = {scaled.in[0], a.in[1], scaled.in[1]};
                }
            }
        }
        output.push_back(std::move(a));
    }
    if (!fused) return 0;
    result = print(output);
    return fused;
}
