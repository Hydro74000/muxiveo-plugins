// Réécritures du graphe au chargement, mêmes poids et mêmes calculs ; un graphe non reconnu reste inchangé.
#ifndef MUXIVEO_GRAPH_FUSION_H
#define MUXIVEO_GRAPH_FUSION_H
#include <string>

// Réduit avant d'assembler, découpe avant d'agrandir, supprime les copies en double. Après make_uhd_param, qui lit la
// forme d'origine.
int reorder_copies(const std::string& param, std::string& result);

// Addition résiduelle, son facteur par canal et son activation en une couche.
int fuse_residual_activations(const std::string& param, std::string& result);
#endif
