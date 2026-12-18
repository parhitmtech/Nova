// Collectives over the GPUs of several nodes (docs/DISTRIBUTED.md, P5): one process a node, each driving its own GPUs
// (dist.h), with MPI between them. An all-reduce goes by levels, since a link between nodes is several times slower
// than one within: the node's GPUs reduce-scatter, each GPU's rail (rail.h) all-reduces its chunk with the same GPU of
// the other nodes, and the node's GPUs all-gather. Between M nodes that sends 2(M - 1)/M of the buffer out of each.
#ifndef NOVA_DIST_NODES_H
#define NOVA_DIST_NODES_H

#include "dist.h"
#include <mpi.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nova_nodes nova_nodes;

// `d` is this node's GPUs, as many on every node. Each rail moves pieces of up to `piece` floats through `slots` slots
// of pinned host memory each way. Called by every process of `comm`, as everything here is; NULL, with the reason in
// *why, if it cannot.
nova_nodes *nova_nodes_open(MPI_Comm comm, nova_dist *d, size_t piece, int slots, const char **why);
void nova_nodes_close(nova_nodes *x);

// buffers[g], n floats on this node's GPU g, become the sum of every GPU's of every node. Returns when it is done: 0,
// or a CUDA error code.
int nova_nodes_all_reduce(nova_nodes *x, float **buffers, size_t n);

#ifdef __cplusplus
}
#endif

#endif
