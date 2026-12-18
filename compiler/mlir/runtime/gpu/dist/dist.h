// Collectives across the GPUs of one node, by the ring of ring.h (docs/DISTRIBUTED.md, P1). One process drives every
// GPU: with peer access, a kernel on GPU r + 1 reads GPU r's memory directly (NVLink or PCIe).
#ifndef NOVA_DIST_H
#define NOVA_DIST_H

#include "ring.h"

#ifdef __cplusplus
extern "C" {
    #endif

    typedef struct nova_dist nova_dist;

    // GPUs 0 .. ranks - 1, each reading its ring predecessor's memory; NULL, with the reason in *why, if they cannot
    nova_dist *nova_dist_open(int ranks, const char **why);
    void nova_dist_close(nova_dist *d);
    int nova_dist_ranks(const nova_dist *d);

    // The operation on buffers[r], n floats on GPU r, in place, moving each chunk in pieces of up to `piece` floats so
    // that consecutive steps overlap. Returns 0, or a CUDA error code. Asynchronous: nova_dist_wait waits for it.
    int nova_dist_run(nova_dist *d, nova_dist_op op, float **buffers, size_t n, size_t piece);
    int nova_dist_wait(nova_dist *d);

    // Whether every GPU can read every other's memory, and the operation done directly then (P5): each GPU takes what it
    // needs from all the others at once, over all its links, in one step for a reduce-scatter or an all-gather and two
    // for an all-reduce. Returns and waits as nova_dist_run.
    int nova_dist_direct(const nova_dist *d);
    int nova_dist_run_direct(nova_dist *d, nova_dist_op op, float **buffers, size_t n);

    #ifdef __cplusplus
}
#endif

#endif