// The ring's schedule for collectives across N ranks (docs/DISTRIBUTED.md, P1): which chunk each rank sends to the 
// next at each step, and whether the receiver adds it into its own copy or copies it. Plain C, no GPU: the CPU
// check (ring_check.c) runs it on N host buffers, and the GPU transport (dist.cu) carries it out on N GPUs.
#ifndef NOVA_DIST_RING_H
#define NOVA_DIST_RING_H 

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
    #endif 

    typedef enum {
        NOVA_DIST_ALL_REDUCE,       // every rank ends with the sum of all ranks' buffers
        NOVA_DIST_REDUCE_SCATTER,   // rank r ends with chunk r of the sum (in place: the rest of its buffer is scratch)
        NOVA_DIST_ALL_GATHER,       // rank r starts with chunk r; every rank ends with every chunk
    } nova_dist_op;

    // A chunk of a buffer: chunk c of n elements over N ranks, as even as possible (the first n % N one longer)
    typedef struct {
        size_t offset, count;
    } nova_dist_chunk;

    nova_dist_chunk nova_dist_chunk_of(size_t n, int ranks, int c);

    // The steps an operation takes: N - 1 for reduce-scatter and all-gather, 2(N - 1) for all-reduce
    int nova_dist_steps(nova_dist_op op, int ranks);

    // At a step, rank r sends this chunk to rank (r + 1) mod N, which adds it into its own (add = 1) or copies it 
    typedef struct {
        int chunk, add;
    } nova_dist_send;

    nova_dist_send nova_dist_step(nova_dist_op op, int ranks, int step, int rank);

    // The whole operation on N host buffers of n doubles each, in place: the CPU reference for the schedule
    void nova_dist_run_host(nova_dist_op op, int ranks, double **buffers, size_t n);

    #ifdef __cplusplus
}
#endif

#endif 