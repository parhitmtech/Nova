// All-reduce between nodes (docs/DISTRIBUTED.md, P5). After each node's own reduce-scatter, GPU g of every node holds
// its node's sum of chunk g, so the GPUs with the same g form a ring of their own across the nodes, a rail, and each
// rail all-reduces its chunk by the ring of ring.h. A rail moves its data in pieces: copied out of the GPU into a slot
// of host memory, sent, received into a slot of the next node's, and added in or copied over by its GPU.
//
// This file is the rail's bookkeeping only: which piece may take its next step, and in which slot. What a step does is
// behind nova_rail_ops: CUDA and MPI in nodes.cc, plain host memory with random delays in rail_check.c. Nothing here
// waits, so one thread drives every rail of a node by calling nova_rail_progress on each in turn.
#ifndef NOVA_DIST_RAIL_H
#define NOVA_DIST_RAIL_H

#include "ring.h"

#ifdef __cplusplus
extern "C" {
#endif

// Each action starts something and returns; its question says whether that is finished. `slot` is below the rail's
// `slots`; send slots and receive slots are separate. Offsets and counts are in elements.
typedef struct {
    void (*stage)(void *self, int slot, size_t offset, size_t count);  // the buffer's piece into a send slot
    int (*staged)(void *self, int slot);
    void (*send)(void *self, int slot, size_t count);                  // a send slot to the next node
    int (*sent)(void *self, int slot);
    void (*recv)(void *self, int slot, size_t count);                  // from the previous node into a receive slot
    int (*received)(void *self, int slot);
    void (*apply)(void *self, int slot, size_t offset, size_t count, int add);  // a receive slot into the buffer
    int (*applied)(void *self, int slot);
} nova_rail_ops;

// Pieces are numbered in the order they are sent: piece p of step s is s * pieces + p, in slot (that number) % slots.
// Each counter is how many pieces, from the first, have got that far, so every stage runs in order.
typedef struct {
    const nova_rail_ops *ops;
    void *self;
    int nodes, node, slots;
    size_t offset, n, piece;                 // the chunk this rail reduces, within the GPU's buffer
    size_t pieces, total;                    // pieces a step, and in all
    size_t staging, sending, sent;           // out: copies started, sends started, sends finished
    size_t receiving, applying, applied;     // in: receives started, applications started, applications finished
} nova_rail;

// The all-reduce over `nodes` nodes of the n elements from `offset`, seen from node `node`
void nova_rail_start(nova_rail *r, const nova_rail_ops *ops, void *self, int nodes, int node, size_t offset, size_t n,
                     size_t piece, int slots);

// Everything that can go on now does; 1 once the rail is finished
int nova_rail_progress(nova_rail *r);

#ifdef __cplusplus
}
#endif

#endif
