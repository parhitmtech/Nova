// The rail's bookkeeping (rail.h): a piece is sent once the piece it is made of has been applied, a step earlier, and
// a slot is used again only when the piece before it in that slot is finished with.
#include "rail.h"

void nova_rail_start(nova_rail *r, const nova_rail_ops *ops, void *self, int nodes, int node, size_t offset, size_t n,
                     size_t piece, int slots)
{
    size_t longest = nova_dist_chunk_of(n, nodes, 0).count;  // chunk 0 is never shorter than another
    r->ops = ops;
    r->self = self;
    r->nodes = nodes;
    r->node = node;
    r->slots = slots;
    r->offset = offset;
    r->n = n;
    r->piece = piece;
    r->pieces = (longest + piece - 1) / piece;
    r->total = r->pieces * (size_t)nova_dist_steps(NOVA_DIST_ALL_REDUCE, nodes);
    r->staging = r->sending = r->sent = 0;
    r->receiving = r->applying = r->applied = 0;
}

// Piece k as node `from` sends it: where it is in the GPU's buffer. Its count is 0 past the end of a shorter chunk;
// it is sent all the same, so that both ends number the pieces alike.
static size_t place(const nova_rail *r, size_t k, int from, size_t *offset, int *add)
{
    nova_dist_send s = nova_dist_step(NOVA_DIST_ALL_REDUCE, r->nodes, (int)(k / r->pieces), from);
    nova_dist_chunk ch = nova_dist_chunk_of(r->n, r->nodes, s.chunk);
    size_t lo = k % r->pieces * r->piece;
    *add = s.add;
    *offset = r->offset + ch.offset + lo;
    if (lo >= ch.count)
    {
        return 0;
    }
    return ch.count - lo < r->piece ? ch.count - lo : r->piece;
}

int nova_rail_progress(nova_rail *r)
{
    const nova_rail_ops *o = r->ops;
    size_t slots = (size_t)r->slots, offset, count;
    int add, prev = (r->node + r->nodes - 1) % r->nodes;

    // In: post receives early, so that the network never waits for one
    while (r->receiving < r->total && r->receiving - r->applied < slots)
    {
        count = place(r, r->receiving, prev, &offset, &add);
        o->recv(r->self, (int)(r->receiving++ % slots), count);
    }
    while (r->applying < r->receiving && o->received(r->self, (int)(r->applying % slots)))
    {
        count = place(r, r->applying, prev, &offset, &add);
        o->apply(r->self, (int)(r->applying++ % slots), offset, count, add);
    }
    while (r->applied < r->applying && o->applied(r->self, (int)(r->applied % slots)))
    {
        r->applied++;
    }

    // Out: the first step's pieces are this node's own; a later step's are what the step before it applied
    while (r->staging < r->total && r->staging - r->sent < slots && r->staging < r->applied + r->pieces)
    {
        count = place(r, r->staging, r->node, &offset, &add);
        o->stage(r->self, (int)(r->staging++ % slots), offset, count);
    }
    while (r->sending < r->staging && o->staged(r->self, (int)(r->sending % slots)))
    {
        count = place(r, r->sending, r->node, &offset, &add);
        o->send(r->self, (int)(r->sending++ % slots), count);
    }
    while (r->sent < r->sending && o->sent(r->self, (int)(r->sent % slots)))
    {
        r->sent++;
    }
    return r->sent == r->total && r->applied == r->total;
}
