// The ring's schedule (ring.h). Reduce-scatter: at step s, rank r sends chunk (r - s - 1) mod N to r + 1, which adds
// it in. The chunk a rank sends at step s + 1 is the one it received at step s, now with one more rank's share, so
// after N - 1 steps rank r holds all N shares of chunk r. All-gather: at step s, rank r sends chunk (r - s) mod N, 
// starting with its own, and the receiver copies it; after N - 1 steps every rank has every chunk. All-reduce is a 
// reduce-scatter followed by an all-gather.
#include "ring.h"

static int mod(int a, int n) { return ((a % n) + n) % n; }

nova_dist_chunk nova_dist_chunk_of(size_t n, int ranks, int c)
{
    size_t base = n / ranks, extra = n % ranks, k = (size_t)c;
    nova_dist_chunk ch;
    ch.count = base + (k < extra ? 1 : 0);
    ch.offset = k * base + (k < extra ? k : extra);
    return ch;
}

int nova_dist_steps(nova_dist_op op, int ranks)
{
    return op == NOVA_DIST_ALL_REDUCE ? 2 * (ranks - 1) : ranks - 1;
}

nova_dist_send nova_dist_step(nova_dist_op op, int ranks, int step, int rank)
{
    nova_dist_send s;
    if (op == NOVA_DIST_REDUCE_SCATTER || (op == NOVA_DIST_ALL_REDUCE && step < ranks - 1)) {
        s.chunk = mod(rank - step - 1, ranks);
        s.add = 1;
    } else {
        int g = op == NOVA_DIST_ALL_REDUCE ? step - (ranks - 1) : step;  // the all-gather's own step
        s.chunk = mod(rank - g, ranks);
        s.add = 0;
    }
    return s;
}

void nova_dist_run_host(nova_dist_op op, int ranks, double **buffers, size_t n)
{
    for (int step = 0; step < nova_dist_steps(op, ranks); step++)
    {
        // Within a step no rank receives into the chunk it sends (it sends the one it received last step), so the 
        // ranks can go in any order, as on the GPUs they go at once
        for (int r = 0; r < ranks; r++)
        {
            nova_dist_send s = nova_dist_step(op, ranks, step, r);
            nova_dist_chunk ch = nova_dist_chunk_of(n, ranks, s.chunk);
            double *src = buffers[r] + ch.offset, *dst = buffers[(r + 1) % ranks] + ch.offset;
            for (size_t i = 0; i < ch.count; i++)
            {
                dst[i] = s.add ? dst[i] + src[i] : src[i];
            }
        }
    }
}