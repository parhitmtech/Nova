// The all-reduce over several nodes checked on the CPU (docs/DISTRIBUTED.md, P5): M nodes of N GPUs, all in this
// process, as host buffers. Each node reduce-scatters among its GPUs, its rails (rail.h) all-reduce each GPU's chunk
// across the nodes, and each node all-gathers; every buffer must then hold the sum of all M x N. Copies and messages
// finish after random delays, and a slot's data is moved only when its step finishes, so a slot or a piece used again
// too early gives a wrong sum. The data are small integers, so every sum must be exact.
#include "rail.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_SLOTS = 4, MAX_PIECE = 64, WIRE = 64 };

// A fixed generator, so a failure repeats
static unsigned long long seed = 1;
static int later(void)
{
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    return (int)(seed >> 33) % 4;  // a step finishes on the first to the fourth time it is asked about
}

// A message on its way between two nodes, in order
typedef struct {
    double data[WIRE][MAX_PIECE];
    size_t count[WIRE], in, out;
} wire;

// A piece's copy or message under way: done when `wait` reaches 0
typedef struct {
    int wait, open, add;
    size_t offset, count;
    double data[MAX_PIECE];
} slot;

typedef struct {
    double *buffer;
    wire *from, *to;
    slot out[MAX_SLOTS], in[MAX_SLOTS];
    int bad;  // a message of another length than the receiver expected
} gpu;

static void stage(void *self, int s, size_t offset, size_t count)
{
    slot *x = &((gpu *)self)->out[s];
    x->offset = offset;
    x->count = count;
    x->wait = later();
    x->open = 1;
}

static int staged(void *self, int s)
{
    gpu *g = self;
    slot *x = &g->out[s];
    if (x->wait-- > 0)
    {
        return 0;
    }
    memcpy(x->data, g->buffer + x->offset, x->count * sizeof(double));
    return 1;
}

static void send(void *self, int s, size_t count)
{
    (void)count;
    ((gpu *)self)->out[s].wait = later();
}

static int sent(void *self, int s)
{
    gpu *g = self;
    slot *x = &g->out[s];
    if (x->wait-- > 0 || g->to->in - g->to->out == WIRE)
    {
        x->wait = x->wait < 0 ? 0 : x->wait;
        return 0;
    }
    memcpy(g->to->data[g->to->in % WIRE], x->data, x->count * sizeof(double));
    g->to->count[g->to->in++ % WIRE] = x->count;
    return 1;
}

static void receive(void *self, int s, size_t count)
{
    slot *x = &((gpu *)self)->in[s];
    x->count = count;
    x->wait = later();
}

static int received(void *self, int s)
{
    gpu *g = self;
    slot *x = &g->in[s];
    if (x->wait-- > 0 || g->from->in == g->from->out)
    {
        x->wait = x->wait < 0 ? 0 : x->wait;
        return 0;
    }
    g->bad += g->from->count[g->from->out % WIRE] != x->count;
    memcpy(x->data, g->from->data[g->from->out++ % WIRE], x->count * sizeof(double));
    return 1;
}

static void apply(void *self, int s, size_t offset, size_t count, int add)
{
    slot *x = &((gpu *)self)->in[s];
    x->offset = offset;
    x->count = count;
    x->add = add;
    x->wait = later();
}

static int applied(void *self, int s)
{
    gpu *g = self;
    slot *x = &g->in[s];
    if (x->wait-- > 0)
    {
        return 0;
    }
    for (size_t i = 0; i < x->count; i++)
    {
        g->buffer[x->offset + i] = x->add ? g->buffer[x->offset + i] + x->data[i] : x->data[i];
    }
    return 1;
}

static const nova_rail_ops host = {stage, staged, send, sent, receive, received, apply, applied};

static double value(int rank, size_t i) { return (double)((rank + 1) * 1000 + (long)(i % 997)); }

// 0 if every GPU ends with the sum, else how many elements are wrong, or -1 if the rails stop short
static int check(int nodes, int gpus, size_t n, size_t piece, int slots)
{
    int all = nodes * gpus, bad = 0, left;
    double **b = malloc(sizeof(double *) * all);
    gpu *g = calloc(all, sizeof(gpu));
    wire *w = calloc(all, sizeof(wire));
    nova_rail *rails = malloc(sizeof(nova_rail) * all);
    for (int r = 0; r < all; r++)
    {
        b[r] = malloc(sizeof(double) * (n ? n : 1));
        for (size_t i = 0; i < n; i++)
        {
            b[r][i] = value(r, i);
        }
    }
    for (int m = 0; m < nodes; m++)
    {
        nova_dist_run_host(NOVA_DIST_REDUCE_SCATTER, gpus, b + m * gpus, n);
        for (int k = 0; k < gpus; k++)
        {
            int r = m * gpus + k;
            nova_dist_chunk ch = nova_dist_chunk_of(n, gpus, k);
            g[r].buffer = b[r];
            g[r].to = &w[r];  // the wire from node m to the next, for GPU k
            g[r].from = &w[(m + nodes - 1) % nodes * gpus + k];
            nova_rail_start(&rails[r], &host, &g[r], nodes, m, ch.offset, ch.count, piece, slots);
        }
    }
    long turns = 0;
    do {
        left = 0;
        for (int r = 0; r < all; r++)
        {
            left += !nova_rail_progress(&rails[r]);
        }
    } while (left && ++turns < 1000000);
    for (int m = 0; m < nodes; m++)
    {
        nova_dist_run_host(NOVA_DIST_ALL_GATHER, gpus, b + m * gpus, n);
    }
    for (int r = 0; r < all; r++)
    {
        bad += g[r].bad;
        for (size_t i = 0; i < n; i++)
        {
            double want = 0;
            for (int q = 0; q < all; q++)
            {
                want += value(q, i);
            }
            bad += b[r][i] != want;
        }
        free(b[r]);
    }
    free(b);
    free(g);
    free(w);
    free(rails);
    return left ? -1 : bad;
}

int main(void)
{
    size_t sizes[] = {0, 1, 3, 7, 100, 1001}, pieces[] = {1, 5, 64};
    int cases = 0, failures = 0;
    for (int nodes = 1; nodes <= 5; nodes++)
    {
        for (int gpus = 1; gpus <= 4; gpus++)
        {
            for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++)
            {
                for (size_t p = 0; p < sizeof pieces / sizeof pieces[0]; p++)
                {
                    for (int slots = 1; slots <= MAX_SLOTS; slots++)
                    {
                        int bad = check(nodes, gpus, sizes[s], pieces[p], slots);
                        cases++;
                        if (bad)
                        {
                            failures++;
                            printf("%d nodes of %d GPUs, %zu elements in pieces of %zu, %d slots: %s (%d)\n", nodes,
                                   gpus, sizes[s], pieces[p], slots, bad < 0 ? "never finishes" : "wrong", bad);
                        }
                    }
                }
            }
        }
    }
    printf("rails: %d cases (1 to 5 nodes of 1 to 4 GPUs, 6 sizes, 3 pieces, 1 to 4 slots), %d failed\n", cases,
           failures);
    return failures != 0;
}
