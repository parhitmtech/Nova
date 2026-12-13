// The ring's schedule checked on the CPU (cc ring.c ring_check.c && ./a.out): every operation, 1 to 8 ranks, sizes
// from 0 to more than the ranks, on host buffers of integer-valued doubles, so every sum must be exact. Also that no
// rank ever receives into the chunk it is sending at the same step, the property that lets the GPUs go at once.
#include "ring.h"
#include <stdio.h>
#include <stdlib.h>

static double value(int rank, size_t i) { return (double)((rank + 1) * 1000 + (long)(i  % 997)); }

static int check(nova_dist_op op, int ranks, size_t n)
{
    double **b = malloc(sizeof(double *) * ranks);
    for (int r = 0; r < ranks; r++)
    {
        b[r] = malloc(sizeof(double) * (n ? n : 1));
        for (size_t i = 0; i < n; i++)
        {
            // all-gather starts with each rank's own chunk only; elsewhere its buffer holds junk to overwrite
            b[r][i] = op == NOVA_DIST_ALL_GATHER ? -1.0 : value(r, i);
        }
        if (op == NOVA_DIST_ALL_GATHER) {
            nova_dist_chunk ch = nova_dist_chunk_of(n, ranks, r);
            for (size_t i = ch.offset; i < ch.offset + ch.count; i++)
            {
                b[r][i] = value(r, i);
            }
        }
    }
    nova_dist_run_host(op, ranks, b, n);
    int bad = 0;
    for (int r = 0; r < ranks; r++)
    {
        nova_dist_chunk mine = nova_dist_chunk_of(n, ranks, r);
        for (size_t i = 0; i < n; i++)
        {
            double want = 0;
            if (op == NOVA_DIST_ALL_GATHER) {
                for (int q = 0; q < ranks; q++) {
                    nova_dist_chunk ch = nova_dist_chunk_of(n, ranks, q);
                    if (i >= ch.offset && i < ch.offset + ch.count)
                    {
                        want = value(q, i);
                    }
                }
            } else {
                if (op == NOVA_DIST_REDUCE_SCATTER && (i < mine.offset || i >= mine.offset + mine.count))
                {
                    continue;  // outside rank r's chunk: scratch
                }
                for (int q = 0; q < ranks; q++)
                {
                    want += value(q, i);
                }
            }
            bad += b[r][i] != want;
        }
    }
    // Within each step, the chunk a rank sends is never the one it receives into 
    for (int s= 0; s < nova_dist_steps(op, ranks); s++)
    {
        for (int r = 0; r < ranks; r++)
        {
            bad += ranks > 1 && nova_dist_step(op, ranks, s, r).chunk == 
                                    nova_dist_step(op, ranks, s, (r + ranks - 1) % ranks).chunk;
        }
    }
    for (int r = 0; r < ranks; r++)
    {
        free(b[r]);
    }
    free(b);
    return bad;
}

int main(void)
{
    const char *names[] = {"all-reduce", "reduce-scatter", "all-gather"};
    size_t sizes[] = {0, 1, 3, 7, 8, 100, 1001};
    int failures = 0, cases = 0;
    for (int op = 0; op < 3; op++)
    {
        for (int ranks = 1; ranks <= 8; ranks++)
        {
            for (size_t k = 0; k < sizeof sizes / sizeof sizes[0]; k++) {
                int bad = check((nova_dist_op)op, ranks, sizes[k]);
                cases++;
                if (bad) {
                    failures++;
                    printf("%s, %d ranks, %zu elements: %d wrong\n", names[op], ranks, sizes[k], bad);
                }
            }
        }
    }
    printf("ring schedule: %d cases (3 operations, 1 to 8 ranks, 7 sizes), %d failed\n", cases, failures);
    return failures != 0;
}