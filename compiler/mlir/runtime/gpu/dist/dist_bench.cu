// The ring's collectives on a node's GPUs against NCCL's (docs/DISTRIBUTED.md, P1):
//     ./dist_bench [--ranks N] [--nccl PATH/libnccl.so.2] [--piece FLOATS]
// For each operation and size (4 KB to 1 GB), the ring, the direct exchange (P5, where every pair of GPUs is linked)
// and NCCL's are run on the same buffers, every result is checked exactly (the data are small integers, so float
// sums are exact whatever the order), and the bus bandwidth is reported as NCCL's tests report it: bytes / time x
// 2(N - 1)/N for all-reduce, x (N - 1)/N for reduce-scatter and all-gather, the data each link carried, comparable
// across N. NCCL is opened at run time (PyTorch's wheel ships libnccl.so.2), so nothing links against it, and
// without it the ring is still measured.
#include "dist.h"
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <vector>

// The few NCCL functions used, by their C signatures (nccl.h); enums by value: ncclFloat32 = 7, ncclSum = 0
typedef void * ncclComm_t;
struct Nccl {
    int (*commInitAll)(ncclComm_t *, int, const int *);
    int (*allReduce)(const void *, void *, size_t, int, int, ncclComm_t, cudaStream_t);
    int (*reduceScatter)(const void *, void *, size_t, int, int, ncclComm_t, cudaStream_t);
    int (*allGather)(const void *, void *, size_t, int, ncclComm_t, cudaStream_t);
    int (*groupStart)(void);
    int (*groupEnd)(void);
    std::vector<ncclComm_t> comms;
    std::vector<cudaStream_t> streams;
};

static bool open_nccl(Nccl &n, const char *path, int ranks)
{
    void *h = dlopen(path, RTLD_NOW);
    if (!h)
    {
        return false;
    }
    *(void **)&n.commInitAll = dlsym(h, "ncclCommInitAll");
    *(void **)&n.allReduce = dlsym(h, "ncclAllReduce");
    *(void **)&n.reduceScatter = dlsym(h, "ncclReduceScatter");
    *(void **)&n.allGather = dlsym(h, "ncclAllGather");
    *(void **)&n.groupStart = dlsym(h, "ncclGroupStart");
    *(void **)&n.groupEnd = dlsym(h, "ncclGroupEnd");
    if (!n.commInitAll || !n.allReduce || !n.reduceScatter || !n.allGather || !n.groupStart || !n.groupEnd)
    {
        return false;
    }
    n.comms.resize(ranks);
    std::vector<int> devs(ranks);
    for (int r = 0; r < ranks; r++)
    {
        devs[r] = r;
    }
    if (n.commInitAll(n.comms.data(), ranks, devs.data()) != 0)
    {
        return false;
    }
    n.streams.resize(ranks);
    for (int r = 0; r < ranks; r++) {
        cudaSetDevice(r);
        cudaStreamCreateWithFlags(&n.streams[r], cudaStreamNonBlocking);
    }
    return true;
}

// NCCL's operations in place, with its conventions: reduce-scatter's output is rank r's chunk, all-gather's input is
// rank r's chunk, both inside the full buffer (n divisible by N, as NCCL requires equal chunks)
static void run_nccl(Nccl& n, nova_dist_op op, float** b, size_t count, int ranks)
{
    size_t c = count / ranks;
    n.groupStart();
    for (int r = 0; r < ranks; r++) {
        if (op == NOVA_DIST_ALL_REDUCE)
        {
            n.allReduce(b[r], b[r], count, 7, 0, n.comms[r], n.streams[r]);
        }
        else if (op == NOVA_DIST_REDUCE_SCATTER)
        {
            n.reduceScatter(b[r], b[r] + r * c, c, 7, 0, n.comms[r], n.streams[r]);
        }
        else 
        {
            n.allGather(b[r] + r * c, b[r], c, 7, n.comms[r], n.streams[r]);
        }
    }
    n.groupEnd();
    for (int r = 0; r < ranks; r++) {
        cudaSetDevice(r);
        cudaStreamSynchronize(n.streams[r]);
    }
}

static float value(int rank, size_t i) { return (float)((rank + 1) + (int)(i % 7)); }

// Each rank's buffer set as the operation expects it on entry
static void fill(nova_dist_op op, float** b, std::vector<float> &host, size_t n, int ranks)
{
    for (int r = 0; r < ranks; r++) {
        for (size_t i = 0; i < n; i++)
        {
            nova_dist_chunk ch = nova_dist_chunk_of(n, ranks, r);
            bool own = i >= ch.offset && i < ch.offset  + ch.count;
            host[i] = op == NOVA_DIST_ALL_GATHER && !own ? -1.0f : value(r, i);
        }
        cudaSetDevice(r);
        cudaMemcpy(b[r], host.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        // A copy from pageable memory can return before it reaches the GPU, and both the ring and NCCL run on
        // non-blocking streams, which do not wait for it: so wait here, or a collective reads a half-written buffer
        cudaDeviceSynchronize();
    }
}

// Whether every rank's result is right, element by element
static bool right(nova_dist_op op, float** b, std::vector<float> &host, size_t n, int ranks)
{
    for (int r= 0; r < ranks; r++) {
        cudaSetDevice(r);
        cudaMemcpy(host.data(), b[r], n * sizeof(float), cudaMemcpyDeviceToHost);
        nova_dist_chunk mine = nova_dist_chunk_of(n, ranks, r);
        for (size_t i = 0; i < n; i++) {
            float want = 0;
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
                    continue;
                }
                for (int q = 0; q < ranks; q++)
                {
                    want += value(q, i);
                }
            }
            if (host[i] != want)
            {
                return false;
            }
        }
    }
    return true;
}

static double now()
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char** argv)
{
    int ranks = 0;
    size_t piece = 1 << 20;  // 4 MB of floats a piece
    const char *nccl_path = getenv("NCCL_LIB");
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ranks") && i + 1 < argc)
        {
            ranks = atoi(argv[++i]);
        }
        else if (!strcmp(argv[i], "--nccl") && i + 1 < argc)
        {
            nccl_path = argv[++i];
        }
        else if (!strcmp(argv[i], "--piece") && i + 1 < argc)
        {
            piece = strtoull(argv[++i], NULL, 10);
        }
    }
    if (ranks == 0)
    {
        cudaGetDeviceCount(&ranks);
    }
    const char *why = "";
    nova_dist *d = nova_dist_open(ranks, &why);
    if (!d) {
        fprintf(stderr, "dist_bench: %d GPUs: %s\n", ranks, why);
        return 1;
    }
    Nccl nccl;
    bool have_nccl = nccl_path && open_nccl(nccl, nccl_path, ranks);
    printf("%d GPUs (%s), pieces of %zu floats; NCCL: %s\n", ranks, ranks > 1 ? "peer access between neighbors" : "one", 
            piece, have_nccl ? nccl_path : "not found (NCCL_LIB or --nccl)");
    
    size_t largest = (size_t)1 << 28;  // 1 GB of floats
    std::vector<float *> b(ranks);
    for (int r = 0; r < ranks; r++) {
        cudaSetDevice(r);
        if (cudaMalloc(&b[r], largest * sizeof(float)) != cudaSuccess) {
            fprintf(stderr, "dist_bench: no room for 1 GB on GPU %d\n", r);
            return 1;
        }
    }
    std::vector<float> host(largest);
    const char *names[] = {"all-reduce", "reduce-scatter", "all-gather"};
    int failures = 0;
    for (int op = 0; op < 3; op++) {
        double factor = (op == NOVA_DIST_ALL_REDUCE ? 2.0 : 1.0) * (ranks - 1) / ranks;
        printf("\n%-15s %10s  %14s  %14s  %14s  %s\n", names[op], "bytes", "ring GB/s", "direct GB/s", "NCCL GB/s",
               "results");
        for (size_t bytes = 4096; bytes <= largest * sizeof(float); bytes *= 4) {
            size_t n = bytes / sizeof(float);
            n -= n % ranks;  // equal chunks, as NCCL needs
            nova_dist_op o = (nova_dist_op)op;
            // Ring: checked once, then timed (median of several runs; fewer at the largest sizes)
            fill(o, b.data(), host, n, ranks);
            nova_dist_run(d, o, b.data(), n, piece);
            nova_dist_wait(d);
            bool ok = right(o, b.data(), host, n, ranks);
            int reps = bytes >= (64 << 20) ? 5 : 20;
            std::vector<double> t;
            for (int k = 0; k < reps; k++) {
                double t0 = now();
                nova_dist_run(d, o, b.data(), n, piece);
                nova_dist_wait(d);
                t.push_back(now() - t0);
            }
            std::sort(t.begin(), t.end());
            double ring = n * sizeof(float) / t[reps / 2] * factor / 1e9;
            double direct = 0, ref = 0;
            bool dok = true, nok = true;
            if (nova_dist_direct(d)) {
                fill(o, b.data(), host, n, ranks);
                nova_dist_run_direct(d, o, b.data(), n);
                nova_dist_wait(d);
                dok = right(o, b.data(), host, n, ranks);
                t.clear();
                for (int k = 0; k < reps; k++) {
                    double t0 = now();
                    nova_dist_run_direct(d, o, b.data(), n);
                    nova_dist_wait(d);
                    t.push_back(now() - t0);
                }
                std::sort(t.begin(), t.end());
                direct = n * sizeof(float) / t[reps / 2] * factor / 1e9;
            }
            if (have_nccl) {
                fill(o, b.data(), host, n, ranks);
                run_nccl(nccl, o, b.data(), n, ranks);
                nok = right(o, b.data(), host, n, ranks);
                t.clear();
                for (int k = 0; k < reps; k++) {
                    double t0 = now();
                    run_nccl(nccl, o, b.data(), n, ranks);
                    t.push_back(now() - t0);
                }
                std::sort(t.begin(), t.end());
                ref = n * sizeof(float) / t[reps / 2] * factor / 1e9;
            }
            failures += !ok + !dok + !nok;
            printf("%-15s %10zu  %14.1f  %14.1f  %14.1f  %s\n", "", n * sizeof(float), ring, direct, ref,
                    ok && dok && nok ? "exact" : (!ok ? "RING WRONG" : !dok ? "DIRECT WRONG" : "NCCL WRONG"));
        }
    }
    nova_dist_close(d);
    printf("\n%s\n", failures ? "FAILED" : "ok");
    return failures != 0;
}