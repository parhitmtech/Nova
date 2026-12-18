// The all-reduce over several nodes against NCCL's (docs/DISTRIBUTED.md, P5), one process a node:
//     mpirun -n NODES --map-by ppr:1:node ./nodes_bench [--gpus N] [--piece FLOATS] [--slots N] [--largest BYTES]
// First what the network itself carries: 64 MB from each node's host memory to the next's, by MPI alone. Then for each
// size, both all-reduces on the same buffers, every result checked exactly (the data are small integers, so float sums
// are exact whatever the order), and the bus bandwidth as NCCL's tests report it, bytes / time x 2(R - 1)/R over all
// R GPUs. A run takes as long as its slowest node. NCCL is opened at run time from NCCL_LIB, as in dist_bench.
#include "nodes.h"
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <functional>
#include <thread>
#include <vector>

// The NCCL functions used, by their C signatures (nccl.h); enums by value: ncclFloat32 = 7, ncclSum = 0
typedef void *ncclComm_t;
struct ncclUniqueId {
    char internal[128];
};
struct Nccl {
    int (*getUniqueId)(ncclUniqueId *);
    int (*commInitRank)(ncclComm_t *, int, ncclUniqueId, int);
    int (*allReduce)(const void *, void *, size_t, int, int, ncclComm_t, cudaStream_t);
    int (*groupStart)(void);
    int (*groupEnd)(void);
    std::vector<ncclComm_t> comms;
    std::vector<cudaStream_t> streams;
};

// Whether every process can say yes
static bool all_say(bool yes)
{
    int mine = yes, all;
    MPI_Allreduce(&mine, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return all;
}

static bool open_nccl(Nccl &n, const char *path, int nodes, int node, int gpus)
{
    void *h = path ? dlopen(path, RTLD_NOW) : NULL;
    if (h)
    {
        *(void **)&n.getUniqueId = dlsym(h, "ncclGetUniqueId");
        *(void **)&n.commInitRank = dlsym(h, "ncclCommInitRank");
        *(void **)&n.allReduce = dlsym(h, "ncclAllReduce");
        *(void **)&n.groupStart = dlsym(h, "ncclGroupStart");
        *(void **)&n.groupEnd = dlsym(h, "ncclGroupEnd");
    }
    if (!all_say(h && n.getUniqueId && n.commInitRank && n.allReduce && n.groupStart && n.groupEnd))
    {
        return false;
    }
    ncclUniqueId id;
    bool ok = node != 0 || n.getUniqueId(&id) == 0;
    MPI_Bcast(&id, sizeof id, MPI_BYTE, 0, MPI_COMM_WORLD);
    if (!all_say(ok))
    {
        return false;
    }
    n.comms.resize(gpus);
    n.streams.resize(gpus);
    std::vector<int> failed(gpus);
    std::vector<std::thread> threads;
    for (int g = 0; g < gpus; g++)  // each call returns only once every GPU of every node has made its own
    {
        threads.emplace_back([&, g] {
            cudaSetDevice(g);
            cudaStreamCreateWithFlags(&n.streams[g], cudaStreamNonBlocking);
            failed[g] = n.commInitRank(&n.comms[g], nodes * gpus, id, node * gpus + g);
        });
    }
    for (std::thread &t : threads)
    {
        t.join();
    }
    return all_say(std::count(failed.begin(), failed.end(), 0) == gpus);
}

static float value(int rank, size_t i) { return (float)((rank + 1) + (int)(i % 7)); }

// Each GPU's buffer set to its own values
static void fill(std::vector<float *> &b, std::vector<float> &host, size_t n, int first)
{
    for (size_t g = 0; g < b.size(); g++)
    {
        for (size_t i = 0; i < n; i++)
        {
            host[i] = value(first + (int)g, i);
        }
        cudaSetDevice((int)g);
        cudaMemcpy(b[g], host.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();  // a copy from pageable memory can return early (dist_bench.cu)
    }
}

// Whether every GPU of every node holds the sum over all `ranks`
static bool right(std::vector<float *> &b, std::vector<float> &host, size_t n, int ranks)
{
    float sums[7];
    for (int k = 0; k < 7; k++)
    {
        sums[k] = 0;
        for (int r = 0; r < ranks; r++)
        {
            sums[k] += value(r, k);
        }
    }
    bool ok = true;
    for (size_t g = 0; g < b.size(); g++)
    {
        cudaSetDevice((int)g);
        cudaMemcpy(host.data(), b[g], n * sizeof(float), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < n && ok; i++)
        {
            ok = host[i] == sums[i % 7];
        }
    }
    return all_say(ok);
}

// The median time of `reps` runs, each as long as its slowest node's
static double timed(int reps, const std::function<void()> &run)
{
    std::vector<double> t(reps);
    for (double &one : t)
    {
        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();
        run();
        one = MPI_Wtime() - start;
    }
    MPI_Allreduce(MPI_IN_PLACE, t.data(), reps, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    std::sort(t.begin(), t.end());
    return t[reps / 2];
}

static void network(int nodes, int node)
{
    const int n = 16 << 20;
    float *out, *in;
    cudaSetDevice(0);
    if (!all_say(cudaMallocHost((void **)&out, n * sizeof(float)) == cudaSuccess &&
                 cudaMallocHost((void **)&in, n * sizeof(float)) == cudaSuccess))
    {
        return;
    }
    memset(out, 0, n * sizeof(float));
    double t = timed(11, [&] {
        MPI_Sendrecv(out, n, MPI_FLOAT, (node + 1) % nodes, 0, in, n, MPI_FLOAT, (node + nodes - 1) % nodes, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    });
    if (node == 0)
    {
        printf("the network, node to node by MPI alone: %.1f GB/s each way at once\n", n * sizeof(float) / t / 1e9);
    }
    cudaFreeHost(out);
    cudaFreeHost(in);
}

int main(int argc, char **argv)
{
    int level, nodes, node, gpus = 0, slots = 8;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
    MPI_Comm_size(MPI_COMM_WORLD, &nodes);
    MPI_Comm_rank(MPI_COMM_WORLD, &node);
    size_t piece = 1 << 20, largest = (size_t)1 << 30;  // 4 MB a piece; up to 1 GB
    for (int i = 1; i + 1 < argc; i += 2)
    {
        size_t v = strtoull(argv[i + 1], NULL, 10);
        if (!strcmp(argv[i], "--gpus"))
        {
            gpus = (int)v;
        }
        else if (!strcmp(argv[i], "--piece"))
        {
            piece = v;
        }
        else if (!strcmp(argv[i], "--slots"))
        {
            slots = (int)v;
        }
        else if (!strcmp(argv[i], "--largest"))
        {
            largest = v;
        }
    }
    if (gpus == 0)
    {
        cudaGetDeviceCount(&gpus);
    }
    char host_name[MPI_MAX_PROCESSOR_NAME];
    int length;
    MPI_Get_processor_name(host_name, &length);
    const char *why = "another node could not open its GPUs";
    nova_dist *d = nova_dist_open(gpus, &why);
    printf("node %d: %s, %d GPUs%s\n", node, host_name, gpus, !d ? ", not opened" : nova_dist_direct(d) ? ", each pair linked" : ", in a ring");
    fflush(stdout);
    nova_nodes *x = all_say(d != NULL) ? nova_nodes_open(MPI_COMM_WORLD, d, piece, slots, &why) : NULL;
    if (!x)
    {
        fprintf(stderr, "nodes_bench: node %d: %s\n", node, why);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    std::vector<float *> b(gpus);
    bool room = true;
    for (int g = 0; g < gpus; g++)
    {
        cudaSetDevice(g);
        room = room && cudaMalloc(&b[g], largest) == cudaSuccess;
    }
    if (!all_say(room))
    {
        fprintf(stderr, "nodes_bench: no room for %zu bytes on every GPU\n", largest);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    network(nodes, node);
    Nccl nccl;
    bool have_nccl = open_nccl(nccl, getenv("NCCL_LIB"), nodes, node, gpus);
    int ranks = nodes * gpus, failures = 0;
    if (node == 0)
    {
        printf("%d nodes of %d GPUs, pieces of %zu floats in %d slots; NCCL: %s\n\n", nodes, gpus, piece, slots,
               have_nccl ? getenv("NCCL_LIB") : "not opened (NCCL_LIB)");
        printf("%-11s %11s  %10s  %10s  %s\n", "all-reduce", "bytes", "ours GB/s", "NCCL GB/s", "results");
    }
    std::vector<float> host(largest / sizeof(float));
    for (size_t bytes = 4096; bytes <= largest; bytes *= 4)
    {
        size_t n = bytes / sizeof(float);
        int reps = bytes >= (64 << 20) ? 5 : 21, error = 0;
        double scale = n * sizeof(float) * 2.0 * (ranks - 1) / ranks / 1e9, ref = 0;
        auto ours = [&] {
            int e = nova_nodes_all_reduce(x, b.data(), n);
            error = error ? error : e;
        };
        auto theirs = [&] {
            nccl.groupStart();
            for (int g = 0; g < gpus; g++)
            {
                nccl.allReduce(b[g], b[g], n, 7, 0, nccl.comms[g], nccl.streams[g]);
            }
            nccl.groupEnd();
            for (int g = 0; g < gpus; g++)
            {
                cudaSetDevice(g);
                cudaStreamSynchronize(nccl.streams[g]);
            }
        };
        fill(b, host, n, node * gpus);
        ours();
        bool ok = right(b, host, n, ranks), nok = true;
        double mine = scale / timed(reps, ours);
        ok = all_say(ok && !error);
        if (have_nccl)
        {
            fill(b, host, n, node * gpus);
            theirs();
            nok = right(b, host, n, ranks);
            ref = scale / timed(reps, theirs);
        }
        failures += !ok + !nok;
        if (node == 0)
        {
            printf("%-11s %11zu  %10.1f  %10.1f  %s\n", "", n * sizeof(float), mine, ref,
                   ok && nok ? "exact" : (!ok ? "OURS WRONG" : "NCCL WRONG"));
            fflush(stdout);
        }
    }
    nova_nodes_close(x);
    nova_dist_close(d);
    if (node == 0)
    {
        printf("\n%s\n", failures ? "FAILED" : "ok");
    }
    MPI_Finalize();
    return failures != 0;
}
