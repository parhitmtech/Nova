// The ring on real GPUs (dist.h). Each step of the schedule is carried out by its receivers: GPU r + 1 runs a kernel
// that reads the chunk straight out of GPU r's memory (peer access over NVLink or PCIe) and adds it into, or copies
// it over, its own. A chunk goes in pieces, and every (rank, step, piece) records an event when its piece is final,
// so the receiver of the next step starts on a piece as soon as that piece is ready, not when the whole chunk is:
// the pieces of consecutive steps flow through the ring like a pipeline.
//
// No piece is overwritten while a neighbor still reads it: the all-gather writes over chunks the reduce-scatter had
// rank r + 1 read, but each piece's chain of events runs back around the ring through every rank, and reaches the 
// reader at the very step of its read; a stream runs in order, so the read is done before the event the writer waits
// on.
#include "dist.h"
#include <cuda_runtime.h>
#include <stdlib.h>
#include <vector>

struct nova_dist {
    int ranks;
    std::vector<cudaStream_t> streams;
    std::vector<cudaEvent_t> events;  // a pool, reused across calls: steps x pieces x ranks
};

// dst[i] += src[i] (or = src[i]): src on the neighbor GPU, read through peer access
__global__ void ring_piece(float *dst, const float *src, size_t n, int add)
{
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    {
        dst[i] = add ? dst[i] + src[i] : src[i];
    }
}

extern "C" nova_dist *nova_dist_open(int ranks, const char **why)
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < ranks || ranks < 1) {
        *why = "fewer GPUs than ranks";
        return NULL;
    }
    for (int r = 0; r < ranks && ranks > 1; r++) {
        int prev = (r + ranks - 1) % ranks, can = 0;
        cudaDeviceCanAccessPeer(&can, r, prev);
        if (!can) {
            *why = "a GPU cannot read its ring neighbor's memory (no peer access)";
            return NULL;
        }
        cudaSetDevice(r);
        cudaError_t e = cudaDeviceEnablePeerAccess(prev, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            *why = cudaGetErrorString(e);
            return NULL;
        }
        cudaGetLastError();  // clear "already enabled"
    }
    nova_dist *d = new nova_dist;
    d->ranks = ranks;
    d->streams.resize(ranks);
    for (int r = 0; r < ranks; r++) {
        cudaSetDevice(r);
        cudaStreamCreateWithFlags(&d->streams[r], cudaStreamNonBlocking);
    }
    return d;
}

extern "C" void nova_dist_close(nova_dist *d)
{
    if (!d)
    {
        return;
    }
    nova_dist_wait(d);
    for (cudaEvent_t e : d->events)
    {
        cudaEventDestroy(e);
    }
    for (int r = 0; r < d->ranks; r++) {
        cudaSetDevice(r);
        cudaStreamDestroy(d->streams[r]);
    }
    delete d;
}

extern "C" int nova_dist_ranks(const nova_dist *d) { return d->ranks; }

extern "C" int nova_dist_run(nova_dist *d, nova_dist_op op, float **buffers, size_t n, size_t piece)
{
    int N = d->ranks, steps = nova_dist_steps(op, N);
    if (steps == 0 || n == 0)
    {
        return 0;
    }
    size_t longest = nova_dist_chunk_of(n, N, 0).count;  // chunk 0 is never shorter than another
    size_t pieces = piece ? (longest + piece - 1) / piece : 1;
    if (!piece)
    {
        piece = longest;
    }
    // An event for each (step, piece, rank), created once and reused by later calls
    size_t need = (size_t)steps * pieces * N;
    while (d->events.size() < need) {
        int r = (int)(d->events.size() % N);  // an event belongs to the device it is recorded on
        cudaSetDevice(r);
        cudaEvent_t e;
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess)
        {
            return (int)cudaGetLastError();
        }
        d->events.push_back(e);
    }
    auto event = [&](int step, size_t p, int rank) { return d->events[((size_t)step * pieces + p) * N + rank]; };
    // Every rank's buffer is ready (the caller's work on its default stream is done) before the ring touches it
    for (int r = 0; r < N; r++) {
        cudaSetDevice(r);
        cudaStreamSynchronize(0);
    }
    for (int s = 0; s < steps; s++)
    {
        for (size_t p = 0; p < pieces; p++) 
        {
            for (int r = 0; r < N; r++)
            {
                int to = (r + 1) % N;
                nova_dist_send send = nova_dist_step(op, N, s, r);
                nova_dist_chunk ch = nova_dist_chunk_of(n, N, send.chunk);
                size_t lo = p * piece;
                if (lo >= ch.count)
                {
                    continue;
                }
                size_t len = ch.count - lo < piece ? ch.count - lo : piece;
                cudaSetDevice(to);
                // The sender's piece is final once the sender received it, a step earlier
                if (s > 0)
                {
                    cudaStreamWaitEvent(d->streams[to], event(s - 1, p, r), 0);
                }
                int threads = 256, blocks = (int)((len + threads - 1) / threads);
                if (blocks > 1024)
                {
                    blocks = 1024;
                }
                ring_piece<<<blocks, threads, 0, d->streams[to]>>>(buffers[to] + ch.offset + lo,
                                                                    buffers[r] + ch.offset + lo, len, send.add);
                cudaEventRecord(event(s, p, to), d->streams[to]);
            }
        }
    }
    return (int)cudaGetLastError();
}

extern "C" int nova_dist_wait(nova_dist *d)
{
    for (int r = 0; r < d->ranks; r++) {
        cudaSetDevice(r);
        cudaError_t e = cudaStreamSynchronize(d->streams[r]);
        if (e != cudaSuccess)
        {
            return (int)e;
        }
    }
    return 0;
}