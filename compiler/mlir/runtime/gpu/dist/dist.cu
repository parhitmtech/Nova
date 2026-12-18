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
    bool direct;                      // every GPU can read every other's memory
    std::vector<cudaEvent_t> last;    // the end of each GPU's last step of a direct operation
};

enum { MAX_DIRECT = 16 };  // the most GPUs a direct operation's kernels take pointers to

// dst[i] += src[i] (or = src[i]): src on the neighbor GPU, read through peer access
__global__ void ring_piece(float *dst, const float *src, size_t n, int add)
{
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    {
        dst[i] = add ? dst[i] + src[i] : src[i];
    }
}

// n floats of src added into dst (or copied over it) on a stream's GPU; src on another GPU, or in pinned host memory
void nova_dist_piece(float *dst, const float *src, size_t n, int add, cudaStream_t stream)
{
    int threads = 256;
    size_t blocks = (n + threads - 1) / threads;
    if (n)
    {
        ring_piece<<<(int)(blocks > 1024 ? 1024 : blocks), threads, 0, stream>>>(dst, src, n, add);
    }
}

// Each rank's buffer, and the chunks of them an operation is on
struct Direct {
    float *buffer[MAX_DIRECT];
    size_t offset[MAX_DIRECT], count[MAX_DIRECT];
    int ranks, me;
};

// This GPU's chunk of every buffer, summed into its own: read from all the others at once, added in rank order
__global__ void direct_reduce(Direct d)
{
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < d.count[d.me]; i += stride)
    {
        size_t at = d.offset[d.me] + i;
        float sum = d.buffer[0][at];
        for (int r = 1; r < d.ranks; r++)
        {
            sum += d.buffer[r][at];
        }
        d.buffer[d.me][at] = sum;
    }
}

// Every other GPU's chunk copied from its buffer: an element of each in turn, so that all the links work at once
__global__ void direct_gather(Direct d)
{
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < d.count[0]; i += stride)
    {
        for (int r = 0; r < d.ranks; r++)
        {
            if (r != d.me && i < d.count[r])
            {
                d.buffer[d.me][d.offset[r] + i] = d.buffer[r][d.offset[r] + i];
            }
        }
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
    // The other pairs too, where they can: with all of them, an operation can go directly
    bool direct = ranks <= MAX_DIRECT;
    for (int r = 0; r < ranks; r++)
    {
        for (int q = 0; q < ranks; q++)
        {
            int can = 0;
            if (q == r)
            {
                continue;
            }
            cudaSetDevice(r);
            cudaDeviceCanAccessPeer(&can, r, q);
            cudaError_t e = can ? cudaDeviceEnablePeerAccess(q, 0) : cudaErrorPeerAccessUnsupported;
            direct = direct && (e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled);
            cudaGetLastError();  // clear it: without this pair there is still the ring
        }
    }
    nova_dist *d = new nova_dist;
    d->ranks = ranks;
    d->direct = direct;
    d->streams.resize(ranks);
    d->last.resize(ranks);
    for (int r = 0; r < ranks; r++) {
        cudaSetDevice(r);
        cudaStreamCreateWithFlags(&d->streams[r], cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&d->last[r], cudaEventDisableTiming);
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
        cudaEventDestroy(d->last[r]);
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
                nova_dist_piece(buffers[to] + ch.offset + lo, buffers[r] + ch.offset + lo, len, send.add,
                                d->streams[to]);
                cudaEventRecord(event(s, p, to), d->streams[to]);
            }
        }
    }
    return (int)cudaGetLastError();
}

extern "C" int nova_dist_direct(const nova_dist *d) { return d->direct; }

// A step starts on a GPU once every GPU has finished the step before (its `last` event). A reduce-scatter writes only
// each GPU's own chunk, which no other reads; an all-gather writes over the chunks the others read in the
// reduce-scatter before it, which is why it waits for all of them and not only for the sums it copies.
extern "C" int nova_dist_run_direct(nova_dist *d, nova_dist_op op, float **buffers, size_t n)
{
    int N = d->ranks;
    if (N == 1 || n == 0)
    {
        return 0;
    }
    Direct a;
    a.ranks = N;
    for (int r = 0; r < N; r++)
    {
        nova_dist_chunk ch = nova_dist_chunk_of(n, N, r);
        a.buffer[r] = buffers[r];
        a.offset[r] = ch.offset;
        a.count[r] = ch.count;
        cudaSetDevice(r);
        cudaStreamSynchronize(0);  // the caller's work on its default stream
    }
    int threads = 256;
    size_t blocks = (a.count[0] + threads - 1) / threads;
    if (blocks > 2048)
    {
        blocks = 2048;
    }
    for (int gather = op == NOVA_DIST_ALL_GATHER; gather <= (op != NOVA_DIST_REDUCE_SCATTER); gather++)
    {
        for (int r = 0; r < N; r++)
        {
            cudaSetDevice(r);
            for (int q = 0; q < N; q++)
            {
                cudaStreamWaitEvent(d->streams[r], d->last[q], 0);
            }
        }
        for (int r = 0; r < N; r++)
        {
            cudaSetDevice(r);
            a.me = r;
            if (gather)
            {
                direct_gather<<<(int)blocks, threads, 0, d->streams[r]>>>(a);
            }
            else
            {
                direct_reduce<<<(int)blocks, threads, 0, d->streams[r]>>>(a);
            }
            cudaEventRecord(d->last[r], d->streams[r]);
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