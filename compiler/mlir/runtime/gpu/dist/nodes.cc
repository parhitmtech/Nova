// The all-reduce over several nodes (nodes.h): CUDA and MPI behind a rail's steps (rail.h). A piece leaves the GPU by a
// copy to pinned host memory and arrives by a kernel that reads it there and adds it in, so it crosses PCIe once each
// way and the CPU never touches the data. Copies out and kernels in have a stream each, so both directions of PCIe are
// in use at once.
#include "nodes.h"
#include "rail.h"
#include <cuda_runtime.h>
#include <vector>

void nova_dist_piece(float *dst, const float *src, size_t n, int add, cudaStream_t stream);  // dist.cu

namespace {

// One GPU's end of its rail
struct Rail {
    nova_rail state;
    MPI_Comm comm;
    int device, next, prev;
    size_t piece;
    float *buffer;                               // the GPU's, for the operation under way
    float *out, *in;                             // pinned: slots x piece floats each
    cudaStream_t out_stream, in_stream;
    std::vector<cudaEvent_t> out_done, in_done;  // a copy out, a kernel in: one a slot
    std::vector<MPI_Request> sends, recvs;
    cudaError_t error;
};

Rail *rail(void *self) { return (Rail *)self; }

void keep(Rail *r, cudaError_t e)
{
    if (e != cudaSuccess && r->error == cudaSuccess)
    {
        r->error = e;
    }
}

// Whether an event has happened; an error counts as yes, so that the rail finishes and reports it
int happened(Rail *r, cudaEvent_t e)
{
    cudaError_t q = cudaEventQuery(e);
    if (q == cudaErrorNotReady)
    {
        return 0;
    }
    keep(r, q);
    return 1;
}

int finished(MPI_Request *q)
{
    int done;
    MPI_Test(q, &done, MPI_STATUS_IGNORE);
    return done;
}

void stage(void *self, int slot, size_t offset, size_t count)
{
    Rail *r = rail(self);
    cudaSetDevice(r->device);
    if (count)
    {
        keep(r, cudaMemcpyAsync(r->out + slot * r->piece, r->buffer + offset, count * sizeof(float),
                                cudaMemcpyDeviceToHost, r->out_stream));
    }
    keep(r, cudaEventRecord(r->out_done[slot], r->out_stream));
}

int staged(void *self, int slot) { return happened(rail(self), rail(self)->out_done[slot]); }

// The GPU's number is the messages' tag: it keeps the rails' messages apart, and MPI keeps each rail's in order
void send(void *self, int slot, size_t count)
{
    Rail *r = rail(self);
    MPI_Isend(r->out + slot * r->piece, (int)count, MPI_FLOAT, r->next, r->device, r->comm, &r->sends[slot]);
}

int sent(void *self, int slot) { return finished(&rail(self)->sends[slot]); }

void receive(void *self, int slot, size_t count)
{
    Rail *r = rail(self);
    MPI_Irecv(r->in + slot * r->piece, (int)count, MPI_FLOAT, r->prev, r->device, r->comm, &r->recvs[slot]);
}

int received(void *self, int slot) { return finished(&rail(self)->recvs[slot]); }

void apply(void *self, int slot, size_t offset, size_t count, int add)
{
    Rail *r = rail(self);
    cudaSetDevice(r->device);
    nova_dist_piece(r->buffer + offset, r->in + slot * r->piece, count, add, r->in_stream);
    keep(r, cudaEventRecord(r->in_done[slot], r->in_stream));
}

int applied(void *self, int slot) { return happened(rail(self), rail(self)->in_done[slot]); }

const nova_rail_ops ops = {stage, staged, send, sent, receive, received, apply, applied};

}  // namespace

struct nova_nodes {
    MPI_Comm comm;
    int nodes, node, slots;
    nova_dist *d;
    std::vector<Rail> rails;
};

extern "C" nova_nodes *nova_nodes_open(MPI_Comm comm, nova_dist *d, size_t piece, int slots, const char **why)
{
    int gpus = nova_dist_ranks(d), range[2] = {gpus, -gpus}, all[2];
    MPI_Allreduce(range, all, 2, MPI_INT, MPI_MIN, comm);  // the fewest, and minus the most
    if (all[0] != -all[1])
    {
        *why = "the nodes have different numbers of GPUs";
        return NULL;
    }
    nova_nodes *x = new nova_nodes;
    MPI_Comm_dup(comm, &x->comm);  // messages of our own, apart from the caller's
    MPI_Comm_size(x->comm, &x->nodes);
    MPI_Comm_rank(x->comm, &x->node);
    x->slots = slots;
    x->d = d;
    x->rails.resize(gpus);
    int ok = 1, every;
    for (int g = 0; g < gpus; g++)
    {
        Rail &r = x->rails[g];
        r.comm = x->comm;
        r.device = g;
        r.next = (x->node + 1) % x->nodes;
        r.prev = (x->node + x->nodes - 1) % x->nodes;
        r.piece = piece;
        r.out = r.in = NULL;
        r.out_done.resize(slots);
        r.in_done.resize(slots);
        r.sends.assign(slots, MPI_REQUEST_NULL);
        r.recvs.assign(slots, MPI_REQUEST_NULL);
        cudaSetDevice(g);
        ok = ok && cudaMallocHost((void **)&r.out, slots * piece * sizeof(float)) == cudaSuccess &&
             cudaMallocHost((void **)&r.in, slots * piece * sizeof(float)) == cudaSuccess;
        cudaStreamCreateWithFlags(&r.out_stream, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&r.in_stream, cudaStreamNonBlocking);
        for (int s = 0; s < slots; s++)
        {
            cudaEventCreateWithFlags(&r.out_done[s], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&r.in_done[s], cudaEventDisableTiming);
        }
    }
    MPI_Allreduce(&ok, &every, 1, MPI_INT, MPI_MIN, x->comm);
    if (!every)
    {
        nova_nodes_close(x);
        *why = "a node has no room for its slots of pinned memory";
        return NULL;
    }
    return x;
}

extern "C" void nova_nodes_close(nova_nodes *x)
{
    if (!x)
    {
        return;
    }
    for (Rail &r : x->rails)
    {
        cudaSetDevice(r.device);
        cudaStreamDestroy(r.out_stream);
        cudaStreamDestroy(r.in_stream);
        for (int s = 0; s < x->slots; s++)
        {
            cudaEventDestroy(r.out_done[s]);
            cudaEventDestroy(r.in_done[s]);
        }
        cudaFreeHost(r.out);
        cudaFreeHost(r.in);
    }
    MPI_Comm_free(&x->comm);
    delete x;
}

// A step among the node's own GPUs: directly where every pair is linked, else by the ring
static int within(nova_nodes *x, nova_dist_op op, float **buffers, size_t n)
{
    int e = nova_dist_direct(x->d) ? nova_dist_run_direct(x->d, op, buffers, n)
                                   : nova_dist_run(x->d, op, buffers, n, (size_t)1 << 20);
    int w = nova_dist_wait(x->d);
    return e ? e : w;
}

extern "C" int nova_nodes_all_reduce(nova_nodes *x, float **buffers, size_t n)
{
    int gpus = (int)x->rails.size();
    int error = within(x, NOVA_DIST_REDUCE_SCATTER, buffers, n);
    for (int g = 0; g < gpus; g++)
    {
        Rail &r = x->rails[g];
        nova_dist_chunk ch = nova_dist_chunk_of(n, gpus, g);
        cudaSetDevice(g);
        cudaStreamSynchronize(0);  // the caller's work, which a node of one GPU has not waited for above
        r.buffer = buffers[g];
        r.error = cudaSuccess;
        nova_rail_start(&r.state, &ops, &r, x->nodes, x->node, ch.offset, ch.count, r.piece, x->slots);
    }
    for (int left = gpus; left;)
    {
        left = 0;
        for (Rail &r : x->rails)
        {
            left += !nova_rail_progress(&r.state);
        }
    }
    for (Rail &r : x->rails)
    {
        error = error ? error : (int)r.error;
    }
    int last = within(x, NOVA_DIST_ALL_GATHER, buffers, n);
    return error ? error : last;
}
