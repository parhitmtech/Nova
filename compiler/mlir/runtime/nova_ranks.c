// Data parallelism's runtime (docs/DISTRIBUTED.md, P2 and P3): a program compiled with --data-parallel=N runs as N
// ranks, threads of one process, each running the whole of main on its own share of each training step's rows. The
// compiler has decided everything else: which rows each rank takes, which tensors are summed over the ranks, in which
// buckets, and where each sum starts and where the program waits for it. This file carries that out.
//
// Each rank has a communication thread beside the one that runs the program. A sum the program starts (a bucket of
// gradients, nova_bucket_start) goes on that thread's queue, and the program goes on with the backward pass while it
// runs; nova_grads_wait waits until the queue is empty. Every rank starts the same sums in the same order, so the
// communication threads take part in the same sum at the same time.
//
// A sum is P1's ring (gpu/dist/ring.c, the schedule the GPU transport also runs), on host memory: at each step,
// rank r adds or copies one chunk of its predecessor's buffer into its own, then the ranks meet at a barrier. At a
// step, the chunk r writes is never the one its successor reads (they are one chunk apart), so a barrier per step is
// all the order it needs, as one event per piece was on the GPU.
//
// ZeRO (P3): with --zero stage 1 or 2, a bucket's gradients are reduce-scattered instead of all-reduced: each tensor 
// is cut into N shares (nova_dist_chunk_of), and rank r ends with the sum of share r of each, which is all its
// optimizer step needs. The bucket is laid out by rank (every tensor's share 0, then every tensor's share 1, ...), so
// rank r's shares are one chunk of the ring. After the optimizer's steps, the weights' shares are all-gathered the same
// way (nova_params_gather). A reduce-scatter and an all-gather move the bytes an all-reduce does. At stage 2 the full
// gradient is freed once its sum is scattered, and the rank's share is kept (grad_shard). At stage 3 the weights too
// are kept as shares (nova_shard_weight), and gathered whole before each use (nova_gather_weight), into a new tensor
// the program frees after the use.
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu/dist/ring.h"
#include "nova_runtime.h"

// What nova_runtime.c gives this file: a tensor's gradient, allocated if it has none, and the memory counts
double* nova_grad_of(NovaTensor* t);
void nova_count_into(int64_t* pair);
void nova_count_bytes(int64_t change);
void nova_set_memory_counts(int64_t peak, int64_t live);

typedef enum
{
    SUM,            // a tensor's elements, all-reduced in place (nova_all_reduce)
    GRADS,          // a bucket's gradients, all-reduced (stage 0)
    GRAD_SHARES,    // a bucket's gradients, reduce-scattered: each rank its shares (stages 1 and 2)
    WEIGHTS,        // a bucket of weights, each rank's shares all-gathered (after a sharded optimizer step)
    GATHER,         // stage 3: a compact weight's shares all-gathered into a new tensor (data)
    BLOCKS,         // tensor parallelism: N equal blocks of data, each rank's own one in place, all-gathered 
} Kind;

// One collective over the ranks
typedef struct Job 
{
    Kind kind;
    double* data;               // SUM: the tensor's elements; GATHER: where the whole weight goes

    size_t n;
    NovaTensor** tensors;       // the bucket's tensors
    int count;
    struct Job* next;
} Job;

typedef struct 
{
    int id;
    int32_t (*main)(void);
    int32_t status;
    int64_t counts[2];          // the rank's memory: live, peak (both its threads count here)
    pthread_t program, communication;
    pthread_mutex_t lock;
    pthread_cond_t changed;
    Job *head, *tail;           // the communication thread's queue
    int64_t started, done;      // collectives started and finished
    int stop;
    NovaTensor** bucket;        // the bucket being filled (nova_bucket_add)
    int held, room;
} Rank;

static int rank_count;
static int zero_stage;          // ZeRO's stage, 0 to 2 (nova_set_zero)
static Rank* ranks;
static double** buffers;  // each rank's buffer in the collective running now: the ring reads its predecessor's
static pthread_barrier_t meet;
static _Thread_local Rank* me;

int64_t nova_rank(void) { return me ? me->id : 0; }

// The stage of ZeRO the compiler chose; the main it writes calls this before nova_spmd
void nova_set_zero(int64_t stage) { zero_stage = (int)stage; }

// Rank r's part of the ring's operation on its buffer data, cut into N chunks: chunk c is at[c] to at[c + 1] - 1
static void ring(nova_dist_op op, int r, double* data, const size_t* at)
{
    int N = rank_count;
    buffers[r] = data;
    pthread_barrier_wait(&meet);
    int from = (r + N - 1) % N;
    for (int s = 0; s < nova_dist_steps(op, N); s++)
    {
        nova_dist_send send = nova_dist_step(op, N, s, from);
        size_t lo = at[send.chunk], count = at[send.chunk + 1] - lo;
        const double* in = buffers[from] + lo;
        double* out = data + lo;
        if (send.add)
        {
            for (size_t i = 0; i < count; i++) out[i] += in[i];
        }
        else 
        {
            memcpy(out, in, count * sizeof(double));
        }
        pthread_barrier_wait(&meet);  // every rank's step done before any reads the next chunk
    }
}

// A tensor's share q
static nova_dist_chunk share(const NovaTensor* t, int q) { return nova_dist_chunk_of((size_t)t->size, rank_count, q); }

// A bucket laid out by rank: every tensor's share 0, then every tensor's share 1, and so on; at[q] is where rank q's 
// shares start. from(t) is what each tensor gives: its gradient or its elements.
static double* by_rank(Job* job, size_t* at, double* (*from)(NovaTensor*))
{
    double* flat = (double*)malloc((job->n ? job->n : 1) * sizeof(double));
    size_t pos = 0;
    for (int q = 0; q < rank_count; q++)
    {
        at[q] = pos;
        for (int k = 0; k < job->count; k++)
        {
            nova_dist_chunk c = share(job->tensors[k], q);
            memcpy(flat + pos, from(job->tensors[k]) + c.offset, c.count * sizeof(double));
            pos += c.count;
        }
    }
    at[rank_count] = pos;
    return flat;
}

static double* grad_of(NovaTensor* t) { return t->grad; }
static double* data_of(NovaTensor* t) { return t->data; }

static void run_job(int r, Job* job)
{
    int N = rank_count;
    size_t* at = (size_t*)malloc((size_t)(N + 1) * sizeof(size_t));
    if (job->kind == SUM  || job->kind == GRADS)
    {
        double* data = job->data;
        if (job->kind == GRADS)  // its gradients one after another in one buffer, summed, then back
        {
            data = (double*)malloc((job->n ? job->n : 1) * sizeof(double));
            size_t pos = 0;
            for (int k = 0; k < job->count; k++)
            {
                memcpy(data + pos, job->tensors[k]->grad, (size_t)job->tensors[k]->size * sizeof(double));
                pos += (size_t)job->tensors[k]->size;
            }
        }
        for (int c= 0; c <= N; c++) at[c] = c < N ? nova_dist_chunk_of(job->n, N, c).offset : job->n;
        ring(NOVA_DIST_ALL_REDUCE, r, data, at);
        if (job->kind == GRADS)
        {
            size_t pos = 0;
            for (int k = 0; k < job->count; k++)
            {
                memcpy(job->tensors[k]->grad, data + pos, (size_t)job->tensors[k]->size * sizeof(double));
                pos += (size_t)job->tensors[k]->size;
            }
            free(data);
        }
    }
    else if (job->kind == GRAD_SHARES)
    {
        double* flat = by_rank(job, at, grad_of);
        ring(NOVA_DIST_REDUCE_SCATTER, r, flat, at);
        size_t pos = at[r];
        for (int k = 0; k < job->count; k++)  // this rank's shares, summed
        {
            NovaTensor* t = job->tensors[k];
            size_t n = (size_t)(t->shard_hi - t->shard_lo);
            if (zero_stage >= 2)  // the share kept; the full gradient freed (this thread counts in the rank's memory)
            {
                if (!t->grad_shard)
                {
                    t->grad_shard = (double*)malloc((n ? n : 1) * sizeof(double));
                    nova_count_bytes((int64_t)n * (int64_t)sizeof(double));
                }
                memcpy(t->grad_shard, flat + pos, n * sizeof(double));
                free(t->grad);
                t->grad = NULL;
                nova_count_bytes(-t->size * (int64_t)sizeof(double));
            }
            else 
            {
                memcpy(t->grad + t->shard_lo, flat + pos, n * sizeof(double));
            }
            pos += n;
        }
        free(flat);
    }
    else if (job->kind == GATHER)  // a compact weight's share, then every rank's, into data
    {
        NovaTensor* t = job->tensors[0];
        for (int q = 0; q <= N; q++) at[q] = q < N ? share(t, q).offset : (size_t)t->size;
        memcpy(job->data + at[r], t->data, (at[r + 1] - at[r]) * sizeof(double));
        ring(NOVA_DIST_ALL_GATHER, r, job->data, at);
    }
    else if (job->kind == BLOCKS)
    {
        for (int q = 0; q <= N; q++) at[q] = (size_t)q * (job->n / (size_t)N);
        ring(NOVA_DIST_ALL_GATHER, r, job->data, at);
    }
    else  // WEIGHTS: each rank's shares to every rank
    {
        double* flat = by_rank(job, at, data_of);
        ring(NOVA_DIST_ALL_GATHER, r, flat, at);
        for (int q = 0; q < N; q++)
        {
            size_t pos = at[q];
            for (int k = 0; k < job->count; k++)
            {
                nova_dist_chunk c = share(job->tensors[k], q);
                memcpy(job->tensors[k]->data + c.offset, flat + pos, c.count * sizeof(double));
                pos += c.count;
            }
        }
        free(flat);
    }
    free(at);
}

static void* communicate(void* arg)
{
    Rank* r = (Rank*)arg;
    nova_count_into(r->counts);  // what it frees is the rank's memory
    for (;;)
    {
        pthread_mutex_lock(&r->lock);
        while (!r->head && !r->stop) pthread_cond_wait(&r->changed, &r->lock);
        Job* job = r->head;
        if (job)
        {
            r->head = job->next;
            if (!r->head) r->tail = NULL;
        }
        pthread_mutex_unlock(&r->lock);
        if (!job) return NULL;  // stopped, with nothing left
        run_job(r->id, job);
        free(job->tensors);
        free(job);
        pthread_mutex_lock(&r->lock);
        r->done++;
        pthread_cond_broadcast(&r->changed);
        pthread_mutex_unlock(&r->lock);
    }
}

static void enqueue(Job* job)
{
    Rank* r = me;
    pthread_mutex_lock(&r->lock);
    if (r->tail) r->tail->next = job;
    else r->head = job;
    r->tail = job;
    r->started++;
    pthread_cond_broadcast(&r->changed);
    pthread_mutex_unlock(&r->lock);
}

// Waits until every collective this rank started is finished
void nova_grads_wait(void)
{
    Rank* r = me;
    if (!r) return;
    pthread_mutex_lock(&r->lock);
    while (r->done < r->started) pthread_cond_wait(&r->changed, &r->lock);
    pthread_mutex_unlock(&r->lock);
}

// t, in place, the sum of every rank's t (nova.all_reduce): the loss, after the gradients
void nova_all_reduce(int32_t line, NovaTensor* t)
{
    (void)line;
    if (!me) return;
    Job* job = (Job*)calloc(1, sizeof(Job));
    job->kind = SUM;
    job->data = t->data;
    job->n = (size_t)t->size;
    enqueue(job);
    nova_grads_wait();
}

// A tensor into the bucket being filled. A gradient the backward pass never reached is zeros, so every rank sums the 
// same tensors.
void nova_bucket_add(NovaTensor* t)
{
    Rank* r = me;
    if (!r) return;
    if (r->held == r->room)
    {
        r->room = r->room ? 2 * r->room : 8;
        r->bucket = (NovaTensor**)realloc(r->bucket, (size_t)r->room * sizeof(NovaTensor*));
    }
    r->bucket[r->held++] = t;
}

// The bucket as a collective of kind, on the communication thread 
static void start(Kind kind)
{
    Rank* r = me;
    Job* job = (Job*)calloc(1, sizeof(Job));
    job->kind = kind;
    job->tensors = (NovaTensor**)malloc((size_t)(r->held ? r->held : 1) * sizeof(NovaTensor*));
    memcpy(job->tensors, r->bucket, (size_t)r->held * sizeof(NovaTensor*));
    job->count = r->held;
    for (int k = 0; k < r->held; k++) job->n += (size_t)r->bucket[k]->size;
    r->held = 0;
    enqueue(job);
}

// The bucket's gradients summed (stage 0), or reduce-scattered (stages 1 and 2): the program goes on meanwhile.
// Before a reduce-scatter, each tensor learns its share, here on the program's thread, before the communication
// thread reads it.
void nova_bucket_start(void)
{
    Rank* r = me;
    if (!r) return;
    for (int k = 0; k < r->held; k++)
    {
        NovaTensor* t = r->bucket[k];
        nova_grad_of(t);
        if (zero_stage >= 1 && !t->sharded)
        {
            nova_dist_chunk c = share(t, r->id);
            t->sharded = 1;
            t->shard_lo = (int64_t)c.offset;
            t->shard_hi = (int64_t)(c.offset + c.count);
        }
    }
    start(zero_stage >= 1 ? GRAD_SHARES : GRADS);
}

// The bucket's weights, each rank's shares updated by its optimizer step, gathered to every rank; it waits
void nova_params_gather(void)
{
    if (!me) return;
    start(WEIGHTS);
    nova_grads_wait();
}

static void* run_rank(void* arg)
{
    Rank* r = (Rank*)arg;
    me = r;
    nova_count_into(r->counts);
    r->status = r->main();
    nova_grads_wait();
    return NULL;
}

// main as n ranks (nova-compile calls this from the main it writes, with the program's main renamed): each a thread
// running it, beside a communication thread. Its status is the first rank's that is not 0. The memory counts NOVA_MEMORY
// prints are one rank's, the most of any: what each GPU would need.
int32_t nova_spmd(int64_t n, int32_t (*main)(void))
{
    if (n < 2) return main();
    rank_count = (int)n;
    ranks = (Rank*)calloc((size_t)n, sizeof(Rank));
    buffers = (double**)calloc((size_t)n, sizeof(double*));
    pthread_barrier_init(&meet, NULL, (unsigned)n);
    for (int k = 0; k < n; k++)
    {
        Rank* r = &ranks[k];
        r->id = k;
        r->main = main;
        pthread_mutex_init(&r->lock, NULL);
        pthread_cond_init(&r->changed, NULL);
        pthread_create(&r->communication, NULL, communicate, r);
        pthread_create(&r->program, NULL, run_rank, r);
    }
    int32_t status = 0;
    int64_t peak = 0, live = 0;
    for (int k = 0; k < n; k++)
    {
        Rank* r = &ranks[k];
        pthread_join(r->program, NULL);
        pthread_mutex_lock(&r->lock);
        r->stop = 1;
        pthread_cond_broadcast(&r->changed);
        pthread_mutex_unlock(&r->lock);
        pthread_join(r->communication, NULL);
        if (!status) status = r->status;
        if (r->counts[1] > peak) peak = r->counts[1];
        if (r->counts[0] > live) live = r->counts[0];
        pthread_mutex_destroy(&r->lock);
        pthread_cond_destroy(&r->changed);
        free(r->bucket);
    }
    nova_set_memory_counts(peak, live);
    pthread_barrier_destroy(&meet);
    free(buffers);
    free(ranks);
    ranks = NULL;
    return status;
}

// ZeRO's stage 3: t, a weight just marked, keeps only this rank's share; the rest is freed
void nova_shard_weight(NovaTensor* t)
{
    Rank* r = me;
    if (!r || zero_stage < 3 || t->compact) return;
    nova_dist_chunk c = share(t, r->id);
    double* mine = (double*)malloc((c.count ? c.count : 1) * sizeof(double));
    memcpy(mine, t->data + c.offset, c.count * sizeof(double));
    free(t->data);
    t->data = mine;
    t->compact = t->sharded = 1;
    t->shard_lo = (int64_t)c.offset;
    t->shard_hi = (int64_t)(c.offset + c.count);
    nova_count_bytes(-(t->size - (int64_t)c.count) * (int64_t)sizeof(double));
}

// ZeRO's stage 3: a new tensor, the whole of t, gathered from every rank's share; the program frees it after its use.
// Outside ranks, or of a tensor not sharded, a copy.
NovaTensor* nova_gather_weight(int32_t line, NovaTensor* t)
{
    int64_t d[NOVA_MAX_RANK] = {0};
    for (int32_t k = 0; k < t->rank; k++) d[k] = t->shape[k];
    NovaTensor* whole = nova_zeros(line, t->rank, d[0], d[1], d[2], d[3], d[4], d[5]);
    if (!me || !t->compact)
    {
        memcpy(whole->data, t->data, (size_t)t->size * sizeof(double));
        return whole;
    }
    Job* job = (Job*)calloc(1, sizeof(Job));
    job->kind = GATHER;
    job->data = whole->data;
    job->tensors = (NovaTensor**)malloc(sizeof(NovaTensor*));
    job->tensors[0] = t;
    job->count = 1;
    job->n = (size_t)t->size;
    enqueue(job);
    nova_grads_wait();
    return whole;
}

// ─── Tensor parallelism (docs/DISTRIBUTED.md, P4) ───────────────────────────
// A 2-D tensor split along dim over the N ranks is N equal blocks: rank r holds rows (dim 0) or columns (dim 1)
// r * b to (r + 1) * b - 1. Sizes that do not split evenly are an error here.

NovaTensor* nova_copy(int32_t line, const NovaTensor* t);

static void need_blocks(int32_t line, const NovaTensor* t, int64_t whole, const char* what)
{
    char message[200];
    if (t->rank != 2)
    {
        snprintf(message, sizeof message, "%s: tensor parallelism splits matrices, and this tensor has rank %d", what,
                 t->rank);
        nova_fail(line, "R0003", message);
    }
    if (whole % rank_count != 0)
    {
        snprintf(message, sizeof message, "%s: %lld do not split evenly over %d ranks", what, (long long)whole, 
                 rank_count);
        nova_fail(line, "R0003", message);
    }
}

// This rank's block of t along dim; outside ranks, a copy
NovaTensor* nova_tp_slice(int32_t line, NovaTensor* t, int64_t dim)
{
    if (!me) return nova_copy(line, t);
    need_blocks(line, t, t->rank == 2 ? t->shape[dim] : 0, "shard");
    int64_t rows = t->shape[0], cols = t->shape[1], r = me->id;
    if (dim == 0)
    {
        int64_t b = rows / rank_count;
        NovaTensor* out = nova_zeros(line, 2, b, cols, 0, 0, 0, 0);
        memcpy(out->data, t->data + r * b * cols, (size_t)(b * cols) * sizeof(double));
        return out;
    }
    int64_t b = cols / rank_count;
    NovaTensor* out = nova_zeros(line, 2, rows, b, 0, 0, 0, 0);
    for (int64_t i = 0; i < rows; i++) memcpy(out->data + i * b, t->data + i * cols + r * b, (size_t)b * sizeof(double));
    return out;
}

// A partial tensor made whole: a new tensor, the sum of every rank's t
NovaTensor* nova_tp_all_reduce(int32_t line, NovaTensor* t)
{
    NovaTensor* out = nova_copy(line, t);
    if (me) nova_all_reduce(line, out);
    return out;
}

// A split tensor made whole: a new tensor, every rank's block of t along dim, joined
NovaTensor* nova_tp_all_gather(int32_t line, NovaTensor* t, int64_t dim)
{
    if (!me) return nova_copy(line, t);
    need_blocks(line, t, 0, "gather");
    int N = rank_count;
    int64_t rows = t->shape[0], cols = t->shape[1], block = rows * cols;
    NovaTensor* out = dim == 0 ? nova_zeros(line, 2, rows * N, cols, 0, 0, 0, 0)
                               : nova_zeros(line, 2, rows, cols * N, 0, 0, 0, 0);
    double* flat = (double*)malloc((size_t)(block * N ? block * N : 1) * sizeof(double));
    memcpy(flat + me->id * block, t->data, (size_t)block * sizeof(double));
    Job* job = (Job*)calloc(1, sizeof(Job));
    job->kind = BLOCKS;
    job->data = flat;
    job->n = (size_t)(block * N);
    enqueue(job);
    nova_grads_wait();
    if (dim == 0)
    {
        memcpy(out->data, flat, (size_t)(block * N) * sizeof(double));
    }
    else // rank q's columns of row i go to columns q * cols to (q + 1) * cols - 1
    {
        for (int q = 0; q < N; q++)
        {
            for (int64_t i = 0; i < rows; i++)
            {
                memcpy(out->data + i * cols * N + q * cols, flat + q * block + i * cols, (size_t)cols * sizeof(double));
            }
        }
    }
    free(flat);
    return out;
}