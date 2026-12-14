// Data parallelism's runtime (docs/DISTRIBUTED.md, P2): a program compiled with --data-parallel=N runs as N ranks, 
// threads of one process, each running the whole of main on its own share of each training step's rows. The compiler
// has decided everything else: which rows each rank takes, which tensors are summed over the ranks, in which buckets,
// and where each sum starts and where the program waits for it. This file carries that out.
//
// Each rank has a communication thread beside the one that runs the program. A sum the program starts (a bucket of
// gradients, nova_bucket_start) goes on that thread's queue, and the program goes on with the backward pass while it
// runs; nova_grads_wait waits until the queue is empty. Every rank starts the same sums in the same order, so the
// communication threads take part in the same sum at the same time.
//
// A sum is P1's ring all-reduce (gpu/dist/ring.c, the schedule the GPU transport also runs), on host memory: at each
// step, rank r adds or copies one chunk of its predecessor's buffer into its own, then the ranks meet at a barrier.
// At a step, the chunk r writes is never the one its successor reads (they are one chunk apart), so a barrier per
// step is all the order it needs, as one event per piece was on the GPU.
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "gpu/dist/ring.h"
#include "nova_runtime.h"

// What nova_runtime.c gives this file: a tensor's gradient, allocated if it has none, and each thread's memory counts
double* nova_grad_of(NovaTensor* t);
void nova_memory_counts(int64_t* peak, int64_t* live);
void nova_set_memory_counts(int64_t peak, int64_t live);

// One sum over the ranks: a tensor's elements (nova_all_reduce), or a bucket of gradients
typedef struct Job 
{
    double* data;               // a tensor's elements, summed in place; null for a bucket
    size_t n;
    NovaTensor** tensors;       // a bucket's tensors, whose gradients are summed
    int count;
    struct Job* next;
} Job;

typedef struct 
{
    int id;
    int32_t (*main)(void);
    int32_t status;
    int64_t peak, live;
    pthread_t program, communication;
    pthread_mutex_t lock;
    pthread_cond_t changed;
    Job *head, *tail;           // the communication thread's queue
    int64_t started, done;      // sums started and finished
    int stop;
    NovaTensor** bucket;        // the bucket being filled (nova_bucket_add)
    int held, room;
} Rank;

static int rank_count;
static Rank* ranks;
static double** buffers;  // each rank's buffer in the sum running now: the ring reads its predecessor's
static pthread_barrier_t meet;
static _Thread_local Rank* me;

int64_t nova_rank(void) { return me ? me->id : 0; }

// The ring all-reduce of n doubles at data, rank r's part of it
static void ring_all_reduce(int r, double* data, size_t n)
{
    int N = rank_count;
    buffers[r] = data;
    pthread_barrier_wait(&meet);
    int from = (r + N - 1) % N;
    for (int s = 0; s < nova_dist_steps(NOVA_DIST_ALL_REDUCE, N); s++)
    {
        nova_dist_send send = nova_dist_step(NOVA_DIST_ALL_REDUCE, N, s, from);
        nova_dist_chunk c = nova_dist_chunk_of(n, N, send.chunk);
        const double* in = buffers[from] + c.offset;
        double* out = data + c.offset;
        if (send.add)
        {
            for (size_t i = 0; i < c.count; i++) out[i] += in[i];
        }
        else 
        {
            memcpy(out, in, c.count * sizeof(double));
        }
        pthread_barrier_wait(&meet);  // every rank's step done before any reads the next chunk
    }
}

static void run_job(int r, Job* job)
{
    if (job->data)
    {
        ring_all_reduce(r, job->data, job->n);
        return;
    }
    // A bucket: its gradients one after another in one buffer, summed, then back
    double* flat = (double*)malloc((job->n ? job->n : 1) * sizeof(double));
    size_t at = 0;
    for (int k = 0; k < job->count; k++)
    {
        NovaTensor* t = job->tensors[k];
        memcpy(flat + at, t->grad, (size_t)t->size * sizeof(double));
        at += (size_t)t->size;
    }
    ring_all_reduce(r, flat, job->n);

    at = 0;
    for (int k = 0; k < job->count; k++)
    {
        NovaTensor* t = job->tensors[k];
        memcpy(t->grad, flat + at, (size_t)t->size * sizeof(double));
        at += (size_t)t->size;
    }
    free(flat);
}

static void* communicate(void* arg)
{
    Rank* r = (Rank*)arg;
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

// Waits until every sum this rank started is finished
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
    job->data = t->data;
    job->n = (size_t)t->size;
    enqueue(job);
    nova_grads_wait();
}

// A gradient into the bucket being filled; zeros if the backward pass never reached it, so every rank sums the same
void nova_bucket_add(NovaTensor* t)
{
    Rank* r = me;
    if (!r) return;
    nova_grad_of(t);
    if (r->held == r->room)
    {
        r->room = r->room ? 2 * r->room : 8;
        r->bucket = (NovaTensor**)realloc(r->bucket, (size_t)r->room * sizeof(NovaTensor*));
    }
    r->bucket[r->held++] = t;
}

// The bucket's sum started, on the communication thread; the program goes on
void nova_bucket_start(void)
{
    Rank* r = me;
    if (!r) return;
    Job* job = (Job*)calloc(1, sizeof(Job));
    job->tensors = (NovaTensor**)malloc((size_t)(r->held ? r->held : 1) * sizeof(NovaTensor*));
    memcpy(job->tensors, r->bucket, (size_t)r->held * sizeof(NovaTensor*));
    job->count = r->held;
    for (int k = 0; k < r->held; k++) job->n += (size_t)r->bucket[k]->size;
    r->held = 0;
    enqueue(job);
}

static void* run_rank(void* arg)
{
    Rank* r = (Rank*)arg;
    me = r;
    r->status = r->main();
    nova_grads_wait();
    nova_memory_counts(&r->peak, &r->live);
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
        if (r->peak > peak) peak = r->peak;
        if (r->live > live) live = r->live;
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
