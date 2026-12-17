// Nova's C runtime: what a Nova program compiled through MLIR (--nova-to-llvm) calls for what LLVM IR has no
// instruction for. --convert-nova-to-runtime turns each nova op into a call to one of these.
//
// Each function does exactly what the interpreter does (src/runtime/tensor.cc and interp_tensor.cc): the same
// shapes, the same order of floating-point operations, the same output format and the same runtime errors, so a
// program gives the same output compiled or interpreted. tools/difftest.py checks that, program by program.
//
// A tensor is a NovaTensor*, which MLIR sees as an opaque !llvm.ptr. Its rank and sizes are known only at run time,
// so subscripts and sizes come as a count and up to NOVA_MAX_RANK i64 values (unused ones 0): one entry point per
// op, with no arrays to build in the caller. A function that can fail takes the Nova line number first, for the
// error message. --nova-free-tensors adds the nova_retain and nova_release calls that free tensors.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nova_runtime.h"

// ─── Scalars ────────────────────────────────────────────────────────────────

void nova_print_i32(int32_t x) { printf("%d\n", x); }

void nova_print_f32(float x) { printf("%f\n", x); }  // the float is passed to printf as a double, as in C

void nova_print_f64(double x) { printf("%lf\n", x); }

// The values of print(a, b, ...) before the last: each followed by a space, not a newline, as the interpreter's OUT
// without its newline. print() prints an empty line.
void nova_print_i32_sp(int32_t x) { printf("%d ", x); }

void nova_print_f32_sp(float x) { printf("%f ", x); }

void nova_print_f64_sp(double x) { printf("%lf ", x); }

void nova_print_newline(void) { printf("\n"); }

// A string literal of print: its text, then a newline, or a space before print's next value
void nova_print_text(const char* s) { printf("%s\n", s); }
void nova_print_text_sp(const char* s) { printf("%s ", s); }

// ─── Errors ─────────────────────────────────────────────────────────────────

// A runtime error stops the program with the file and the Nova line and the code the interpreter reports
// (docs/ERRORS.md): "program.nova:4: runtime error[R0001]: integer division by zero". The compiled main tells the
// runtime its file first (nova-compile adds the call).
static const char* nova_file = 0;

void nova_set_source_file(const char* file) { nova_file = file; }

static void nova_error(int32_t line, const char* code, const char* message)
{
    fflush(stdout);
    if (nova_file) fprintf(stderr, "%s:%d: runtime error[%s]: %s\n", nova_file, line, code, message);
    else fprintf(stderr, "line %d: runtime error[%s]: %s\n", line, code, message);
    exit(1);
}

void nova_fail(int32_t line, const char* code, const char* message) { nova_error(line, code, message); }

// "(2, 3)", as the interpreter writes a shape in its messages
static void shape_text(const NovaTensor* t, char* out, size_t n)
{
    size_t used = (size_t)snprintf(out, n, "(");
    for (int32_t k = 0; k < t->rank && used < n; k++)
        used += (size_t)snprintf(out + used, n - used, "%s%lld", k ? ", " : "", (long long)t->shape[k]);
    if (used < n) snprintf(out + used, n - used, ")");
}

// Before an integer a / b or a % b (nova.check_divisor): the interpreter's check, where C's division by zero is
// undefined
void nova_check_divisor(int32_t line, int32_t divisor)
{
    if (divisor == 0) nova_error(line, "R0001", "integer division by zero");
}

// ─── Making tensors ─────────────────────────────────────────────────────────

// The bytes of elements alive now, and the most there have been. With NOVA_MEMORY set, the program prints the peak as it
// ends: the number --nova-memory-report predicts. A program run as ranks (nova_ranks.c) counts each rank's tensors 
// apart, as each GPU's memory would be: a rank's two threads share its pair of counts (nova_count_into), updated
// atomically, since its communication thread frees gradients too (ZeRO's stage 2). Any other thread has its own.

static _Thread_local int64_t own_counts[2];  // live, then peak
static _Thread_local int64_t* counts;        // a rank's, or null for own_counts

static int64_t* current_counts(void) { return counts ? counts : own_counts; }
#define live_bytes (__atomic_load_n(&current_counts()[0], __ATOMIC_SEQ_CST))
#define peak_bytes (__atomic_load_n(&current_counts()[1], __ATOMIC_SEQ_CST))

void nova_count_into(int64_t* pair) { counts = pair; }

void nova_set_memory_counts(int64_t peak, int64_t live)
{
    current_counts()[0] = live;
    current_counts()[1] = peak;
}

static void print_peak(void)
{
    fprintf(stderr, "nova-memory: peak %lld bytes, %lld never freed\n", (long long)peak_bytes, (long long)live_bytes);
}

static void count_bytes(int64_t change)
{
    static int started;  // once, whichever rank's thread comes first
    if (!__atomic_exchange_n(&started, 1, __ATOMIC_SEQ_CST))
    {
        if (getenv("NOVA_MEMORY")) atexit(print_peak);
    }
    int64_t* c = current_counts();
    int64_t live = __atomic_add_fetch(&c[0], change, __ATOMIC_SEQ_CST);
    int64_t peak = __atomic_load_n(&c[1], __ATOMIC_SEQ_CST);
    while (live > peak && !__atomic_compare_exchange_n(&c[1], &peak, live, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
    {
    }
}

// count_bytes for nova_ranks.c, whose communication thread frees a rank's gradients at ZeRO's stage 2
void nova_count_bytes(int64_t change) { count_bytes(change); }

// The budgets in force (docs/MEMORY_BUDGETS.md, M2), each a limit on live_bytes: the program's (nova-compile
// --memory-budget, less the quantum state), and one for each call of a function with @memory that has not returned yet,
// the bytes in use when it was called plus its budget. A tensor that would take live_bytes past the lowest limit is a 
// runtime error at its line (R0012), before it is made.
typedef struct 
{
    int64_t limit;      // live_bytes may not go past this
    int64_t budget;     // the budget it came from
    const char* name;   // the function's; null for the program's
    int32_t lowest;     // the budget with the lowest limit, of this one and those under it
} Budget;

static _Thread_local Budget* budgets;  // each rank's own, as its memory is
static _Thread_local int32_t budget_count, budget_room;

static void push_budget(int64_t bytes, const char* name)
{
    if (budget_count == budget_room)
    {
        budget_room = budget_room ? 2 * budget_room : 16;
        budgets = (Budget*)realloc(budgets, (size_t)budget_room * sizeof(Budget));
    }
    Budget* b = &budgets[budget_count];
    b->limit = bytes > INT64_MAX - live_bytes ? INT64_MAX : live_bytes + bytes;
    b->budget = bytes;
    b->name = name;
    b->lowest = budget_count;
    if (budget_count > 0 && budgets[budgets[budget_count - 1].lowest].limit <= b->limit)
    {
        b->lowest = budgets[budget_count - 1].lowest;
    }
    budget_count++;
}

// The program's budget, main's first act
void nova_set_budget(int64_t bytes) { push_budget(bytes, NULL); }

// A function with @memory(bytes) calls these as it starts and before it returns
void nova_budget_enter(int64_t bytes, const char* name) { push_budget(bytes, name); }
void nova_budget_exit(void) { budget_count--; }

// A runtime error if a tensor of bytes would take live_bytes past the lowest limit
static void check_budget(int32_t line, int64_t bytes)
{
    if (budget_count == 0) return;
    const Budget* b = &budgets[budgets[budget_count - 1].lowest];
    if (bytes <= b->limit - live_bytes) return;
    char message[300];
    if (!b->name)
    {
        snprintf(message, sizeof message, "the tensor made here needs %lld bytes, with %lld in use: over the memory "
                 "budget of %lld bytes for tensors", (long long)bytes, (long long)live_bytes, (long long)b->budget);
    }
    else 
    {
        snprintf(message, sizeof message, "the tensor made here needs %lld bytes, with %lld in use since '%.80s' was "
                 "called: over its budget of %lld bytes", (long long)bytes, (long long)(live_bytes - (b->limit - b->budget)),
                 b->name, (long long)b->budget);
    }
    nova_error(line, "R0012", message);
}

static NovaTensor* allocate(int32_t line, int32_t rank, const int64_t* shape)
{
    int64_t size = 1, bytes;
    int huge = 0;  // more bytes than 64 bits count: over any budget
    for (int32_t k = 0; k < rank; k++) huge |= __builtin_mul_overflow(size, shape[k], &size);
    huge |= __builtin_mul_overflow(size, (int64_t)sizeof(double), &bytes);
    if (huge) bytes = INT64_MAX;
    check_budget(line, bytes);
    NovaTensor* t = (NovaTensor*)malloc(sizeof(NovaTensor));
    t->rank = rank;
    t->size = size;
    t->references = 1;
    t->grad = t->moment1 = t->moment2 = t->grad_shard = NULL;
    t->moments = t->steps = t->shard_lo = t->shard_hi = 0;
    t->sharded = t->compact = 0;
    for (int32_t k = 0; k < rank; k++) t->shape[k] = shape[k];
    int64_t stride = 1;
    for (int32_t k = rank - 1; k >= 0; k--)
    {
        t->strides[k] = stride;
        stride *= shape[k];
    }
    t->cols = rank == 0 ? 1 : shape[rank - 1];
    t->rows = 1;
    for (int32_t k = 0; k + 1 < rank; k++) t->rows *= shape[k];
    t->data = (double*)calloc(t->size ? (size_t)t->size : 1, sizeof(double));  // zeros
    count_bytes(t->size * (int64_t)sizeof(double));
    return t;
}

// A null tensor is a variable nothing was assigned to yet
void nova_retain(NovaTensor* t)
{
    if (t) t->references++;
}

void nova_release(NovaTensor* t)
{
    if (!t || --t->references > 0) return;
    int64_t elements = (t->compact ? t->shard_hi - t->shard_lo : t->size) + (t->grad ? t->size : 0) + 
                       (t->moment1 ? 2 * t->moments : 0) + 
                       (t->grad_shard ? t->shard_hi - t->shard_lo : 0);
    count_bytes(-elements * (int64_t)sizeof(double));
    free(t->data);
    free(t->grad);
    free(t->moment1);
    free(t->moment2);
    free(t->grad_shard);
    free(t);
}

static NovaTensor* allocate_like(int32_t line, const NovaTensor* t) { return allocate(line, t->rank, t->shape); }

static NovaTensor* filled(int32_t line, int32_t rank, int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t d4,
                          int64_t d5, double value)
{
    int64_t shape[NOVA_MAX_RANK] = {d0, d1, d2, d3, d4, d5};
    for (int32_t k = 0; k < rank; k++)
    {
        if (shape[k] < 0)
        {
            char message[64];
            snprintf(message, sizeof message, "negative dimension %lld", (long long)shape[k]);
            nova_error(line, "R0004", message);
        }
    }
    NovaTensor* t = allocate(line, rank, shape);
    if (value != 0.0)
        for (int64_t i = 0; i < t->size; i++) t->data[i] = value;
    return t;
}

NovaTensor* nova_zeros(int32_t line, int32_t rank, int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t d4,
                       int64_t d5)
{
    return filled(line, rank, d0, d1, d2, d3, d4, d5, 0.0);
}

NovaTensor* nova_ones(int32_t line, int32_t rank, int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t d4,
                      int64_t d5)
{
    return filled(line, rank, d0, d1, d2, d3, d4, d5, 1.0);
}

// ─── Elements ───────────────────────────────────────────────────────────────

// The flat offset of t[i0, i1, ...], with the interpreter's rank and bounds checks (tensor_offset)
static int64_t offset(int32_t line, const char* op, const NovaTensor* t, int32_t n, const int64_t* idx)
{
    char message[160];
    if (n != t->rank)
    {
        snprintf(message, sizeof message, "%s: a rank-%d tensor needs %d indices, got %d", op, t->rank, t->rank, n);
        nova_error(line, "R0002", message);
    }
    int64_t off = 0;
    for (int32_t k = 0; k < n; k++)
    {
        if (idx[k] < 0 || idx[k] >= t->shape[k])
        {
            snprintf(message, sizeof message, "%s: index %lld out of range for dimension %d (size %lld)", op,
                     (long long)idx[k], k, (long long)t->shape[k]);
            nova_error(line, "R0002", message);
        }
        off += idx[k] * t->strides[k];
    }
    return off;
}

double nova_get(int32_t line, NovaTensor* t, int32_t n, int64_t i0, int64_t i1, int64_t i2, int64_t i3, int64_t i4,
                int64_t i5)
{
    int64_t idx[NOVA_MAX_RANK] = {i0, i1, i2, i3, i4, i5};
    return t->data[offset(line, "tensor_get", t, n, idx)];
}

void nova_set(int32_t line, NovaTensor* t, double value, int32_t n, int64_t i0, int64_t i1, int64_t i2, int64_t i3,
              int64_t i4, int64_t i5)
{
    int64_t idx[NOVA_MAX_RANK] = {i0, i1, i2, i3, i4, i5};
    t->data[offset(line, "tensor_set", t, n, idx)] = value;
}

// ─── Element-wise ───────────────────────────────────────────────────────────

static int same_shape(const NovaTensor* a, const NovaTensor* b)
{
    if (a->rank != b->rank) return 0;
    for (int32_t k = 0; k < a->rank; k++)
        if (a->shape[k] != b->shape[k]) return 0;
    return 1;
}

// Equal shapes; + and - also take an MxN matrix with a 1xN row on the right (require_elementwise)
static void require_elementwise(int32_t line, const char* op, const NovaTensor* a, const NovaTensor* b,
                                int rowBroadcast)
{
    if (same_shape(a, b)) return;
    if (rowBroadcast && a->rank <= 2 && b->rank <= 2 && a->cols == b->cols && b->rows == 1) return;
    char as[96], bs[96], message[256];
    shape_text(a, as, sizeof as);
    shape_text(b, bs, sizeof bs);
    snprintf(message, sizeof message, "'%s' needs tensors of the same shape, got %s and %s", op, as, bs);
    nova_error(line, "R0003", message);
}

NovaTensor* nova_add(int32_t line, NovaTensor* a, NovaTensor* b)
{
    if (a->rows == 1 && b->rows > 1)  // + commutes: a row on the left moves to the right, the side that broadcasts
    {
        NovaTensor* swap = a;
        a = b;
        b = swap;
    }
    require_elementwise(line, "+", a, b, 1);
    NovaTensor* c = allocate_like(line, a);
    if (a->rows == b->rows && a->cols == b->cols)
        for (int64_t i = 0; i < a->size; i++) c->data[i] = a->data[i] + b->data[i];
    else  // b is a 1xN row, added to every row of a
        for (int64_t i = 0; i < a->rows; i++)
            for (int64_t j = 0; j < a->cols; j++) c->data[i * a->cols + j] = a->data[i * a->cols + j] + b->data[j];
    return c;
}

NovaTensor* nova_sub(int32_t line, NovaTensor* a, NovaTensor* b)
{
    require_elementwise(line, "-", a, b, 1);
    NovaTensor* c = allocate_like(line, a);
    if (a->rows == b->rows && a->cols == b->cols)
        for (int64_t i = 0; i < a->size; i++) c->data[i] = a->data[i] - b->data[i];
    else
        for (int64_t i = 0; i < a->rows; i++)
            for (int64_t j = 0; j < a->cols; j++) c->data[i * a->cols + j] = a->data[i * a->cols + j] - b->data[j];
    return c;
}

NovaTensor* nova_mul(int32_t line, NovaTensor* a, NovaTensor* b)
{
    require_elementwise(line, "*", a, b, 0);
    NovaTensor* c = allocate_like(line, a);
    for (int64_t i = 0; i < a->size; i++) c->data[i] = a->data[i] * b->data[i];
    return c;
}

NovaTensor* nova_div(int32_t line, NovaTensor* a, NovaTensor* b)
{
    require_elementwise(line, "/", a, b, 0);
    NovaTensor* c = allocate_like(line, a);
    for (int64_t i = 0; i < a->size; i++) c->data[i] = a->data[i] / b->data[i];
    return c;
}

NovaTensor* nova_scale(int32_t line, NovaTensor* t, double k)
{
    NovaTensor* c = allocate_like(line, t);
    for (int64_t i = 0; i < t->size; i++) c->data[i] = t->data[i] * k;
    return c;
}

NovaTensor* nova_add_scalar(int32_t line, NovaTensor* t, double k)
{
    NovaTensor* c = allocate_like(line, t);
    for (int64_t i = 0; i < t->size; i++) c->data[i] = t->data[i] + k;
    return c;
}

// ─── Autograd ───────────────────────────────────────────────────────────────
// Each tensor's gradient, as the interpreter keeps one per tensor (autograd.cc).  --nova-autodiff writes the backward
// pass itself as nova ops; these are the state it adds to and the built-ins that read it.

// g added to t's gradient (nova.accumulate_grad), which the first one allocates, counted with the tensors' bytes
void nova_accumulate_grad(int32_t line, NovaTensor* t, const NovaTensor* g)
{
    require_elementwise(line, "backward", t, g, 0);
    if (!t->grad)
    {
        check_budget(line, t->size * (int64_t)sizeof(double));
        t->grad = (double*)calloc(t->size ? (size_t)t->size : 1, sizeof(double));
        count_bytes(t->size * (int64_t)sizeof(double));
    }
    for (int64_t i = 0; i < t->size; i++) t->grad[i] += g->data[i];
}

// t's gradient, zeros first if backward has not reached it: a bucket sums every rank's (nova_ranks.c)
double* nova_grad_of(NovaTensor* t)
{
    if (!t->grad)
    {
        t->grad = (double*)calloc(t->size ? (size_t)t->size : 1, sizeof(double));
        count_bytes(t->size * (int64_t)sizeof(double));
    }
    return t->grad;
}

// tensor_grad(t): a copy of its gradient, zeros if backward has not reached it
NovaTensor* nova_grad(int32_t line, const NovaTensor* t)
{
    NovaTensor* c = allocate_like(line, t);
    if (t->grad) memcpy(c->data, t->grad, (size_t)t->size * sizeof(double));
    return c;
}

void nova_zero_grad(NovaTensor* t)
{
    if (t->grad) memset(t->grad, 0, (size_t)t->size * sizeof(double));
}

// What an optimizer step updates: all of t, or under ZeRO this rank's share, and the gradient for it (null if none)
static double* step_range(NovaTensor* t, int64_t* lo, int64_t* hi)
{
    *lo = 0;
    *hi = t->size;
    if (!t->sharded) return t->grad;
    *lo = t->shard_lo;
    *hi = t->shard_hi;
    if (t->grad_shard) return t->grad_shard;
    return t->grad ? t->grad + t->shard_lo : NULL;
}

// grad_step(t, lr): t -= lr * gradient, in place; then the gradient is zero. Sharded, this rank's share only: the
// ranks' shares are gathered after (nova_params_gather).
void nova_grad_step(NovaTensor* t, double lr)
{
    int64_t lo, hi;
    double* g = step_range(t, &lo, &hi);
    if (!g) return;
    if (t->sharded)
    {
        int64_t base = t->compact ? 0 : lo;  // a compact tensor holds only its share
        for (int64_t i = lo; i < hi; i++) t->data[base + i - lo] -= lr * g[i - lo]; 
        memset(g, 0, (size_t)(hi - lo) * sizeof(double));
        if (t->grad) memset(t->grad, 0, (size_t)t->size * sizeof(double));
        return;
    }
    for (int64_t i = 0; i < t->size; i++) t->data[i] -= lr * t->grad[i];
    memset(t->grad, 0, (size_t)t->size * sizeof(double));
}

// adam_step(t, lr): an Adam step in place, then the gradient is zero; nothing without a gradient. The same operations
// in the same order as the interpreter's adam_step (autograd.cc), so the two agree exactly. The moments are made at
// the first step, counted with the tensors' bytes.
//
// Sharded by ZeRO, a rank updates its share only, with moments of its share's size (stage 1 and up): the ranks'
// shares are gathered after (nova_params_gather). Each element's arithmetic is the same either way.

void nova_adam_step(NovaTensor* t, double lr)
{
    int64_t lo, hi;
    double* g = step_range(t, &lo, &hi);
    if (!g) return;
    int64_t n = hi - lo;
    if (!t->moment1)
    {
        t->moment1 = (double*)calloc(n ? (size_t)n : 1, sizeof(double));
        t->moment2 = (double*)calloc(n ? (size_t)n : 1, sizeof(double));
        t->moments = n;
        count_bytes(2 * n * (int64_t)sizeof(double));
    }
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    t->steps++;
    double c1 = 1.0 - pow(b1, (double)t->steps), c2 = 1.0 - pow(b2, (double)t->steps);
    double* d = t->data + (t->compact ? 0 : lo);  // a compact tensor (stage 3) holds only its share
    for (int64_t k = 0; k < n; k++)
    {
        t->moment1[k] = b1 * t->moment1[k] + (1.0 - b1) * g[k];
        t->moment2[k] = b2 * t->moment2[k] + (1.0 - b2) * g[k] * g[k];
        d[k] -= lr * (t->moment1[k] / c1) / (sqrt(t->moment2[k] / c2) + eps);
    }
    memset(g, 0, (size_t)n * sizeof(double));
    if (t->sharded && t->grad) memset(t->grad, 0, (size_t)t->size * sizeof(double)); 
}

// A tensor of ones of t's shape: the loss's own gradient
NovaTensor* nova_ones_like(int32_t line, const NovaTensor* t)
{
    NovaTensor* c = allocate_like(line, t);
    for (int64_t i = 0; i < c->size; i++) c->data[i] = 1.0;
    return c;
}

// g summed to like's shape: a copy of g if the shapes are equal, or, when like is the 1xN row that + or - broadcast
// over g's rows, the sum of those rows (in order, as the interpreter sums them)
NovaTensor* nova_sum_to(int32_t line, const NovaTensor* g, const NovaTensor* like)
{
    NovaTensor* c = allocate_like(line, like);
    if (same_shape(g, like))
    {
        memcpy(c->data, g->data, (size_t)g->size * sizeof(double));
        return c;
    }
    require_elementwise(line, "backward", g, like, 1);
    for (int64_t i = 0; i < g->rows; i++)
    {
        for (int64_t j = 0; j < g->cols; j++) c->data[j] += g->data[i * g->cols + j];
    }
    return c;
}

// ─── Matmul ─────────────────────────────────────────────────────────────────

// The interpreter's matmul_plan: a right side of rank 1 or 2 is one (k x m) matrix every row of the left side
// meets, (..., n, k) @ (k, m); a right side of rank 3 or more is a batched matmul, (b..., n, k) @ (b..., k, m), the
// batch dimensions broadcast as NumPy's do. The product and its two gradients share it, so they agree on which of a's
// and b's matrices each product q takes.
typedef struct MatmulPlan 
{
    int64_t n, k, m, batches;
    int32_t batch;                                                          // batch dimensions, 0 for one product
    int64_t aDims[NOVA_MAX_RANK], bDims[NOVA_MAX_RANK], out[NOVA_MAX_RANK]; // lined up from the right
    int32_t rank;                                                           // the product's shape
    int64_t shape[NOVA_MAX_RANK];       
} MatmulPlan;

static void plan_matmul(int32_t line, const NovaTensor* a, const NovaTensor* b, MatmulPlan* p)
{
    char message[160];
    p->batches = 1;
    p->batch = 0;
    if (b->rank <= 2)
    {
        if (a->cols != b->rows)
        {
            snprintf(message, sizeof message, "matmul: inner dimensions differ (%lld vs %lld)", (long long)a->cols,
                     (long long)b->rows);
            nova_error(line, "R0003", message);
        }
        p->n = a->rows;
        p->k = a->cols;
        p->m = b->cols;
        if (a->rank > 2)
        {
            p->rank = a->rank;
            memcpy(p->shape, a->shape, sizeof p->shape);
        }
        else
        {
            p->rank = 2;
            p->shape[0] = a->rows;
        }
        p->shape[p->rank - 1] = b->cols;
        return;
    }
    if (a->rank < 2) nova_error(line, "R0003", "matmul: a batched matmul needs a left side of rank 2 or more (got rank 1)");
    int32_t aBatch = a->rank - 2, bBatch = b->rank - 2;
    p->batch = aBatch > bBatch ? aBatch : bBatch;
    for (int32_t d = 0; d < p->batch; d++) p->aDims[d] = p->bDims[d] = 1;
    for (int32_t d = 0; d < aBatch; d++) p->aDims[p->batch - aBatch + d] = a->shape[d];
    for (int32_t d = 0; d < bBatch; d++) p->bDims[p->batch - bBatch + d] = b->shape[d];
    for (int32_t d = 0; d < p->batch; d++)
    {
        if (p->aDims[d] != p->bDims[d] && p->aDims[d] != 1 && p->bDims[d] != 1)
        {
            snprintf(message, sizeof message, "matmul: batch dimension %d differs (%lld vs %lld)", d,
                     (long long)p->aDims[d], (long long)p->bDims[d]);
            nova_error(line, "R0003", message);
        }
        p->out[d] = p->aDims[d] > p->bDims[d] ? p->aDims[d] : p->bDims[d];
        p->batches *= p->out[d];
    }
    int64_t inner = b->shape[b->rank - 2];
    if (a->cols != inner)
    {
        snprintf(message, sizeof message, "matmul: inner dimensions differ (%lld vs %lld)", (long long)a->cols,
                 (long long)inner);
        nova_error(line, "R0003", message);
    }
    p->n = a->shape[a->rank - 2];
    p->k = a->cols;
    p->m = b->cols;
    p->rank = p->batch + 2;
    for (int32_t d = 0; d < p->batch; d++) p->shape[d] = p->out[d];
    p->shape[p->batch] = p->n;
    p->shape[p->batch + 1] = p->m;
}

// Which of a's and b's matrices product q takes: q counts through the batch, the last dimension fastest, and a 
// stretched dimension (size 1) stays at 0
static void plan_matrices(const MatmulPlan* p, int64_t q, int64_t* ai, int64_t* bi)
{
    *ai = *bi = 0;
    int64_t rest = q, aStride = 1, bStride = 1;
    for (int32_t d = p->batch - 1; d >= 0; d--)
    {
        int64_t idx = rest % p->out[d];
        rest /= p->out[d];
        if (p->aDims[d] > 1) *ai += idx * aStride;
        if (p->bDims[d] > 1) *bi += idx * bStride;
        aStride *= p->aDims[d];
        bStride *= p->bDims[d];
    }
}

// The products are summed in the interpreter's order (i, then t, then j), so the numbers are the same
NovaTensor* nova_matmul(int32_t line, NovaTensor* a, NovaTensor* b)
{
    MatmulPlan p;
    plan_matmul(line, a, b, &p);
    NovaTensor* c = allocate(line, p.rank, p.shape);
    int64_t n = p.n, k = p.k, m = p.m;
    for (int64_t q = 0; q < p.batches; q++)
    {
        int64_t ai, bi;
        plan_matrices(&p, q, &ai, &bi);
        const double* A = a->data + ai * n * k;
        const double* B = b->data + bi * k * m;
        double* C = c->data + q * n * m;
        for (int64_t i = 0; i < n; i++)
        {
            for (int64_t t = 0; t < k; t++)
            {
                for (int64_t j = 0; j < m; j++) C[i * m + j] += A[i * k + t] * B[t * m + j];
            }
        }
    }
    return c;
}

// The gradients of c = a @ b, given c's gradient g, as the interpreter's ag_matmul works them out: a's is g @ b^T and 
// b's is a^T @ g, product by product, into the matrix each product took. So a matrix broadcast over the batch gets the 
// sum of its products' gradients, added in the interpreter's order, and no batch-sized temporary is made (written as
// matmul, transpose and a sum over the batch, one would be).
NovaTensor* nova_matmul_grad_lhs(int32_t line, const NovaTensor* g, const NovaTensor* a, const NovaTensor* b)
{
    MatmulPlan p;
    plan_matmul(line, a, b, &p);
    NovaTensor* d = allocate_like(line, a);
    int64_t n = p.n, k = p.k, m = p.m;
    for (int64_t q = 0; q < p.batches; q++)
    {
        int64_t ai, bi;
        plan_matrices(&p, q, &ai, &bi);
        const double* G = g->data + q * n * m;
        const double* B = b->data + bi * k * m;
        double* D = d->data + ai * n * k;
        for (int64_t i = 0; i < n; i++)
        {
            for (int64_t j = 0; j < m; j++)
            {
                for (int64_t t = 0; t < k; t++) D[i * k + t] += G[i * m + j] * B[t * m + j];
            }
        }
    }
    return d;
}

NovaTensor* nova_matmul_grad_rhs(int32_t line, const NovaTensor* g, const NovaTensor* a, const NovaTensor* b)
{
    MatmulPlan p;
    plan_matmul(line, a, b, &p);
    NovaTensor* d = allocate_like(line, b);
    int64_t n = p.n, k = p.k, m = p.m;
    for (int64_t q = 0; q < p.batches; q++)
    {
        int64_t ai, bi;
        plan_matrices(&p, q, &ai, &bi);
        const double* G = g->data + q * n * m;
        const double* A = a->data + ai * n * k;
        double* D = d->data + bi * k * m;
        for (int64_t t = 0; t < k; t++)
        {
            for (int64_t i = 0; i < n; i++)
            {
                for (int64_t j = 0; j < m; j++) D[t * m + j] += A[i * k + t] * G[i * m + j];
            }
        }
    }
    return d;
}

// ─── Transpose ──────────────────────────────────────────────────────────────

// Nova's t.T and tensor_T(t): rows and columns swapped. As the interpreter's, only for a tensor of rank 1 or 2: a row
// of n elements becomes an nx1 column.
NovaTensor* nova_transpose(int32_t line, const NovaTensor* a)
{
    if (a->rank > 2)
    {
        char message[160];
        snprintf(message, sizeof message,
                 "tensor_T supports 1-D and 2-D tensors only (got rank %d); use tensor_reshape first", a->rank);
        nova_error(line, "R0003", message);
    }
    int64_t shape[2] = {a->cols, a->rows};
    NovaTensor* c = allocate(line, 2, shape);
    for (int64_t i = 0; i < a->rows; i++)
    {
        for (int64_t j = 0; j < a->cols; j++) c->data[j * a->rows + i] = a->data[i * a->cols + j];
    }
    return c;
}

// ─── Rows ───────────────────────────────────────────────────────────────────

// A copy of t: Nova's shard(t, dim) without --tensor-parallel, where one rank holds the whole (docs/DISTRIBUTED.md, P4)
NovaTensor* nova_copy(int32_t line, const NovaTensor* t)
{
    NovaTensor* c = allocate_like(line, t);
    memcpy(c->data, t->data, (size_t)t->size * sizeof(double));
    return c;
}

// Nova's tensor_slice_rows(a, start, end): a copy of rows start to end - 1 of a matrix. The interpreter reads past the
// end of rows that are not there; here that is an error (R0002), as an index out of range is.
NovaTensor* nova_slice_rows(int32_t line, const NovaTensor* a, int64_t start, int64_t end)
{
    char message[160];
    if (a->rank != 2)
    {
        snprintf(message, sizeof message, "tensor_slice_rows needs a 2-D tensor (got rank %d)", a->rank);
        nova_error(line, "R0003", message);
    }
    if (start < 0 || end < start || end > a->rows)
    {
        snprintf(message, sizeof message, "tensor_slice_rows: rows %lld to %lld out of range for a tensor of %lld rows",
                 (long long)start, (long long)end, (long long)a->rows);
        nova_error(line, "R0002", message);
    }
    int64_t shape[2] = {end - start, a->cols};
    NovaTensor* c = allocate(line, 2, shape);
    memcpy(c->data, a->data + start * a->cols, (size_t)((end - start) * a->cols) * sizeof(double));
    return c;
}

// ─── Activations, sums and losses ───────────────────────────────────────────

// relu, sigmoid and tanh_t, element by element, with the interpreter's formulas (so the same numbers): relu(x) is
// max(0, x), which is 0 for -0.0 and NaN too
NovaTensor* nova_relu(int32_t line, const NovaTensor* a)
{
    NovaTensor* c = allocate_like(line, a);
    for (int64_t i = 0; i < a->size; i++) c->data[i] = a->data[i] > 0.0 ? a->data[i] : 0.0;
    return c;
}

NovaTensor* nova_sigmoid(int32_t line, const NovaTensor* a)
{
    NovaTensor* c = allocate_like(line, a);
    for (int64_t i = 0; i < a->size; i++) c->data[i] = 1.0 / (1.0 + exp(-a->data[i]));
    return c;
}

NovaTensor* nova_tanh(int32_t line, const NovaTensor* a)
{
    NovaTensor* c = allocate_like(line, a);
    for (int64_t i = 0; i < a->size; i++) c->data[i] = tanh(a->data[i]);
    return c;
}

// Their gradients, given the result's gradient g. relu's needs its input x; sigmoid's and tanh's need their output y,
// as the interpreter reuses it: g * y * (1 - y) and g * (1 - y^2).
NovaTensor* nova_relu_grad(int32_t line, const NovaTensor* g, const NovaTensor* x)
{
    NovaTensor* d = allocate_like(line, x);
    for (int64_t i = 0; i < x->size; i++) d->data[i] = x->data[i] > 0.0 ? g->data[i] : 0.0;
    return d;
}

NovaTensor* nova_sigmoid_grad(int32_t line, const NovaTensor* g, const NovaTensor* y)
{
    NovaTensor* d = allocate_like(line, y);
    for (int64_t i = 0; i < y->size; i++) d->data[i] = g->data[i] * y->data[i] * (1.0 - y->data[i]);
    return d;
}

NovaTensor* nova_tanh_grad(int32_t line, const NovaTensor* g, const NovaTensor* y)
{
    NovaTensor* d = allocate_like(line, y);
    for (int64_t i = 0; i < y->size; i++) d->data[i] = g->data[i] * (1.0 - y->data[i] * y->data[i]);
    return d;
}

// tensor_sum_rows(a): the 1 x cols row of a's column sums (a's rows are all its dimensions but the last), each summed
// from the first row down, as the interpreter sums
NovaTensor* nova_sum_rows(int32_t line, const NovaTensor* a)
{
    int64_t shape[2] = {1, a->cols};
    NovaTensor* c = allocate(line, 2, shape);
    for (int64_t j = 0; j < a->cols; j++)
    {
        double s = 0.0;
        for (int64_t i = 0; i < a->rows; i++) s += a->data[i * a->cols + j];
        c->data[j] = s;
    }
    return c;
}

// Its gradient: the row g copied into every row of a tensor of like's shape (what sum_to undoes for a bias row)
NovaTensor* nova_broadcast_rows(int32_t line, const NovaTensor* g, const NovaTensor* like)
{
    NovaTensor* d = allocate_like(line, like);
    size_t row = (size_t)like->cols * sizeof(double);
    for (int64_t i = 0; i < like->rows; i++) memcpy(d->data + i * like->cols, g->data, row);
    return d;
}

// mse_loss(pred, target): the mean of the squared differences, as a 1 x 1 tensor (so backward can start from it). The
// two must have as many elements: the interpreter reads past the end of a smaller target, which is never right.
NovaTensor* nova_mse_loss(int32_t line, const NovaTensor* p, const NovaTensor* t)
{
    if (p->size != t->size)
    {
        char message[160];
        snprintf(message, sizeof message, "mse_loss needs tensors of the same size (got %lld and %lld elements)",
                 (long long)p->size, (long long)t->size);
        nova_error(line, "R0003", message);
    }
    double sum = 0.0;
    for (int64_t i = 0; i < p->size; i++)
    {
        double d = p->data[i] - t->data[i];
        sum += d * d;
    }
    int64_t shape[2] = {1, 1};
    NovaTensor* c = allocate(line, 2, shape);
    c->data[0] = sum / (double)p->size;
    return c;
}

// Its gradient for pred, given the loss's gradient g (1 x 1): 2 / size * g times each difference. As in the
// interpreter, the target gets none: it is what pred is fitted to.
NovaTensor* nova_mse_loss_grad(int32_t line, const NovaTensor* g, const NovaTensor* p, const NovaTensor* t)
{
    NovaTensor* d = allocate_like(line, p);
    double scale = 2.0 / (double)p->size * g->data[0];
    for (int64_t i = 0; i < p->size; i++) d->data[i] = scale * (p->data[i] - t->data[i]);
    return d;
}

// ─── Printing ───────────────────────────────────────────────────────────────

// As the interpreter's TEN_PRINT: rank 1 and 2 as [[a, b],\n [c, d]], each element %.4f; a higher-rank tensor as a
// list of its 2-D blocks (the last two dimensions), separated by a blank line
void nova_print_tensor(NovaTensor* t)
{
    int64_t bRows = t->rank >= 2 ? t->shape[t->rank - 2] : 1;
    int64_t bCols = t->cols;
    int64_t nBlocks = (bRows * bCols == 0) ? 0 : t->size / (bRows * bCols);
    if (t->rank > 2) printf("[");
    for (int64_t blk = 0; blk < nBlocks; blk++)
    {
        int64_t base = blk * bRows * bCols;
        if (blk > 0) printf(",\n\n ");
        printf("[");
        for (int64_t i = 0; i < bRows; i++)
        {
            if (bRows > 1) printf("%s", i == 0 ? "[" : (t->rank > 2 ? "  [" : " ["));
            for (int64_t j = 0; j < bCols; j++)
            {
                printf("%.4f", t->data[base + i * bCols + j]);
                if (j < bCols - 1) printf(", ");
            }
            if (bRows > 1) printf("%s", i < bRows - 1 ? "],\n" : "]");
        }
        printf("]");
    }
    if (t->rank > 2) printf("]");
    printf("\n");
}
