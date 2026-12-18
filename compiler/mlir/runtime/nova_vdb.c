// NovaDB in compiled Nova programs: the runtime functions nova.vdb ops become (NovaToRuntime.cpp's VdbLowering), each
// nova_vdb_<fn>(line, texts..., args...), as the interpreter's vdb_* built-ins (src/runtime/vdb.cc) with the same
// messages. They call NovaDB's C interface (third_party/NovaDB/include/novadb.h), linked in when the build found cargo
// (NOVA_WITH_NOVADB); without it every call stops the program with R0013, saying so.
//
// An index is an int handle, its place in this file's table. A tensor is the runtime's NovaTensor (f64 elements).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nova_runtime.h"

#ifdef NOVA_WITH_NOVADB
#include "novadb.h"
#endif

static void vdb_fail(int32_t line, const char* what, const char* why)
{
    char message[512];
    snprintf(message, sizeof message, "%s: %s", what, why);
    nova_fail(line, "R0013", message);
}

#ifdef NOVA_WITH_NOVADB

static nvdb** handles;  // a handle is an index here; a freed one's entry is null
static int32_t count, capacity;

static void failed(int32_t line, const char* what)
{
    vdb_fail(line, what, nvdb_last_error());
}

static nvdb* get(int32_t line, int32_t db, const char* what)
{
    if (db < 0 || db >= count || !handles[db])
    {
        char why[128];
        snprintf(why, sizeof why, "%d is not a vector database handle (never made, or freed)", db);
        vdb_fail(line, what, why);
    }
    return handles[db];
}

static int32_t keep(int32_t line, nvdb* h, const char* what)
{
    if (!h) failed(line, what);
    if (count == capacity)
    {
        capacity = capacity ? 2 * capacity : 8;
        handles = realloc(handles, (size_t)capacity * sizeof *handles);
    }
    handles[count] = h;
    return count++;
}

static int32_t metric(int32_t line, const char* m, const char* what)
{
    if (strcmp(m, "l2") == 0) return NVDB_L2;
    if (strcmp(m, "ip") == 0 || strcmp(m, "inner_product") == 0) return NVDB_INNER_PRODUCT;
    if (strcmp(m, "cosine") == 0) return NVDB_COSINE;
    char why[160];
    snprintf(why, sizeof why, "unknown metric '%s': use \"l2\", \"ip\" or \"cosine\"", m);
    (void)what;
    nova_fail(line, "R0013", why);
    return 0;
}

int32_t nova_vdb_flat(int32_t line, const char* m, int32_t dim)
{
    if (dim <= 0) vdb_fail(line, "vdb_flat", "a vector needs at least one dimension");
    return keep(line, nvdb_new_flat((uint32_t)dim, metric(line, m, "vdb_flat")), "vdb_flat");
}

int32_t nova_vdb_hnsw(int32_t line, const char* m, int32_t dim)
{
    if (dim <= 0) vdb_fail(line, "vdb_hnsw", "a vector needs at least one dimension");
    return keep(line, nvdb_new_hnsw((uint32_t)dim, metric(line, m, "vdb_hnsw"), 0, 0, 1), "vdb_hnsw");
}

int32_t nova_vdb_auto(int32_t line, const char* m, int32_t dim, double vectors, double queries)
{
    if (dim <= 0) vdb_fail(line, "vdb_auto", "a vector needs at least one dimension");
    if (vectors < 0 || queries < 0) vdb_fail(line, "vdb_auto", "the vectors and queries expected must not be negative");
    nvdb* h = nvdb_new_auto((uint32_t)dim, metric(line, m, "vdb_auto"), (uint64_t)vectors, (uint64_t)queries);
    return keep(line, h, "vdb_auto");
}

int32_t nova_vdb_open(int32_t line, const char* path) { return keep(line, nvdb_open(path), "vdb_open"); }

int32_t nova_vdb_load(int32_t line, const char* path) { return keep(line, nvdb_load(path), "vdb_load"); }

int32_t nova_vdb_add(int32_t line, int32_t db, const NovaTensor* v)
{
    int64_t id = nvdb_add_f64(get(line, db, "vdb_add"), v->data, (uint32_t)v->size);
    if (id < 0) failed(line, "vdb_add");
    return (int32_t)id;
}

// A search, of every vector or of one tag's: a found x 2 tensor of ids and distances
static NovaTensor* search(int32_t line, const char* what, int32_t db, const NovaTensor* q, int32_t k, int32_t ef,
                          const int32_t* tag)
{
    nvdb* h = get(line, db, what);
    if (k < 0) vdb_fail(line, what, "k must not be negative");
    if (ef < 0) ef = k > 64 ? k : 64;  // not given: 64, or k
    uint32_t* ids = malloc(((size_t)k + 1) * sizeof *ids);
    float* distances = malloc(((size_t)k + 1) * sizeof *distances);
    int64_t found = tag ? nvdb_search_tagged_f64(h, q->data, (uint32_t)q->size, (uint32_t)k, (uint32_t)ef,
                                                 (uint32_t)*tag, ids, distances)
                        : nvdb_search_f64(h, q->data, (uint32_t)q->size, (uint32_t)k, (uint32_t)ef, ids, distances);
    if (found < 0) failed(line, what);
    NovaTensor* t = nova_zeros(line, 2, found, 2, 0, 0, 0, 0);
    for (int64_t i = 0; i < found; i++)
    {
        t->data[2 * i] = ids[i];
        t->data[2 * i + 1] = distances[i];
    }
    free(ids);
    free(distances);
    return t;
}

NovaTensor* nova_vdb_search(int32_t line, int32_t db, const NovaTensor* q, int32_t k, int32_t ef)
{
    return search(line, "vdb_search", db, q, k, ef, NULL);
}

NovaTensor* nova_vdb_search_tagged(int32_t line, int32_t db, const NovaTensor* q, int32_t k, int32_t tag, int32_t ef)
{
    if (tag < 0) vdb_fail(line, "vdb_search_tagged", "a tag must not be negative");
    return search(line, "vdb_search_tagged", db, q, k, ef, &tag);
}

void nova_vdb_save(int32_t line, const char* path, int32_t db)
{
    if (nvdb_save(get(line, db, "vdb_save"), path) != 0) failed(line, "vdb_save");
}

int32_t nova_vdb_len(int32_t line, int32_t db) { return (int32_t)nvdb_len(get(line, db, "vdb_len")); }

int32_t nova_vdb_live(int32_t line, int32_t db) { return (int32_t)nvdb_live(get(line, db, "vdb_live")); }

void nova_vdb_free(int32_t line, int32_t db)
{
    nvdb_free(get(line, db, "vdb_free"));
    handles[db] = NULL;
}

void nova_vdb_budget(int32_t line, int32_t db, double bytes)
{
    if (bytes < 0) vdb_fail(line, "vdb_budget", "a budget must not be negative");
    if (nvdb_set_budget(get(line, db, "vdb_budget"), (uint64_t)bytes) != 0) failed(line, "vdb_budget");
}

double nova_vdb_bytes(int32_t line, int32_t db)
{
    int64_t n = nvdb_bytes(get(line, db, "vdb_bytes"));
    if (n < 0) failed(line, "vdb_bytes");
    return (double)n;
}

void nova_vdb_delete(int32_t line, int32_t db, int32_t id)
{
    if (id < 0) vdb_fail(line, "vdb_delete", "an id must not be negative");
    if (nvdb_delete(get(line, db, "vdb_delete"), (uint32_t)id) != 0) failed(line, "vdb_delete");
}

void nova_vdb_set_tag(int32_t line, int32_t db, int32_t id, int32_t tag)
{
    if (id < 0 || tag < 0) vdb_fail(line, "vdb_set_tag", "an id and a tag must not be negative");
    if (nvdb_set_tag(get(line, db, "vdb_set_tag"), (uint32_t)id, (uint32_t)tag) != 0) failed(line, "vdb_set_tag");
}

void nova_vdb_quantize(int32_t line, int32_t db)
{
    if (nvdb_quantize(get(line, db, "vdb_quantize")) != 0) failed(line, "vdb_quantize");
}

#else

static void missing(int32_t line, const char* what)
{
    vdb_fail(line, what, "this Nova was built without NovaDB (build it with Rust's cargo installed, and the "
                         "third_party submodules checked out)");
}

int32_t nova_vdb_flat(int32_t line, const char* m, int32_t dim) { (void)m, (void)dim; missing(line, "vdb_flat"); return 0; }
int32_t nova_vdb_hnsw(int32_t line, const char* m, int32_t dim) { (void)m, (void)dim; missing(line, "vdb_hnsw"); return 0; }
int32_t nova_vdb_auto(int32_t line, const char* m, int32_t dim, double v, double q)
{
    (void)m, (void)dim, (void)v, (void)q;
    missing(line, "vdb_auto");
    return 0;
}
int32_t nova_vdb_open(int32_t line, const char* p) { (void)p; missing(line, "vdb_open"); return 0; }
int32_t nova_vdb_load(int32_t line, const char* p) { (void)p; missing(line, "vdb_load"); return 0; }
int32_t nova_vdb_add(int32_t line, int32_t db, const NovaTensor* v) { (void)db, (void)v; missing(line, "vdb_add"); return 0; }
NovaTensor* nova_vdb_search(int32_t line, int32_t db, const NovaTensor* q, int32_t k, int32_t ef)
{
    (void)db, (void)q, (void)k, (void)ef;
    missing(line, "vdb_search");
    return NULL;
}
NovaTensor* nova_vdb_search_tagged(int32_t line, int32_t db, const NovaTensor* q, int32_t k, int32_t tag, int32_t ef)
{
    (void)db, (void)q, (void)k, (void)tag, (void)ef;
    missing(line, "vdb_search_tagged");
    return NULL;
}
void nova_vdb_save(int32_t line, const char* p, int32_t db) { (void)p, (void)db; missing(line, "vdb_save"); }
int32_t nova_vdb_len(int32_t line, int32_t db) { (void)db; missing(line, "vdb_len"); return 0; }
int32_t nova_vdb_live(int32_t line, int32_t db) { (void)db; missing(line, "vdb_live"); return 0; }
void nova_vdb_free(int32_t line, int32_t db) { (void)db; missing(line, "vdb_free"); }
void nova_vdb_budget(int32_t line, int32_t db, double b) { (void)db, (void)b; missing(line, "vdb_budget"); }
double nova_vdb_bytes(int32_t line, int32_t db) { (void)db; missing(line, "vdb_bytes"); return 0; }
void nova_vdb_delete(int32_t line, int32_t db, int32_t id) { (void)db, (void)id; missing(line, "vdb_delete"); }
void nova_vdb_set_tag(int32_t line, int32_t db, int32_t id, int32_t t) { (void)db, (void)id, (void)t; missing(line, "vdb_set_tag"); }
void nova_vdb_quantize(int32_t line, int32_t db) { (void)db; missing(line, "vdb_quantize"); }

#endif
