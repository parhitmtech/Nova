// The vdb_* built-ins: NovaDB, the vector database (third_party/NovaDB, a submodule), through its C interface
// (include/novadb.h), linked in as a static library when the build finds cargo (Makefile). Without it the built-ins
// stop the program with R0013, saying so.
//
// An index is an int handle: its place in this file's table, so a Nova program holds it like any number. A handle
// that was freed or never made is an error, as a freed tensor is. Vectors and queries are tensors of any shape with
// dim elements (1 x dim, dim x 1, or dim); a search gives a k x 2 tensor, each row an id and its distance, nearest
// first (fewer rows if the index holds fewer vectors).
#include "vdb.h"

#include <string>
#include <vector>

#include "compiler.h"
#include "tensor_ops.h"

#ifdef NOVA_WITH_NOVADB
#include "novadb.h"
#endif

using namespace std;

namespace
{
    [[noreturn]] void fail(int line, const string& message)
    {
        runtime_failure(DiagCode::VectorDbFailed, line, message);
    }

#ifdef NOVA_WITH_NOVADB
    vector<nvdb*> handles;  // a handle is an index here; a freed one's entry is null

    [[noreturn]] void failed(int line, const string& what)
    {
        fail(line, what + ": " + nvdb_last_error());
    }

    nvdb* get(int db, int line, const char* what)
    {
        if (db < 0 || db >= (int)handles.size() || !handles[db])
        {
            fail(line, string(what) + ": " + to_string(db) + " is not a vector database handle (never made, or freed)");
        }
        return handles[db];
    }

    int keep(nvdb* h)
    {
        handles.push_back(h);
        return (int)handles.size() - 1;
    }

    int metric_code(const string& m, int line)
    {
        if (m == "l2") return NVDB_L2;
        if (m == "ip" || m == "inner_product") return NVDB_INNER_PRODUCT;
        if (m == "cosine") return NVDB_COSINE;
        fail(line, "unknown metric '" + m + "': use \"l2\", \"ip\" or \"cosine\"");
    }
#else
    [[noreturn]] void missing(int line, const char* what)
    {
        fail(line, string(what) + ": this Nova was built without NovaDB (build it with Rust's cargo installed, and "
                   "the third_party/NovaDB submodule checked out)");
    }
#endif
}

#ifdef NOVA_WITH_NOVADB

int vdb_new(bool hnsw, int dim, const string& metric, int line)
{
    const char* what = hnsw ? "vdb_hnsw" : "vdb_flat";
    if (dim <= 0) fail(line, string(what) + ": a vector needs at least one dimension, not " + to_string(dim));
    int code = metric_code(metric, line);
    nvdb* h = hnsw ? nvdb_new_hnsw((uint32_t)dim, code, 0, 0, 1) : nvdb_new_flat((uint32_t)dim, code);
    if (!h) failed(line, what);
    return keep(h);
}

int vdb_open(const string& path, bool load, int line)
{
    nvdb* h = load ? nvdb_load(path.c_str()) : nvdb_open(path.c_str());
    if (!h) failed(line, load ? "vdb_load" : "vdb_open");
    return keep(h);
}

int vdb_add(int db, int tensor, int line)
{
    nvdb* h = get(db, line, "vdb_add");
    const vector<double>& v = tensor_heap[tensor].data;
    int64_t id = nvdb_add_f64(h, v.data(), (uint32_t)v.size());
    if (id < 0) failed(line, "vdb_add");
    return (int)id;
}

// A search, of every vector or of one tag's: a found x 2 tensor of ids and distances
static int search(const char* what, int db, int tensor, int k, int ef, const int* tag, int line)
{
    nvdb* h = get(db, line, what);
    if (k < 0) fail(line, string(what) + ": k must not be negative, not " + to_string(k));
    if (ef < 0) fail(line, string(what) + ": ef must not be negative, not " + to_string(ef));
    const vector<double>& q = tensor_heap[tensor].data;
    vector<uint32_t> ids(k);
    vector<float> distances(k);
    int64_t found = tag ? nvdb_search_tagged_f64(h, q.data(), (uint32_t)q.size(), (uint32_t)k, (uint32_t)ef,
                                                 (uint32_t)*tag, ids.data(), distances.data())
                        : nvdb_search_f64(h, q.data(), (uint32_t)q.size(), (uint32_t)k, (uint32_t)ef, ids.data(),
                                          distances.data());
    if (found < 0) failed(line, what);
    int result = alloc_tensor((int)found, 2);
    Tensor& t = tensor_heap[result];
    for (int i = 0; i < found; i++)
    {
        t.at(i, 0) = ids[i];
        t.at(i, 1) = distances[i];
    }
    return result;
}

int vdb_search(int db, int tensor, int k, int ef, int line)
{
    return search("vdb_search", db, tensor, k, ef, nullptr, line);
}

int vdb_search_tagged(int db, int tensor, int k, int tag, int ef, int line)
{
    if (tag < 0) fail(line, "vdb_search_tagged: a tag must not be negative, not " + to_string(tag));
    return search("vdb_search_tagged", db, tensor, k, ef, &tag, line);
}

int vdb_auto(int dim, const string& metric, double vectors, double queries, int line)
{
    if (dim <= 0) fail(line, "vdb_auto: a vector needs at least one dimension, not " + to_string(dim));
    if (vectors < 0 || queries < 0) fail(line, "vdb_auto: the vectors and queries expected must not be negative");
    nvdb* h = nvdb_new_auto((uint32_t)dim, metric_code(metric, line), (uint64_t)vectors, (uint64_t)queries);
    if (!h) failed(line, "vdb_auto");
    return keep(h);
}

void vdb_budget(int db, double bytes, int line)
{
    if (bytes < 0) fail(line, "vdb_budget: a budget must not be negative");
    if (nvdb_set_budget(get(db, line, "vdb_budget"), (uint64_t)bytes) != 0) failed(line, "vdb_budget");
}

double vdb_bytes(int db, int line)
{
    int64_t n = nvdb_bytes(get(db, line, "vdb_bytes"));
    if (n < 0) failed(line, "vdb_bytes");
    return (double)n;
}

void vdb_delete(int db, int id, int line)
{
    if (id < 0) fail(line, "vdb_delete: an id must not be negative, not " + to_string(id));
    if (nvdb_delete(get(db, line, "vdb_delete"), (uint32_t)id) != 0) failed(line, "vdb_delete");
}

int vdb_live(int db, int line)
{
    return (int)nvdb_live(get(db, line, "vdb_live"));
}

void vdb_set_tag(int db, int id, int tag, int line)
{
    if (id < 0 || tag < 0) fail(line, "vdb_set_tag: an id and a tag must not be negative");
    if (nvdb_set_tag(get(db, line, "vdb_set_tag"), (uint32_t)id, (uint32_t)tag) != 0) failed(line, "vdb_set_tag");
}

void vdb_quantize(int db, int line)
{
    if (nvdb_quantize(get(db, line, "vdb_quantize")) != 0) failed(line, "vdb_quantize");
}

void vdb_save(int db, const string& path, int line)
{
    if (nvdb_save(get(db, line, "vdb_save"), path.c_str()) != 0) failed(line, "vdb_save");
}

int vdb_len(int db, int line)
{
    return (int)nvdb_len(get(db, line, "vdb_len"));
}

void vdb_free(int db, int line)
{
    nvdb_free(get(db, line, "vdb_free"));
    handles[db] = nullptr;
}

#else

int vdb_new(bool hnsw, int, const string&, int line) { missing(line, hnsw ? "vdb_hnsw" : "vdb_flat"); }
int vdb_open(const string&, bool load, int line) { missing(line, load ? "vdb_load" : "vdb_open"); }
int vdb_add(int, int, int line) { missing(line, "vdb_add"); }
int vdb_search(int, int, int, int, int line) { missing(line, "vdb_search"); }
void vdb_save(int, const string&, int line) { missing(line, "vdb_save"); }
int vdb_len(int, int line) { missing(line, "vdb_len"); }
void vdb_free(int, int line) { missing(line, "vdb_free"); }
int vdb_auto(int, const string&, double, double, int line) { missing(line, "vdb_auto"); }
void vdb_budget(int, double, int line) { missing(line, "vdb_budget"); }
double vdb_bytes(int, int line) { missing(line, "vdb_bytes"); }
void vdb_delete(int, int, int line) { missing(line, "vdb_delete"); }
int vdb_live(int, int line) { missing(line, "vdb_live"); }
void vdb_set_tag(int, int, int, int line) { missing(line, "vdb_set_tag"); }
int vdb_search_tagged(int, int, int, int, int, int line) { missing(line, "vdb_search_tagged"); }
void vdb_quantize(int, int line) { missing(line, "vdb_quantize"); }

#endif
