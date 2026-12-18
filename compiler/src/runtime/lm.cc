// The lm_* built-ins: NovaLM, language models (third_party/NovaLM, a submodule), through its C interface
// (include/novalm.h), linked in with NovaDB as one static library when the build finds cargo (Makefile). Without it
// the built-ins stop the program with R0014, saying so.
//
// A model is an int handle: its place in this file's table. lm_open maps a Nova weights file (.nvw; novalm convert
// makes one from a model on the Hugging Face Hub); lm_generate decodes greedily; lm_embed gives a 1 x hidden tensor,
// for NovaDB (vdb_add, vdb_search) in retrieval; lm_budget_tokens says how many tokens of keys and values a memory
// budget holds beside the weights.
#include "lm.h"

#include <string>
#include <vector>

#include "compiler.h"
#include "tensor_ops.h"

#ifdef NOVA_WITH_NOVALM
#include "novalm.h"
#endif

using namespace std;

namespace
{
    [[noreturn]] void fail(int line, const string& message)
    {
        runtime_failure(DiagCode::LanguageModelFailed, line, message);
    }

#ifdef NOVA_WITH_NOVALM
    vector<nvlm*> models;  // a handle is an index here; a freed one's entry is null

    [[noreturn]] void failed(int line, const string& what)
    {
        fail(line, what + ": " + nvlm_last_error());
    }

    nvlm* get(int lm, int line, const char* what)
    {
        if (lm < 0 || lm >= (int)models.size() || !models[lm])
        {
            fail(line, string(what) + ": " + to_string(lm) + " is not a language model handle (never opened, or freed)");
        }
        return models[lm];
    }
#else
    [[noreturn]] void missing(int line, const char* what)
    {
        fail(line, string(what) + ": this Nova was built without NovaLM (build it with Rust's cargo installed, and "
                   "the third_party submodules checked out)");
    }
#endif
}

#ifdef NOVA_WITH_NOVALM

int lm_open(const string& path, int line)
{
    nvlm* h = nvlm_open(path.c_str());
    if (!h) failed(line, "lm_open");
    models.push_back(h);
    return (int)models.size() - 1;
}

string lm_generate(int lm, const string& prompt, int max_tokens, int line)
{
    nvlm* h = get(lm, line, "lm_generate");
    if (max_tokens < 0) fail(line, "lm_generate: max_tokens must not be negative, not " + to_string(max_tokens));
    // ask with a buffer for about 8 bytes a token; again with the size returned, when that was not enough
    vector<char> out((size_t)max_tokens * 8 + 64);
    int64_t n = nvlm_generate(h, prompt.c_str(), (uint32_t)max_tokens, out.data(), out.size());
    if (n < 0) failed(line, "lm_generate");
    if ((size_t)n >= out.size())
    {
        out.resize((size_t)n + 1);
        n = nvlm_generate(h, prompt.c_str(), (uint32_t)max_tokens, out.data(), out.size());
        if (n < 0) failed(line, "lm_generate");
    }
    return string(out.data(), (size_t)n);
}

int lm_embed(int lm, const string& text, int line)
{
    nvlm* h = get(lm, line, "lm_embed");
    int64_t dim = nvlm_hidden_size(h);
    vector<float> e((size_t)dim);
    if (nvlm_embed(h, text.c_str(), e.data(), e.size()) < 0) failed(line, "lm_embed");
    int t = alloc_tensor(1, (int)dim);
    for (int64_t j = 0; j < dim; j++) tensor_heap[t].at(0, (int)j) = e[j];
    return t;
}

int lm_tokens(int lm, const string& text, int line)
{
    int64_t n = nvlm_tokenize(get(lm, line, "lm_tokens"), text.c_str(), nullptr, 0);
    if (n < 0) failed(line, "lm_tokens");
    return (int)n;
}

int lm_budget_tokens(int lm, double bytes, int line)
{
    if (bytes < 0) fail(line, "lm_budget_tokens: a budget must not be negative");
    int64_t n = nvlm_budget_tokens(get(lm, line, "lm_budget_tokens"), (uint64_t)bytes, 16);
    if (n < 0) failed(line, "lm_budget_tokens");
    return (int)n;
}

void lm_free(int lm, int line)
{
    nvlm_free(get(lm, line, "lm_free"));
    models[lm] = nullptr;
}

void lm_write_tiny(const string& path, int seed, int line)
{
    if (nvlm_write_tiny(path.c_str(), (uint64_t)seed) != 0) failed(line, "lm_write_tiny");
}

#else

int lm_open(const string&, int line) { missing(line, "lm_open"); }
string lm_generate(int, const string&, int, int line) { missing(line, "lm_generate"); }
int lm_embed(int, const string&, int line) { missing(line, "lm_embed"); }
int lm_tokens(int, const string&, int line) { missing(line, "lm_tokens"); }
int lm_budget_tokens(int, double, int line) { missing(line, "lm_budget_tokens"); }
void lm_free(int, int line) { missing(line, "lm_free"); }
void lm_write_tiny(const string&, int, int line) { missing(line, "lm_write_tiny"); }

#endif
