// The tensor built-ins: their names, which give nothing, an int or a double instead of a Tensor, and what each one's
// arguments must be. The check pass declares and checks them by these tables, and lowering lowers them by them.
#include <map>
#include <set>
#include <string>
#include "compiler.h"
#include "tensor_ops.h"

using namespace std;

// The tensor built-ins by name
extern const map<string, TensorOp> TENSOR_OP_MAP = {
    {"tensor", TEN_ALLOC},
    {"tensor_zeros", TEN_ZEROS},
    {"tensor_ones", TEN_ONES},
    {"tensor_randn", TEN_RANDN},
    {"tensor_xavier", TEN_XAVIER},
    {"tensor_get", TEN_GET},
    {"tensor_set", TEN_SET},
    {"tensor_rows", TEN_ROWS},
    {"tensor_cols", TEN_COLS},
    {"tensor_print", TEN_PRINT},
    {"matmul", TEN_MATMUL},
    {"tensor_add", TEN_ADD},
    {"tensor_sub", TEN_SUB},
    {"tensor_mul", TEN_MUL},
    {"tensor_div", TEN_DIV},
    {"tensor_scale", TEN_SCALE},
    {"tensor_T", TEN_T},
    {"tensor_sum", TEN_SUM},
    {"tensor_mean", TEN_MEAN},
    {"tensor_max", TEN_MAX},
    {"tensor_clip", TEN_CLIP},
    {"relu", TEN_RELU},
    {"sigmoid", TEN_SIGMOID},
    {"tanh_t", TEN_TANH},
    {"softmax", TEN_SOFTMAX},
    {"relu_grad", TEN_RELU_GRAD},
    {"sigmoid_grad", TEN_SIGMOID_GRAD},
    {"mse_loss", TEN_MSE_LOSS},
    {"mse_grad", TEN_MSE_GRAD},
    {"bce_grad", TEN_BCE_GRAD},
    {"cross_entropy_loss", TEN_CE_LOSS},
    {"cross_entropy_grad", TEN_CE_GRAD},
    {"tensor_sum_rows",    TEN_SUM_AXIS0},
    {"rand_int", TEN_RAND_INT},
    {"tensor_get_row", TEN_GET_ROW},
    {"tensor_set_row", TEN_SET_ROW},
    {"tensor_slice_rows", TEN_SLICE_ROWS},
    {"tensor_load_csv", TEN_LOAD_CSV},
    {"progress_bar", TEN_PROGRESS_BAR},
    {"progress_update", TEN_PROGRESS_UPDATE},
    {"progress_done", TEN_PROGRESS_DONE},
    {"requires_grad", TEN_REQUIRES_GRAD},
    {"backward", TEN_BACKWARD},
    {"tensor_grad", TEN_TENSOR_GRAD},
    {"zero_grad", TEN_ZERO_GRAD},
    {"grad_step", TEN_GRAD_STEP},
    {"adam_step", TEN_ADAM_STEP},
    {"shard", TEN_SHARD},
    {"tensor_live_count", TEN_LIVE_COUNT},
    {"tensor_rank", TEN_RANK},
    {"tensor_dim", TEN_DIM},
    {"tensor_reshape", TEN_RESHAPE},
    // NovaDB: an index is an int handle (src/runtime/vdb.cc)
    {"vdb_flat", TEN_VDB_FLAT},
    {"vdb_hnsw", TEN_VDB_HNSW},
    {"vdb_open", TEN_VDB_OPEN},
    {"vdb_load", TEN_VDB_LOAD},
    {"vdb_add", TEN_VDB_ADD},
    {"vdb_search", TEN_VDB_SEARCH},
    {"vdb_save", TEN_VDB_SAVE},
    {"vdb_len", TEN_VDB_LEN},
    {"vdb_free", TEN_VDB_FREE},
    {"vdb_auto", TEN_VDB_AUTO},
    {"vdb_budget", TEN_VDB_BUDGET},
    {"vdb_bytes", TEN_VDB_BYTES},
    {"vdb_delete", TEN_VDB_DELETE},
    {"vdb_live", TEN_VDB_LIVE},
    {"vdb_set_tag", TEN_VDB_SET_TAG},
    {"vdb_search_tagged", TEN_VDB_SEARCH_TAGGED},
    {"vdb_quantize", TEN_VDB_QUANTIZE},
    // NovaLM: a model is an int handle (src/runtime/lm.cc)
    {"lm_open", TEN_LM_OPEN},
    {"lm_generate", TEN_LM_GENERATE},
    {"lm_embed", TEN_LM_EMBED},
    {"lm_tokens", TEN_LM_TOKENS},
    {"lm_budget_tokens", TEN_LM_BUDGET},
    {"lm_free", TEN_LM_FREE},
    {"lm_write_tiny", TEN_LM_TINY},
    // short names
    {"zeros", TEN_ZEROS},
    {"ones", TEN_ONES},
    {"randn", TEN_RANDN},
    {"xavier", TEN_XAVIER},
    {"reshape", TEN_RESHAPE}
};

// ops that don't return a meaningful value (void)
extern const set<TensorOp> TENSOR_VOID_OPS = {
    TEN_SET, TEN_PRINT, TEN_SET_ROW, 
    TEN_PROGRESS_UPDATE, TEN_PROGRESS_DONE,
    TEN_REQUIRES_GRAD, TEN_BACKWARD, TEN_ZERO_GRAD,
    TEN_GRAD_STEP, TEN_ADAM_STEP, // update the tensor in place; used as statements
    TEN_VDB_SAVE, TEN_VDB_FREE, TEN_LM_FREE, TEN_LM_TINY,
    TEN_VDB_BUDGET, TEN_VDB_DELETE, TEN_VDB_SET_TAG, TEN_VDB_QUANTIZE
};

// ops that return a plain int (a size, a random int, a progress-bar id), not a tensor handle.
// Their result must not be tagged as a tensor slot, or the tensor-free pass would "release" the 
// number 4 as if it were handle 4.
extern const set<TensorOp> TENSOR_INT_OPS = {
    TEN_ROWS, TEN_COLS, TEN_RAND_INT, TEN_PROGRESS_BAR, TEN_LIVE_COUNT,
    TEN_RANK, TEN_DIM,
    TEN_VDB_FLAT, TEN_VDB_HNSW, TEN_VDB_OPEN, TEN_VDB_LOAD, TEN_VDB_ADD, TEN_VDB_LEN,  // a NovaDB handle, an id, a count
    TEN_LM_OPEN, TEN_LM_TOKENS, TEN_LM_BUDGET,  // a NovaLM handle, counts
    TEN_VDB_AUTO, TEN_VDB_LIVE
};

// ops that return a string (its index in strMem)
extern const set<TensorOp> TENSOR_STRING_OPS = {
    TEN_LM_GENERATE
};

// ops that return a scalar double (pushed to dmem, result is a dslot index), as opposed to a 
// tensor handle into tensor_heap. mse_loss/cross_entropy_loss are deliberately NOT here: they always
// return a tensor handle (1x1), in both grad and non-grad mode, so their type doesn't depend on
// a runtime flag.
extern const set<TensorOp> TENSOR_DOUBLE_OPS = {
    TEN_SUM, TEN_MEAN, TEN_MAX, TEN_GET, TEN_VDB_BYTES, CON_GET_D, CON_POP_D, CON_MIN_D, CON_MAX_D, CON_SUM_D, OBJ_GET_D
};

// What each argument of a tensor built-in must be: 'T' a Tensor, 'n' a number (int, float, double
// or bool), 's' a string. A trailing '*' repeats the previous kind for any further arguments (one
// argument per dimension: tensor_zeros(2, 3, 4), tensor_get(t, i, j, k)).
const char* tensor_op_signature(TensorOp op)
{
    switch (op)
    {
        case TEN_ZEROS: case TEN_ONES: case TEN_RANDN:            return "n*";
        case TEN_ALLOC: case TEN_XAVIER: case TEN_RAND_INT:
        case TEN_PROGRESS_BAR:                                    return "nn";
        case TEN_GET: case TEN_SET: case TEN_RESHAPE:             return "Tn*";
        case TEN_MATMUL: case TEN_ADD: case TEN_SUB: case TEN_MUL: case TEN_DIV:
        case TEN_MSE_LOSS: case TEN_MSE_GRAD: case TEN_BCE_GRAD:
        case TEN_CE_LOSS: case TEN_CE_GRAD:                       return "TT";
        case TEN_SCALE: case TEN_GET_ROW: case TEN_GRAD_STEP: case TEN_ADAM_STEP: case TEN_ADD_SCALAR: case TEN_SHARD:
        case TEN_DIM:                                             return "Tn";
        case TEN_CLIP: case TEN_SLICE_ROWS:                       return "Tnn";
        case TEN_SET_ROW:                                         return "TnT";
        case TEN_LOAD_CSV:                                        return "snn";
        case TEN_PROGRESS_UPDATE:                                 return "nnn";
        case TEN_PROGRESS_DONE:                                   return "n";
        case TEN_LIVE_COUNT:                                      return "";
        case TEN_VDB_FLAT: case TEN_VDB_HNSW:                     return "ns";
        case TEN_VDB_OPEN: case TEN_VDB_LOAD:                     return "s";
        case TEN_VDB_ADD:                                         return "nT";
        case TEN_VDB_SEARCH:                                      return "nTn*";  // k, then ef if given
        case TEN_VDB_SAVE:                                        return "ns";
        case TEN_VDB_LEN: case TEN_VDB_FREE:                      return "n";
        case TEN_LM_OPEN:                                         return "s";
        case TEN_VDB_AUTO:                                        return "nsnn";
        case TEN_VDB_BUDGET: case TEN_VDB_DELETE:                 return "nn";
        case TEN_VDB_BYTES: case TEN_VDB_LIVE: case TEN_VDB_QUANTIZE: return "n";
        case TEN_VDB_SET_TAG:                                     return "nnn";
        case TEN_VDB_SEARCH_TAGGED:                               return "nTnn*";  // k, tag, then ef if given
        case TEN_LM_GENERATE:                                     return "nsn";
        case TEN_LM_EMBED: case TEN_LM_TOKENS:                    return "ns";
        case TEN_LM_BUDGET:                                       return "nn";
        case TEN_LM_FREE:                                         return "n";
        case TEN_LM_TINY:                                         return "sn";
        case CON_VEC_NEW: case CON_MAP_NEW: case CON_PUSH: case CON_POP: case CON_POP_D: case CON_GET:
        case CON_GET_D: case CON_SET: case CON_SIZE: case CON_HAS: case CON_REMOVE: case CON_CLEAR:
        case CON_SORT: case CON_REVERSE: case CON_CONTAINS: case CON_INDEX_OF: case CON_BSEARCH: case CON_MIN: case CON_MIN_D: case CON_MAX: case CON_MAX_D: case CON_SUM: case CON_SUM_D:
        case OBJ_NEW: case OBJ_GET: case OBJ_GET_D: case OBJ_SET: case OBJ_STORE: case OBJ_MOVE: case OBJ_RELEASE:
                                                                  return "";   // checked by the parser
        default:                                                  return "T";  // one tensor
    }
}
