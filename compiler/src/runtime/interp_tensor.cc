// Interpreter: tensor built-ins (TENSOR_CALL) and compiler-inserted releases. Split out of execute_program (interpreter.cc).
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <cstdarg>
#include <cctype>
#include <cstring>
#include <string>
#include <stack>
#include <chrono>
#include <map>
#include <set>
#include <vector>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <cmath>
#include <random>
#include <unordered_map>
#include <unordered_set>
#ifndef _WIN32
#include <unistd.h>
#endif
#include "lexer.h"
#include "compiler.h"
#include "autograd.h"
#include "optimizer.h"
#include "regalloc.h"
#include "codegen.h"
#include "integrations.h"
#include "runtime.h"
#include "tensor_ops.h"
#include "interp_internal.h"
#include "vdb.h"
#include "lm.h"

using namespace std;

InstructionNode* exec_tensor_call(InstructionNode* pc)
{
    do {
            auto& tc = pc->tensor_call_inst;
            if (tc.op >= OBJ_NEW) return exec_object_call(pc);  // class instances
            if (tc.op >= CON_VEC_NEW) return exec_container_call(pc);  // vector / map
            int* a = tc.arg_slots;
            int res = 0;

            // Returns the scalar double value for arg i, regardless of whether it's
            // an int (mem[]), float (fmem[]), or double (dmem[]) arg.
            auto getScalar = [&](int i) -> double {
                switch (tc.arg_types[i]) {
                    case TYPE_FLOAT:  return (double)fmem[a[i]];
                    case TYPE_DOUBLE: return dmem[a[i]];
                    default:          return (double)mem[a[i]];
                }
            };

            // Every tensor argument must be a live handle. A Tensor declared without a value holds -1,
            // and a freed one is marked freed: either is a clear error here, not a read outside tensor_heap.
            {
                const char* sig = tensor_op_signature(tc.op);
                int len = (int)strlen(sig);
                bool repeat = (len > 0 && sig[len - 1] == '*');
                int fixed = repeat ? len - 1 : len;
                for (int i = 0; i < tc.num_args; i++)
                {
                    char want = (i < fixed) ? sig[i] : (repeat ? sig[fixed - 1] : 0);
                    if (want == 'T' && !tensor_is_live(mem[a[i]]))
                    {
                        runtime_failure(DiagCode::UseAfterFree, pc->line_no, "tensor argument " + std::to_string(i + 1) +
                                      " is not set or was already freed");
                    }
                }
            }

            switch (tc.op)
            {
                case TEN_ALLOC:
                {
                    res = alloc_tensor(mem[a[0]], mem[a[1]]);
                    break;
                }
                case TEN_ZEROS:
                case TEN_ONES:
                case TEN_RANDN:
                {
                    // one argument per dimension: tensor_zeros(2, 3, 4) is 2x3x4
                    std::vector<int> shape;
                    for (int i = 0;i < tc.num_args; i++)
                    {
                        if (mem[a[i]] < 0)
                        {
                            runtime_failure(DiagCode::InvalidDimension, pc->line_no, "negative dimension " + std::to_string(mem[a[i]]));
                        }
                        shape.push_back(mem[a[i]]);
                    }
                    res = (tc.op == TEN_ZEROS) ? ten_zeros(shape)
                        : (tc.op == TEN_ONES) ? ten_ones(shape)
                        :                       ten_randn(shape);
                    break;
                }
                case TEN_XAVIER:
                {
                    res = ten_xavier(mem[a[0]], mem[a[1]]);
                    break;
                }
                case TEN_GET:
                {
                    // Returns a double: push to dmem and return the dslot index, same convention
                    // as TEN_SUM/TEN_MEAN/TEN_MAX below. Previously this truncated the value to int,
                    // silently dropping the fraction.
                    if (!tensor_is_live(mem[a[0]]))
                    {
                        runtime_failure(DiagCode::UseAfterFree, pc->line_no, "tensor_get on a freed tensor: the "
                                      "compiler freed it too early; please report this as a bug");
                    }
                    // double v = tensor_heap[mem[a[0]]].at(mem[a[1]], mem[a[2]]);
                    // one index per dimension, checked against the shape
                    int idx[TENSOR_MAX_RANK + 1];
                    int n = tc.num_args - 1;
                    for (int k = 0;k < n && k <= TENSOR_MAX_RANK; k++) idx[k] = mem[a[k + 1]];
                    const Tensor& GT = tensor_heap[mem[a[0]]];
                    double v = GT.data[tensor_offset(GT, idx, n, "tensor_get", pc->line_no)];
                    int dslot = (int)dmem.size();
                    dmem.push_back(v);
                    next_double_available++;
                    res = dslot;
                    break;
                }
                case TEN_SET:
                {
                    if (!tensor_is_live(mem[a[0]]))
                    {
                        runtime_failure(DiagCode::UseAfterFree, pc->line_no, "tensor_set on a freed tensor: the "
                                      "compiler freed it too early; please report this as a bug");
                    }
                    // tensor_heap[mem[a[0]]].at(mem[a[1]], mem[a[2]]) = getScalar(3);
                    // indices first, value last: tensor_set(t, i, j, k, v)
                    int idx[TENSOR_MAX_RANK + 1];
                    int n = tc.num_args - 2;
                    for (int k = 0; k < n && k <= TENSOR_MAX_RANK; k++) idx[k] = mem[a[k + 1]];
                    Tensor& ST = tensor_heap[mem[a[0]]];
                    ST.data[tensor_offset(ST, idx, n, "tensor_set", pc->line_no)] = getScalar(tc.num_args - 1);
                    res = 0;
                    break;
                }
                case TEN_ROWS:
                {
                    res = tensor_heap[mem[a[0]]].rows;
                    break;
                }
                case TEN_COLS:
                {
                    res = tensor_heap[mem[a[0]]].cols;
                    break;
                }
                case TEN_PRINT:
                {
                    Tensor& T = tensor_heap[mem[a[0]]];
                    // Build entire output as single string then print once.
                    // Rank 1 and 2 print exactly as before. A higher-rank tensor prints as a list
                    // of its 2-D blocks (the last two dimensions), separated by a blank line.
                    int bRows = (T.ndim() >= 2) ? T.shape[T.ndim() - 2] : 1;
                    int bCols = T.cols;
                    int nBlocks = (bRows * bCols == 0) ? 0 : (int)(T.data.size() / ((size_t)bRows * bCols));
                    string out_str = "";
                    if (T.ndim() > 2) out_str += "[";
                    for (int blk = 0; blk < nBlocks; blk++)
                    {
                        size_t base = (size_t)blk * bRows * bCols;
                        if (blk > 0) out_str += ",\n\n ";
                        out_str += "[";
                        for (int i = 0; i < bRows; i++)
                        {
                            if (bRows > 1) out_str += (i == 0 ? "[" : (T.ndim() > 2 ? "  [" : " ["));
                            for (int j = 0; j < bCols; j++)
                            {
                                char buf[32];
                                snprintf(buf, sizeof(buf), "%.4f", T.data[base + (size_t)i * bCols + j]);
                                out_str += buf;
                                if (j < bCols - 1) out_str += ", ";
                            }
                            if (bRows > 1) out_str += (i < bRows - 1 ? "],\n" : "]");
                        }
                        out_str += "]";
                    }
                    if (T.ndim() > 2) out_str += "]";
                    out_str += "\n";
                    printf("%s", out_str.c_str());
                    fflush(stdout);
                    res = 0;
                    break;
                }
                case TEN_MATMUL: 
                {
                    // (..., n, k) @ (k, m): an N-D left side is a stack of rows. (b..., n, k) @ (b..., k, m):
                    // a batched matmul, one matrix product per batch index, with the batch dimensions broadcast.
                    // ten_matmul gives the result its shape (matmul_plan).
                    require_matmul(mem[a[0]], mem[a[1]], pc->line_no);
                    if (grad_mode)
                    {
                        res = ag_matmul(mem[a[0]], mem[a[1]]);
                    }
                    else
                    {
                        res = ten_matmul(mem[a[0]], mem[a[1]]);
                    }
                    break;
                }
                case TEN_ADD: 
                {
                    // + commutes, so a row on the left (b + x) moves to the right, the side that broadcasts
                    int x = mem[a[0]], y = mem[a[1]];
                    if (tensor_heap[x].rows == 1 && tensor_heap[y].rows > 1) std::swap(x, y);
                    require_elementwise(x, y, "+", pc->line_no, true);
                    if (grad_mode)
                        res = ag_add(x, y);
                    else
                        res = ten_add(x, y); 
                    break;
                }
                case TEN_SUB:
                { 
                    require_elementwise(mem[a[0]], mem[a[1]], "-", pc->line_no, true);
                    if (grad_mode)
                        res = ag_sub(mem[a[0]], mem[a[1]]);
                    else
                        res = ten_sub(mem[a[0]], mem[a[1]]); 
                    break;
                }
                case TEN_MUL: 
                {
                    require_elementwise(mem[a[0]], mem[a[1]], "*", pc->line_no, false);
                    if (grad_mode)
                        res = ag_mul(mem[a[0]], mem[a[1]]);
                    else
                        res = ten_mul(mem[a[0]], mem[a[1]]); 
                    break;
                }
                case TEN_SCALE: 
                {
                    if (grad_mode)
                        res = ag_scale(mem[a[0]], getScalar(1));
                    else
                        res = ten_scale(mem[a[0]], getScalar(1)); 
                    break;
                }
                case TEN_ADD_SCALAR:
                {
                    if (grad_mode)
                    {
                        res = ag_add_scalar(mem[a[0]], getScalar(1));
                    }
                    else
                    {
                        res = ten_add_scalar(mem[a[0]], getScalar(1));
                    }
                    break;
                }
                case TEN_DIV:
                {
                    require_elementwise(mem[a[0]], mem[a[1]], "/", pc->line_no, false);
                    if (grad_mode)
                    {
                        res = ag_div(mem[a[0]], mem[a[1]]);
                    }
                    else
                    {
                        res = ten_div(mem[a[0]], mem[a[1]]);
                    }
                    break;
                }
                case TEN_T: 
                {
                    require_2d(mem[a[0]], "tensor_T", pc->line_no);
                    if (grad_mode)
                        res = ag_transpose(mem[a[0]]);
                    else
                        res = ten_transpose(mem[a[0]]); 
                    break;
                }
                case TEN_SUM:
                {
                    double s = 0.0;
                    for (auto v : tensor_heap[mem[a[0]]].data)
                    {
                        s += v;
                    }
                    int dslot = (int)dmem.size();
                    dmem.push_back(s);
                    next_double_available++;
                    res = dslot;
                    break;
                }
                case TEN_MEAN:
                {
                    Tensor& T = tensor_heap[mem[a[0]]];
                    double s = 0.0;
                    for (auto v : T.data)
                    {
                        s += v;
                    }
                    int dslot = (int)dmem.size();
                    dmem.push_back(s / T.data.size());
                    next_double_available++;
                    res = dslot;
                    break;
                }
                case TEN_MAX:
                {
                    Tensor& T = tensor_heap[mem[a[0]]];
                    double mx = T.data[0];
                    for (auto v : T.data)
                    {
                        mx = std::max(mx, v);
                    }
                    int dslot = (int)dmem.size();
                    dmem.push_back(mx);
                    next_double_available++;
                    res = dslot;
                    break;
                }
                case TEN_CLIP: res = ten_clip(mem[a[0]], getScalar(1), getScalar(2)); break;
                case TEN_RELU:
                {
                    if (grad_mode)
                        res = ag_relu(mem[a[0]]);
                    else 
                        res = ten_relu(mem[a[0]]); 
                    break;
                }
                case TEN_SIGMOID: 
                {
                    if (grad_mode)
                        res = ag_sigmoid(mem[a[0]]);
                    else
                        res = ten_sigmoid(mem[a[0]]); 
                    break;
                }
                case TEN_TANH:
                { 
                    if (grad_mode)
                        res = ag_tanh_t(mem[a[0]]);
                    else
                        res = ten_tanh(mem[a[0]]); 
                    break;
                }
                case TEN_SOFTMAX: 
                {
                    if (grad_mode)
                        res = ag_softmax(mem[a[0]]);
                    else
                        res = ten_softmax(mem[a[0]]); 
                    break;
                }
                case TEN_RELU_GRAD: res = ten_relu_grad(mem[a[0]]); break;
                case TEN_SIGMOID_GRAD: res = ten_sigmoid_grad(mem[a[0]]); break;
                case TEN_MSE_LOSS:
                {
                    if (grad_mode)
                    {
                        res = ag_mse_loss(mem[a[0]], mem[a[1]]);
                    }
                    else
                    {
                        // Always return a 1x1 tensor handle, matching ag_mse_loss, 
                        // so mse_loss's result type doesn't depend on grad_mode.
                        // (Previously this branch returned a dmemdslot instead, which the parser
                        // typed identically to the tensor-handle brnahc - a real type mismatch 
                        // depending on runtime state.)
                        double loss = ten_mse_loss(mem[a[0]], mem[a[1]]);
                        int h= alloc_tensor(1, 1);
                        tensor_heap[h].at(0, 0) = loss;
                        res = h;
                    }
                    break;
                }
                case TEN_MSE_GRAD: res = ten_mse_grad(mem[a[0]], mem[a[1]]); break;
                case TEN_BCE_GRAD: res = ten_bce_grad(mem[a[0]], mem[a[1]]); break;
                case TEN_CE_LOSS:
                {
                    if (grad_mode)
                    {
                        res = ag_ce_loss(mem[a[0]], mem[a[1]]);
                    }
                    else
                    {
                        // same fix as ten_mse_loss, always a 1x1 tensor handle
                        double loss = ten_ce_loss(mem[a[0]], mem[a[1]]);
                        int h = alloc_tensor(1, 1);
                        tensor_heap[h].at(0, 0) = loss;
                        res = h;
                    }
                    break;
                }
                case TEN_CE_GRAD:    res = ten_ce_grad(mem[a[0]], mem[a[1]]); break;
                case TEN_SUM_AXIS0: 
                {
                    if (grad_mode)
                        res = ag_sum_axis0(mem[a[0]]);
                    else
                        res = ten_sum_axis0(mem[a[0]]); 
                    break;
                }
                case TEN_RAND_INT:
                {
                    res = ten_rand_int(mem[a[0]], mem[a[1]]);
                    break;
                }
                case TEN_GET_ROW:
                { 
                    require_2d(mem[a[0]], "tensor_get_row", pc->line_no);
                    res = ten_get_row(mem[a[0]], mem[a[1]]); 
                    break;
                }
                case TEN_SET_ROW:
                {
                    require_2d(mem[a[0]], "tensor_set_row", pc->line_no);
                    ten_set_row(mem[a[0]], mem[a[1]], mem[a[2]]);
                    res = 0;
                    break;
                }
                case TEN_SLICE_ROWS: 
                {
                    require_2d(mem[a[0]], "tensor_slice_rows", pc->line_no);
                    res = ten_slice_rows(mem[a[0]], mem[a[1]], mem[a[2]]); 
                    break;
                }
                case TEN_RESHAPE:  // tensor_reshape(t, d0, d1, ...)
                {
                    if (!tensor_is_live(mem[a[0]]))
                    {
                        runtime_failure(DiagCode::UseAfterFree, pc->line_no, "tensor_reshape on a freed or invalid tensor handle");
                    }
                    std::vector<int> shape;
                    for (int i = 1; i < tc.num_args; i++) shape.push_back(mem[a[i]]);
                    // ten_reshape checks the shape and fills in a -1; ag_reshape also records the gradient
                    res = grad_mode ? ag_reshape(mem[a[0]], shape, pc->line_no)
                                    : ten_reshape(mem[a[0]], shape, pc->line_no);
                    break;
                }
                case TEN_LOAD_CSV:
                {
                    int strIdx = mem[a[0]];
                    res = ten_load_csv(strMem[strIdx], mem[a[1]], mem[a[2]]);
                    if (res < 0)
                    {
                        runtime_failure(DiagCode::FileReadFailed, pc->line_no, "tensor_load_csv could not read '" +
                                      strMem[strIdx] + "' as a CSV file of numbers");
                    }
                    break;
                }
                // NovaDB (vdb.cc): a string argument is its index in strMem; a number may be any number type
                case TEN_VDB_FLAT:
                case TEN_VDB_HNSW:
                    res = vdb_new(tc.op == TEN_VDB_HNSW, (int)getScalar(0), strMem[mem[a[1]]], pc->line_no);
                    break;
                case TEN_VDB_OPEN:
                case TEN_VDB_LOAD:
                    res = vdb_open(strMem[mem[a[0]]], tc.op == TEN_VDB_LOAD, pc->line_no);
                    break;
                case TEN_VDB_ADD:
                    res = vdb_add((int)getScalar(0), mem[a[1]], pc->line_no);
                    break;
                case TEN_VDB_SEARCH:  // ef 64 unless given (at least k): HNSW's beam while searching
                {
                    int k = (int)getScalar(2);
                    res = vdb_search((int)getScalar(0), mem[a[1]], k, tc.num_args > 3 ? (int)getScalar(3) : std::max(k, 64),
                                     pc->line_no);
                    break;
                }
                case TEN_VDB_SAVE:
                    vdb_save((int)getScalar(0), strMem[mem[a[1]]], pc->line_no);
                    break;
                case TEN_VDB_LEN:
                    res = vdb_len((int)getScalar(0), pc->line_no);
                    break;
                case TEN_VDB_FREE:
                    vdb_free((int)getScalar(0), pc->line_no);
                    break;
                case TEN_VDB_AUTO:
                    res = vdb_auto((int)getScalar(0), strMem[mem[a[1]]], getScalar(2), getScalar(3), pc->line_no);
                    break;
                case TEN_VDB_BUDGET:
                    vdb_budget((int)getScalar(0), getScalar(1), pc->line_no);
                    break;
                case TEN_VDB_BYTES:
                {
                    res = (int)dmem.size();
                    dmem.push_back(vdb_bytes((int)getScalar(0), pc->line_no));
                    next_double_available++;
                    break;
                }
                case TEN_VDB_DELETE:
                    vdb_delete((int)getScalar(0), (int)getScalar(1), pc->line_no);
                    break;
                case TEN_VDB_LIVE:
                    res = vdb_live((int)getScalar(0), pc->line_no);
                    break;
                case TEN_VDB_SET_TAG:
                    vdb_set_tag((int)getScalar(0), (int)getScalar(1), (int)getScalar(2), pc->line_no);
                    break;
                case TEN_VDB_SEARCH_TAGGED:
                {
                    int k = (int)getScalar(2);
                    res = vdb_search_tagged((int)getScalar(0), mem[a[1]], k, (int)getScalar(3),
                                            tc.num_args > 4 ? (int)getScalar(4) : std::max(k, 64), pc->line_no);
                    break;
                }
                case TEN_VDB_QUANTIZE:
                    vdb_quantize((int)getScalar(0), pc->line_no);
                    break;
                // NovaLM (lm.cc): a string result is its index in strMem
                case TEN_LM_OPEN:
                    res = lm_open(strMem[mem[a[0]]], pc->line_no);
                    break;
                case TEN_LM_GENERATE:
                {
                    std::string text = lm_generate((int)getScalar(0), strMem[mem[a[1]]], (int)getScalar(2), pc->line_no);
                    res = (int)strMem.size();
                    strMem.push_back(text);
                    break;
                }
                case TEN_LM_EMBED:
                    res = lm_embed((int)getScalar(0), strMem[mem[a[1]]], pc->line_no);
                    break;
                case TEN_LM_TOKENS:
                    res = lm_tokens((int)getScalar(0), strMem[mem[a[1]]], pc->line_no);
                    break;
                case TEN_LM_BUDGET:
                    res = lm_budget_tokens((int)getScalar(0), getScalar(1), pc->line_no);
                    break;
                case TEN_LM_FREE:
                    lm_free((int)getScalar(0), pc->line_no);
                    break;
                case TEN_LM_TINY:
                    lm_write_tiny(strMem[mem[a[0]]], (int)getScalar(1), pc->line_no);
                    break;
                // progress_bar(total, width) -> handle; progress_update(bar, step, loss); progress_done(bar)
                case TEN_PROGRESS_BAR:
                    res = ten_progress_bar(mem[a[0]], tc.num_args > 1 ? mem[a[1]] : 40);
                    break;
                case TEN_PROGRESS_UPDATE:
                    ten_progress_update(mem[a[0]], mem[a[1]], tc.num_args > 2 ? getScalar(2) : 0.0);
                    break;
                case TEN_PROGRESS_DONE:
                    ten_progress_done(mem[a[0]]);
                    break;
                case TEN_REQUIRES_GRAD:
                {
                    requires_grad(mem[a[0]]);
                    res = 0;
                    break;
                }
                case TEN_BACKWARD:
                {
                    backward(mem[a[0]]);
                    res = 0;
                    break;
                }
                case TEN_TENSOR_GRAD:
                {
                    res = tensor_grad(mem[a[0]]);
                    break;
                }
                case TEN_ZERO_GRAD:
                {
                    zero_grad(mem[a[0]]);
                    res = 0;
                    break;
                }
                case TEN_GRAD_STEP:
                {
                    res = grad_step(mem[a[0]], getScalar(1));
                    break;
                }
                case TEN_ADAM_STEP:
                {
                    res = adam_step(mem[a[0]], getScalar(1));
                    break;
                }
                case TEN_SHARD:  // one process is one rank: the whole tensor, a copy (docs/DISTRIBUTED.md, P4)
                {
                    if (!tensor_is_live(mem[a[0]]))
                    {
                        runtime_failure(DiagCode::UseAfterFree, pc->line_no, "shard on a tensor that is not set or was freed");
                    }
                    int copy = alloc_tensor_like(mem[a[0]]);
                    tensor_heap[copy].data = tensor_heap[mem[a[0]]].data;
                    res = copy;
                    break;
                }
                case TEN_RANK:
                case TEN_DIM:
                {
                    int th = mem[a[0]];
                    if (!tensor_is_live(th))
                    {
                        runtime_failure(DiagCode::UseAfterFree, pc->line_no, std::string(tc.op == TEN_RANK ?
                                      "tensor_rank" : "tensor_dim") + " on a tensor that is not set or was freed");
                    }
                    Tensor& T = tensor_heap[th];
                    if (tc.op == TEN_RANK) { res = T.ndim(); break; }
                    int d = mem[a[1]];
                    if (d < 0 || d >= T.ndim())
                    {
                        runtime_failure(DiagCode::IndexOutOfRange, pc->line_no, "tensor_dim: dimension " +
                                      std::to_string(d) + " out of range for a rank-" + std::to_string(T.ndim()) +
                                      " tensor");
                    }
                    res = T.shape[d];
                    break;
                }
                case CON_VEC_NEW: case CON_MAP_NEW: case CON_PUSH: case CON_POP: case CON_POP_D: case CON_GET:
                case CON_GET_D: case CON_SET: case CON_SIZE: case CON_HAS: case CON_REMOVE: case CON_CLEAR:
                case CON_SORT: case CON_REVERSE: case CON_CONTAINS: case CON_INDEX_OF: case CON_BSEARCH: case CON_MIN: case CON_MIN_D: case CON_MAX: case CON_MAX_D: case CON_SUM: case CON_SUM_D:
                case OBJ_NEW: case OBJ_GET: case OBJ_GET_D: case OBJ_SET: case OBJ_STORE: case OBJ_MOVE: case OBJ_RELEASE:
                    break;  // handled by exec_container_call above
                case TEN_LIVE_COUNT:
                {
                    // number of tensors not yet freed; lets a test assert "no leak"
                    int live = 0;
                    for (auto& t : tensor_heap) if (!t.freed) live++;
                    res = live;
                    break;
                }
            }
            if (tc.result_slot >= 0)
            {
                // TEN_SUM/TEN_MEAN/TEN_MAX/TEN_GET push their value to a freshdmem slot and leave 
                // its index in `res`; the parser allocated result_slot as a double slot 
                // (alloc_double_slot) for these ops, so copy the value across. Everything else stores
                // a tensor handle, int result directly in mem[] as before.
                switch (tc.op)
                {
                    case TEN_SUM: case TEN_MEAN: case TEN_MAX: case TEN_GET: case TEN_VDB_BYTES:
                    {
                        dmem[tc.result_slot] = dmem[res];
                        break;
                    }
                    default:
                    {
                        mem[tc.result_slot] = res;
                        break;
                    }
                }
            }
            pc = pc->next;
            break;
    } while (0);
    return pc;
}

InstructionNode* exec_tensor_release(InstructionNode* pc)
{
    do {
            // Compiler-inserted (see insert_tensor_releases()): this slot's tensor handle is dead 
            // from here on (per liveness) - release this alias. tensor_release() silently no-ops if mem[slot]
            // isn't a live handle; that should never happen given how insertion points are chosen 
            // (see the big comment above insert_tensor_releases()), but the no-op is kept as a defensive fallback rather
            // than a hard error, since a false positive here would halt an otherwise-correct program.
            tensor_release(mem[pc->tensor_release_inst.slot]);
            pc = pc->next;
            break;
    } while (0);
    return pc;
}
