#ifndef _COMPILER_H_
#define _COMPILER_H_

#include <cstdint>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <string>

extern std::vector<int> mem;  // int memory - grows on demand
extern int next_available;

extern std::vector<std::string> strMem;  // string memory - grows on demand
extern int next_str_available;

extern std::vector<int> freeList;  // recycled int slots

extern std::vector<float> fmem;
extern int next_float_available;

extern std::vector<double> dmem;
extern int next_double_available;

// Slot Allocator
// Use these everywhere instead of raw next_available++
int alloc_slot();  // reuse freed slot grow mem
void free_slot(int idx);  // return slot to free list
int alloc_float_slot();  // reuse freed slot grow fmem
int alloc_double_slot();  // reuse freed slot grow dmem

// Variable type system 
enum VarType {
    TYPE_UNKNOWN = 0,    // untyped (auto-declared) — no type checking
    TYPE_INT,            // int x = 5 ;
    TYPE_BOOL,           // bool flag = true ;
    TYPE_STRING,         // string s = "hello" ;
    TYPE_FLOAT,          // float x = 3.14
    TYPE_DOUBLE,         // double x = 3.14159265358979
    TYPE_CLASS,           // class instance
    TYPE_TENSOR,         // tensor handle (index into tensor_heap)
    TYPE_VECTOR,         // vector<T> handle (index into container_heap)
    TYPE_MAP,            // map<K, V> handle
};

// Arithmetic operators 
enum ArithmeticOperatorType {
    OPERATOR_NONE = 123,
    OPERATOR_PLUS,
    OPERATOR_MINUS,
    OPERATOR_MULT,
    OPERATOR_DIV
};

// Condition operators 
enum ConditionalOperatorType {
    CONDITION_GREATER = 345,
    CONDITION_LESS,
    CONDITION_NOTEQUAL,
    CONDITION_EQUAL,  // "==" (added after the others so existing values don't change)
    CONDITION_GREATER_EQUAL,  // ">="
    CONDITION_LESS_EQUAL,     // "<="
};

// Tensor operation codes
enum TensorOp {
    TEN_ALLOC = 0,  // tensor(rows, cols)
    TEN_ZEROS,      // tensor_zeros(rows, cols)
    TEN_ONES,       // tensor_ones(rows, cols)
    TEN_RANDN,      // tensor_randn(rows, cols) - random normal
    TEN_XAVIER,     // tensor_xavier(rows, cols) - xavier normal
    TEN_GET,        // tensor_get(t, i, j) -> scalar in mem[]
    TEN_SET,        // tensor_set(t, i, j, v) -> void
    TEN_ROWS,       // tensor_rows(t) -> scalar
    TEN_COLS,       // tensor_cols(t) -> scalar
    TEN_PRINT,      // tensor_print(t) - void
    TEN_MATMUL,     // matmul(a, b) -> handle
    TEN_ADD,        // tensor_add(a, b) -> handle
    TEN_SUB,        // tensor_sub(a, b) -> handle
    TEN_MUL,        // tensor_mul(a, b) -> Hadamard product
    TEN_SCALE,      // tensor_scale(t, s) -> handle
    TEN_T,          // tensor_T(t) -> transposed handle
    TEN_SUM,        // tensor_sum(t) -> scalar (written as double to dmem)
    TEN_MEAN,       // tensor_mean(t) -> scalar
    TEN_MAX,        // tensor_max(t) -> scalar
    TEN_CLIP,       // tensor_clip(t, lo, hi) -> handle
    TEN_RELU,       // relu(t) -> handle
    TEN_SIGMOID,    // sigmoid(t) -> handle
    TEN_TANH,       // tanh_t(t) -> handle
    TEN_SOFTMAX,    // softmax(t) - row-wise softmax -> handle
    TEN_RELU_GRAD,  // relu_grad(t) -> handle
    TEN_SIGMOID_GRAD,  // sigmoid_grad(t) -> handle
    TEN_MSE_LOSS,   // mse_loss(pred, target) -> scalar (double)
    TEN_MSE_GRAD,   // mse_grad(pred, target) -> handle
    TEN_BCE_GRAD,   // bce_grad(pred, target) -> handle 
    TEN_CE_LOSS,    // cross_entropy_loss(logits, target) -> scalar
    TEN_CE_GRAD,    // cross_entropy_grad(logits, target) -> handle
    TEN_SUM_AXIS0,   // tensor_sum_rows(t) -> 1×N handle (sum along axis 0)
    TEN_RAND_INT,
    TEN_GET_ROW, 
    TEN_SET_ROW,
    TEN_SLICE_ROWS,
    TEN_LOAD_CSV,
    TEN_PROGRESS_BAR,
    TEN_PROGRESS_UPDATE,
    TEN_PROGRESS_DONE,
    //Autograd ops
    TEN_REQUIRES_GRAD, // requires_grad(t) -> void
    TEN_BACKWARD,  // backward(loss) -> void
    TEN_TENSOR_GRAD,  // tensor_grad(t) -> handle
    TEN_ZERO_GRAD,  // zero_grad(t) -> void
    TEN_GRAD_STEP,  // grad_step(t, lr) -> void (updates t in place, clears its grad)
    TEN_ADAM_STEP,  // adam_step(t, lr) -> void: an Adam step in place (its two moments kept per tensor), clears its grad
    TEN_SHARD,      // shard(t, dim) -> handle: a copy of t, which nova-compile --tensor-parallel splits along dim over ranks
    TEN_LIVE_COUNT, // tensor_live_count() -> int: tensors not yet freed (for leak tests)
    TEN_RANK,  // tensor_rank(t) -> int: number of dimensions
    TEN_DIM,  // tensor_dim(t, i) -> int: size of dimension i (0 = outermost)
    TEN_RESHAPE,  // tensor_reshape(t, d0, d1, ...) -> handle; one dimension may be -1 (inferred)
    TEN_ADD_SCALAR, // t + k: k added to every element (also t - k, k + t, k - t via the parser)
    TEN_DIV,   // a / b element-wise, same shape
    // NovaDB, the vector database (src/runtime/vdb.cc). An index is an int handle.
    TEN_VDB_FLAT,    // vdb_flat(dim, metric) -> handle: an exact index; metric "l2", "ip" or "cosine"
    TEN_VDB_HNSW,    // vdb_hnsw(dim, metric) -> handle: an HNSW index
    TEN_VDB_OPEN,    // vdb_open(path) -> handle: an index file, mapped read-only
    TEN_VDB_LOAD,    // vdb_load(path) -> handle: an index file read into memory, to add to
    TEN_VDB_ADD,     // vdb_add(db, v) -> int: v's id
    TEN_VDB_SEARCH,  // vdb_search(db, q, k[, ef]) -> k x 2 tensor: each row an id and its distance, nearest first
    TEN_VDB_SAVE,    // vdb_save(db, path) -> void
    TEN_VDB_LEN,     // vdb_len(db) -> int
    TEN_VDB_FREE,    // vdb_free(db) -> void
    TEN_VDB_AUTO,    // vdb_auto(dim, metric, vectors, queries) -> handle: flat or HNSW, whichever costs less (NovaDB V4)
    TEN_VDB_BUDGET,  // vdb_budget(db, bytes) -> void: an add past it is an error
    TEN_VDB_BYTES,   // vdb_bytes(db) -> double: the bytes the index holds
    TEN_VDB_DELETE,  // vdb_delete(db, id) -> void (NovaDB V5)
    TEN_VDB_LIVE,    // vdb_live(db) -> int: the vectors not deleted
    TEN_VDB_SET_TAG, // vdb_set_tag(db, id, tag) -> void
    TEN_VDB_SEARCH_TAGGED,  // vdb_search_tagged(db, q, k, tag[, ef]) -> k x 2 tensor, among one tag's vectors
    TEN_VDB_QUANTIZE,       // vdb_quantize(db) -> void: one byte an element
    // NovaLM, language models (src/runtime/lm.cc). A model is an int handle.
    TEN_LM_OPEN,      // lm_open(path) -> handle: a .nvw weights file, mapped
    TEN_LM_GENERATE,  // lm_generate(lm, prompt, max_tokens) -> string: the greedy continuation
    TEN_LM_EMBED,     // lm_embed(lm, text) -> 1 x hidden tensor: the mean of its final hidden states, unit length
    TEN_LM_TOKENS,    // lm_tokens(lm, text) -> int: how many tokens the text is
    TEN_LM_BUDGET,    // lm_budget_tokens(lm, bytes) -> int: the tokens of keys and values a budget holds beside the weights
    TEN_LM_FREE,      // lm_free(lm) -> void
    TEN_LM_TINY,      // lm_write_tiny(path, seed) -> void: a tiny random model, for tests and examples
    // Built-in containers (src/runtime/interp_containers.cc). Argument 0 is the container handle.
    CON_VEC_NEW,  // vector<T>(): args T -> handle
    CON_MAP_NEW,  // map<K, V>(): args K, V -> handle
    CON_PUSH,     // v.push(x)
    CON_POP,      // v.pop() -> the last element (mem[])
    CON_POP_D,    // the same for a float / double element (dmem[])
    CON_GET,      // v[i], m[k] -> element (mem[])
    CON_GET_D,    // the same for a float / double element (dmem[])
    CON_SET,      // v[i] = x, m[k] = x
    CON_SIZE,     // .size() -> int
    CON_HAS,      // m.has(k) -> bool
    CON_REMOVE,   // m.remove(k)
    CON_CLEAR,    // .clear() 
    CON_SORT,     // v.sort(): ascending (strings by their text)
    CON_REVERSE,  // v.reverse()
    CON_CONTAINS, // v.contains(x) -> bool
    CON_INDEX_OF, // v.index_of(x) -> the first index of x, or -1
    CON_BSEARCH,  // v.binary_search(x) on a sorted vector -> an index of x, or -1
    CON_MIN,      // v.min() -> the smallest element (mem[])
    CON_MIN_D,    // the same for a float / double element (dmem[])
    CON_MAX,      // v.max() (mem[])
    CON_MAX_D,    // (dmem[])
    CON_SUM,      // v.sum() of an int vector (mem[])
    CON_SUM_D,    // of a float / double vector (dmem[])
    // Class instances (src/runtime/interp_objects.cc). Argument 0 is the object's handle (except for OBJ_NEW).
    OBJ_NEW,      // a new object: args field count -> handle
    OBJ_GET,      // a field: args handle, field index -> its value (mem[])
    OBJ_GET_D,    // the same for a float / double field (dmem[])
    OBJ_SET,      // args handle, field index, value
    OBJ_STORE,    // args slot, value: the variable in slot refers to the value's object (one more reference)
    OBJ_MOVE,     // the same for a temporary value: its reference becomes the variable's
    OBJ_RELEASE,  // args value: drops a temporary nothing took (an argument after its call, a discarded result)
};

// ── IR instruction types ──────────────────────────────────────────────────────
enum InstructionType
{
    NOOP = 1000,
    IN, OUT, ASSIGN, CJMP, JMP, CALL, RET,
    ARRAY_READ, ARRAY_WRITE, ALLOC, STRCAT, SCMP,
    ASSIGN_F,  // float-arithmetic/assignment 
    ASSIGN_D,  // double arithmetic/assignment
    CAST,    // explicit type cast
    TENSOR_CALL,  // tensor built-in operation
    SPILL_LOAD,   // load spilled slot from stack into temp slot
    SPILL_STORE,  // store temp slot back to stack
    HF_INFER,     // HuggingFace Inference API call
    SOL_CALL,     // SOL HPC cluster operation
    TENSOR_RELEASE,  // drop one refcount on the tensor handle in mem[slot]
};

enum HFOp {
    HF_OP_INFER = 0,   // hf.infer(model, input)
    HF_OP_GENERATE,    // hf.generate(model, prompt, max_tokens)
    HF_OP_CLASSIFY,    // hf.classify(model, text)
    HF_OP_SET_TOKEN,   // hf.set_token(token_str)
    HF_OP_DATASET,     // hf.dataset(name, split) → string handle "name:split"
};

enum SolOp {
    SOL_OP_FINETUNE = 0,  // sol.finetune(model, task, dataset, epochs, lr, batch_size)
    SOL_OP_WAIT,          // sol.wait(job)
    SOL_OP_PREDICT,       // sol.predict(job, input)
    SOL_OP_SAVE,          // sol.save(job, path)
    SOL_OP_SET_KEY,       // sol.set_key(path)
};

struct InstructionNode
{
    InstructionType type;
    int line_no;
    uint32_t loc = 0;         // the source location (a SourceLoc) of the expression it runs, when lowering knows it
    uint32_t loc_length = 0;  // and the length of its token, for the underline under a runtime error
    union
    {
        struct
        {
            int left_hand_side_index;
            int operand1_index;
            int operand2_index;
            ArithmeticOperatorType op;
        } assign_inst;

        struct
        {
            int var_index;
        } input_inst;

        struct
        {
            int var_index;
            bool is_string;      // true = string output (not int)
            bool is_string_var;  // true = var_index is a mem slot holding a strMem index
                                 //        (used for string variables)
                                 // false = var_index is a direct strMem index
                                 //        (used for string literals)
            bool newline;
            VarType value_type;  // TYPE_INT, TYPE_FLOAT, TYPE_DOUBLE, TYPE_STRING
        } output_inst;

        struct {
            ConditionalOperatorType condition_op;
            int operand1_index;
            int operand2_index;
            struct InstructionNode* target;
            VarType operand_type;  // TYPE_INT (default), TYPE_FLOAT or TYPE_DOUBLE.
            // Comparisons previously always read mem[] (int space) regardless of operand type, so
            // comparing float/double variables in a condition silently compared the wrong memory, and for
            // doubles, whose slot indices run past mem[]'s size, could read out of bounds. Must be set explitcitly
            // at every CJMP construction site; TYPE_INT is the correct default since int is the common case
            // and matches every pre-existing CJMP's behavior. 
        } cjmp_inst;

        struct {
            struct InstructionNode* target;
        } jmp_inst;

        struct {
            struct InstructionNode* function_head;
            VarType* param_types;
            VarType* arg_types;
            int ret_val_index;
            int func_slot_base;
            int func_slot_count;
            int num_params;
            int* param_slots;
            int* arg_val_slots;
            int* all_ret_slots;
            int num_ret_slots;
            // Type of ret_val_index. mem[], fmem[], dmem[] are seperately slot spaces.
            // TYPE_UNKNOWN (0) = old mem[] behavior.
            VarType ret_type;
            // Type of each slot in all_ret_slots (null when it is null).
            VarType* ret_slot_types;
            // 0: a direct call. Otherwise a method call on the object in arg_val_slots[0], and this is the method's
            // id: the call runs the method of that name the object's own class has (virtualTable), so a subclass's
            // override runs when the object is one.
            int virtual_method;
        } call_inst;

        struct {
            int ret_val_index;
            // Type of ret_val_index (which slot space to read)
            VarType ret_type;
        } ret_inst;

        struct {
            int base_slot;
            int size_slot;
        } alloc_inst;

        struct {
            int dest_slot;  // mem slot to store new strMem index
            int left_slot;  // mem slot holding left string's strMem index
            int right_slot;  // mem slot holding right string's strMem index
        } strcat_inst;

        struct {
            ConditionalOperatorType condition_op;
            int operand1_index;  // mem slot holding left strMem index
            int operand2_index;  // mem slot handling right strMem index
            struct InstructionNode* target;  // jump target on conditoin FAIL
        } scmp_inst;

        struct {
            int left_hand_side_index;   // fmem index
            int operand1_index;  // fmem index
            int operand2_index;  // fmem index
            ArithmeticOperatorType op;
        } assign_f_inst;

        struct {
            int left_hand_side_index;  // dmem index
            int operand1_index;  // dmem index
            int operand2_index;  // dmem index
            ArithmeticOperatorType op;
        } assign_d_inst;

        struct {
            int src_index;  // source slot index
            int dst_index;  // destination slot index
            VarType src_type;  // TYPE_INT / TYPE_FLOAT / TYPE_DOUBLE
            VarType dst_type;  // TYPE_INT / TYPE_FLOAT / TYPE_DOUBLE
        } cast_inst;

        struct {
            int base_index;
            bool dynamic_base;
            int index_slot;
            int target_index;
            int array_size;
            int size_slot;
            int line_no;
        } array_inst;

        struct {
            TensorOp op;
            int result_slot;   // mem[] slot for returned handle/scalar; -1 if void
            int num_args;
            int arg_slots[8];       // slot index per arg (mem[], fmem[], or dmem[] depending on type)
            VarType arg_types[8];   // type tag so executor knows which array to read
        } tensor_call_inst;

        struct {
            int spill_slot;  // the spilled slot index (stack location)
            int temp_slot;   // temporary register slot
        } spill_inst;

        struct {
            HFOp op;
            int model_slot;   // mem slot holding strMem index for model/token string
            int input_slot;   // mem slot holding strMem index for input (-1 if none)
            int result_slot;  // mem slot to receive strMem index result (-1 if void)
            int max_tokens;   // for generate: max new tokens (default 100)
        } hf_inst;

        struct {
            SolOp op;
            int job_slot;      // mem slot for job handle (output for finetune, input for others)
            int model_slot;    // mem slot → strMem for model name (-1 if n/a)
            int task_slot;     // mem slot → strMem for task type (-1 if n/a)
            int dataset_slot;  // mem slot → strMem for "name:split" (-1 if n/a)
            int epochs;        // training epochs
            int batch_size;    // batch size
            float lr;          // learning rate
            int input_slot;    // mem slot → strMem for predict input (-1 if n/a)
            int result_slot;   // mem slot for predict/dataset result (-1 if void)
            int path_slot;     // mem slot → strMem for save path (-1 if n/a)
        } sol_inst;

        struct {
            int slot;  // mem slot holding the tensor handle to release
        } tensor_release_inst;
    };

    struct InstructionNode* next;
};

// A class's method as a virtual call runs it: its body, its parameter slots (0 is the object), its slot range.
struct MethodTarget
{
    InstructionNode* head;
    int* param_slots;
    VarType* param_types;
    int num_params;
    int slot_base;
    int slot_count;
};

// class id -> method id -> the method that class runs (its own, or the one it inherits); filled as classes compile
extern std::map<int, std::map<int, MethodTarget>> virtualTable;

void debug(const char* format, ...);

struct Tensor {
    // 2-D view used by every existing op: cols = the last dimension, rows = the product of all the 
    // others (1 for a 1-D tensor). For a 2-D tensor this is exactly rows x cols, as before. Never set 
    // tese directly: use tensor_set_shape() so shape, strides, rows, and cols stay in step.
    int rows, cols;
    std::vector<int> shape;  // full N-D shape, outermost first ({rows, cols}) for 2-D)
    std::vector<int> strides;  // row-major strides in elements (last one is 1)
    std::vector<double> data;
    int refCount = 0;  // number of mem[] slots currently holding this handle
    bool freed = false;  // true once refCount hit 0 and data was released
    double& at(int i, int j)  { return data[i * cols + j]; }
    const double& at(int i, int j) const { return data[i * cols + j]; }
    int ndim() const { return (int)shape.size(); }
};

// Set a tensor's N-D shape: recomputes strides and the rows/cols 2-D view.
void tensor_set_shape(Tensor& t, const std::vector<int>& shape);

// class name (Box<int> for a copy) -> method name -> its body (lowering fills it; the tensor-free pass reads it)
extern std::map<std::string, std::map<std::string, InstructionNode*>> classMethodTable;

extern std::vector<Tensor> tensor_heap;
extern std::set<int> g_tensorSlots;  // mem[] slots known to hold a tensor handle (lowering lists them)
int alloc_tensor(int rows, int cols);  // allocates and returns handle index; refcount starts at 1
int alloc_tensor_nd(const std::vector<int>& shape);  // same, for any number of dimensions
int alloc_tensor_like(int src);  // new tensor with src's N-D shape (contents zero)
static const int TENSOR_MAX_RANK = 6;  // limit set by the 8-argument tensor-call slots
void tensor_retain(int h);  // a second mem[] slot now also holds this handle
void tensor_release(int h);  // one fewer slot holds this handle; frees data at refcount 0
bool tensor_is_live(int h);  // false if h is out of range or already freed

// The tables lowering fills for the passes after it, by function name (scale<int, int> for a copy)
extern std::map<std::string, InstructionNode*> functionTable;
// funcName -> return type / param types. Used to keep float, double and tensor functions out of the
// int-only memo cache.
extern std::map<std::string, VarType> functionReturnType;
extern std::map<std::string, std::vector<VarType>> functionParamTypes;
extern std::map<std::string, std::vector<int>> functionReturnSlots;  // all of a function's return slots

void execute_program(struct InstructionNode* head);

#endif /* _COMPILER_H_ */