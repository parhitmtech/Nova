// The nova dialect's types and ops. Step C1 has the first of each: the tensor type, and the ops that make tensors,
// combine them (matmul, element-wise, with a number), read and write their elements, and print them.
#ifndef NOVA_OPS
#define NOVA_OPS

include "Nova/NovaDialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// ─────────────────────────────────────────────────────────────────────────────
// Types
// ─────────────────────────────────────────────────────────────────────────────

// !nova.tensor<f64>: a reference to a tensor of that element type, whose rank and sizes are known at run time
// (docs/DESIGN.md, C3: a Nova tensor can change in place and be shared, so it is a reference, not a value)
def Nova_TensorType : TypeDef<Nova_Dialect, "Tensor"> {
    let mnemonic = "tensor";
    let summary = "a reference to a Nova tensor";
    let parameters = (ins "::mlir::Type":$elementType);
    let assemblyFormat = "`<` $elementType `>`";
}

// ─────────────────────────────────────────────────────────────────────────────
// Ops
// ─────────────────────────────────────────────────────────────────────────────

// Memory effects. A Nova tensor is a reference that nova.set changes in place (docs/DESIGN.md, C3), so no op that
// makes a tensor is Pure: two zeros are two tensors, and a write to one must not show in the other. Instead each
// op says what it does to memory, value by value: MemAlloc on a result it makes, MemRead or MemWrite on a tensor
// it reads or writes. MLIR's passes act on that, with no code of Nova's:
//   - CSE merges two ops only if neither has an effect other than reads, and nothing writes between them: two
//     nova.get of one element merge, two nova.zeros never do.
//   - LICM hoists only ops with no effects, so a zeros in a loop stays there, one new tensor per iteration.
//   - An op whose only effects are allocating its results and reading is dead when nothing uses its results, so
//     canonicalize removes a nova.scale nothing uses.
//
// Runtime errors are an effect too. An op that can stop the program (a shape that does not fit, an index out of
// range, a negative size, a zero divisor) writes Nova_RuntimeError, a resource of its own (NovaOps.h): so it is
// never removed for an unused result, nor moved to where it would not have run, and the error the interpreter
// reports is reported here too. The price: two equal reads of one element are not merged, since each may fail. A
// later step can split each check into its own op that a pass proves away, as check_divisor already is.
def Nova_RuntimeError : Resource<"::nova::RuntimeErrorResource">;
defvar CanFail = MemoryEffects<[MemWrite<Nova_RuntimeError>]>;

// A new tensor filled with one value: %t = nova.zeros %rows, %cols : !nova.tensor<f64>. A TableGen class, so zeros
// and ones are written once; each def below is one op. A negative size is a runtime error.
class Nova_FillOp<string mnemonic, string what> : Nova_Op<mnemonic, [CanFail]> {
    let summary = "a new tensor of " # what;
    let arguments = (ins Variadic<Index>:$sizes);
    let results = (outs Res<Nova_TensorType, "the new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$sizes attr-dict `:` qualified(type($result))";
}

def Nova_ZerosOp : Nova_FillOp<"zeros", "zeros">;  // Nova's zeros(r, c) and tensor_zeros
def Nova_OnesOp : Nova_FillOp<"ones", "ones">;     // Nova's ones(r, c) and tensor_ones

// %c = nova.matmul %a, %b : !nova.tensor<f64>   (Nova's a @ b and matmul(a, b), batched and broadcast as the
// interpreter's)
// Both operands and the result have one type (AllTypesMatch), so the assembly writes it once; the verifier adds
// what a trait cannot say: matmul needs floats. It reads its operands and makes a new tensor.
def Nova_MatmulOp : Nova_Op<"matmul", [AllTypesMatch<["lhs", "rhs", "result"]>, CanFail]> {
    let summary = "matrix product, batched when an operand has rank 3 or more";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$lhs, Arg<Nova_TensorType, "", [MemRead]>:$rhs);
    let results = (outs Res<Nova_TensorType, "the product, a new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$lhs `,` $rhs attr-dict `:` qualified(type($result))";  // !nova.tensor<f64>, not <f64>
    let hasVerifier = 1;  // MatmulOp::verify in NovaOps.cpp
}

// %t = nova.transpose %a : !nova.tensor<f64>   (Nova's a.T and tensor_T(a): rows and columns swapped; rank 1 or 2,
// or a runtime error, as in the interpreter)
def Nova_TransposeOp : Nova_Op<"transpose", [AllTypesMatch<["tensor", "result"]>, CanFail]> {
    let summary = "a matrix's transpose";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$tensor);
    let results = (outs Res<Nova_TensorType, "a new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$tensor attr-dict `:` qualified(type($result))";
}

// The gradients of c = a @ b that --nova-autodiff writes, given c's gradient g: a's (g @ b^T) and b's (a^T @ g), each
// summed over the batch into the matrix a broadcast operand gave, as the interpreter does, without a batch-sized
// temporary
//   %ga = nova.matmul_grad_lhs %g, %a, %b      a tensor of a's shape
//   %gb = nova.matmul_grad_rhs %g, %a, %b      a tensor of b's shape
class Nova_MatmulGradOp<string mnemonic, string which>
    : Nova_Op<mnemonic, [AllTypesMatch<["grad", "lhs", "rhs", "result"]>]> {
    let summary = "the gradient of a matmul's " # which # " operand";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$grad, Arg<Nova_TensorType, "", [MemRead]>:$lhs,
                         Arg<Nova_TensorType, "", [MemRead]>:$rhs);
    let results = (outs Res<Nova_TensorType, "a new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$grad `,` $lhs `,` $rhs attr-dict `:` qualified(type($result))";
}

def Nova_MatmulGradLhsOp : Nova_MatmulGradOp<"matmul_grad_lhs", "left">;
def Nova_MatmulGradRhsOp : Nova_MatmulGradOp<"matmul_grad_rhs", "right">;

// Activations, element by element: %y = nova.relu %x : !nova.tensor<f64>   (Nova's relu(x), sigmoid(x), tanh_t(x))
class Nova_ActivationOp<string mnemonic, string what> : Nova_Op<mnemonic, [AllTypesMatch<["tensor", "result"]>]> {
    let summary = what # " of each element";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$tensor);
    let results = (outs Res<Nova_TensorType, "a new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$tensor attr-dict `:` qualified(type($result))";
}

def Nova_ReluOp : Nova_ActivationOp<"relu", "max(0, x)">;
def Nova_SigmoidOp : Nova_ActivationOp<"sigmoid", "1 / (1 + e^-x)">;
def Nova_TanhOp : Nova_ActivationOp<"tanh", "tanh(x)">;

// %s = nova.sum_rows %a : !nova.tensor<f64>   (Nova's tensor_sum_rows(a): the 1 x cols row of a's column sums)
def Nova_SumRowsOp : Nova_Op<"sum_rows", [AllTypesMatch<["tensor", "result"]>]> {
    let summary = "the sum of a tensor's rows";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$tensor);
    let results = (outs Res<Nova_TensorType, "a new 1 x cols tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$tensor attr-dict `:` qualified(type($result))";
}

// %s = nova.slice_rows %a, %start, %end : !nova.tensor<f64>   (Nova's tensor_slice_rows(a, start, end): a copy of a
// matrix's rows start to end - 1; a runtime error out of range). Micro-batches are made of it (M2 part 9).
def Nova_SliceRowsOp : Nova_Op<"slice_rows", [AllTypesMatch<["tensor", "result"]>, CanFail]> {
    let summary = "a copy of some of a matrix's rows";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$tensor, Index:$start, Index:$end);
    let results = (outs Res<Nova_TensorType, "a new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$tensor `,` $start `,` $end attr-dict `:` qualified(type($result))";
}

// A call of NovaDB, the vector database (Nova's vdb_* built-ins, NovaDB V3 to V5), lowered to the runtime's
// nova_vdb_<fn>(line, texts..., args...):
//   %db = nova.vdb "hnsw" ["l2"] (%dim) : (i32) -> i32
//   %hits = nova.vdb "search" [] (%db, %q, %k, %ef) : (i32, !nova.tensor<f64>, i32, i32) -> !nova.tensor<f64>
// texts are the call's string arguments, which compiled code takes as literals (an index's metric, a file's path).
// Its effects, by hand (NovaOps.cpp): it reads and writes NovaDB's indexes (a resource of their own), may stop the
// program, reads its tensor operands and allocates its tensor results (a search's k x 2 ids and distances).
def Nova_VdbOp : Nova_Op<"vdb", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
    let summary = "a NovaDB call";
    let arguments = (ins StrAttr:$fn, StrArrayAttr:$texts, Variadic<AnyType>:$args);
    let results = (outs Variadic<AnyType>:$results);
    let assemblyFormat = "$fn $texts `(` $args `)` attr-dict `:` functional-type($args, $results)";
}

// %l = nova.mse_loss %pred, %target : !nova.tensor<f64>   (Nova's mse_loss: the mean squared difference, a 1 x 1
// tensor; a runtime error if the two have different numbers of elements)
def Nova_MseLossOp : Nova_Op<"mse_loss", [AllTypesMatch<["pred", "target", "result"]>, CanFail]> {
    let summary = "the mean squared error";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$pred, Arg<Nova_TensorType, "", [MemRead]>:$target);
    let results = (outs Res<Nova_TensorType, "a new 1 x 1 tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$pred `,` $target attr-dict `:` qualified(type($result))";
}

// The type of a tensor's elements, for TypesMatchWith: $_self is the tensor's type
defvar ElementType = "::llvm::cast<::nova::TensorType>($_self).getElementType()";

// %x = nova.get %t[%i, %j] : !nova.tensor<f64>   (Nova's t[i, j] and tensor_get(t, i, j))
// One subscript per dimension; the rank is known only at run time, so the verifier cannot count them. The result
// is the tensor's element type (TypesMatchWith), so the assembly does not write it.
def Nova_GetOp : Nova_Op<"get", [CanFail, TypesMatchWith<"the result is the tensor's element type", "tensor", "result",
                                                         ElementType>]> {
    let summary = "read one element of a tensor";
    let arguments = (ins Arg<Nova_TensorType, "the tensor read", [MemRead]>:$tensor, Variadic<Index>:$indices);
    let results = (outs AnyType:$result);
    let assemblyFormat = "$tensor `[` $indices `]` attr-dict `:` qualified(type($tensor))";
}

// nova.set %x, %t[%i, %j] : !nova.tensor<f64>   (Nova's t[i, j] = x and tensor_set(t, i, j, x))
// It changes the tensor in place: the SSA value %t still names the same tensor afterwards.
def Nova_SetOp : Nova_Op<"set", [CanFail, TypesMatchWith<"the value is the tensor's element type", "tensor", "value",
                                                         ElementType>]> {
    let summary = "write one element of a tensor";
    let arguments = (ins AnyType:$value, Arg<Nova_TensorType, "the tensor written", [MemWrite]>:$tensor,
                         Variadic<Index>:$indices);
    let assemblyFormat = "$value `,` $tensor `[` $indices `]` attr-dict `:` qualified(type($tensor))";
}

// Element-wise: %c = nova.add %a, %b : !nova.tensor<f64>   (Nova's a + b and tensor_add(a, b); sub, mul, div)
// A new tensor, each element the two operands' elements combined. The operands have the same shape, or (add and
// sub) one is a 1xN row, which is combined with every row of the other: for add either one, for sub the right one.
// Shapes are known only at run time, so the runtime checks them, as the interpreter's does.
class Nova_ElementwiseOp<string mnemonic, string what>
    : Nova_Op<mnemonic, [AllTypesMatch<["lhs", "rhs", "result"]>, CanFail]> {
    let summary = "element-wise " # what # " of two tensors";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$lhs, Arg<Nova_TensorType, "", [MemRead]>:$rhs);
    let results = (outs Res<Nova_TensorType, "a new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$lhs `,` $rhs attr-dict `:` qualified(type($result))";
}

def Nova_AddOp : Nova_ElementwiseOp<"add", "sum">;
def Nova_SubOp : Nova_ElementwiseOp<"sub", "difference">;
def Nova_MulOp : Nova_ElementwiseOp<"mul", "product">;  // the Hadamard product; a @ b is nova.matmul
def Nova_DivOp : Nova_ElementwiseOp<"div", "quotient">;

// A tensor and one number: %s = nova.scale %t, %k : !nova.tensor<f64>   (Nova's t * k and k * t; t / k is
// t * (1 / k), and -t is t * -1, as the interpreter computes them). nova.add_scalar adds k to every element (t + k;
// t - k is t + -k). The number is the tensor's element type, so the assembly writes only the tensor's type.
class Nova_ScalarOp<string mnemonic, string what>
    : Nova_Op<mnemonic, [AllTypesMatch<["tensor", "result"]>,
                         TypesMatchWith<"the number is the tensor's element type", "tensor", "scalar", ElementType>]> {
    let summary = what;
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$tensor, AnyType:$scalar);
    let results = (outs Res<Nova_TensorType, "a new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$tensor `,` $scalar attr-dict `:` qualified(type($tensor))";
}

def Nova_ScaleOp : Nova_ScalarOp<"scale", "every element times a number">;
def Nova_AddScalarOp : Nova_ScalarOp<"add_scalar", "every element plus a number">;

// nova.check_divisor %b : i32   (before each of Nova's integer a / b and a % b)
// Stops the program with "integer division by zero" when %b is 0, as the interpreter does, where arith.divsi by
// zero is undefined behavior. It can fail, so it is never removed or moved (Nova_RuntimeError), except that
// canonicalize drops it when %b is a constant other than 0.
def Nova_CheckDivisorOp : Nova_Op<"check_divisor", [CanFail]> {
    let summary = "stop the program if an integer divisor is zero";
    let arguments = (ins AnySignlessInteger:$divisor);
    let assemblyFormat = "$divisor attr-dict `:` type($divisor)";
    let hasCanonicalizeMethod = 1;  // CheckDivisorOp::canonicalize in NovaOps.cpp
}

// nova.retain %t and nova.release %t : !nova.tensor<f64>   (nothing in Nova: --nova-free-tensors adds them)
// A tensor counts the references to it. retain adds one, release drops one, and the last release frees the tensor.
class Nova_CountOp<string mnemonic, string what> : Nova_Op<mnemonic> {
    let summary = what;
    let arguments = (ins Arg<Nova_TensorType, "the tensor counted", [MemWrite, MemFree]>:$tensor);
    let assemblyFormat = "$tensor attr-dict `:` qualified(type($tensor))";
}

def Nova_RetainOp : Nova_CountOp<"retain", "one more reference to a tensor">;
def Nova_ReleaseOp : Nova_CountOp<"release", "one reference fewer; the last one frees the tensor">;

// ─────────────────────────────────────────────────────────────────────────────
// Autograd (docs/MEMORY_BUDGETS.md, M2): Nova's requires_grad, backward, tensor_grad, zero_grad and grad_step. Each 
// tensor has a gradient of its own, which backward adds to and tensor_grad reads, as the interpreter's does. backward
// is not lowered to a call: --nova-autodiff replaces it with the backward pass as ordinary nova ops, so the pass is IR
// that the memory analyses see and the passes after it optimize.
// ─────────────────────────────────────────────────────────────────────────────

// nova.requires_grad %w : !nova.tensor<f64>   (Nova's requires_grad(w))
// From here on, backward finds w's gradient. It writes (w now has a gradient), so it is never removed.
def Nova_RequiresGradOp : Nova_Op<"requires_grad"> {
    let summary = "mark a tensor whose gradient backward finds";
    let arguments = (ins Arg<Nova_TensorType, "the tensor marked", [MemWrite]>:$tensor);
    let assemblyFormat = "$tensor attr-dict `:` qualified(type($tensor))";
}

// nova.backward %loss : !nova.tensor<f64>   (Nova's backward(loss))
// Adds to each marked tensor's gradient the derivative of the sum of loss's elements. --nova-autodiff replaces it.
def Nova_BackwardOp : Nova_Op<"backward", [MemoryEffects<[MemWrite]>]> {
    let summary = "the backward pass from a loss, before --nova-autodiff writes it out";
    let arguments = (ins Arg<Nova_TensorType, "the loss", [MemRead]>:$loss);
    let assemblyFormat = "$loss attr-dict `:` qualified(type($loss))";
}

// nova.accumulate_grad %w, %g : !nova.tensor<f64>   (what --nova-autodiff writes for each marked tensor)
// Adds g to w's gradient, which the first one allocates: so it can go over a memory budget.
def Nova_AccumulateGradOp : Nova_Op<"accumulate_grad", [CanFail, AllTypesMatch<["tensor", "grad"]>]> {
    let summary = "add to a tensor's gradient";
    let arguments = (ins Arg<Nova_TensorType, "the tensor", [MemWrite]>:$tensor,
                         Arg<Nova_TensorType, "what is added", [MemRead]>:$grad);
    let assemblyFormat = "$tensor `,` $grad attr-dict `:` qualified(type($tensor))";
}

// %g = nova.grad %w : !nova.tensor<f64>   (Nova's tensor_grad(w): a new tensor, zeros if w has no gradient yet)
def Nova_GradOp : Nova_Op<"grad", [AllTypesMatch<["tensor", "result"]>]> {
    let summary = "a copy of a tensor's gradient";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$tensor);
    let results = (outs Res<Nova_TensorType, "a new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$tensor attr-dict `:` qualified(type($tensor))";
}

// nova.zero_grad %w   (Nova's zero_grad(w)); nova.grad_step %w, %lr   (Nova's grad_step(w, lr): w -= lr * gradient, 
// in place, then the gradient is zero)
def Nova_ZeroGradOp : Nova_Op<"zero_grad"> {
    let summary = "set a tensor's gradient to zero";
    let arguments = (ins Arg<Nova_TensorType, "", [MemWrite]>:$tensor);
    let assemblyFormat = "$tensor attr-dict `:` qualified(type($tensor))";
}

def Nova_GradStepOp : Nova_Op<"grad_step", [TypesMatchWith<"the rate is the tensor's element type", "tensor", "rate",
                              ElementType>]> {
    let summary = "a step of gradient descent, in place";
    let arguments = (ins Arg<Nova_TensorType, "", [MemWrite]>:$tensor, AnyType:$rate);
    let assemblyFormat = "$tensor `,` $rate attr-dict `:` qualified(type($tensor))";                                
}

// ─────────────────────────────────────────────────────────────────────────────
// Data parallelism (docs/DISTRIBUTED.md, P2). The program runs as N ranks, each the whole of main on its share of 
// each training step's rows (--nova-data-parallel), and the ranks add up what they must agree on:
//   %r = nova.rank                         this rank's number, 0 to N - 1
//   nova.all_reduce %t                     t, in place, becomes the sum of every rank's t (the loss)
//   nova.sync_grads %w1, %w2               after a backward: each tensor's gradient becomes the sum of every rank's.
//                                          --nova-grad-buckets writes it out as the two below
//   nova.grads_all_reduce %w2 {bucket}     starts summing these gradients (a bucket), while the program goes on 
//   nova.grads_wait %w1, %w2               waits until every bucket started is summed 
//   nova.params_all_gather %w1, %w2        under ZeRO (P3), after the optimizer's steps on each rank's shares: every
//                                          rank's shares of the weights to every rank
//   nova.shard_weight %w                   ZeRO's stage 3, after requires_grad: the rank keeps only its share of w 
//   %f = nova.gather_weight %w             stage 3, before each use of w: a new tensor, the whole of w, gathered from
//                                         every rank's share; freed after the use, as any tensor is
// Every rank runs the same collectives in the same order, so they meet; only rank 0 prints.
// ─────────────────────────────────────────────────────────────────────────────

def Nova_RankOp : Nova_Op<"rank", [Pure]> {
    let summary = "this rank's number";
    let results = (outs Index:$result);
    let assemblyFormat = "attr-dict";
    let builders = [OpBuilder<(ins), [{ build($_builder, $_state, $_builder.getIndexType()); }]>];
}

def Nova_AllReduceOp : Nova_Op<"all_reduce"> {
    let summary = "a tensor summed over the ranks, in place";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead, MemWrite]>:$tensor);
    let assemblyFormat = "$tensor attr-dict `:` qualified(type($tensor))";
}

def Nova_SyncGradsOp : Nova_Op<"sync_grads"> {
    let summary = "gradients summed over the ranks, before --nova-grad-buckets";
    let arguments = (ins Arg<Variadic<Nova_TensorType>, "", [MemRead, MemWrite]>:$tensors);
    let assemblyFormat = "$tensors attr-dict `:` qualified(type($tensors))";
}

def Nova_GradsAllReduceOp : Nova_Op<"grads_all_reduce"> {
    let summary = "start summing a bucket of gradients over the ranks";
    let arguments = (ins Arg<Variadic<Nova_TensorType>, "", [MemRead, MemWrite]>:$tensors, I64Attr:$bucket);
    let assemblyFormat = "$tensors attr-dict `:` qualified(type($tensors))";
}

def Nova_GradsWaitOp : Nova_Op<"grads_wait"> {
    let summary = "wait until every bucket started is summed";
    let arguments = (ins Arg<Variadic<Nova_TensorType>, "", [MemRead, MemWrite]>:$tensors);
    let assemblyFormat = "$tensors attr-dict `:` qualified(type($tensors))";
}

def Nova_ParamsAllGatherOp : Nova_Op<"params_all_gather"> {
    let summary = "the ranks' shares of the weights, gathered to every rank";
    let arguments =  (ins Arg<Variadic<Nova_TensorType>, "", [MemRead, MemWrite]>:$tensors);
    let assemblyFormat = "$tensors attr-dict `:` qualified(type($tensors))";
}

def Nova_ShardWeightOp : Nova_Op<"shard_weight"> {
    let summary = "keep only this rank's share of a weight (ZeRO's stage 3)";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead, MemWrite]>:$tensor);
    let assemblyFormat = "$tensor attr-dict `:` qualified(type($tensor))";
}

def Nova_GatherWeightOp : Nova_Op<"gather_weight", [AllTypesMatch<["tensor", "result"]>, CanFail]> {
    let summary = "the whole of a sharded weight, gathered from every rank (ZeRO's stage 3)";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$tensor);
    let results = (outs Res<Nova_TensorType, "a new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$tensor attr-dict `:` qualified(type($result))";
}

// ─────────────────────────────────────────────────────────────────────────────
// Tensor parallelism (docs/DISTRIBUTED.md, P4). Under --tensor-parallel=N each rank holds a block of some tensors: a 
// tensor is whole on every rank (replicated), split along a dimension (rank r has block r), or partial (the whole is 
// the sum of the ranks' tensors). --nova-tensor-parallel works out each value's layout and puts in the ops below.
//   %l = nova.shard_hint %t {dim}         Nova's shard(t, dim): a copy of t, which --tensor-parallel splits along 
//                                         dim; on one rank a copy 
//   %l = nova.tp_slice %t {dim}           this rank's block of t along dim (no communication)
//   %r = nova.tp_all_reduce %p            a partial tensor made whole: the sum over the ranks, a new tensor 
//   %r = nova.tp_all_gather %s {dim}      a split tensor made whole: the ranks' blocks along dim, joined
// The gradient of an all-reduce is its result's gradient, whole on every rank; of an all-gather, this rank's block of 
// it. All four make a new tensor.
// ─────────────────────────────────────────────────────────────────────────────

class Nova_DimOp<string mnemonic, string what> : Nova_Op<mnemonic, [AllTypesMatch<["tensor", "result"]>, CanFail]> {
    let summary = what;
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$tensor, I64Attr:$dim);
    let results = (outs Res<Nova_TensorType, "a new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$tensor attr-dict `:` qualified(type($result))";
}

def Nova_ShardHintOp : Nova_DimOp<"shard_hint", "a tensor to be split along a dimension over the ranks">;
def Nova_TpSliceOp : Nova_DimOp<"tp_slice", "this rank's block of a tensor along a dimension">;
def Nova_TpAllGatherOp : Nova_DimOp<"tp_all_gather", "the ranks' blocks along a dimension, joined">;

def Nova_TpAllReduceOp : Nova_Op<"tp_all_reduce", [AllTypesMatch<["tensor", "result"]>, CanFail]> {
    let summary = "the sum over the ranks of a partial tensor";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$tensor);
    let results = (outs Res<Nova_TensorType, "a new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$tensor attr-dict `:` qualified(type($result))";
}

// nova.adam_step %w, %lr   (Nova's adam_step(w, lr): an Adam step in place, PyTorch's defaults, then the gradient is 
// zero). Its two moments, each of w's size, are made at its first step and kept with w: the optimizer state ZeRO 
// shards first (docs/DISTRIBUTED.md, P3).
def Nova_AdamStepOp : Nova_Op<"adam_step", [TypesMatchWith<"the rate is the tensor's element type", "tensor", "rate",
                              ElementType>]> {
    let summary = "a step of Adam, in place";
    let arguments = (ins Arg<Nova_TensorType, "", [MemWrite]>:$tensor, AnyType:$rate);
    let assemblyFormat = "$tensor `,` $rate attr-dict `:` qualified(type($tensor))";
} 

// The two ops --nova-autodiff needs that Nova has no name for:
//   %o = nova.ones_like %t      a new tensor of ones, of t's shape: the loss's own gradient, where backward starts
//  %s = nova.sum_to %g, %like   g summed to like's shape: a copy when they are equal, and the sum of g's rows when like 
//                               is the 1xN row that add or sub broadcast
def Nova_OnesLikeOp : Nova_Op<"ones_like", [AllTypesMatch<["tensor", "result"]>]> {
    let summary = "a new tensor of ones, of another's shape";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$tensor);
    let results = (outs Res<Nova_TensorType, "a new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$tensor attr-dict `:` qualified(type($tensor))";
}

def Nova_SumToOp : Nova_Op<"sum_to", [AllTypesMatch<["grad", "like", "result"]>]> {
    let summary = "a gradient summed to an operand's shape, undoing a broadcast";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$grad, Arg<Nova_TensorType, "", [MemRead]>:$like);
    let results = (outs Res<Nova_TensorType, " a new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$grad `,` $like attr-dict `:` qualified(type($result))";
}

// The gradients of the ops above that --nova-autodiff writes, given the result's gradient g:
//   %d = nova.relu_grad %g, %x        g where x > 0, else 0 (x: relu's input)
//   %d = nova.sigmoid_grad %g, %y     g * y * (1 - y)       (y: sigmoid's output, as the interpreter reuses it)
//   %d = nova.tanh_grad %g, %y        g * (1 - y * y)       (y: tanh's output)
//   %d = nova.broadcast_rows %g, %a   the 1 x cols row g in every row of a tensor of a's shape (sum_rows's)
//   %d = nova.mse_loss_grad %g, %p, %t  2 / size * g * (p - t), for pred only (the target gets none, as in the
//                                       interpreter)
class Nova_ElementwiseGradOp<string mnemonic, string what>
    : Nova_Op<mnemonic, [AllTypesMatch<["grad", "value", "result"]>]> {
    let summary = what;
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$grad, Arg<Nova_TensorType, "", [MemRead]>:$value);
    let results = (outs Res<Nova_TensorType, "a new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$grad `,` $value attr-dict `:` qualified(type($result))";
}

def Nova_ReluGradOp : Nova_ElementwiseGradOp<"relu_grad", "relu's gradient">;
def Nova_SigmoidGradOp : Nova_ElementwiseGradOp<"sigmoid_grad", "sigmoid's gradient">;
def Nova_TanhGradOp : Nova_ElementwiseGradOp<"tanh_grad", "tanh's gradient">;
def Nova_BroadcastRowsOp : Nova_ElementwiseGradOp<"broadcast_rows", "a row repeated to a tensor's shape">;

def Nova_MseLossGradOp : Nova_Op<"mse_loss_grad", [AllTypesMatch<["grad", "pred", "target", "result"]>]> {
    let summary = "mse_loss's gradient for its prediction";
    let arguments = (ins Arg<Nova_TensorType, "", [MemRead]>:$grad, Arg<Nova_TensorType, "", [MemRead]>:$pred,
                         Arg<Nova_TensorType, "", [MemRead]>:$target);
    let results = (outs Res<Nova_TensorType, "a new tensor", [MemAlloc]>:$result);
    let assemblyFormat = "$grad `,` $pred `,` $target attr-dict `:` qualified(type($result))";
}

// nova.print %t : !nova.tensor<f64>   (Nova's print and tensor_print: writes, so not Pure)
def Nova_PrintOp : Nova_Op<"print"> {
    let summary = "print a value";
    let description = [{
        Prints a value, then a newline: `nova.print %x : i32`. With `continues`, a space instead of the newline, for
        the values of `print(a, b, ...)` before the last: `nova.print %x {continues} : i32`. (A tensor ends its own
        line either way.)
    }];
    let arguments = (ins AnyType:$value, UnitAttr:$continues);
    let assemblyFormat = "$value attr-dict `:` type($value)";
}

// nova.print_text "PASS" : a string literal of print, as written (Nova has no escapes), then a newline (with
// continues, a space, as nova.print's)
def Nova_PrintTextOp : Nova_Op<"print_text"> {
    let summary = "print a string literal";
    let arguments = (ins StrAttr:$text, UnitAttr:$continues);
    let assemblyFormat = "$text attr-dict";
}

def Nova_NewlineOp : Nova_Op<"newline"> {
    let summary = "print an empty line: print()";
    let assemblyFormat = "attr-dict";
}

#endif  // NOVA_OPS
