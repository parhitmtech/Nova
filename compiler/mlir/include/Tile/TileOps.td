// The tile dialect's type and ops (docs/KERNELS.md)
#ifndef TILE_OPS
#define TILE_OPS

include "Tile/TileDialect.td"
include "mlir/IR/BuiltinTypes.td"

// !tile.ptr<f32>: a pointer to a tensor's elements in GPU memory, a kernel's argument
def Tile_PtrType : TypeDef<Tile_Dialect, "Ptr"> {
    let mnemonic = "ptr";
    let summary = "a pointer to elements in GPU memory";
    let parameters = (ins "::mlir::Type":$pointee);
    let assemblyFormat = "`<` $pointee `>`";
}

// %pid = tile.program_id 0 : this program's index on the launch grid's axis 0, 1 or 2
def Tile_ProgramIdOp : Tile_Op<"program_id", [Pure]> {
    let summary = "the program's index on an axis of the launch grid";
    let arguments = (ins I32Attr:$axis);
    let results = (outs I32:$id);
    let assemblyFormat = "$axis attr-dict";
}

// %r = tile.arange 0 to 1024 : tensor<1024xi32> : the ints start..end-1, a block
def Tile_ArangeOp : Tile_Op<"arange", [Pure]> {
    let summary = "a block of consecutive ints";
    let arguments = (ins I32Attr:$start, I32Attr:$end);
    let results = (outs RankedTensorOf<[I32]>:$result);
    let assemblyFormat = "$start `to` $end attr-dict `:` type($result)";
    let hasVerifier = 1;
}

// %b = tile.splat %x : i32 -> tensor<1024xi32> : a scalar in every lane
def Tile_SplatOp : Tile_Op<"splat", [Pure]> {
    let summary = "a scalar as a block, the same in every lane";
    let arguments = (ins AnyType:$src);
    let results = (outs AnyRankedTensor:$result);
    let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
    let hasVerifier = 1;
}

// %v = tile.load %x[%offsets] mask %m : ... : the elements at x + offsets, 0 where the mask is false
def Tile_LoadOp : Tile_Op<"load", [MemoryEffects<[MemRead]>]> {
    let summary = "a block of elements through a pointer at a block of offsets";
    let arguments = (ins Tile_PtrType:$ptr, RankedTensorOf<[I32]>:$offsets, Optional<RankedTensorOf<[I1]>>:$mask);
    let results = (outs AnyRankedTensor:$result);
    let assemblyFormat = [{
        $ptr `[` $offsets `]` (`mask` $mask^)? attr-dict `:` qualified(type($ptr)) `,` type($offsets)
        (`,` type($mask)^)? `->` type($result)
    }];
    let hasVerifier = 1;
}

// tile.store %x[%offsets], %v mask %m : ... : the block's elements written at x + offsets where the mask is true
def Tile_StoreOp : Tile_Op<"store", [MemoryEffects<[MemWrite]>]> {
    let summary = "a block of elements written through a pointer at a block of offsets";
    let arguments = (ins Tile_PtrType:$ptr, RankedTensorOf<[I32]>:$offsets, AnyRankedTensor:$value,
                         Optional<RankedTensorOf<[I1]>>:$mask);
    let assemblyFormat = [{
        $ptr `[` $offsets `]` `,` $value (`mask` $mask^)? attr-dict `:` qualified(type($ptr)) `,` type($offsets) `,`
        type($value) (`,` type($mask)^)?
    }];
    let hasVerifier = 1;
}

// %c = tile.expand_dims %r {axis = 1} : tensor<64xi32> -> tensor<64x1xi32> : a block given an axis of size 1,
// tile.column (axis 1) and tile.row (axis 0) in Nova
def Tile_ExpandDimsOp : Tile_Op<"expand_dims", [Pure]> {
    let summary = "a block with a new axis of size 1";
    let arguments = (ins AnyRankedTensor:$src, I32Attr:$axis);
    let results = (outs AnyRankedTensor:$result);
    let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
    let hasVerifier = 1;
}

// %b = tile.broadcast %c : tensor<64x1xi32> -> tensor<64x32xi32> : axes of size 1 repeated to a larger shape
def Tile_BroadcastOp : Tile_Op<"broadcast", [Pure]> {
    let summary = "a block's axes of size 1 repeated";
    let arguments = (ins AnyRankedTensor:$src);
    let results = (outs AnyRankedTensor:$result);
    let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
    let hasVerifier = 1;
}

// %t = tile.trans %x : tensor<16x64xf32> -> tensor<64x16xf32> : a 2-D block's axes swapped (tt.trans), in registers:
// a block loaded along its contiguous axis, then turned for tile.dot, instead of loaded with a stride
def Tile_TransOp : Tile_Op<"trans", [Pure]> {
    let summary = "a 2-D block transposed";
    let arguments = (ins AnyRankedTensor:$src);
    let results = (outs AnyRankedTensor:$result);
    let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
    let hasVerifier = 1;
}

// %d = tile.dot %a, %b, %acc : M x K times K x N plus M x N, in f32; with tf32, on tensor cores (inputs rounded to
// TF32's 10-bit mantissa); with tf32x3, on tensor cores in three products of each input's TF32 high part and its
// remainder, close to f32 (Triton's input_precision "tf32x3"): as Triton's input_precision
def Tile_DotOp : Tile_Op<"dot", [Pure, AllTypesMatch<["acc", "result"]>]> {
    let summary = "a block matrix product added to an accumulator";
    let arguments = (ins RankedTensorOf<[F32]>:$a, RankedTensorOf<[F32]>:$b, RankedTensorOf<[F32]>:$acc, UnitAttr:$tf32,
                         UnitAttr:$tf32x3);
    let results = (outs RankedTensorOf<[F32]>:$result);
    let assemblyFormat = "$a `,` $b `,` $acc attr-dict `:` type($a) `*` type($b) `->` type($result)";
    let hasVerifier = 1;
}

// %m = tile.reduce max %s {axis = 1} : tensor<64x64xf32> -> tensor<64xf32> : the largest (max) or the sum (sum)
// along an axis, which the result loses; tile.max(b, axis) and tile.sum(b, axis) in Nova
def Tile_ReduceOp : Tile_Op<"reduce", [Pure]> {
    let summary = "a block reduced along an axis, by max or sum";
    let arguments = (ins RankedTensorOf<[F32]>:$src, StrAttr:$kind, I32Attr:$axis);
    let results = (outs RankedTensorOf<[F32]>:$result);
    let assemblyFormat = "$kind $src attr-dict `:` type($src) `->` type($result)";
    let hasVerifier = 1;
}

// %e = tile.exp %x : tensor<64x64xf32> : e to the power of each element (math.exp in Triton IR)
def Tile_ExpOp : Tile_Op<"exp", [Pure, AllTypesMatch<["src", "result"]>]> {
    let summary = "e to the power of each element";
    let arguments = (ins RankedTensorOf<[F32]>:$src);
    let results = (outs RankedTensorOf<[F32]>:$result);
    let assemblyFormat = "$src attr-dict `:` type($src)";
}

// %r = tile.sqrt %x : tensor<1xf32> : the square root of each element (math.sqrt), for RMSNorm
def Tile_SqrtOp : Tile_Op<"sqrt", [Pure, AllTypesMatch<["src", "result"]>]> {
    let summary = "the square root of each element";
    let arguments = (ins RankedTensorOf<[F32]>:$src);
    let results = (outs RankedTensorOf<[F32]>:$result);
    let assemblyFormat = "$src attr-dict `:` type($src)";
}

// %p = tile.ptr_cast %x : !tile.ptr<f32> -> !tile.ptr<i32> : the same address, read as other elements (tt.bitcast);
// tile.load_int in Nova, for int data such as a paged KV cache's block tables
def Tile_PtrCastOp : Tile_Op<"ptr_cast", [Pure]> {
    let summary = "a pointer to the same memory, as elements of another type";
    let arguments = (ins Tile_PtrType:$src);
    let results = (outs Tile_PtrType:$result);
    let assemblyFormat = "$src attr-dict `:` qualified(type($src)) `->` qualified(type($result))";
}

#endif  // TILE_OPS
