// The tile dialect: GPU kernels as blocks of values, Nova's level above Triton IR (docs/KERNELS.md)
#ifndef TILE_DIALECT
#define TILE_DIALECT

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Tile_Dialect : Dialect {
    let name = "tile";
    let summary = "GPU kernels on blocks: a program's index, ranges, masked loads and stores";
    let description = [{
        A @kernel function of Nova, lowered: a func.func marked tile.kernel whose arguments are pointers to tensors'
        data (!tile.ptr<f32>) and numbers. Its values are scalars or blocks, a block being a builtin ranked tensor
        (tensor<1024xi32>), as in Triton: arithmetic on blocks is arith's, elementwise. The ops here are what is not
        arithmetic: the program's index on the launch grid, a range of ints, a scalar made a block, and loads and
        stores through a pointer at a block of offsets, masked. --tile-to-ttir (nova-translate) writes Triton IR,
        which Triton's own compiler takes to PTX.
    }];
    let cppNamespace = "::tile";
    let useDefaultTypePrinterParser = 1;
}

class Tile_Op<string mnemonic, list<Trait> traits = []> : Op<Tile_Dialect, mnemonic, traits>;

#endif  // TILE_DIALECT
