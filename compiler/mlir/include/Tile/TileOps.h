// The tile dialect's type (tile::PtrType) and ops (tile::LoadOp, ...), as TableGen writes them from TileOps.td
#ifndef TILE_TILEOPS_H
#define TILE_TILEOPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "Tile/TileDialect.h"

#define GET_TYPEDEF_CLASSES
#include "Tile/TileOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "Tile/TileOps.h.inc"

namespace mlir
{
class ModuleOp;
}
namespace llvm
{
class raw_ostream;
}

namespace tile
{
// The module's kernels (func.func marked tile.kernel) as Triton IR, text Triton's compiler reads, or only the one named
// 'only' (Triton compiles one kernel per module); failure (with an error at the op) for what Triton IR has no form for
mlir::LogicalResult exportTritonIR(mlir::ModuleOp module, llvm::raw_ostream& out, llvm::StringRef only = "");

// nova-translate --tile-to-ttir
void registerTranslations();
}  // namespace tile

#endif  // TILE_TILEOPS_H
