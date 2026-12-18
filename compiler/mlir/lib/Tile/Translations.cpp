// The tile dialect's translation, as mlir-translate registers its own: nova-translate --tile-to-ttir
#include "Tile/TileDialect.h"
#include "Tile/TileOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Tools/mlir-translate/Translation.h"

void tile::registerTranslations()
{
    mlir::TranslateFromMLIRRegistration exporter(
        "tile-to-ttir", "Write a module's @kernel functions as Triton IR (docs/KERNELS.md)",
        [](mlir::Operation* op, llvm::raw_ostream& os) { return exportTritonIR(llvm::cast<mlir::ModuleOp>(op), os); },
        [](mlir::DialectRegistry& registry) {
            registry.insert<tile::TileDialect, mlir::func::FuncDialect, mlir::arith::ArithDialect, mlir::scf::SCFDialect>();
        });
}
