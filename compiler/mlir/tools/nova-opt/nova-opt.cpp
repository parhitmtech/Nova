// nova-opt: Nova's version of mlir-opt. It reads a .mlir file, runs the passes named on the command line
// (--canonicalize, --cse, Nova's --convert-nova-to-runtime, the --nova-to-llvm pipeline), and prints the result;
// the dialect tests are written against it.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

#include "Nova/NovaDialect.h"
#include "Nova/Passes.h"
#include "QNova/QNovaDialect.h"
#include "QNova/QNovaPasses.h"
#include "Atom/AtomDialect.h"
#include "Atom/AtomPasses.h"
#include "Tile/TileDialect.h"

int main(int argc, char** argv)
{
    mlir::registerTransformsPasses();  // the general passes: canonicalize, cse, loop-invariant code motion, ...
    nova::registerPasses();            // Nova's lowering toward LLVM
    nova::registerAnalysisPasses();    // Nova's analyses: --nova-memory-report
    qnova::registerPasses();           // compiling circuits for a neutral-atom machine
    atom::registerPasses();            // ... down to its timed hardware instructions

    // The dialects a .mlir file may use: nova, and the upstream ones Nova lowers to (docs/DESIGN.md, C2)
    mlir::DialectRegistry registry;
    registry.insert<nova::NovaDialect, mlir::arith::ArithDialect, mlir::func::FuncDialect, mlir::scf::SCFDialect,
                    mlir::ub::UBDialect, qnova::QNovaDialect, atom::AtomDialect, tile::TileDialect>();

    return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "Nova's MLIR driver\n", registry));
}
