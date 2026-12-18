// The qnova dialect's passes (lib/QNova): compiling a logical circuit for a neutral-atom machine
#ifndef QNOVA_QNOVAPASSES_H
#define QNOVA_QNOVAPASSES_H

#include <memory>

#include "mlir/Pass/Pass.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace qnova
{
// --qnova-decompose: each logical gate (h, x, cx, cp, swap, ...) as native ones: r, rz and cz
std::unique_ptr<mlir::Pass> createDecomposePass();

// --qnova-schedule: places the atoms on a grid, moves an atom next to its partner before each cz that needs it, and
// gives each op the hardware layer it runs in ({layer = n}), under the machine's constraints
std::unique_ptr<mlir::Pass> createSchedulePass(llvm::StringRef machine = "");  // a machine file, or the default

// --qnova-stats: prints each function's qubits, gates by kind, two-qubit gates, moves and depth
std::unique_ptr<mlir::Pass> createStatsPass();

// --qnova-parameter-shift: each qnova.gradient written out as runs of its circuit with one angle shifted by +-pi/2
// (docs/QUANTUM_MACHINE.md, QM5)
std::unique_ptr<mlir::Pass> createParameterShiftPass();

// The qubits f allocates as it runs, with the functions it calls
struct QubitCount
{
    std::optional<int64_t> most;        // the most it can allocate: none with a loop whose trip count is unknown, or
                                        // with recursion
    bool exact = true;                  // whether it allocates that many whichever way its ifs go
    std::optional<mlir::Location> over; // the op that first takes the count past limit, if one does
};
QubitCount countQubits(mlir::func::FuncOp f, int64_t limit = INT64_MAX);

// The bytes of the state of n qubits, 2^n amplitudes of 16 bytes (none without qubits), never past 64 bits
int64_t stateBytes(int64_t qubits);

// --qnova-qubit-limit: an error when the program can use more qubits than the simulator holds (limit)
std::unique_ptr<mlir::Pass> createQubitLimitPass(int64_t limit);

// The --qnova-to-native pipeline: decompose, canonicalize (cancel and merge gates), schedule
void buildToNativePipeline(mlir::OpPassManager& pm, llvm::StringRef machine = "");

// Registers the passes and the pipeline with nova-opt's command line
void registerPasses();
}  // namespace qnova

#endif  // QNOVA_QNOVAPASSES_H
