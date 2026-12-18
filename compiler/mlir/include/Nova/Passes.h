// Nova's passes: lowering the nova dialect toward LLVM (lib/Conversion)
#ifndef NOVA_PASSES_H
#define NOVA_PASSES_H

#include <memory>

#include "mlir/Pass/Pass.h"

namespace nova
{
// --convert-nova-to-runtime: nova ops become calls to Nova's C runtime (runtime/nova_runtime.c), and @main returns
// an i32, as C's main does
std::unique_ptr<mlir::Pass> createConvertNovaToRuntimePass();

// --nova-autodiff: each nova.backward written out as the backward pass, in nova ops (Autodiff.cpp). It runs first in
// both pipelines below, since everything after it must see the backward pass.
std::unique_ptr<mlir::Pass> createAutodiffPass();

// --nova-free-tensors: reference counting (nova.retain, nova.release), so each tensor is freed after its last use
std::unique_ptr<mlir::Pass> createFreeTensorsPass();

// The --nova-to-llvm pipeline: --nova-autodiff, canonicalize and CSE, --nova-free-tensors, --convert-nova-to-runtime, then MLIR's
// conversions of scf, arith, cf, func and ub to the llvm dialect. pm runs on the module.
void buildNovaToLLVMPipeline(mlir::OpPassManager& pm);

// Registers the passes above and the --nova-to-llvm pipeline with nova-opt's command line
void registerPasses();

// Prints, for each function, the tensors it allocates, their sizes and its peak memory, to stderr (docs/MEMORY_BUDGETS.md,
// M1). It reads the reference counting, so it runs after --nova-free-tensors.
std::unique_ptr<mlir::Pass> createMemoryReportPass();

// An error if the program can need more than budget bytes of tensors, and a warning if that cannot be told. It also runs
// after --nova-free-tensors.
std::unique_ptr<mlir::Pass> createMemoryBudgetPass(int64_t budget);

// The same for each function with a budget of its own (@memory(80 GiB) in Nova, the nova.memory attribute here), at each
// call of it from main with that call's sizes, or on its own if main never calls it
std::unique_ptr<mlir::Pass> createFunctionBudgetsPass();

// Makes the program fit budget bytes of tensors where it can, by making tensors again instead of holding them (M2 part
// 8), with a remark at each. It runs after --nova-free-tensors too, and unlike the three above it changes the program.
std::unique_ptr<mlir::Pass> createRecomputePass(int64_t budget);

// Makes the program fit budget bytes of tensors where it can, by running training steps on a few of their rows at a
// time (M2 part 9), with a remark at each. Unlike the four above, it runs before --nova-autodiff: it splits each
// nova.backward, and the passes the others need run on copies of its own.
std::unique_ptr<mlir::Pass> createMicroBatchPass(int64_t budget);

// Data parallelism (docs/DISTRIBUTED.md, P2): each training step's rows split across ranks, before --nova-autodiff,
// with a nova.sync_grads after each backward and only rank 0 printing; main gets nova.ranks, which nova-compile reads
std::unique_ptr<mlir::Pass> createDataParallelPass(int64_t ranks);

// After --nova-autodiff: each nova.sync_grads as buckets of about bytes, each started where its gradients are final
std::unique_ptr<mlir::Pass> createGradBucketsPass(int64_t bytes);

// ZeRO (docs/DISTRIBUTED.md, P3), after --nova-data-parallel: the stage (0 to 2) at which each rank's tensors fit
// budget bytes, or the stage given (stage >= 0), as main's nova.zero
std::unique_ptr<mlir::Pass> createZeroPass(int64_t budget, int64_t stage);

// Tensor parallelism (docs/DISTRIBUTED.md, P4), before --nova-autodiff: the tensors shard() names split over the 
// ranks, every value's layout worked out, and the collectives its uses need put in; main gets nova.ranks
std::unique_ptr<mlir::Pass> createTensorParallelPass(int64_t ranks); 

// ZeRO's stage 3, after --nova-autodiff: each weight sharded after its mark, and gathered whole before each use
std::unique_ptr<mlir::Pass> createShardWeightsPass();

// Adds the passes the first four above need before them
void prepareForMemoryPasses(mlir::OpPassManager& pm);

// Registers Nova's analyses (lib/Analysis) with nova-opt's command line
void registerAnalysisPasses();
}  // namespace nova

#endif  // NOVA_PASSES_H
