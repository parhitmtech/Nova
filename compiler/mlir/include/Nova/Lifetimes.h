// Tensor lifetimes: which values an op allocates, and where each one's last use is. --nova-memory-report
// predicts the peak from them; --nova-free-tensors releases a tensor at the same last use.
#ifndef NOVA_LIFETIMES_H
#define NOVA_LIFETIMES_H

#include "Nova/NovaOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace nova 
{
    // The values op allocates: its own results that it declares a MemAlloc effect on
    inline llvm::SmallVector<mlir::Value> allocated(mlir::Operation* op)
    {
        llvm::SmallVector<mlir::Value> out;
        auto effects = llvm::dyn_cast<mlir::MemoryEffectOpInterface>(op);
        if (!effects) return out;
        llvm::SmallVector<mlir::MemoryEffects::EffectInstance> list;
        effects.getEffects(list);
        for (mlir::MemoryEffects::EffectInstance& e : list)
        {
            if (!llvm::isa<mlir::MemoryEffects::Allocate>(e.getEffect())) continue;
            if (mlir::Value v = e.getValue(); v && v.getDefiningOp() == op) out.push_back(v);
        }
        return out;
    }
}

#endif  // NOVA_LIFETIMES_H