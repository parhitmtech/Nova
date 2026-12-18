// --nova-free-tensors: reference counting, so each tensor is freed after its last use, as the interpreter frees them.
//
// Which tensor a variable holds can depend on what ran, so a tensor counts its references, and the last nova.release
// frees it. Two rules say who holds a reference:
//
//  - Every tensor value owns one: an op's result, a value a loop carries. A function's arguments do not: the caller
//    holds them for the whole call.
//  - A return, a yield and a loop's starting values hand a reference over. Every other use only borrows the tensor.
//
// So a value is retained before it is handed over, and released after its last use. When its last use is the handing over,
// the two cancel: the value's own reference goes.
#include "Nova/NovaOps.h"
#include "Nova/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace
{
    bool isTensor(Value v) { return isa<nova::TensorType>(v.getType()); }

    // Whether op takes over a reference to each tensor it is given
    bool takes(Operation* op)
    {
        return isa<func::ReturnOp, scf::YieldOp, scf::ConditionOp, scf::WhileOp, scf::ForOp>(op);
    }

    // Whether the rules above cover every op of f that has to do with tensors
    bool understood(func::FuncOp f)
    {
        WalkResult result = f.walk([](Operation* op) {
            for (Region& region : op->getRegions())
            {
                if (!region.empty() && !region.hasOneBlock()) return WalkResult::interrupt();
            }
            bool tensors = llvm::any_of(op->getOperands(), isTensor) || llvm::any_of(op->getResults(), isTensor);
            bool known = takes(op) || isa<func::CallOp, scf::IfOp, arith::SelectOp, ub::PoisonOp>(op) || 
                         isa_and_nonnull<nova::NovaDialect>(op->getDialect());
            return tensors && !known ? WalkResult::interrupt() : WalkResult::advance();
        });
        return !result.wasInterrupted();
    }

    struct FreeTensors : PassWrapper<FreeTensors, OperationPass<func::FuncOp>>
    {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FreeTensors)

        StringRef getArgument() const override { return "nova-free-tensors"; }
        StringRef getDescription() const override { return "Free each tensor after its last use, by reference counting"; }

        void runOnOperation() override 
        {
            func::FuncOp f = getOperation();
            if (f.isExternal()) return;

            // Collected first: inserting ops while walking would visit them too
            SmallVector<Value> tensors;
            SmallVector<arith::SelectOp> selects;
            bool done = false;  // the pass has run on f before
            f.walk([&](Block* block) {
                for (Value v : block->getArguments())
                {
                    if (isTensor(v)) tensors.push_back(v);
                }
                for (Operation& op : *block)
                {
                    if (isa<nova::RetainOp, nova::ReleaseOp>(op)) done = true;
                    for (Value v : op.getResults())
                    {
                        if (isTensor(v)) tensors.push_back(v);
                    }
                    if (auto s = dyn_cast<arith::SelectOp>(op); s && isTensor(s.getResult())) selects.push_back(s);
                }
            });
            if (done) return;

            // In a function with anything the rules do not cover, only retain: its tensors leak, but none is freed early
            bool release = understood(f);
            OpBuilder builder(&getContext());
            for (Value v : tensors)
            {
                bool argument = isa<BlockArgument>(v) && v.getParentBlock() == &f.getBody().front();
                count(builder, v, release && !argument);
            }
            // A select's result is one of its operands again: one more reference, before either operand is released
            for (arith::SelectOp s : selects)
            {
                builder.setInsertionPointAfter(s);
                builder.create<nova::RetainOp>(s.getLoc(), s.getResult());
            }
        }

        // Retains v where it is handed over and, if v has a reference of its own to give up, releases it after its last use
        void count(OpBuilder& builder, Value v, bool release)
        {
            Block* block = v.getParentBlock();
            Operation* last = nullptr;       // the last op of v's block that uses v, or holds a use inside it
            bool inside = false;             // whether last holds a use inside it
            SmallVector<Operation*> takers;  // each op v is handed to, once for each time
            for (OpOperand& use : v.getUses())
            {
                Operation* user = use.getOwner();
                if (takes(user)) takers.push_back(user);
                Operation* in = block->findAncestorOpInBlock(*user);
                if (!in) continue;  // in another block, which happens only when release is false
                if (!last || last->isBeforeInBlock(in))
                {
                    last = in;
                    inside = false;
                }
                if (in == last && in != user) inside = true;
            }        

            // A loop that is given v and also uses it inside needs it for every iteration, so it cannot have v's own reference
            auto taker = llvm::find(takers, last);
            bool handedOver = release && !inside && taker != takers.end();
            if (handedOver) takers.erase(taker);
            for (Operation* op : takers)
            {
                builder.setInsertionPoint(op);
                builder.create<nova::RetainOp>(op->getLoc(), v);
            }
            if (!release || handedOver) return;
            if (!last) last = v.getDefiningOp();
            if (last) builder.setInsertionPointAfter(last);
            else builder.setInsertionPointToStart(block);
            builder.create<nova::ReleaseOp>(v.getLoc(), v);
        }
    };
}

std::unique_ptr<Pass> nova::createFreeTensorsPass() { return std::make_unique<FreeTensors>(); }