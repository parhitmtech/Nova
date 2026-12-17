// --nova-autodiff: the backward pass as nova ops (docs/MEMORY_BUDGETS.md, M2; docs/ROADMAP.md, step C). Each
// nova.backward %loss becomes the ops that compute, for each tensor marked with nova.requires_grad, the derivative of the
// sum of loss's elements, added to the tensor's gradient (nova.accumulate_grad). That is reverse-mode differentiation
// written out at compile time, where the interpreter records a tape as the program runs (autograd.cc). The backward
// pass is then IR like the forward one: the memory analyses see its tensors, and later passes can recompute or split
// them.
//
// What is differentiated. The interpreter's tape holds the ops that ran since the last backward with an operand that
// requires a gradient. Here those are the ops of backward's own block, after the block's previous backward, that are
// active: an operand is a marked tensor (its requires_grad comes before the op) or an active op's result. Their
// derivatives are written in reverse order, each as the interpreter computes it, so the numbers are the same, rounding
// and all (g is the gradient of the op's result):
//   add a, b         a: g, b: g, each summed to its operand's shape (nova.sum_to: a 1xN row was broadcast)
//   sub a, b         a: g; b: -g, summed likewise
//   mul a, b         a: g * b; b: g * a
//   div a, b         a: g / b; b: (-g * a) / (b * b)
//   scale t, k       t: g * k
//   add_scalar t, k  t: g
//   matmul a , b     a: g @ b^T; b : a^T @ g, each summed over the batch into the matrix a broadcast operand gave
//                    (nova.matmul_grad_lhs and _rhs: the interpreter's loops, so no batch-sized temporary)
//   transpose t      t: g^T
//   relu x           x: g where x > 0, else 0 (nova.relu_grad)
//   sigmoid x        x: g * y * (1 - y), y the sigmoid's own result (nova.sigmoid_grad)
//   tanh x           x: g * (1 - y * y), likewise (nova.tanh_grad)
//   sum_rows a       a: g, the 1 x cols row, in each of a's rows (nova.broadcast_rows)
//   mse_loss p, t    p: 2 / size * g * (p - t) (nova.mse_loss_grad); t: none, as in the interpreter, which treats the
//                    target as data even when it has a gradient
//   tensor parallelism's collectives (docs/DISTRIBUTED.md, P4), each the other's adjoint:
//   tp_all_reduce p  p: g (the sum is whole on every rank; each rank's part counts once)
//   tp_all_gather s  s: this rank's block of g (nova.tp_slice)
//   tp_slice t       t: every rank's block of g, joined (nova.tp_all_gather): t is whole on every rank
// The loss's own gradient is ones (nova.ones_like). An intermediate used twice gets the sum of its gradients; a marked
// tensor gets each one added as it comes, in the interpreter's order.
//
// What is not differentiated yet: a gradient that would pass through anything else (an if, a loop, a call, a
// tensor from another block or from before the previous backward) is an error, never a wrong number. To tell, the
// module's tensors that a marked tensor may have influenced are found first, through calls too (an activity analysis,
// as Enzyme's): a value backward reaches that is influenced but not differentiable here stops the pass. The rest are constants, as
// they are to the interpreter: no gradient flows through a number, nor through a tensor_grad.
#include "Nova/NovaOps.h"
#include "Nova/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

#include <functional>

using namespace mlir;

namespace
{
    bool isTensor(Value v) { return isa<nova::TensorType>(v.getType()); }

    bool differentiable(Operation* op)
    {
        return isa<nova::AddOp, nova::SubOp, nova::MulOp, nova::DivOp, nova::ScaleOp, nova::AddScalarOp, nova::MatmulOp,
                   nova::TransposeOp, nova::ReluOp, nova::SigmoidOp, nova::TanhOp, nova::SumRowsOp, nova::MseLossOp,
                   nova::TpAllReduceOp, nova::TpAllGatherOp, nova::TpSliceOp>(op);
    }

    bool marks(func::FuncOp f)
    {
        return f.walk([](nova::RequiresGradOp) { return WalkResult::interrupt(); }).wasInterrupted();
    }

    // The tensors a marked tensor may have influenced, in every function of the module: the marked ones; the tensors an
    // op makes from one; through an if, a loop or a select, the tensors they pass on; a function's arguments that a call
    // gives one; and what a call gives back when it is given one, or when the function called marks a tensor of its own
    class Influence
    {
        public:
            explicit Influence(ModuleOp m)
            {
                bool changed;
                do
                {
                    changed = false;
                    for (auto f : m.getOps<func::FuncOp>())
                    {
                        if (!f.isExternal()) changed |= spread(f);
                    }
                } while (changed);
            }

            bool contains(Value v) const { return set.contains(v); }

        private:
            // f's influenced tensors, as far as they go; whether any were new
            bool spread(func::FuncOp f)
            {
                bool any = false, changed;
                auto add = [&](Value v) {
                    if (isTensor(v) && set.insert(v).second) changed = any = true;
                };
                auto flow = [&](ValueRange from, ValueRange to) {
                    for (auto [a, b] : llvm::zip_equal(from, to))
                    {
                        if (set.contains(a)) add(b);
                    }
                };
                do
                {
                    changed = false;
                    f.walk([&](Operation* op) {
                        if (auto r = dyn_cast<nova::RequiresGradOp>(op)) return add(r.getTensor());
                        if (auto loop = dyn_cast<scf::WhileOp>(op)) return flow(loop.getInits(), loop.getBeforeArguments());
                        if (auto loop = dyn_cast<scf::ForOp>(op))
                        {
                            flow(loop.getInitArgs(), loop.getRegionIterArgs());
                            return flow(loop.getInitArgs(), loop.getResults());
                        }
                        if (auto condition = dyn_cast<scf::ConditionOp>(op))
                        {
                            auto loop = cast<scf::WhileOp>(op->getParentOp());
                            flow(condition.getArgs(), loop.getAfterArguments());
                            return flow(condition.getArgs(), loop.getResults());
                        }
                        if (isa<scf::YieldOp>(op))
                        {
                            Operation* parent = op->getParentOp();
                            if (auto loop = dyn_cast<scf::WhileOp>(parent))
                                return flow(op->getOperands(), loop.getBeforeArguments());
                            if (auto loop = dyn_cast<scf::ForOp>(parent)) flow(op->getOperands(), loop.getRegionIterArgs());
                            return flow(op->getOperands(), parent->getResults());
                        }
                        if (isa<nova::GradOp>(op)) return;  // a copy of a gradient, which the interpreter does not follow
                        bool in = llvm::any_of(op->getOperands(), [&](Value v) { return set.contains(v); });
                        if (auto call = dyn_cast<func::CallOp>(op))
                        {
                            auto to = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr());
                            if (to && !to.isExternal())
                            {
                                flow(call.getOperands(), to.getArguments());
                                in |= marks(to);
                            }
                        }
                        if (in && op->getNumRegions() == 0)
                        {
                            for (Value v : op->getResults()) add(v);
                        }
                    });
                } while (changed);
                return any;
            }

            llvm::DenseSet<Value> set;
    };

    struct Autodiff : PassWrapper<Autodiff, OperationPass<ModuleOp>>
    {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Autodiff)

        StringRef getArgument() const override { return "nova-autodiff"; }
        StringRef getDescription() const override { return "Write each nova.backward out as the backward pass, in nova ops"; }
        void getDependentDialects(DialectRegistry& registry) const override { registry.insert<arith::ArithDialect>(); }

        void runOnOperation() override
        {
            Influence reached(getOperation());
            for (auto f : getOperation().getOps<func::FuncOp>())
            {
                SmallVector<nova::BackwardOp> backwards;
                f.walk([&](nova::BackwardOp b) { backwards.push_back(b); });
                if (backwards.empty()) continue;
                DominanceInfo dominance(f);
                // The last first: each one's window ends at the backward before it, which must still be there
                for (nova::BackwardOp b : llvm::reverse(backwards))
                {
                    if (failed(differentiate(b, dominance, reached))) return signalPassFailure();
                }
            }
        }

        LogicalResult differentiate(nova::BackwardOp backward, DominanceInfo& dominance, const Influence& reached)
        {
            // Whether v is marked before user, so user's use of it is on the tape
            auto marked = [&](Value v, Operation* user) {
                return llvm::any_of(v.getUsers(), [&](Operation* u) {
                    return isa<nova::RequiresGradOp>(u) && dominance.properlyDominates(u, user);
                });
            };

            // Whether v may carry a gradient where at uses it: it is marked before at, or made from a value that may
            // carry one where its op uses it. The module-wide influence is not ordered (a tensor marked further on is
            // in it here too, where it is still a constant), so it is narrowed here, op by op; through a block's
            // argument, a call or an op with regions it is taken as it is.
            llvm::DenseMap<std::pair<Value, Operation*>, bool> carried;
            std::function<bool(Value, Operation*)> carries = [&](Value v, Operation* at) -> bool {
                if (marked(v, at)) return true;
                if (!reached.contains(v)) return false;
                Operation* def = v.getDefiningOp();
                if (!def || def->getNumRegions() > 0 || isa<func::CallOp>(def)) return true;
                auto [it, fresh] = carried.try_emplace({v, at}, false);
                if (!fresh) return it->second;
                bool any = llvm::any_of(def->getOperands(), [&](Value o) { return isTensor(o) && carries(o, def); });
                carried[{v, at}] = any;
                return any;
            };

            // The window, last op first, and the values active in it
            SmallVector<Operation*> window;
            for (Operation* op = backward->getPrevNode(); op && !isa<nova::BackwardOp>(op); op = op->getPrevNode())
            {
                window.push_back(op);
            }
            llvm::SmallPtrSet<Operation*, 16> inWindow(window.begin(), window.end());
            llvm::DenseSet<Value> active;
            for (Operation* op : llvm::reverse(window))
            {
                if (!differentiable(op)) continue;
                if (llvm::any_of(op->getOperands(), [&](Value v) {
                        return isTensor(v) && (active.contains(v) || marked(v, op));
                    }))
                {
                    active.insert(op->getResult(0));
                }
            }

            OpBuilder b(backward);
            Location loc = backward.getLoc();
            llvm::DenseMap<Value, Value> grads;  // the gradient of each active value, as far as it has been summed
            bool stopped = false;

            // g, the gradient of v that its use in at gives
            auto give = [&](Value v, Value g, Operation* at) {
                if (marked(v, at)) b.create<nova::AccumulateGradOp>(loc, v, g);
                if (active.contains(v))
                {
                    auto [it, first] = grads.try_emplace(v, g);
                    if (!first) it->second = b.create<nova::AddOp>(loc, g.getType(), it->second, g);
                }
                else if (!marked(v, at) && carries(v, at) && !stopped)
                {
                    // Where the gradient stops: up the chain of ops in the window that are not active, to the first
                    // value that is not one of theirs
                    while (Operation* def = v.getDefiningOp())
                    {
                        if (!differentiable(def) || !inWindow.contains(def)) break;
                        auto next = llvm::find_if(def->getOperands(), [&](Value o) {
                            return carries(o, def) && !marked(o, def);
                        });
                        if (next == def->operand_end()) break;
                        v = *next;
                    }
                    InFlightDiagnostic error = backward.emitError("backward cannot reach the tensors marked by "
                                                                  "requires_grad through ");
                    if (Operation* def = v.getDefiningOp())
                    {
                        if (differentiable(def)) error << "a tensor computed in another block, or before an earlier "
                                                          "backward";
                        else error << "'" << def->getName() << "'";
                    }
                    else error << "a loop's or a function's argument";
                    error << " in compiled code yet: the compiler differentiates +, -, *, /, their tensor-and-number "
                             "forms, @, .T, relu, sigmoid, tanh_t, tensor_sum_rows and mse_loss within one block";
                    error.attachNote(v.getLoc()) << "the gradient would pass through this value";
                    stopped = true;
                }
            };
            // Whether v needs its gradient from its use in at
            auto wants = [&](Value v, Operation* at) { return marked(v, at) || active.contains(v) || carries(v, at); };

            Value loss = backward.getLoss();
            if (wants(loss, backward)) give(loss, b.create<nova::OnesLikeOp>(loc, loss.getType(), loss), backward);
            for (Operation* op : window)
            {
                if (stopped) break;
                if (!differentiable(op)) continue;
                auto it = grads.find(op->getResult(0));
                if (it == grads.end()) continue;
                Value g = it->second;
                Type t = g.getType();
                auto number = [&](double x) {
                    Type element = cast<nova::TensorType>(t).getElementType();
                    return b.create<arith::ConstantOp>(loc, b.getFloatAttr(element, x)).getResult();
                };
                auto negate = [&](Value v) { return b.create<nova::ScaleOp>(loc, t, v, number(-1.0)).getResult(); };
                if (auto add = dyn_cast<nova::AddOp>(op))
                {
                    Value l = add.getLhs(), r = add.getRhs();
                    if (wants(l, op)) give(l, b.create<nova::SumToOp>(loc, t, g, l), op);
                    if (wants(r, op)) give(r, b.create<nova::SumToOp>(loc, t, g, r), op);
                }
                else if (auto sub = dyn_cast<nova::SubOp>(op))
                {
                    Value l = sub.getLhs(), r = sub.getRhs();
                    if (wants(l, op)) give(l, b.create<nova::SumToOp>(loc, t, g, l), op);
                    if (wants(r, op)) give(r, negate(b.create<nova::SumToOp>(loc, t, g, r)), op);
                }
                else if (auto mul = dyn_cast<nova::MulOp>(op))
                {
                    Value l = mul.getLhs(), r = mul.getRhs();
                    if (wants(l, op)) give(l, b.create<nova::MulOp>(loc, t, g, r), op);
                    if (wants(r, op)) give(r, b.create<nova::MulOp>(loc, t, g, l), op);
                }
                else if (auto div = dyn_cast<nova::DivOp>(op))
                {
                    Value l = div.getLhs(), r = div.getRhs();
                    if (wants(l, op)) give(l, b.create<nova::DivOp>(loc, t, g, r), op);
                    if (wants(r, op))
                    {
                        Value top = b.create<nova::MulOp>(loc, t, negate(g), l);
                        give(r, b.create<nova::DivOp>(loc, t, top, b.create<nova::MulOp>(loc, t, r, r)), op);
                    }
                }
                else if (auto scale = dyn_cast<nova::ScaleOp>(op))
                {
                    give(scale.getTensor(), b.create<nova::ScaleOp>(loc, t, g, scale.getScalar()), op);
                }
                else if (auto shift = dyn_cast<nova::AddScalarOp>(op))
                {
                    give(shift.getTensor(), g, op);
                }
                else if (auto matmul = dyn_cast<nova::MatmulOp>(op))
                {
                    Value l = matmul.getLhs(), r = matmul.getRhs();
                    if (wants(l, op)) give(l, b.create<nova::MatmulGradLhsOp>(loc, t, g, l, r), op);
                    if (wants(r, op)) give(r, b.create<nova::MatmulGradRhsOp>(loc, t, g, l, r), op);
                }
                else if (auto transpose = dyn_cast<nova::TransposeOp>(op))
                {
                    give(transpose.getTensor(), b.create<nova::TransposeOp>(loc, t, g), op);
                }
                else if (auto relu = dyn_cast<nova::ReluOp>(op))
                {
                    give(relu.getTensor(), b.create<nova::ReluGradOp>(loc, t, g, relu.getTensor()), op);
                }
                else if (auto sigmoid = dyn_cast<nova::SigmoidOp>(op))
                {
                    give(sigmoid.getTensor(), b.create<nova::SigmoidGradOp>(loc, t, g, sigmoid.getResult()), op);
                }
                else if (auto tanh = dyn_cast<nova::TanhOp>(op))
                {
                    give(tanh.getTensor(), b.create<nova::TanhGradOp>(loc, t, g, tanh.getResult()), op);
                }
                else if (auto sum = dyn_cast<nova::SumRowsOp>(op))
                {
                    give(sum.getTensor(), b.create<nova::BroadcastRowsOp>(loc, t, g, sum.getTensor()), op);
                }
                else if (auto mse = dyn_cast<nova::MseLossOp>(op))
                {
                    Value p = mse.getPred();
                    if (wants(p, op)) give(p, b.create<nova::MseLossGradOp>(loc, t, g, p, mse.getTarget()), op);
                }
                else if (auto reduce = dyn_cast<nova::TpAllReduceOp>(op))
                {
                    give(reduce.getTensor(), g, op);
                }
                else if (auto gather = dyn_cast<nova::TpAllGatherOp>(op))
                {
                    give(gather.getTensor(), b.create<nova::TpSliceOp>(loc, t, g, gather.getDimAttr()), op);
                }
                else if (auto slice = dyn_cast<nova::TpSliceOp>(op))
                {
                    give(slice.getTensor(), b.create<nova::TpAllGatherOp>(loc, t, g, slice.getDimAttr()), op);
                }
            }
            if (stopped) return failure();
            backward.erase();
            return success();
        }
    };
}

std::unique_ptr<Pass> nova::createAutodiffPass() { return std::make_unique<Autodiff>(); }
