// --qnova-parameter-shift: qnova.gradient @f(%x, ...) written out by the parameter-shift rule (docs/QUANTUM_MACHINE.md,
// QM5).
//
// For a gate exp(-i theta G) whose generator G has two eigenvalues +-1/2 (rx, ry, rz; and cp, whose generator's
// eigenvalues 0 and 1 are 1/2 +- 1/2, a global phase apart), the derivative of any expectation E with respect to theta
// is exact from two runs: dE/dtheta = (E(theta + pi/2) - E(theta - pi/2)) / 2. Unlike a finite difference, nothing is
// small, so a machine's noise does not swamp it. A function f whose gates' angles depend on its first argument x has
// dE/dx = sum over those gates k of dtheta_k/dx (E with gate k shifted up - E with it shifted down) / 2: the chain rule
// through the angles, each shifted on its own.
//
// So f gets a copy, f.shift(x, ..., k, s), whose gate k's angle has s added, and which returns with its result
// dtheta_k/dx: the angles' derivatives in x written out forward (tangents through + - * / and negation), the way M2's
// autodiff writes derivatives out as ops rather than recording a tape. The gradient becomes 2K calls of the copy, K
// the gates whose angles depend on x. Each call is bracketed by nova_q_mark and nova_q_rewind: f is given numbers
// only, so the qubits it makes are a product with the rest and are traced out after it, and K runs use f's qubits
// once (the call is marked qnova.rewound for the qubit count).
//
// The runs share their prefixes: everything before gate k is the same in every run k' >= k. When nothing before the
// last shiftable gate measures, prints, calls or takes an expectation (which a skipped prefix would leave undone),
// each shiftable gate j gets a qnova.point j before it, every live qubit through it so no gate moves across, and the
// runs are bracketed by nova_q_cache_begin / _end and each by nova_q_run(k): the runtime keeps the state at points
// up to k and later runs resume from it (runtime/nova_quantum.c, the prefix cache).
//
// Errors rather than wrong numbers: f must return one double and take a double first; x may reach only gate angles,
// through arithmetic, and only gates in f's body (a gate in a loop or an if would be shifted in every run at once).
#include "QNova/QNovaPasses.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "QNova/QNovaOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;
using namespace qnova;

namespace
{
// The angle operand of a gate the rule applies to, or null
Value shiftableAngle(Operation* op)
{
    if (auto g = dyn_cast<RxOp>(op)) return g.getTheta();
    if (auto g = dyn_cast<RyOp>(op)) return g.getTheta();
    if (auto g = dyn_cast<RzOp>(op)) return g.getTheta();
    if (auto g = dyn_cast<CpOp>(op)) return g.getLambda();
    return nullptr;
}

bool arithmetic(Operation* op) { return isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp, arith::NegFOp>(op); }

struct ParameterShift : PassWrapper<ParameterShift, OperationPass<ModuleOp>>
{
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ParameterShift)

    StringRef getArgument() const override { return "qnova-parameter-shift"; }
    StringRef getDescription() const override
    {
        return "Write each qnova.gradient out as runs of its circuit with one angle shifted by +-pi/2";
    }
    void getDependentDialects(DialectRegistry& registry) const override
    {
        registry.insert<arith::ArithDialect, func::FuncDialect>();
    }

    // f's copy with a shift, made once per function, and whether its runs can share prefixes
    llvm::DenseMap<Operation*, std::pair<func::FuncOp, int64_t>> shifted;
    llvm::DenseSet<Operation*> cacheable;

    // qnova.point j before each gate, every qubit live there through it; false (and nothing changed) when an op
    // before the last gate does what a skipped prefix would not (measures, prints, calls, takes an expectation)
    bool addPoints(Block& body, ArrayRef<Operation*> gates)
    {
        if (gates.empty()) return false;
        bool unsafe = false;
        for (Operation& op : body)
        {
            if (op.isBeforeInBlock(gates.back()) || &op == gates.back())
                op.walk([&](Operation* o) { unsafe |= isa<MeasureOp, ProbsOp, ExpectOp, func::CallOp>(o); });
        }
        if (unsafe) return false;
        OpBuilder b(body.getParentOp()->getContext());
        for (auto [j, gate] : llvm::enumerate(gates))
        {
            SmallVector<Value> live;
            for (Operation& op : body)
            {
                if (!op.isBeforeInBlock(gate)) break;
                for (Value r : op.getResults())
                    if (isa<QubitType>(r.getType()) && llvm::any_of(r.getUsers(), [&](Operation* u) {
                            Operation* a = body.findAncestorOpInBlock(*u);
                            return a && !a->isBeforeInBlock(gate);
                        }))
                        live.push_back(r);
            }
            b.setInsertionPoint(gate);
            SmallVector<Type> types(live.size(), qubit(b));
            auto point = b.create<PointOp>(gate->getLoc(), types, b.getI64IntegerAttr(int64_t(j)), live);
            for (auto [v, out] : llvm::zip(live, point.getOut()))
                v.replaceUsesWithIf(out, [&](OpOperand& use) {
                    Operation* a = body.findAncestorOpInBlock(*use.getOwner());
                    return a && a != point && !a->isBeforeInBlock(point);
                });
        }
        return true;
    }

    // f.shift: the copy of f that shifts its gate 'index' by 'shift' and also returns that gate's dtheta/dx; and K
    FailureOr<std::pair<func::FuncOp, int64_t>> shiftedCopy(func::FuncOp f, Operation* at)
    {
        if (auto it = shifted.find(f); it != shifted.end()) return it->second;
        auto fail = [&](Operation* where, const Twine& why) -> FailureOr<std::pair<func::FuncOp, int64_t>> {
            InFlightDiagnostic error = at->emitError("qpu.gradient of '") << f.getSymName() << "': " << why;
            if (where) error.attachNote(where->getLoc()) << "here";
            return failure();
        };
        FunctionType type = f.getFunctionType();
        if (f.isExternal()) return fail(nullptr, "it has no body");
        if (type.getNumResults() != 1 || !type.getResult(0).isF64()) return fail(nullptr, "it must return one double");
        if (type.getNumInputs() == 0 || !type.getInput(0).isF64())
            return fail(nullptr, "its first argument, which the derivative is in, must be a double");
        if (!llvm::hasSingleElement(f.getBody()) || !isa<func::ReturnOp>(f.getBody().front().getTerminator()))
            return fail(nullptr, "it must have one block, ending in its return");

        ModuleOp module = getOperation();
        OpBuilder b(f);
        auto copy = cast<func::FuncOp>(b.clone(*f));
        SymbolTable symbols(module);
        copy.setSymName((f.getSymName() + ".shift").str());
        symbols.insert(copy);  // renames it if the name is taken
        copy.setPrivate();
        Block& body = copy.getBody().front();
        Value x = body.getArgument(0);
        Value index = body.addArgument(b.getI64Type(), copy.getLoc());
        Value shift = body.addArgument(b.getF64Type(), copy.getLoc());

        // What x reaches: arithmetic in the body, then gate angles; anything else is an error
        llvm::SetVector<Value> active;
        active.insert(x);
        SmallVector<Operation*> gates;
        for (size_t i = 0; i < active.size(); i++)
            for (Operation* user : active[i].getUsers())
            {
                if (user->getBlock() != &body)
                {
                    copy.erase();
                    return fail(user, "its first argument reaches a loop or an if, whose gates would all be shifted "
                                      "at once");
                }
                if (arithmetic(user)) active.insert(user->getResult(0));
                else if (shiftableAngle(user) == active[i]) gates.push_back(user);
                else
                {
                    copy.erase();
                    return fail(user, "its first argument may reach only gate angles (rx, ry, rz, cp), through + - * "
                                      "and /; here it reaches '" + user->getName().getStringRef() + "'");
                }
            }
        // In program order, each gate once
        llvm::sort(gates, [](Operation* a, Operation* c) { return a->isBeforeInBlock(c); });
        gates.erase(std::unique(gates.begin(), gates.end()), gates.end());

        // Tangents: d(value)/dx, written after each active op
        llvm::DenseMap<Value, Value> tangent;
        b.setInsertionPointToStart(&body);
        Value zero = b.create<arith::ConstantOp>(copy.getLoc(), b.getF64FloatAttr(0));
        tangent[x] = b.create<arith::ConstantOp>(copy.getLoc(), b.getF64FloatAttr(1));
        auto t = [&](Value v) { return tangent.count(v) ? tangent[v] : zero; };
        for (Operation& op : llvm::make_early_inc_range(body))
        {
            if (!arithmetic(&op) || !active.contains(op.getResult(0))) continue;
            b.setInsertionPointAfter(&op);
            Location loc = op.getLoc();
            Value r;
            if (auto o = dyn_cast<arith::AddFOp>(op)) r = b.create<arith::AddFOp>(loc, t(o.getLhs()), t(o.getRhs()));
            else if (auto o = dyn_cast<arith::SubFOp>(op)) r = b.create<arith::SubFOp>(loc, t(o.getLhs()), t(o.getRhs()));
            else if (auto o = dyn_cast<arith::NegFOp>(op)) r = b.create<arith::NegFOp>(loc, t(o.getOperand()));
            else if (auto o = dyn_cast<arith::MulFOp>(op))  // a'b + ab'
                r = b.create<arith::AddFOp>(loc, b.create<arith::MulFOp>(loc, t(o.getLhs()), o.getRhs()),
                                            b.create<arith::MulFOp>(loc, o.getLhs(), t(o.getRhs())));
            else if (auto o = dyn_cast<arith::DivFOp>(op))  // (a'b - ab') / b^2
            {
                Value num = b.create<arith::SubFOp>(loc, b.create<arith::MulFOp>(loc, t(o.getLhs()), o.getRhs()),
                                                    b.create<arith::MulFOp>(loc, o.getLhs(), t(o.getRhs())));
                r = b.create<arith::DivFOp>(loc, num, b.create<arith::MulFOp>(loc, o.getRhs(), o.getRhs()));
            }
            tangent[op.getResult(0)] = r;
        }

        // Gate k's angle plus (index == k ? shift : 0); the weight returned, gate index's tangent
        Value weight = zero;
        for (auto [k, gate] : llvm::enumerate(gates))
        {
            b.setInsertionPoint(gate);
            Location loc = gate->getLoc();
            Value angle = shiftableAngle(gate);
            Value k64 = b.create<arith::ConstantOp>(loc, b.getI64IntegerAttr(int64_t(k)));
            Value chosen = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, index, k64);
            Value by = b.create<arith::SelectOp>(loc, chosen, shift, zero);
            Value moved = b.create<arith::AddFOp>(loc, angle, by);
            for (OpOperand& operand : gate->getOpOperands())
                if (operand.get() == angle) operand.set(moved);
            weight = b.create<arith::SelectOp>(loc, chosen, t(angle), weight);
        }
        auto ret = cast<func::ReturnOp>(body.getTerminator());
        b.setInsertionPoint(ret);
        b.create<func::ReturnOp>(ret.getLoc(), ValueRange{ret.getOperand(0), weight});
        ret.erase();
        SmallVector<Type> inputs(type.getInputs());
        inputs.append({b.getI64Type(), b.getF64Type()});
        copy.setFunctionType(b.getFunctionType(inputs, {b.getF64Type(), b.getF64Type()}));
        copy->setAttr("qnova.shift_gates", b.getI64IntegerAttr(int64_t(gates.size())));
        if (addPoints(body, gates)) cacheable.insert(copy);
        return shifted[f] = {copy, int64_t(gates.size())};
    }

    func::FuncOp runtime(StringRef name, FunctionType type)
    {
        ModuleOp module = getOperation();
        if (auto f = module.lookupSymbol<func::FuncOp>(name)) return f;
        OpBuilder b = OpBuilder::atBlockEnd(module.getBody());
        auto f = b.create<func::FuncOp>(module.getLoc(), name, type);
        f.setPrivate();
        return f;
    }

    void runOnOperation() override
    {
        SmallVector<GradientOp> gradients;
        getOperation().walk([&](GradientOp g) { gradients.push_back(g); });
        if (gradients.empty()) return;
        OpBuilder b(&getContext());
        func::FuncOp mark = runtime("nova_q_mark", b.getFunctionType({}, {b.getI32Type()}));
        func::FuncOp rewind = runtime("nova_q_rewind", b.getFunctionType({b.getI32Type()}, {}));
        auto none = b.getFunctionType({}, {});
        for (GradientOp g : gradients)
        {
            auto f = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(g, g.getCalleeAttr());
            if (!f)
            {
                g.emitError("qpu.gradient of '") << g.getCallee() << "', which is not a function of the program";
                return signalPassFailure();
            }
            FailureOr<std::pair<func::FuncOp, int64_t>> copy = shiftedCopy(f, g);
            if (failed(copy)) return signalPassFailure();
            auto [shiftFn, gates] = *copy;
            b.setInsertionPoint(g);
            Location loc = g.getLoc();
            Value sum = b.create<arith::ConstantOp>(loc, b.getF64FloatAttr(0));
            Value half = b.create<arith::ConstantOp>(loc, b.getF64FloatAttr(0.5));
            bool cache = cacheable.contains(shiftFn);
            if (cache) b.create<func::CallOp>(loc, runtime("nova_q_cache_begin", none), ValueRange{});
            for (int64_t k = 0; k < gates; k++)
            {
                Value runs[2], weight;
                for (int side = 0; side < 2; side++)
                {
                    SmallVector<Value> args(g.getArgs());
                    args.push_back(b.create<arith::ConstantOp>(loc, b.getI64IntegerAttr(k)));
                    args.push_back(b.create<arith::ConstantOp>(loc, b.getF64FloatAttr(side ? -M_PI / 2 : M_PI / 2)));
                    Value at = b.create<func::CallOp>(loc, mark, ValueRange{}).getResult(0);
                    if (cache)
                    {
                        Value k32 = b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(int32_t(k)));
                        b.create<func::CallOp>(loc, runtime("nova_q_run", b.getFunctionType({b.getI32Type()}, {})),
                                               ValueRange{k32});
                    }
                    auto run = b.create<func::CallOp>(loc, shiftFn, args);
                    run->setAttr("qnova.rewound", b.getUnitAttr());
                    b.create<func::CallOp>(loc, rewind, ValueRange{at});
                    runs[side] = run.getResult(0);
                    weight = run.getResult(1);
                }
                Value diff = b.create<arith::SubFOp>(loc, runs[0], runs[1]);
                Value term = b.create<arith::MulFOp>(loc, weight, b.create<arith::MulFOp>(loc, diff, half));
                sum = b.create<arith::AddFOp>(loc, sum, term);
            }
            if (cache) b.create<func::CallOp>(loc, runtime("nova_q_cache_end", none), ValueRange{});
            g.replaceAllUsesWith(sum);
            g.erase();
        }
    }
};
}  // namespace

std::unique_ptr<Pass> qnova::createParameterShiftPass() { return std::make_unique<ParameterShift>(); }
