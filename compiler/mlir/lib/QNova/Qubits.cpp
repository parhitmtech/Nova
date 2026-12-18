// --qnova-qubit-limit: an error when a program can use more qubits than the simulator holds, before it runs
// (docs/MEMORY_BUDGETS.md, Q1). The statevector of n qubits is 2^n amplitudes of 16 bytes, so the limit is a memory
// limit: 30 qubits are 16 GiB on the CPU, 32 are 64 GiB on the GPU.
//
// The runtime never frees a qubit, so the qubits a program uses are the qubits it allocates as it runs: each
// qnova.alloc, in each iteration of a loop and each call of a function. An if uses the most either branch does. A loop
// that allocates is counted when its trip count is known (scf.for with constant bounds, or the scf.while a Nova for
// loop becomes); otherwise, or with recursion, the count is unknown, and the runtime's own check is left to stop it.
// A call marked qnova.rewound (a run of qpu.gradient's, QUANTUM_MACHINE.md QM5) gives its qubits back as it returns:
// it counts toward the most at once, not toward the count after it.
#include "QNova/QNovaPasses.h"

#include <algorithm>
#include <string>

#include "QNova/QNovaOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace qnova;

namespace 
{
    // The constant an integer or index value is, if it is one
    std::optional<int64_t> constant(Value v)
    {
        APInt c;
        if (v && matchPattern(v, m_ConstantInt(&c))) return c.getSExtValue();
        return std::nullopt;
    }

    // How many times loop runs its body, when its shape shows it: Nova's for (int i = a; i < b; i += s) is a while whose
    // before block compares an argument with a constant, and whose body yields that argument plus a positive constant
    std::optional<int64_t> tripCount(scf::WhileOp loop)
    {
        auto condition = cast<scf::ConditionOp>(loop.getBefore().front().getTerminator());
        auto compare = condition.getCondition().getDefiningOp<arith::CmpIOp>();
        if (!compare) return std::nullopt;
        auto i = dyn_cast<BlockArgument>(compare.getLhs());
        std::optional<int64_t> end = constant(compare.getRhs());
        if (!i || i.getOwner() != &loop.getBefore().front() || !end) return std::nullopt;
        std::optional<int64_t> start = constant(loop.getInits()[i.getArgNumber()]);
        // The value the body sees is the one the condition passes on
        auto passed = llvm::find(condition.getArgs(), i);
        if (!start || passed == condition.getArgs().end()) return std::nullopt;
        Value inBody = loop.getAfterArguments()[passed - condition.getArgs().begin()];
        auto next = loop.getYieldOp().getOperand(i.getArgNumber()).getDefiningOp<arith::AddIOp>();
        if (!next || next.getLhs() != inBody) return std::nullopt;
        std::optional<int64_t> step = constant(next.getRhs());
        if (!step || *step <= 0) return std::nullopt;
        int64_t last;  // the last value the body runs with is below this
        if (compare.getPredicate() == arith::CmpIPredicate::slt) last = *end;
        else if (compare.getPredicate() == arith::CmpIPredicate::sle) last = *end + 1;
        else return std::nullopt;
        return last <= *start ? 0 : (last - *start + *step - 1) / *step;
    }

    std::optional<int64_t> tripCount(scf::ForOp loop)
    {
        std::optional<int64_t> start = constant(loop.getLowerBound()), end = constant(loop.getUpperBound());
        std::optional<int64_t> step = constant(loop.getStep());
        if (!start || !end || !step || *step <= 0) return std::nullopt;
        return *end <= *start ? 0 : (*end - *start + *step - 1) / *step;
    }

    // a + b * c, but never past what 62 bits hold, so a huge count stays huge
    int64_t addTimes(int64_t a, int64_t b, int64_t c)
    {
        const int64_t most = int64_t(1) << 62;
        if (c != 0 && b > (most - a) / c) return most;
        return a + b * c;
    }

    // The qubits allocated by the time a function, a block or an op has run, from the count before it. It also notes the 
    // first op that takes the count past a limit, for the error to point at: an alloc, or a loop or call whose qubits all
    // together do.
    class QubitCounter
    {
        public:
            explicit QubitCounter(int64_t limit) : limit(limit) {}

            std::optional<int64_t> function(func::FuncOp f, int64_t before)
            {
                if (f.isExternal() || llvm::is_contained(calling, f)) return std::nullopt;  // not here, or recursive
                calling.push_back(f);
                std::optional<int64_t> after = block(f.getBody().front(), before);
                calling.pop_back();
                return after;
            }

            std::optional<Location> over;  // the op that takes the count past the limit, the first time
            int64_t peak = 0;              // the most at once
            bool exact = true;             // false once an if's branches allocate different numbers

        private:
            std::optional<int64_t> block(Block& b, int64_t before)
            {
                int64_t count = before;
                for (Operation& o : b)
                {
                    std::optional<int64_t> after = op(o, count);
                    if (!after) return std::nullopt;
                    if (!over && count <= limit && *after > limit) over = o.getLoc();
                    count = *after;
                    peak = std::max(peak, count);
                }
                return count;
            }

            std::optional<int64_t> op(Operation& o, int64_t before)
            {
                if (isa<AllocOp>(o)) return before + 1;
                if (auto call = dyn_cast<func::CallOp>(o))
                {
                    auto f = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr());
                    if (!f) return before;  // a function of the runtime's, which allocates no qubits
                    if (!call->hasAttr("qnova.rewound")) return function(f, before);
                    std::optional<int64_t> inner = function(f, before);
                    if (!inner) return std::nullopt;
                    if (!over && before <= limit && *inner > limit) over = o.getLoc();
                    peak = std::max(peak, *inner);
                    return before;
                }
                if (auto branch = dyn_cast<scf::IfOp>(o))
                {
                    std::optional<int64_t> then = block(branch.getThenRegion().front(), before);
                    if (!then) return std::nullopt;
                    std::optional<int64_t> otherwise = before;  // no else: nothing allocated
                    if (!branch.getElseRegion().empty()) otherwise = block(branch.getElseRegion().front(), before);
                    if (!otherwise) return std::nullopt;
                    if (*then != *otherwise) exact = false;
                    return std::max(*then, *otherwise);
                }
                if (isa<scf::WhileOp, scf::ForOp>(o))
                {
                    // What one run of each region allocates: a while's condition, then its body; a for's body
                    SmallVector<int64_t, 2> once;
                    for (Region& r : o.getRegions())
                    {
                        std::optional<int64_t> after = block(r.front(), 0);
                        if (!after) return std::nullopt;
                        once.push_back(*after);
                    }
                    if (llvm::all_of(once, [](int64_t n) { return n == 0; })) return before;
                    auto w = dyn_cast<scf::WhileOp>(o);
                    std::optional<int64_t> trips = w ? tripCount(w) : tripCount(cast<scf::ForOp>(o));
                    if (!trips) return std::nullopt;
                    if (!w) return addTimes(before, once[0], *trips);
                    return addTimes(addTimes(before, once[0], *trips + 1), once[1], *trips);  // the condition runs once more 
                }
                int64_t count = before;  // any other op with regions: run once each, in order
                for (Region& r : o.getRegions())
                {
                    for (Block& b : r)
                    {
                        std::optional<int64_t> after = block(b, count);
                        if (!after) return std::nullopt;
                        count = *after;
                    }
                }
                return count;
            }

            int64_t limit;
            SmallVector<func::FuncOp> calling;  // the functions being counted, so recursion is seen
    };

    // "32 GiB": the statevector of n qubits, 2^n amplitudes of 16 bytes
    std::string stateSize(int64_t n)
    {
        if (n > 56) return "2^" + std::to_string(n + 4) + " bytes";
        if (n >= 26) return std::to_string(int64_t(1) << (n - 26)) + " GiB";
        if (n >= 16) return std::to_string(int64_t(1) << (n - 16)) + " MiB";
        return std::to_string(int64_t(16) << n) + " bytes";
    }

    struct QubitLimit : PassWrapper<QubitLimit, OperationPass<ModuleOp>>
    {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(QubitLimit)

        QubitLimit() = default;
        QubitLimit(const QubitLimit& other) : PassWrapper(other) {}
        explicit QubitLimit(int64_t qubits) { limit = qubits; }

        Option<int64_t> limit{*this, "limit", llvm::cl::desc("The most qubits the simulator holds"), llvm::cl::init(30)};

        StringRef getArgument() const override { return "qnova-qubit-limit"; }
        StringRef getDescription() const override
        {
            return "An error when the program can use more qubits than the simulator holds";
        }

        void runOnOperation() override
        {
            auto main = getOperation().lookupSymbol<func::FuncOp>("main");
            if (!main || main.isExternal()) return;
            int64_t most = limit;
            QubitCounter counter(most);
            std::optional<int64_t> qubits = counter.function(main, 0);
            if (qubits) qubits = std::max(*qubits, counter.peak);
            if (!counter.over) return;  // within the limit, or unknown before it was passed
            InFlightDiagnostic error = emitError(*counter.over) << "the program can use ";
            if (qubits) error << *qubits;
            else error << "more than " << most;
            error << " qubits, more than the simulator holds (" << most << ", a state of " << stateSize(most) << ")";
            if (qubits) error << ": their state would be " << stateSize(*qubits);
            signalPassFailure();
        }
    };
}  // namespace

int64_t qnova::stateBytes(int64_t qubits)
{
    if (qubits <= 0) return 0;
    return qubits > 58 ? INT64_MAX : int64_t(16) << qubits;
}

qnova::QubitCount qnova::countQubits(func::FuncOp f, int64_t limit)
{
    QubitCounter counter(limit);
    QubitCount count;
    count.most = counter.function(f, 0);
    if (count.most) count.most = std::max(*count.most, counter.peak);
    count.exact = counter.exact;
    count.over = counter.over;
    return count;
}

std::unique_ptr<Pass> qnova::createQubitLimitPass(int64_t limit) { return std::make_unique<QubitLimit>(limit); }