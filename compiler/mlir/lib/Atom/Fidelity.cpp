// --atom-fidelity: a hardware program's estimated fidelity on the machine, and its budget (docs/QUANTUM_MACHINE.md,
// QM4).
//
// The chance that a run has no error is about the product of every instruction's fidelity, per atom it acts on, and
// every atom's survival over the run: F = prod f_op x exp(-atoms x duration / T2). (An atom dephases while gates act
// on others, and while it is carried, so the whole run counts, not only its idle gaps.) Its logarithm is a sum, as a
// program's bytes are, so it is budgeted the same way: a function's @fidelity(0.9) (the attribute nova.fidelity) or
// --budget=0.9 for the functions without one; an estimate under it is an error at the function, with a note for each
// kind of instruction, the largest losses first. Each function gets atom.fidelity, the estimate.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "Atom/AtomOps.h"
#include "Atom/AtomPasses.h"
#include "QNova/Machine.h"
#include "QNova/QNovaOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace
{
std::string fixed(const char* format, double x)
{
    char text[32];
    std::snprintf(text, sizeof text, format, x);
    return text;
}

struct Fidelity : PassWrapper<Fidelity, OperationPass<func::FuncOp>>
{
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Fidelity)

    Fidelity() = default;
    Fidelity(const Fidelity& other) : PassWrapper(other) {}

    Option<std::string> machine{*this, "machine",
                                llvm::cl::desc("A machine description (JSON, docs/QUANTUM_MACHINE.md); none: the default"),
                                llvm::cl::init("")};
    Option<double> budget{*this, "budget",
                          llvm::cl::desc("The least estimated fidelity of a function without a @fidelity of its own "
                                         "(0: none)"),
                          llvm::cl::init(0)};
    Option<bool> print{*this, "print", llvm::cl::desc("Print each program's estimate to stderr"), llvm::cl::init(false)};

    StringRef getArgument() const override { return "atom-fidelity"; }
    StringRef getDescription() const override
    {
        return "Estimate each hardware program's fidelity from the machine's error rates, against its budget";
    }

    void runOnOperation() override
    {
        func::FuncOp f = getOperation();
        auto own = f->getAttrOfType<FloatAttr>("nova.fidelity");
        double least = own ? own.getValueAsDouble() : double(budget);
        int64_t atoms = 0, oneQubit = 0, cz = 0, moved = 0, measured = 0, end = 0;
        bool circuit = false;
        f.walk([&](Operation* op) {
            circuit |= op->getDialect() && isa<qnova::QNovaDialect>(op->getDialect());
            if (auto start = op->getAttrOfType<IntegerAttr>("start"))
                if (auto duration = op->getAttrOfType<IntegerAttr>("duration"))
                    end = std::max(end, start.getInt() + duration.getInt());
            if (isa<atom::LoadOp>(op)) atoms++;
            else if (auto r = dyn_cast<atom::RamanOp>(op)) oneQubit += int64_t(r.getSite().size()) / 2;
            else if (auto s = dyn_cast<atom::ShiftOp>(op)) oneQubit += int64_t(s.getSite().size()) / 2;
            else if (auto r = dyn_cast<atom::RydbergOp>(op)) cz += int64_t(r.getPairs().size()) / 4;
            else if (auto m = dyn_cast<atom::MoveOp>(op)) moved += int64_t(m.getFrom().size()) / 2;
            else if (auto s = dyn_cast<atom::SweepOp>(op)) moved += int64_t(s.getFrom().size()) / 2;
            else if (auto m = dyn_cast<atom::MeasureOp>(op)) measured += int64_t(m.getSite().size()) / 2;
            else if (auto r = dyn_cast<atom::ReadoutOp>(op)) measured += int64_t(r.getSites().size()) / 2;
        });
        if (atoms == 0)
        {
            // A budget on a circuit that did not reach the machine cannot be checked; say so rather than pass it
            if (own && circuit)
            {
                f.emitError("'") << f.getSymName()
                                 << "' has a fidelity budget, but its circuit is not compiled for the machine (it has "
                                    "control flow, or its qubits come from its caller), so it has no estimate";
                return signalPassFailure();
            }
            return;
        }
        llvm::Expected<qnova::Machine> loaded = qnova::machineFor(machine);
        if (!loaded)
        {
            f.emitError(llvm::toString(loaded.takeError()));
            return signalPassFailure();
        }
        const qnova::Machine& m = *loaded;

        struct Term
        {
            std::string what;
            double log;
        };
        char buffer[160];
        std::vector<Term> terms;
        auto term = [&](int64_t n, const char* one, const char* many, double each) {
            if (n == 0) return;
            std::snprintf(buffer, sizeof buffer, "%lld %s at %g each", (long long)n, n == 1 ? one : many, each);
            terms.push_back({buffer, double(n) * std::log(each)});
        };
        term(oneQubit, "one-qubit gate", "one-qubit gates", m.f_one_qubit);
        term(cz, "cz", "cz", m.f_cz);
        term(moved, "atom moved", "atoms moved", m.f_move);
        term(measured, "atom measured", "atoms measured", m.f_measure);
        double seconds = double(end) * 1e-9;
        std::snprintf(buffer, sizeof buffer, "%lld atoms for %.3g ms against a T2 of %g s", (long long)atoms,
                      seconds * 1e3, m.t2_s);
        terms.push_back({buffer, -double(atoms) * seconds / m.t2_s});
        double log = 0;
        for (const Term& t : terms) log += t.log;
        double estimate = std::exp(log);
        f->setAttr("atom.fidelity", Builder(&getContext()).getF64FloatAttr(estimate));
        std::stable_sort(terms.begin(), terms.end(), [](const Term& a, const Term& b) { return a.log < b.log; });
        if (print)
        {
            // One write, so functions estimated on other threads do not interleave with it
            std::string line = "atom-fidelity @" + f.getSymName().str() + ": " + fixed("%.4f", estimate) + " (";
            for (size_t k = 0; k < terms.size(); k++)
                line += (k ? ", " : "") + terms[k].what + ": x" + fixed("%.4f", std::exp(terms[k].log));
            llvm::errs() << line + ")\n";
        }
        if (least > 0 && estimate < least)
        {
            InFlightDiagnostic error = f.emitError();
            error << "'" << f.getSymName() << "' has an estimated fidelity of " << fixed("%.4f", estimate)
                  << " on the machine '" << m.name << "', under its budget of " << fixed("%g", least);
            for (const Term& t : terms) error.attachNote() << t.what << ": x" << fixed("%.4f", std::exp(t.log));
            return signalPassFailure();
        }
    }
};
}  // namespace

std::unique_ptr<Pass> atom::createFidelityPass(llvm::StringRef machine, double budget, bool print)
{
    auto pass = std::make_unique<Fidelity>();
    pass->machine = machine.str();
    pass->budget = budget;
    pass->print = print;
    return pass;
}
