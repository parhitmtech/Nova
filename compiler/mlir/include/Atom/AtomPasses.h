// The passes to and on the atom dialect (lib/Atom)
#ifndef ATOM_ATOMPASSES_H
#define ATOM_ATOMPASSES_H

#include <memory>

#include "mlir/Pass/Pass.h"

namespace atom
{
// --qnova-to-atom: a scheduled qnova circuit as timed hardware instructions, under a timing model (its options)
// With skipUnscheduled, a circuit the scheduler left unplaced (one with control flow) stays at native gates
std::unique_ptr<mlir::Pass> createQNovaToAtomPass(bool skipUnscheduled = false, llvm::StringRef machine = "");

// --atom-timing: prints each program's instructions, layers and run time, by kind of instruction
std::unique_ptr<mlir::Pass> createTimingPass();

// --atom-fidelity: each program's estimated fidelity on the machine (atom.fidelity), an error under its budget (its
// @fidelity, or 'budget' for a function without one); with 'print', the estimate by kind of instruction to stderr
std::unique_ptr<mlir::Pass> createFidelityPass(llvm::StringRef machine = "", double budget = 0, bool print = false);

// Registers the passes with nova-opt's command line
void registerPasses();
}  // namespace atom

#endif  // ATOM_ATOMPASSES_H
