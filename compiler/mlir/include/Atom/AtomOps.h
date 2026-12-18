// The atom dialect's instructions (atom::RamanOp, ...), as TableGen writes them from AtomOps.td
#ifndef ATOM_ATOMOPS_H
#define ATOM_ATOMOPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "Atom/AtomDialect.h"

#define GET_OP_CLASSES
#include "Atom/AtomOps.h.inc"

namespace atom
{
// Whether moves (ax, ay) -> (ax2, ay2) and (bx, by) -> (bx2, by2) can share a sweep of the tweezers: columns keep their
// order (and stay together, or apart), and rows likewise
bool orderPreserving(int64_t ax, int64_t ay, int64_t ax2, int64_t ay2, int64_t bx, int64_t by, int64_t bx2,
                     int64_t by2);
}  // namespace atom

#endif  // ATOM_ATOMOPS_H
