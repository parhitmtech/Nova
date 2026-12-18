// The atom dialect: TableGen's generated definitions, the registration of its instructions, and their verifier
#include "Atom/AtomDialect.h"

#include <cstdlib>

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"

#include "Atom/AtomOps.h"

using namespace mlir;
using namespace atom;

#include "Atom/AtomOpsDialect.cpp.inc"

#define GET_OP_CLASSES
#include "Atom/AtomOps.cpp.inc"

void AtomDialect::initialize()
{
    addOperations<
#define GET_OP_LIST
#include "Atom/AtomOps.cpp.inc"
        >();
}

// Whether two moves can be one sweep: their columns keep their order, and their rows theirs
bool atom::orderPreserving(int64_t ax, int64_t ay, int64_t ax2, int64_t ay2, int64_t bx, int64_t by, int64_t bx2,
                           int64_t by2)
{
    auto sign = [](int64_t d) { return d < 0 ? -1 : d > 0 ? 1 : 0; };
    return sign(ax - bx) == sign(ax2 - bx2) && sign(ay - by) == sign(ay2 - by2);
}

// A sweep: the same number of sources and destinations, no two the same, and rows and columns kept in order
LogicalResult SweepOp::verify()
{
    ArrayRef<int64_t> f = getFrom(), t = getTo();
    if (f.empty() || f.size() % 2 != 0 || f.size() != t.size())
        return emitOpError("needs as many destinations as sources, two numbers each");
    for (size_t i = 0; i < f.size(); i += 2)
        for (size_t j = i + 2; j < f.size(); j += 2)
        {
            if ((f[i] == f[j] && f[i + 1] == f[j + 1]) || (t[i] == t[j] && t[i + 1] == t[j + 1]))
                return emitOpError("moves two atoms from one site, or to one site");
            if (!orderPreserving(f[i], f[i + 1], t[i], t[i + 1], f[j], f[j + 1], t[j], t[j + 1]))
                return emitOpError("would cross the tweezers' rows or columns: (")
                       << f[i] << ", " << f[i + 1] << ") to (" << t[i] << ", " << t[i + 1] << ") and (" << f[j] << ", "
                       << f[j + 1] << ") to (" << t[j] << ", " << t[j + 1] << ")";
        }
    return success();
}

// A Rydberg pulse's pairs: four numbers each, two different sites within the interaction radius (Chebyshev distance)
LogicalResult RydbergOp::verify()
{
    ArrayRef<int64_t> p = getPairs();
    if (p.empty() || p.size() % 4 != 0) return emitOpError("needs pairs of sites, four numbers each");
    if (getRadius() < 1) return emitOpError("needs an interaction radius of at least 1");
    for (size_t k = 0; k < p.size(); k += 4)
    {
        int64_t d = std::max(std::abs(p[k] - p[k + 2]), std::abs(p[k + 1] - p[k + 3]));
        if (d < 1 || d > getRadius())
            return emitOpError("pairs atoms that are not within the interaction radius: (") << p[k] << ", " << p[k + 1] << ") and ("
                                                                         << p[k + 2] << ", " << p[k + 3] << ")";
    }
    return success();
}
