// The tile dialect: TableGen's generated definitions, registration, and the ops' verifiers (docs/KERNELS.md)
#include "Tile/TileDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include "Tile/TileOps.h"

using namespace mlir;
using namespace tile;

#include "Tile/TileOpsDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "Tile/TileOpsTypes.cpp.inc"

#define GET_OP_CLASSES
#include "Tile/TileOps.cpp.inc"

void TileDialect::initialize()
{
    addTypes<
#define GET_TYPEDEF_LIST
#include "Tile/TileOpsTypes.cpp.inc"
        >();
    addOperations<
#define GET_OP_LIST
#include "Tile/TileOps.cpp.inc"
        >();
}

// A block's size is a power of two, as Triton's must be (its layouts split it evenly over threads)
static bool powerOfTwo(int64_t n) { return n > 0 && (n & (n - 1)) == 0; }

LogicalResult ArangeOp::verify()
{
    auto type = getResult().getType();
    int64_t n = int64_t(getEnd()) - int64_t(getStart());
    if (type.getRank() != 1 || type.getDimSize(0) != n)
        return emitOpError("gives ") << n << " ints, so its type is tensor<" << n << "xi32>";
    if (!powerOfTwo(n)) return emitOpError("is ") << n << " ints long: a block's size is a power of two";
    return success();
}

LogicalResult SplatOp::verify()
{
    if (getResult().getType().getElementType() != getSrc().getType())
        return emitOpError("makes a block of its operand's type");
    return success();
}

// The offsets, the mask and the values: blocks of one shape
static LogicalResult sameShape(Operation* op, Value offsets, Value other, const char* what)
{
    if (!other) return success();
    auto a = cast<RankedTensorType>(offsets.getType()), b = cast<RankedTensorType>(other.getType());
    if (a.getShape() != b.getShape()) return op->emitOpError("has offsets and ") << what << " of different shapes";
    return success();
}

LogicalResult ExpandDimsOp::verify()
{
    auto in = getSrc().getType(), out = getResult().getType();
    int64_t axis = getAxis();
    if (axis > in.getRank()) return emitOpError("has no axis ") << axis << " to add";
    SmallVector<int64_t> shape(in.getShape());
    shape.insert(shape.begin() + axis, 1);
    if (out.getShape() != ArrayRef<int64_t>(shape) || out.getElementType() != in.getElementType())
        return emitOpError("gives the block with an axis of size 1 at ") << axis;
    return success();
}

LogicalResult BroadcastOp::verify()
{
    auto in = getSrc().getType(), out = getResult().getType();
    if (in.getRank() != out.getRank() || in.getElementType() != out.getElementType())
        return emitOpError("keeps the block's rank and element type");
    for (int64_t i = 0; i < in.getRank(); i++)
        if (in.getDimSize(i) != out.getDimSize(i) && in.getDimSize(i) != 1)
            return emitOpError("repeats only axes of size 1");
    return success();
}

LogicalResult TransOp::verify()
{
    auto in = getSrc().getType(), out = getResult().getType();
    if (in.getRank() != 2 || out.getRank() != 2 || in.getElementType() != out.getElementType() ||
        in.getDimSize(0) != out.getDimSize(1) || in.getDimSize(1) != out.getDimSize(0))
        return emitOpError("swaps the two axes of a 2-D block");
    return success();
}

LogicalResult DotOp::verify()
{
    auto a = getA().getType(), b = getB().getType(), c = getAcc().getType();
    if (a.getRank() != 2 || b.getRank() != 2 || c.getRank() != 2) return emitOpError("multiplies 2D blocks");
    if (a.getDimSize(1) != b.getDimSize(0)) return emitOpError("multiplies M x K by K x N: the K differ");
    if (c.getDimSize(0) != a.getDimSize(0) || c.getDimSize(1) != b.getDimSize(1) || getResult().getType() != c)
        return emitOpError("adds to an M x N accumulator, which it gives");
    if (getTf32() && getTf32x3()) return emitOpError("is tf32 or tf32x3, not both");
    for (int64_t d : {a.getDimSize(0), a.getDimSize(1), b.getDimSize(1)})
        if (d < 16) return emitOpError("needs each side at least 16, as Triton's tl.dot does");
    return success();
}

LogicalResult ReduceOp::verify()
{
    if (getKind() != "max" && getKind() != "sum") return emitOpError("reduces by max or sum, not ") << getKind();
    auto in = getSrc().getType();
    int64_t axis = getAxis();
    if (axis >= in.getRank()) return emitOpError("has no axis ") << axis << " to reduce";
    SmallVector<int64_t> shape(in.getShape());
    shape.erase(shape.begin() + axis);
    if (getResult().getType().getShape() != ArrayRef<int64_t>(shape))
        return emitOpError("gives the block without axis ") << axis;
    return success();
}

LogicalResult LoadOp::verify()
{
    auto pointee = cast<PtrType>(getPtr().getType()).getPointee();
    if (getResult().getType().getElementType() != pointee)
        return emitOpError("loads ") << pointee << " elements through its pointer";
    if (failed(sameShape(*this, getOffsets(), getResult(), "result"))) return failure();
    return sameShape(*this, getOffsets(), getMask(), "mask");
}

LogicalResult StoreOp::verify()
{
    auto pointee = cast<PtrType>(getPtr().getType()).getPointee();
    if (cast<RankedTensorType>(getValue().getType()).getElementType() != pointee)
        return emitOpError("stores ") << pointee << " elements through its pointer";
    if (failed(sameShape(*this, getOffsets(), getValue(), "values"))) return failure();
    return sameShape(*this, getOffsets(), getMask(), "mask");
}
