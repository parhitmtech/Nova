// The nova dialect's ops: TableGen's generated definitions, and the checks ODS cannot express
#include "Nova/NovaOps.h"

#include "mlir/IR/Builders.h"  // the generated parsers build types through the parser's Builder
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/OpImplementation.h"

#define GET_OP_CLASSES
#include "Nova/NovaOps.cpp.inc"

using namespace mlir;

// A matrix product of floats. AllTypesMatch has already made both operands and the result one type, so only its
// element type is left to check.
LogicalResult nova::MatmulOp::verify()
{
    Type element = llvm::cast<nova::TensorType>(getResult().getType()).getElementType();
    if (!llvm::isa<FloatType>(element)) return emitOpError("needs tensors of floats, not of ") << element;
    return success();
}

// A check of a divisor known not to be zero can never stop the program: x / 2 needs none
LogicalResult nova::CheckDivisorOp::canonicalize(CheckDivisorOp op, PatternRewriter& rewriter)
{
    APInt value;
    if (!matchPattern(op.getDivisor(), m_ConstantInt(&value)) || value.isZero()) return failure();
    rewriter.eraseOp(op);
    return success();
}

// A NovaDB call reads and writes the indexes, may stop the program, reads its tensors and makes its tensor results
void nova::VdbOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>& effects)
{
    effects.emplace_back(MemoryEffects::Read::get(), VectorDbResource::get());
    effects.emplace_back(MemoryEffects::Write::get(), VectorDbResource::get());
    effects.emplace_back(MemoryEffects::Write::get(), RuntimeErrorResource::get());
    for (OpOperand& operand : getOperation()->getOpOperands())
    {
        if (llvm::isa<TensorType>(operand.get().getType())) effects.emplace_back(MemoryEffects::Read::get(), &operand);
    }
    for (OpResult result : getOperation()->getResults())
    {
        if (llvm::isa<TensorType>(result.getType())) effects.emplace_back(MemoryEffects::Allocate::get(), result);
    }
}
