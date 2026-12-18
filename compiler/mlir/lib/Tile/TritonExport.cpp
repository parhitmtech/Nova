// --tile-to-ttir: a module's kernels as Triton IR, the text Triton's compiler reads (docs/KERNELS.md).
//
// Triton is built on its own copy of MLIR and LLVM, pinned to versions of its own; linking its dialects into Nova's
// MLIR would tie Nova to them. So Nova writes Triton IR as text, as a frontend writes C, and Triton's compiler
// (triton.compile on a .ttir file) parses it with its own dialects and takes it to Triton GPU IR, LLVM IR and PTX.
// The forms written are Triton's own (as compiler/kernels/triton/ir/*.ttir show them): tt.func with !tt.ptr arguments,
// tt.get_program_id, tt.make_range, tt.splat, tt.addptr, tt.load, tt.store, and arith as it is.
//
// A tile.load or tile.store through a pointer at a block of offsets becomes Triton's form: the pointer splat to a
// block of pointers, tt.addptr the offsets, then tt.load or tt.store on the block of pointers. A masked load reads 0
// where its mask is false (tt.load's 'other'), so a block past a tensor's end holds zeros, not whatever memory held.
#include "Tile/TileOps.h"

#include <string>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace
{
class Writer
{
    public:
        explicit Writer(llvm::raw_ostream& out) : out(out) {}

        LogicalResult kernel(func::FuncOp f)
        {
            names.clear();
            next = 0;
            out << "  tt.func public @" << f.getSymName() << "(";
            for (auto [i, arg] : llvm::enumerate(f.getArguments()))
            {
                std::string name = "%arg" + std::to_string(i);
                names[arg] = name;
                out << (i ? ", " : "") << name << ": " << type(arg.getType());
                if (isa<tile::PtrType>(arg.getType())) out << " {tt.divisibility = 16 : i32}";  // torch aligns its data
            }
            out << ") attributes {noinline = false} {\n";
            for (Operation& op : f.getBody().front())
                if (failed(write(op))) return failure();
            out << "  }\n";
            return success();
        }

    private:
        llvm::raw_ostream& out;
        llvm::DenseMap<Value, std::string> names;
        int next = 0;
        std::string pad = "    ";  // deeper inside a loop

        std::string fresh() { return "%" + std::to_string(next++); }
        std::string name(Value v) { return names.lookup(v); }
        std::string define(Value v)
        {
            std::string n = fresh();
            names[v] = n;
            return n;
        }

        // Types as Triton writes them: !tt.ptr<f32>, and a block of pointers tensor<1024x!tt.ptr<f32>>
        static std::string type(Type t)
        {
            std::string s;
            llvm::raw_string_ostream os(s);
            if (auto p = dyn_cast<tile::PtrType>(t)) os << "!tt.ptr<" << p.getPointee() << ">";
            else os << t;
            return s;
        }
        static std::string pointers(RankedTensorType shape, Type pointee)
        {
            std::string s = "tensor<";
            for (int64_t d : shape.getShape()) s += std::to_string(d) + "x";
            llvm::raw_string_ostream os(s);
            os << "!tt.ptr<" << pointee << ">>";
            return s;
        }

        // The block of pointers ptr + offsets: tt.splat, then tt.addptr
        std::string address(Value ptr, Value offsets)
        {
            auto shape = cast<RankedTensorType>(offsets.getType());
            Type pointee = cast<tile::PtrType>(ptr.getType()).getPointee();
            std::string blockType = pointers(shape, pointee);
            std::string splat = fresh(), sum = fresh();
            out << pad << splat << " = tt.splat " << name(ptr) << " : " << type(ptr.getType()) << " -> " << blockType
                << "\n";
            out << pad << sum << " = tt.addptr " << splat << ", " << name(offsets) << " : " << blockType << ", "
                << type(shape) << "\n";
            return sum;
        }

        LogicalResult write(Operation& op)
        {
            if (auto c = dyn_cast<arith::ConstantOp>(op))
            {
                std::string value;
                llvm::raw_string_ostream os(value);
                c.getValue().print(os);  // "1024 : i32", "1.000000e+00 : f32", "dense<...> : tensor<...>"
                out << pad << define(c) << " = arith.constant " << value << "\n";
                return success();
            }
            if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp, arith::RemSIOp, arith::AddFOp,
                    arith::SubFOp, arith::MulFOp, arith::DivFOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp,
                    arith::MaxNumFOp>(op))
            {
                std::string a = name(op.getOperand(0)), b = name(op.getOperand(1));
                out << pad << define(op.getResult(0)) << " = " << op.getName() << " " << a << ", " << b << " : "
                    << type(op.getResult(0).getType()) << "\n";
                return success();
            }
            if (auto s = dyn_cast<arith::SelectOp>(op))  // %r = arith.select %mask, %a, %b : tensor<..xi1>, tensor<..>
            {
                std::string c = name(s.getCondition()), a = name(s.getTrueValue()), b = name(s.getFalseValue());
                out << pad << define(s) << " = arith.select " << c << ", " << a << ", " << b << " : "
                    << type(s.getCondition().getType()) << ", " << type(s.getType()) << "\n";
                return success();
            }
            if (auto e = dyn_cast<tile::ExpOp>(op))
            {
                out << pad << define(e) << " = math.exp " << name(e.getSrc()) << " : " << type(e.getType()) << "\n";
                return success();
            }
            if (auto t = dyn_cast<tile::TransOp>(op))  // as Triton 3.2 writes it
            {
                out << pad << define(t) << " = tt.trans " << name(t.getSrc()) << " {order = array<i32: 1, 0>} : "
                    << type(t.getSrc().getType()) << " -> " << type(t.getType()) << "\n";
                return success();
            }
            if (auto r = dyn_cast<tile::SqrtOp>(op))
            {
                out << pad << define(r) << " = math.sqrt " << name(r.getSrc()) << " : " << type(r.getType()) << "\n";
                return success();
            }
            if (auto r = dyn_cast<tile::ReduceOp>(op))  // tt.reduce in its generic form, its region the combining op
            {
                std::string src = name(r.getSrc()), a = "%ra" + std::to_string(next), b = "%rb" + std::to_string(next);
                std::string combined = "%rc" + std::to_string(next++);
                const char* combine = r.getKind() == "max" ? "arith.maxnumf" : "arith.addf";
                out << pad << define(r) << " = \"tt.reduce\"(" << src << ") <{axis = " << r.getAxis() << " : i32}> ({\n";
                out << pad << "^bb0(" << a << ": f32, " << b << ": f32):\n";
                out << pad << "  " << combined << " = " << combine << " " << a << ", " << b << " : f32\n";
                out << pad << "  tt.reduce.return " << combined << " : f32\n";
                out << pad << "}) : (" << type(r.getSrc().getType()) << ") -> " << type(r.getType()) << "\n";
                return success();
            }
            if (auto c = dyn_cast<arith::CmpIOp>(op))
            {
                out << pad << define(c) << " = arith.cmpi " << arith::stringifyCmpIPredicate(c.getPredicate()) << ", "
                    << name(c.getLhs()) << ", " << name(c.getRhs()) << " : " << type(c.getLhs().getType()) << "\n";
                return success();
            }
            if (auto c = dyn_cast<arith::CmpFOp>(op))
            {
                out << pad << define(c) << " = arith.cmpf " << arith::stringifyCmpFPredicate(c.getPredicate()) << ", "
                    << name(c.getLhs()) << ", " << name(c.getRhs()) << " : " << type(c.getLhs().getType()) << "\n";
                return success();
            }
            if (auto n = dyn_cast<arith::NegFOp>(op))  // as 0 - x: Triton's GPU lowering has no arith.negf on blocks
            {
                std::string zero = fresh(), t = type(n.getType());
                bool block = isa<RankedTensorType>(n.getType());
                out << pad << zero << " = arith.constant " << (block ? "dense<0.000000e+00>" : "0.000000e+00") << " : "
                    << t << "\n";
                out << pad << define(n) << " = arith.subf " << zero << ", " << name(n.getOperand()) << " : " << t << "\n";
                return success();
            }
            if (isa<arith::SIToFPOp, arith::FPToSIOp, arith::ExtFOp>(op))  // extf: bf16 weights widened to f32
            {
                std::string from = name(op.getOperand(0));
                out << pad << define(op.getResult(0)) << " = " << op.getName() << " " << from << " : "
                    << type(op.getOperand(0).getType()) << " to " << type(op.getResult(0).getType()) << "\n";
                return success();
            }
            if (auto p = dyn_cast<tile::ProgramIdOp>(op))
            {
                if (p.getAxis() > 2) return op.emitError("a launch grid has axes 0, 1 and 2");
                out << pad << define(p) << " = tt.get_program_id " << "xyz"[p.getAxis()] << " : i32\n";
                return success();
            }
            if (auto r = dyn_cast<tile::ArangeOp>(op))
            {
                out << pad << define(r) << " = tt.make_range {end = " << r.getEnd() << " : i32, start = " << r.getStart()
                    << " : i32} : " << type(r.getType()) << "\n";
                return success();
            }
            if (auto s = dyn_cast<tile::SplatOp>(op))
            {
                out << pad << define(s) << " = tt.splat " << name(s.getSrc()) << " : " << type(s.getSrc().getType())
                    << " -> " << type(s.getType()) << "\n";
                return success();
            }
            if (auto l = dyn_cast<tile::LoadOp>(op))
            {
                std::string at = address(l.getPtr(), l.getOffsets());
                std::string blockType = pointers(l.getOffsets().getType(), l.getType().getElementType());
                if (!l.getMask())
                {
                    out << pad << define(l) << " = tt.load " << at << " : " << blockType << "\n";
                    return success();
                }
                std::string zero = fresh();  // where the mask is false: 0
                bool floats = isa<FloatType>(l.getType().getElementType());
                out << pad << zero << " = arith.constant dense<" << (floats ? "0.000000e+00" : "0") << "> : "
                    << type(l.getType()) << "\n";
                out << pad << define(l) << " = tt.load " << at << ", " << name(l.getMask()) << ", " << zero << " : "
                    << blockType << "\n";
                return success();
            }
            if (auto c = dyn_cast<tile::PtrCastOp>(op))  // the same address read as other elements
            {
                out << pad << define(c) << " = tt.bitcast " << name(c.getSrc()) << " : " << type(c.getSrc().getType())
                    << " -> " << type(c.getType()) << "\n";
                return success();
            }
            if (auto s = dyn_cast<tile::StoreOp>(op))
            {
                std::string at = address(s.getPtr(), s.getOffsets());
                std::string blockType = pointers(s.getOffsets().getType(), s.getPtr().getType().getPointee());
                out << pad << "tt.store " << at << ", " << name(s.getValue());
                if (s.getMask()) out << ", " << name(s.getMask());
                out << " : " << blockType << "\n";
                return success();
            }
            if (auto e = dyn_cast<tile::ExpandDimsOp>(op))
            {
                out << pad << define(e) << " = tt.expand_dims " << name(e.getSrc()) << " {axis = " << e.getAxis()
                    << " : i32} : " << type(e.getSrc().getType()) << " -> " << type(e.getType()) << "\n";
                return success();
            }
            if (auto b = dyn_cast<tile::BroadcastOp>(op))
            {
                out << pad << define(b) << " = tt.broadcast " << name(b.getSrc()) << " : " << type(b.getSrc().getType())
                    << " -> " << type(b.getType()) << "\n";
                return success();
            }
            if (auto d = dyn_cast<tile::DotOp>(op))  // inputPrecision = tf32 or tf32x3: tensor cores; none: IEEE f32
            {
                std::string a = name(d.getA()), b = name(d.getB()), c = name(d.getAcc());
                out << pad << define(d) << " = tt.dot " << a << ", " << b << ", " << c
                    << (d.getTf32() ? ", inputPrecision = tf32" : d.getTf32x3() ? ", inputPrecision = tf32x3" : "") << " : " << type(d.getA().getType()) << " * "
                    << type(d.getB().getType()) << " -> " << type(d.getType()) << "\n";
                return success();
            }
            if (auto loop = dyn_cast<scf::ForOp>(op))  // as Triton prints it: %r:2 = scf.for %iv = ... iter_args(...)
            {
                std::string result = fresh();
                size_t n = loop.getNumResults();
                for (size_t i = 0; i < n; i++) names[loop.getResult(i)] = n == 1 ? result : result + "#" + std::to_string(i);
                std::string iv = "%iv" + std::to_string(next++);
                names[loop.getInductionVar()] = iv;
                std::string lb = name(loop.getLowerBound()), ub = name(loop.getUpperBound()), st = name(loop.getStep());
                out << pad;
                if (n) out << result << (n > 1 ? ":" + std::to_string(n) : "") << " = ";
                out << "scf.for " << iv << " = " << lb << " to " << ub << " step " << st;
                if (n)
                {
                    out << " iter_args(";
                    for (size_t i = 0; i < n; i++)
                    {
                        std::string arg = "%carried" + std::to_string(next++);
                        names[loop.getRegionIterArgs()[i]] = arg;
                        out << (i ? ", " : "") << arg << " = " << name(loop.getInitArgs()[i]);
                    }
                    out << ") -> (";
                    for (size_t i = 0; i < n; i++) out << (i ? ", " : "") << type(loop.getResult(i).getType());
                    out << ")";
                }
                out << " : " << type(loop.getInductionVar().getType()) << " {\n";
                std::string outer = pad;
                pad += "  ";
                for (Operation& inner : loop.getBody()->without_terminator())
                    if (failed(write(inner))) return failure();
                auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
                if (yield.getNumOperands())
                {
                    out << pad << "scf.yield ";
                    for (auto [i, v] : llvm::enumerate(yield.getOperands())) out << (i ? ", " : "") << name(v);
                    out << " : ";
                    for (auto [i, v] : llvm::enumerate(yield.getOperands())) out << (i ? ", " : "") << type(v.getType());
                    out << "\n";
                }
                pad = outer;
                out << pad << "}\n";
                return success();
            }
            if (isa<func::ReturnOp>(op))
            {
                out << pad << "tt.return\n";
                return success();
            }
            return op.emitError("Triton IR has no form for this op in a kernel yet");
        }
};
}  // namespace

LogicalResult tile::exportTritonIR(ModuleOp module, llvm::raw_ostream& out, llvm::StringRef only)
{
    out << "module {\n";
    Writer writer(out);
    for (auto f : module.getOps<func::FuncOp>())
    {
        if (!f->hasAttr("tile.kernel") || (!only.empty() && f.getSymName() != only)) continue;
        if (!llvm::hasSingleElement(f.getBody())) return f.emitError("a kernel is one block (its loops are scf.for)");
        if (failed(writer.kernel(f))) return failure();
    }
    out << "}\n";
    return success();
}
