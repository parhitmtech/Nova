// --nova-memory-report: what each function allocates, to stderr, one function after another in module order:
//
//   nova-memory @main: 2 tensors allocated
//      line 12: nova.zeros: 8*%arg0^2 bytes
//      line 15: nova.matmul (in a loop): 8*%arg0*%arg1 bytes
//
// An allocation is a result an op declares MemAlloc on (NovaOps.td), found through MemoryEffectOpInterface, so a new
// op that makes tensors is counted with no change here. One in a loop runs every iteration. 
// 
// Each allocation's size is a formula in the values the analysis cannot evaluate (SizeExpr.h), from its shape: the
// sizes given to zeros and ones, and the rules each op follows for its result's shape (Shapes, below). A size the 
// analysis cannot tell is reported as unknown, never guessed. 
//
// Then the function's peak: the most bytes alive at once, with the functions it calls (PeakFinder, below):
//
//      peak: 16*%arg0^2 bytes, at line 15 (alive: line 12, line 15)
//
// The program never needs more. It can need less: a branch may not run, and with "at most" two variables may share a
// tensor. This is M1 of docs/MEMORY_BUDGETS.md, parts 1 to 6.
#include "Nova/Passes.h"

#include <string>

#include "Nova/NovaOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/Support/raw_ostream.h"
#include "SizeExpr.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "Nova/Lifetimes.h"
#include "QNova/QNovaPasses.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/Format.h"

using namespace mlir;
using nova::SizeExpr;
using nova::allocated;
using qnova::stateBytes;

namespace
{
    bool isTensor(Value v) { return isa<nova::TensorType>(v.getType()); }

    // "line 12" for the first file-and-line inside loc (a location can be wrapped in a name, a call site or a fusion)
    std::string where(Location loc)
    {
        std::string out = "unknown line";
        loc->walk([&](Location inner){
            if (auto file = dyn_cast<FileLineColLoc>(inner))
            {
                out = "line " + std::to_string(file.getLine());
                return WalkResult::interrupt();
            }
            return WalkResult::advance();
        });
        return out;
    }

    // A tensor's dimensions, outermost first, each a formula; none when the analysis cannot tell
    using Dims = SmallVector<SizeExpr, 4>;
    using Shape = std::optional<Dims>;

    // NumPy broadcasting, as Nova's matmul batch dimensions and + / - with a row do it: dimensions lined up from the
    // right, equal ones stay, a 1 stretches to the other side's. Two different formulas (n and m) could be equal at run
    // time, or one could be 1, so the result is unknown rather than a guess.
    Shape broadcast(ArrayRef<SizeExpr> a, ArrayRef<SizeExpr> b)
    {
        size_t n = std::max(a.size(), b.size());
        Dims out(n, SizeExpr::constant(1));
        for (size_t i = 0; i < n; i++)
        {
            SizeExpr x = i < a.size() ? a[a.size() - 1- i] : SizeExpr::constant(1);
            SizeExpr y = i < b.size() ? b[b.size() - 1- i] : SizeExpr::constant(1);
            if (x == y || y.value() == 1)
            {
                out[n - 1- i] = x;
            }
            else if (x.value() == 1)
            {
                out[n - 1 - i] = y;
            }
            else 
            {
                return std::nullopt;
            }
        }
        return out;
    }

    // What a call knows of one argument: a tensor's shape, or an integer's value
    struct Argument 
    {
        Shape shape;
        std::optional<SizeExpr> integer;
        bool operator==(const Argument& o) const { return shape == o.shape && integer == o.integer; }
    };

    // The shape analysis of one function. An if or a loop can give a value several tensors, so shapes flow from value to
    // value until nothing changes, and a value that gets two different ones is unknown.
    //
    // A function called with known sizes is analyzed again for that call, in the caller's formulas. In it, an integer the
    // caller does not know is unknown, not a symbol: it could differ from call to call.
    class Shapes 
    {
        public:
            Shapes(func::FuncOp f, ArrayRef<Argument> arguments, nova::Symbols* symbols, const Shapes* caller)
                : f(f), arguments(arguments), symbols(symbols), caller(caller)
            {
                for (BlockArgument a : f.getArguments())
                {
                    if (isTensor(a)) shapes[a] = symbols ? Shape() : arguments[a.getArgNumber()].shape;
                }
                do 
                {
                    changed = false;
                    f.walk([&](Operation* op) { visit(op); });
                } while (changed);
            }

            // The bytes a tensor's elements take. The runtime stores every element as a double, so 8 bytes each whatever the 
            // element type. A variable nothing is assigned to has no shape, and takes none.
            std::optional<SizeExpr> bytes(Value t) const 
            {
                auto it = shapes.find(t);
                if (it == shapes.end()) return SizeExpr::constant(0);
                if (!it->second) return std::nullopt;
                SizeExpr total = SizeExpr::constant(8);
                for (const SizeExpr& d : *it->second) total = total * d;
                return total;
            }

            // A tensor's shape, as far as it is known
            Shape shape(Value t) const
            {
                auto it = shapes.find(t);
                return it == shapes.end() ? Shape() : it->second;
            }

            // The analysis of the function call calls, for that call; null if it cannot be followed
            Shapes* callee(func::CallOp call)
            {
                auto it = callees.find(call);
                return it == callees.end() ? nullptr : it->second.get();
            }

            func::FuncOp f;

        private:
            // An integer or index value as a formula: constants fold, casts and + - * are looked through. Anything else is a 
            // symbol.
            std::optional<SizeExpr> integer(Value v)
            {
                if (auto c = v.getDefiningOp<arith::ConstantOp>())
                {
                    if (auto i = dyn_cast<IntegerAttr>(c.getValue())) return SizeExpr::constant(i.getValue().getSExtValue());
                }
                if (Operation* op = v.getDefiningOp())
                {
                    if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp, arith::ExtUIOp>(op))
                    {
                        return integer(op->getOperand(0));
                    }
                    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op))
                    {
                        std::optional<SizeExpr> a = integer(op->getOperand(0)), b = integer(op->getOperand(1));
                        if (!a || !b) return std::nullopt;
                        return isa<arith::AddIOp>(op) ? *a + *b : isa<arith::SubIOp>(op) ? *a - *b : *a * *b;
                    }
                }
                if (symbols) return SizeExpr::symbol(symbols->id(v));
                auto a = dyn_cast<BlockArgument>(v);
                return a && a.getOwner() == &f.getBody().front() ? arguments[a.getArgNumber()].integer : std::nullopt;
            }

            void set(Value t, Shape s)
            {
                auto [it, inserted] = shapes.try_emplace(t, s);
                if (!inserted && (!it->second || it->second == s)) return;
                if (!inserted) it->second = std::nullopt;
                changed = true;
            }

            void flow(ValueRange from, ValueRange to)
            {
                for (auto [a, b] : llvm::zip_equal(from, to))
                {
                    if (auto it = shapes.find(a); it != shapes.end()) set(b, Shape(it->second));
                }
            }

            void visit(Operation* op)
            {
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
                    if (auto loop = dyn_cast<scf::WhileOp>(parent)) return flow(op->getOperands(), loop.getBeforeArguments());
                    if (auto loop = dyn_cast<scf::ForOp>(parent)) flow(op->getOperands(), loop.getRegionIterArgs());
                    return flow(op->getOperands(), parent->getResults());
                }
                if (auto call = dyn_cast<func::CallOp>(op)) return visitCall(call);
                if (isa<scf::IfOp, ub::PoisonOp>(op)) return;  // an if's results come from its yields; poison is no tensor yet
                if (isa<arith::SelectOp>(op))
                {
                    flow(op->getOperand(1), op->getResult(0));
                    return flow(op->getOperand(2), op->getResult(0));
                }
                for (Value v : op->getOperands())
                {
                    if (isTensor(v) && !shapes.count(v)) return;  // nothing has reached this op yet
                }
                for (Value v : op->getResults())
                {
                    if (isTensor(v)) set(v, compute(op));
                }
            }

            void visitCall(func::CallOp call)
            {
                std::vector<Argument> given;
                for (Value v : call.getOperands())
                {
                    if (isTensor(v) && !shapes.count(v)) return;
                    given.push_back(isTensor(v) ? Argument{shapes[v], std::nullopt} : Argument{std::nullopt, integer(v)});
                }
                auto to = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(call, call.getCalleeAttr());
                bool recursive = false;
                for (const Shapes* s = this; s; s = s->caller) recursive |= s->f == to;
                if (!to || to.isExternal() || recursive)
                {
                    for (Value v : call.getResults())
                    {
                        if (isTensor(v)) set(v, std::nullopt);
                    }
                    return;
                }
                std::unique_ptr<Shapes>& inside = callees[call];
                if (!inside || inside->arguments != given) inside = std::make_unique<Shapes>(to, given, nullptr, this);
                to.walk([&](func::ReturnOp ret) {
                    for (auto [from, result] : llvm::zip_equal(ret.getOperands(), call.getResults()))
                    {
                        auto it = inside->shapes.find(from);
                        if (it != inside->shapes.end()) set(result, Shape(it->second));
                    }
                });
            }

            // The shape of the tensor op makes
            Shape compute(Operation* op)
            {
                if (isa<nova::ZerosOp, nova::OnesOp>(op))
                {
                    Dims dims;
                    for (Value size : op->getOperands())
                    {
                        std::optional<SizeExpr> d = integer(size);
                        if (!d) return std::nullopt;
                        dims.push_back(*d);
                    }
                    return dims;
                }
                if (isa<nova::ScaleOp, nova::AddScalarOp, nova::GradOp, nova::OnesLikeOp, nova::ReluOp, nova::SigmoidOp,
                        nova::TanhOp, nova::GatherWeightOp, nova::ShardHintOp, nova::TpAllReduceOp>(op))
                {
                    return shapes[op->getOperand(0)];  // the tensor's shape
                }
                if (isa<nova::SumToOp>(op)) return shapes[op->getOperand(1)];  // the shape it is summed to
                if (isa<nova::ReluGradOp, nova::SigmoidGradOp, nova::TanhGradOp, nova::BroadcastRowsOp,
                        nova::MseLossGradOp>(op))
                {
                    return shapes[op->getOperand(1)];  // the shape of what the gradient is for
                }
                if (isa<nova::MseLossOp>(op)) return Dims{SizeExpr::constant(1), SizeExpr::constant(1)};
                if (isa<nova::SumRowsOp>(op))  // 1 x the last dimension
                {
                    Shape a = shapes[op->getOperand(0)];
                    if (!a || a->empty()) return std::nullopt;
                    return Dims{SizeExpr::constant(1), a->back()};
                }
                if (auto slice = dyn_cast<nova::SliceRowsOp>(op))  // end - start rows of a matrix
                {
                    Shape a = shapes[slice.getTensor()];
                    std::optional<SizeExpr> start = integer(slice.getStart()), end = integer(slice.getEnd());
                    if (!a || a->size() != 2 || !start || !end) return std::nullopt;
                    return Dims{*end - *start, (*a)[1]};
                }
                if (auto vdb = dyn_cast<nova::VdbOp>(op))  // a search: at most k rows of an id and a distance
                {
                    if ((vdb.getFn() != "search" && vdb.getFn() != "search_tagged") || vdb.getArgs().size() < 3)
                    {
                        return std::nullopt;
                    }
                    std::optional<SizeExpr> k = integer(vdb.getArgs()[2]);
                    if (!k) return std::nullopt;
                    return Dims{*k, SizeExpr::constant(2)};
                }
                if (isa<nova::MatmulGradLhsOp>(op)) return shapes[op->getOperand(1)];  // the left operand's shape
                if (isa<nova::MatmulGradRhsOp>(op)) return shapes[op->getOperand(2)];  // the right operand's
                if (isa<nova::TransposeOp>(op))  // (r, c) is (c, r); a row of n, (n), is an n x 1 column
                {
                    Shape a = shapes[op->getOperand(0)];
                    if (!a || a->empty() || a->size() > 2) return std::nullopt;
                    if (a->size() == 1) return Dims{a->front(), SizeExpr::constant(1)};
                    return Dims{(*a)[1], (*a)[0]};
                }
                if (!isa<nova::MatmulOp, nova::AddOp, nova::SubOp, nova::MulOp, nova::DivOp>(op)) return std::nullopt;
                Shape a = shapes[op->getOperand(0)], b = shapes[op->getOperand(1)];
                if (!a || !b) return std::nullopt;
                if (!isa<nova::MatmulOp>(op)) return broadcast(*a, *b);
                // (batch..., n, k) @ (batch..., k, m) is (batch..., n, m), the batch dimensions broadcast
                if (a->size() < 2 || b->size() < 2) return std::nullopt;
                Shape batch = broadcast(ArrayRef<SizeExpr>(*a).drop_back(2), ArrayRef<SizeExpr>(*b).drop_back(2));
                if (!batch) return std::nullopt;
                batch->push_back((*a)[a->size() - 2]);
                batch->push_back(b->back());
                return batch;
            }

            std::vector<Argument> arguments;
            nova::Symbols* symbols;  // null in a called function
            const Shapes* caller;
            llvm::DenseMap<Value, Shape> shapes;  // a value that is not here yet has had no tensor
            llvm::DenseMap<Operation*, std::unique_ptr<Shapes>> callees;
            bool changed = false;
    };

    // One reference held to a tensor; or, of kind 1, a full gradient ZeRO's stage 2 holds until it is scattered
    struct Held 
    {
        Value tensor;
        SizeExpr bytes;
        int kind = 0;
    };

    // One program point: the op there, and the references held
    struct Point
    {
        SizeExpr bytes;
        Operation* at;
        std::vector<Held> live;
    };

    // A function's peak: the points it may be at, none of them below another for every size, or why it cannot be told
    struct Peak
    {
        std::vector<Point> points;
        bool shared = false;  // two references may be to one tensor, so the peak may be less
        std::string unknown;  // empty when the peak is known
    };

    // The peak (docs/MEMORY_BUDGETS.md, 5.3), from the reference counting --nova-free-tensors adds: every tensor alive has a 
    // reference held to it, so the references held at a point, added up, are at least the memory in use there. A branch, a 
    // loop's body and a called function are each the same walk, on top of what is held outside. One iteration is enough: a
    // loop's body hands on as many references as it was given.
    //
    // The function's own tensor arguments are the caller's memory and are not counted.
    class PeakFinder
    {
        public:
            Peak run(Shapes& shapes)
            {
                // Under ZeRO (docs/DISTRIBUTED.md, P3), what main's ranks and stage shard
                if (auto main = shapes.f->getParentOfType<ModuleOp>().lookupSymbol<func::FuncOp>("main"))
                {
                    if (auto n = main->getAttrOfType<IntegerAttr>("nova.ranks")) ranks = n.getInt();
                    if (auto z = main->getAttrOfType<IntegerAttr>("nova.zero")) stage = z.getInt();
                }
                walk(shapes, shapes.f.getBody().front(), {});
                return std::move(peak);
            }

        private:
            void hold(Shapes& shapes, std::vector<Held>& live, Value v)
            {
                if (std::optional<SizeExpr> bytes = shapes.bytes(v)) live.push_back({v, *bytes});
                else if (peak.unknown.empty()) peak.unknown = where(v.getLoc()) + ": a tensor whose size is unknown";
            }

            void drop(std::vector<Held>& live, Value v, int kind = 0)
            {
                auto it = llvm::find_if(live, [&](const Held& h) { return h.tensor == v && h.kind == kind; });
                if (it != live.end()) live.erase(it);
            }

            // count tensors of v's size (kind 0), or one rank's share of each: the ring's longest, ceil(size / N)
            void holdShares(Shapes& shapes, std::vector<Held>& live, Value v, int count, bool shared)
            {
                std::optional<SizeExpr> bytes = shapes.bytes(v);
                if (!bytes)
                {
                    hold(shapes, live, v);  // says why
                    return;
                }
                SizeExpr each = *bytes;
                if (shared && ranks > 1)
                {
                    std::optional<int64_t> known = bytes->value();
                    if (!known)
                    {
                        if (peak.unknown.empty()) peak.unknown = where(v.getLoc()) + ": a sharded tensor whose size is unknown";
                        return;
                    }
                    int64_t elements = *known / 8;
                    each = SizeExpr::constant((elements + ranks - 1) / ranks * 8);
                }
                for (int k = 0; k < count; k++) live.push_back({v, each});
            }

            int64_t ranks = 1, stage = 0;

            // Through block's ops in order, with live held before it
            void walk(Shapes& shapes, Block& block, std::vector<Held> live)
            {
                if (!block.getParent()->hasOneBlock())
                {
                    peak.unknown = where(block.getParentOp()->getLoc()) + ": more than one block";
                }
                for (Operation& op : block)
                {
                    if (!peak.unknown.empty()) return;
                    if (auto release = dyn_cast<nova::ReleaseOp>(op))
                    {
                        drop(live, release.getTensor());
                        continue;
                    }
                    // A marked tensor's gradient, from the mark on: one more tensor of its size. It is freed with the 
                    // tensor, which this does not follow: a little more than the program needs, never less.
                    // So are Adam's two moments, if the tensor is ever given to adam_step: from the mark on, too, since
                    // a loop's next step has them from its first
                    // Under ZeRO, stage 1 holds a rank's share of Adam's moments, and stage 2 a share of the gradient too
                    // (its full gradient is held from the first nova.accumulate_grad to the sync, below)
                    if (auto mark = dyn_cast<nova::RequiresGradOp>(op))
                    {
                        Value w = mark.getTensor();
                        if (stage >= 3)  // the weight itself: a share from here (nova.shard_weight), gathered for each use
                        {
                            drop(live, w);
                            holdShares(shapes, live, w, 1, true);
                        }
                        holdShares(shapes, live, w, 1, stage >= 2);
                        if (llvm::any_of(w.getUsers(), [](Operation* u) { return isa<nova::AdamStepOp>(u); }))
                        {
                            holdShares(shapes, live, w, 2, stage >= 1);
                        }
                        continue;
                    }
                    if (auto add = dyn_cast<nova::AccumulateGradOp>(op); add && stage >= 2)
                    {
                        Value w = add.getTensor();
                        bool held = llvm::any_of(live, [&](const Held& h) { return h.tensor == w && h.kind == 1; });
                        if (!held)
                        {
                            if (std::optional<SizeExpr> bytes = shapes.bytes(w)) live.push_back({w, *bytes, 1});
                            else hold(shapes, live, w);
                        }
                    }
                    if (stage >= 2 && isa<nova::SyncGradsOp, nova::GradsWaitOp>(op))
                    {
                        for (Value w : op.getOperands()) drop(live, w, 1);
                    }
                    if (auto retain = dyn_cast<nova::RetainOp>(op))
                    {
                        hold(shapes, live, retain.getTensor());
                        peak.shared = true;
                        continue;
                    }
                    if (isa<scf::WhileOp, scf::ForOp>(op))  // it takes over the references it starts with
                    {
                        for (Value v : op.getOperands()) drop(live, v);
                    }
                    for (Region& region : op.getRegions())
                    {
                        for (Block& inner : region)
                        {
                            std::vector<Held> held = live;
                            for (Value v : inner.getArguments())
                            {
                                if (isTensor(v)) hold(shapes, held, v);
                            }
                            walk(shapes, inner, held);
                        }
                    }
                    if (auto call = dyn_cast<func::CallOp>(op))
                    {
                        if (Shapes* inside = shapes.callee(call)) walk(*inside, inside->f.getBody().front(), live);
                        else peak.unknown = where(op.getLoc()) + ": a call that cannot be followed (recursive, or not defined here)";
                    }
                    for (Value v : op.getResults())
                    {
                        if (isTensor(v) && !isa<arith::SelectOp>(op)) hold(shapes, live, v);  // a select is retained next
                    }
                    if (!peak.unknown.empty()) return;
                    Point p{SizeExpr::constant(0), &op, live};
                    for (const Held& h : live) p.bytes = p.bytes + h.bytes;
                    add(std::move(p));
                }
            }

            // Whether a is at least b whatever the sizes turn out to be: their difference is a known number, or a has
            // tensors of all of b's sizes (any others it has only add to it)
            static bool covers(const Point& a, const Point& b)
            {
                if (std::optional<int64_t> more = (a.bytes - b.bytes).value()) return *more >= 0;
                std::vector<Held> left = a.live;
                for (const Held& h : b.live)
                {
                    auto same = llvm::find_if(left, [&](const Held& l) { return l.bytes == h.bytes; });
                    if (same == left.end()) return false;
                    left.erase(same);
                }
                return true;
            }

            // Keeps p unless a point already kept covers it, and drops the points p covers. Of equal points, the first
            // stays.
            void add(Point p)
            {
                for (const Point& q : peak.points)
                {
                    if (covers(q, p)) return;
                }
                llvm::erase_if(peak.points, [&](const Point& q) { return covers(p, q); });
                peak.points.push_back(std::move(p));
            }

            Peak peak;
    };

    // "8*%arg0^2 bytes, at line 13 (alive: line 11, line 13)"
    void printPoint(llvm::raw_ostream& os, const Point& p, const nova::Symbols& symbols)
    {
        p.bytes.print(os, symbols);
        os << " bytes, at " << where(p.at->getLoc()) << " (alive: ";
        for (size_t i = 0; i < p.live.size(); i++) os << (i ? ", " : "") << where(p.live[i].tensor.getLoc());
        os << ")";
    }

    struct MemoryReport : PassWrapper<MemoryReport, OperationPass<ModuleOp>>
    {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MemoryReport)
        
        StringRef getArgument() const override { return "nova-memory-report"; }
        StringRef getDescription() const override { return "Print the tensors each function allocates, and their sizes"; }

        void runOnOperation() override
        {
            // A module pass, so functions report in order (a function pass may run them in parallel)
            for (auto f : getOperation().getOps<func::FuncOp>())
            {
                if (f.isExternal()) continue;
                nova::Symbols symbols(f);  // one function's unknowns, names as the IR prints them
                Shapes shapes(f, {}, &symbols, nullptr);
                SmallVector<std::string> lines;
                f.walk([&](Operation* op) {
                    for (Value v : allocated(op))
                    {
                        std::string line;
                        llvm::raw_string_ostream os(line);
                        os << "  " << where(op->getLoc()) << ": " << op->getName().getStringRef();
                        if (op->getParentOfType<LoopLikeOpInterface>()) os << " (in a loop)";
                        os << ": ";
                        if (std::optional<SizeExpr> size = shapes.bytes(v))
                        {
                            size->print(os, symbols);
                            os << " bytes";
                        }
                        else 
                        {
                            os << "size unknown";
                        }
                        lines.push_back(os.str());
                    }
                });
                Peak peak = PeakFinder().run(shapes);
                bool nothing = llvm::all_of(peak.points, [](const Point& p) { return p.bytes.value() == 0; });
                if (lines.empty() && peak.unknown.empty() && nothing) continue;
                llvm::errs() << "nova-memory @" << f.getSymName() << ": " << lines.size() << " tensor"
                             << (lines.size() == 1 ? "" : "s") << " allocated\n";
                for (const std::string& line : lines) llvm::errs() << line << "\n";

                llvm::errs() << "  peak: " << (peak.shared && peak.unknown.empty() ? "at most " : "");
                if (!peak.unknown.empty())
                {
                    llvm::errs() << "unknown, " << peak.unknown << "\n";
                }
                else if (peak.points.size() == 1)
                {
                    printPoint(llvm::errs(), peak.points[0], symbols);
                    llvm::errs() << "\n";
                }
                else
                {
                    llvm::errs() << "the largest of\n";
                    for (const Point& p : peak.points)
                    {
                        llvm::errs() << "    ";
                        printPoint(llvm::errs(), p, symbols);
                        llvm::errs() << "\n";
                    }
                }
            }
        }
    };

    // "320000 bytes (312.5 KiB)"
    std::string amount(int64_t bytes)
    {
        std::string out = std::to_string(bytes) + " bytes";
        if (bytes < 1024) return out;
        const char* units[] = {"KiB", "MiB", "GiB", "TiB", "PiB", "EiB"};
        double n = bytes / 1024.0;
        int unit = 0;
        for (; n >= 1024; n /= 1024) unit++;
        llvm::raw_string_ostream(out) << llvm::format(" (%.1f %s)", n, units[unit]);
        return out;
    } 

    // The notes on the largest tensors alive at p, which is over a budget: three at most, and all of known size
    void noteTensors(InFlightDiagnostic& error, Point& p)
    {
        llvm::stable_sort(p.live, [](const Held& a, const Held& b) { return *a.bytes.value() > *b.bytes.value(); });
        for (const Held& h : ArrayRef<Held>(p.live).take_front(3))
        {
            error.attachNote(h.tensor.getLoc()) << amount(*h.bytes.value()) << " of it is this tensor";
        }
    }

    // The most qubits whose state fits in bytes
    int64_t qubitsWithin(int64_t bytes)
    {
        int64_t n = 0;
        while (n < 58 && stateBytes(n + 1) <= bytes) n++;
        return n;
    }

    // Whether the program fits a budget (docs/MEMORY_BUDGETS.md, 5.4 and 6): an error where it can need more, and a 
    // warning where the compiler cannot tell. Only main is checked: its peak has in it every function it calls.
    //
    // The quantum state counts too. The runtime never frees a qubit, so the state of all the qubits main allocates, 
    // added to the tensors' peak, is never less than the memory in use. (With --hardware, the qubits are atoms by the 
    // time this runs, and are not counted.)
    struct MemoryBudget : PassWrapper<MemoryBudget, OperationPass<ModuleOp>>
    {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MemoryBudget)

        explicit MemoryBudget(int64_t budget) : budget(budget) {}

        void runOnOperation() override
        {
            auto main = getOperation().lookupSymbol<func::FuncOp>("main");
            if (!main || main.isExternal()) return;
            nova::Symbols symbols(main);
            Shapes shapes(main, {}, &symbols, nullptr);
            Peak peak = PeakFinder().run(shapes);

            qnova::QubitCount qubits = qnova::countQubits(main, qubitsWithin(budget));
            if (qubits.over) return tooManyQubits(*qubits.over, qubits.most);
            int64_t n = qubits.most.value_or(0);  // unknown: at least none, which is enough for an error

            // A point over the budget is an error even when the rest of the program cannot be told
            for (Point& p : peak.points)
            {
                std::optional<int64_t> bytes = p.bytes.value();
                if (bytes && *bytes > budget - stateBytes(n)) return tooMuch(p, *bytes, n);
            }
            for (const Point& p : peak.points)
            {
                if (p.bytes.value()) continue;
                return cannotTell(p.at->getLoc(), "the memory needed here depends on sizes known only when it runs");
            }
            if (!peak.unknown.empty()) return cannotTell(main.getLoc(), peak.unknown);
            if (!qubits.most) cannotTell(main.getLoc(), "the qubits it allocates are not known (a loop with an unknown " 
                                                        "trip count, or recursion)");    
        }

        void cannotTell(Location loc, StringRef why)
        {
            emitWarning(loc) << "cannot tell whether the program fits its budget of " << amount(budget) << ": " << why;
        }

        // The error, with the largest tensors alive at that point, and the state of the qubits
        void tooMuch(Point& p, int64_t bytes, int64_t qubits)
        {
            int64_t state = stateBytes(qubits);
            int64_t total = bytes > INT64_MAX - state ? INT64_MAX : bytes + state;
            InFlightDiagnostic error = emitError(p.at->getLoc()) << "the program can need " << amount(total)
                                                                 << " here, over its budget of " << amount(budget);
            if (qubits) error.attachNote() << amount(state) << " of it is the state of " << qubits << " qubits";
            noteTensors(error, p);
            signalPassFailure();
        } 

        // The error where the qubits alone are more than the budget holds, at the op that takes them past it
        void tooManyQubits(Location loc, std::optional<int64_t> qubits)
        {
            InFlightDiagnostic error = emitError(loc) << "the program can use ";
            if (qubits) error << *qubits << " qubits, whose state is " << amount(stateBytes(*qubits));
            else error << "more than " << qubitsWithin(budget) << " qubits, whose state is more than "    
                       << amount(stateBytes(qubitsWithin(budget)));
            error << ", over its budget of " << amount(budget);
            signalPassFailure();
        }

        int64_t budget;
    };

    // Making a program fit its budget by making tensors again instead of holding them (docs/MEMORY_BUDGETS.md, 5.5; M2
    // part 8). A tensor held across a point over the budget, and not used there, is split in two: the tensor is released
    // after its last use before the point, and the op that made it runs again just before its first use after it. Or,
    // when nothing uses it before the point, its op simply moves down to that use. No point then holds more than before,
    // and the point over the budget holds the tensor's bytes less.
    //
    // A second run makes the same tensor only if what the op reads is the same, so:
    //  - the op makes its result from its operands alone (recomputable, below);
    //  - each tensor it reads still has its reference where it runs again, and nothing writes to it in between;
    //  - nothing writes to the tensor itself, shares it (a select or a retain) or reads its gradient.
    //
    // Greedy, one split at a time: at the first point over the budget, a move (it costs nothing) before a recomputation,
    // then the largest tensor. Each split lowers the points it spans and raises none, so the rounds end. What still does
    // not fit is left as it is, for the budget's error.

    // Whether op's result depends only on its operands, so running it again makes the same tensor
    bool recomputable(Operation* op)
    {
        return isa<nova::ZerosOp, nova::OnesOp, nova::AddOp, nova::SubOp, nova::MulOp, nova::DivOp, nova::ScaleOp,
                   nova::AddScalarOp, nova::MatmulOp, nova::TransposeOp, nova::ReluOp, nova::SigmoidOp, nova::TanhOp,
                   nova::SumRowsOp, nova::SliceRowsOp>(op);
    }

    // Whether op, or an op inside it, may change what tensor v holds. An op that says nothing of its effects, such as a
    // call, may.
    bool writes(Operation* op, Value v)
    {
        WalkResult result = op->walk([&](Operation* inner) {
            if (!llvm::is_contained(inner->getOperands(), v)) return WalkResult::advance();
            if (isa<nova::RetainOp, nova::ReleaseOp, nova::PrintOp>(inner)) return WalkResult::advance();
            auto effects = dyn_cast<MemoryEffectOpInterface>(inner);
            if (!effects) return WalkResult::interrupt();
            SmallVector<MemoryEffects::EffectInstance> list;
            effects.getEffectsOnValue(v, list);
            bool write = llvm::any_of(list, [](MemoryEffects::EffectInstance& e) {
                return isa<MemoryEffects::Write>(e.getEffect());
            });
            return write ? WalkResult::interrupt() : WalkResult::advance();
        });
        return result.wasInterrupted();
    }

    // Whether tensor v still has its reference where op runs: nothing that gives it up (a release, or handing it over)
    // comes before op in op's block. A function's arguments are never given up.
    bool alive(Value v, Operation* op)
    {
        for (Operation* user : v.getUsers())
        {
            if (isa<arith::SelectOp>(user)) return false;  // shared: a write through the other name is not seen here
            if (!isa<nova::ReleaseOp, func::ReturnOp, scf::YieldOp, scf::ConditionOp, scf::WhileOp, scf::ForOp>(user))
            {
                continue;
            }
            Operation* in = op->getBlock()->findAncestorOpInBlock(*user);
            if (in && in->isBeforeInBlock(op)) return false;
        }
        return true;
    }

    // One tensor split in two
    struct Split
    {
        Operation* def;         // the op that makes it
        Operation* lastBefore;  // its last use before the point, in def's block; none when the op moves instead
        Operation* firstAfter;  // its first use after the point
        Operation* point;       // the point, or the op in def's block that holds it
        int64_t bytes;
    };

    // How h, held at at, can be split, if it can
    std::optional<Split> splitAt(const Held& h, Operation* at)
    {
        Value v = h.tensor;
        Operation* def = v.getDefiningOp();
        std::optional<int64_t> bytes = h.bytes.value();
        if (!def || !bytes || !recomputable(def)) return std::nullopt;
        Block* block = def->getBlock();
        Operation* point = block->findAncestorOpInBlock(*at);
        if (!point || !def->isBeforeInBlock(point)) return std::nullopt;

        Split s{def, nullptr, nullptr, point, *bytes};
        int releases = 0;
        for (Operation* user : v.getUsers())
        {
            if (isa<nova::RetainOp, arith::SelectOp, nova::GradOp>(user) || writes(user, v)) return std::nullopt;
            if (isa<nova::ReleaseOp>(user) && user->getBlock() == block)
            {
                releases++;
                continue;
            }
            Operation* in = block->findAncestorOpInBlock(*user);
            if (!in || in == point) return std::nullopt;  // used at the point: it has to be held there
            if (in->isBeforeInBlock(point))
            {
                if (!s.lastBefore || s.lastBefore->isBeforeInBlock(in)) s.lastBefore = in;
            }
            else if (!s.firstAfter || in->isBeforeInBlock(s.firstAfter))
            {
                s.firstAfter = in;
            }
        }
        if (releases != 1 || !s.firstAfter) return std::nullopt;

        // What def reads, the same where it runs again
        for (Value operand : def->getOperands())
        {
            if (!isTensor(operand)) continue;
            if (!alive(operand, s.firstAfter)) return std::nullopt;
            for (Operation* op = def->getNextNode(); op != s.firstAfter; op = op->getNextNode())
            {
                if (writes(op, operand)) return std::nullopt;
            }
        }
        return s;
    }

    // Of two splits, the one to make first: a move costs nothing; then the larger tensor; then a cheap op over a matmul
    bool better(const Split& a, const Split& b)
    {
        if (!a.lastBefore != !b.lastBefore) return !a.lastBefore;
        if (a.bytes != b.bytes) return a.bytes > b.bytes;
        return !isa<nova::MatmulOp>(a.def) && isa<nova::MatmulOp>(b.def);
    }

    struct Recompute : PassWrapper<Recompute, OperationPass<ModuleOp>>
    {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Recompute)

        Recompute() = default;
        Recompute(const Recompute& other) : PassWrapper(other) {}
        explicit Recompute(int64_t bytes) { budget = bytes; }

        StringRef getArgument() const override { return "nova-recompute"; }
        StringRef getDescription() const override
        {
            return "Make tensors again instead of holding them, where the program can need more than its budget";
        }

        void runOnOperation() override
        {
            auto main = getOperation().lookupSymbol<func::FuncOp>("main");
            if (!main || main.isExternal() || budget < 0) return;
            while (true)
            {
                nova::Symbols symbols(main);
                Shapes shapes(main, {}, &symbols, nullptr);
                Peak peak = PeakFinder().run(shapes);
                std::optional<Split> best;
                for (Point& p : peak.points)
                {
                    std::optional<int64_t> bytes = p.bytes.value();
                    if (!bytes || *bytes <= budget) continue;
                    for (const Held& h : p.live)
                    {
                        std::optional<Split> s = splitAt(h, p.at);
                        if (s && (!best || better(*s, *best))) best = s;
                    }
                    if (best) break;
                }
                if (!best) return;
                apply(*best);
            }
        }

        // Splits the tensor, and says where it is made again
        void apply(const Split& s)
        {
            Value v = s.def->getResult(0);
            std::string what = where(s.def->getLoc()) + ", " + amount(s.bytes) + ",";
            if (!s.lastBefore)
            {
                s.def->moveBefore(s.firstAfter);
                emitRemark(s.firstAfter->getLoc()) << "the tensor of " << what << " is made here, where it is first used, "
                                                   << "so it is not held at " << where(s.point->getLoc());
                return;
            }
            OpBuilder builder(s.firstAfter);
            Operation* copy = builder.clone(*s.def);
            Block* block = s.def->getBlock();
            v.replaceUsesWithIf(copy->getResult(0), [&](OpOperand& use) {
                Operation* in = block->findAncestorOpInBlock(*use.getOwner());
                return in && !in->isBeforeInBlock(s.firstAfter);
            });
            builder.setInsertionPointAfter(s.lastBefore);
            builder.create<nova::ReleaseOp>(v.getLoc(), v);
            emitRemark(s.firstAfter->getLoc()) << "the tensor of " << what << " is made again here, so it is not "
                                               << "held at " << where(s.point->getLoc());
        }

        Option<int64_t> budget{*this, "budget", llvm::cl::desc("The most bytes the program's tensors may need"),
                               llvm::cl::init(-1)};
    };

    // Micro-batching (docs/MEMORY_BUDGETS.md, 5.5; M2 part 9). A training step whose loss adds up its batch's rows
    // has the same gradients when the rows are taken a few at a time: each micro-batch runs forward and backward on its
    // own rows, and backward adds its gradients to those before. Only one micro-batch's tensors are alive at once, so a
    // step too big for its budget can fit, with no arithmetic added but the ops on the weights alone, which run again
    // for each micro-batch. It is loop tiling, the tile read off the peak's formula:
    //  - on a copy, each step that can be split is split into micro-batches of b rows, b a symbol of its own, so the
    //    peak is a formula in the b's; the largest b's that fit the budget are read off it;
    //  - the program is then split with those: a loop over the micro-batches of b rows, and a smaller last one when b
    //    does not divide the rows.
    //
    // A step can be split when its rows stay apart all the way to the loss, so that its gradient is their gradients'
    // sum:
    //  - its data are the tensors it reads with a row per example, none of them marked by requires_grad;
    //  - each op from the data to the loss keeps the rows apart: a matmul with the data on its left, + - * / with
    //    other data or a 1 x n row, a number, an activation. A transpose, or data on a matmul's right, mixes them;
    //  - the loss is a tensor of rows, its rows' sum (tensor_sum_rows) or their mean (mse_loss), whose micro-batches
    //    are weighted by their share of the rows. Only a mean may be used after backward: the weighted sum is it;
    //  - nothing writes to what the step reads before its backward, and no backward comes after it in its block (the
    //    interpreter's next one would take in ops from before this one).

    // One training step that can be split
    struct Step
    {
        nova::BackwardOp backward;
        SmallVector<Operation*> ops;  // the ops its loss is made by, in order
        llvm::SetVector<Value> data;  // the tensors with a row per example
        int64_t rows;                 // the batch's
        bool mean;                    // the loss is mse_loss
    };

    // The training step that ends at backward, if it can be split
    std::optional<Step> splittable(nova::BackwardOp backward, const Shapes& shapes)
    {
        Block* block = backward->getBlock();
        for (Operation* op = backward->getNextNode(); op; op = op->getNextNode())
        {
            bool later = op->walk([](nova::BackwardOp) { return WalkResult::interrupt(); }).wasInterrupted();
            if (later) return std::nullopt;
        }
        Operation* first = &block->front();  // the step's first op: the one after the backward before
        for (Operation* op = backward->getPrevNode(); op; op = op->getPrevNode())
        {
            if (!isa<nova::BackwardOp>(op)) continue;
            first = op->getNextNode();
            break;
        }

        // The ops the loss is made by, back to the tensors made before the step, or by ops that are not differentiated
        Value loss = backward.getLoss();
        llvm::SmallPtrSet<Operation*, 16> in;
        llvm::SetVector<Value> leaves;
        SmallVector<Value> work{loss};
        while (!work.empty())
        {
            Value v = work.pop_back_val();
            Operation* def = v.getDefiningOp();
            bool inStep = def && def->getBlock() == block && !def->isBeforeInBlock(first);
            if (!inStep || !isa<nova::AddOp, nova::SubOp, nova::MulOp, nova::DivOp, nova::ScaleOp, nova::AddScalarOp,
                                nova::MatmulOp, nova::TransposeOp, nova::ReluOp, nova::SigmoidOp, nova::TanhOp,
                                nova::SumRowsOp, nova::MseLossOp>(def))
            {
                leaves.insert(v);
                continue;
            }
            if (!in.insert(def).second) continue;
            for (Value o : def->getOperands())
            {
                if (isTensor(o)) work.push_back(o);
            }
        }
        Operation* def = loss.getDefiningOp();
        if (!in.contains(def)) return std::nullopt;
        Step step{backward, {}, {}, 0, isa<nova::MseLossOp>(def)};
        for (Operation* op = first; op != backward.getOperation(); op = op->getNextNode())
        {
            if (in.contains(op)) step.ops.push_back(op);
        }

        // Its tensors are used by it alone; the loss also by backward, and after it if it is a mean
        for (Operation* op : step.ops)
        {
            for (Operation* user : op->getResult(0).getUsers())
            {
                if (in.contains(user) || user == backward.getOperation()) continue;
                Operation* at = block->findAncestorOpInBlock(*user);
                if (op != def || !step.mean || !at || !backward->isBeforeInBlock(at)) return std::nullopt;
            }
        }

        // The batch's rows: the loss's, or those of what it sums or averages
        auto rowsOf = [&](Value v) -> std::optional<int64_t> {
            Shape s = shapes.shape(v);
            if (!s || s->size() != 2) return std::nullopt;
            return (*s)[0].value();
        };
        std::optional<int64_t> rows = rowsOf(isa<nova::SumRowsOp, nova::MseLossOp>(def) ? def->getOperand(0) : loss);
        if (!rows || *rows < 2) return std::nullopt;
        step.rows = *rows;

        // Which tensors have a row per example: the data, and what the ops make of them
        llvm::DenseSet<Value> batched;
        for (Value leaf : leaves)
        {
            if (rowsOf(leaf) != step.rows) continue;
            if (llvm::any_of(leaf.getUsers(), [](Operation* u) { return isa<nova::RequiresGradOp>(u); }))
            {
                return std::nullopt;  // a weight with a row per example
            }
            batched.insert(leaf);
            step.data.insert(leaf);
        }
        for (Operation* op : step.ops)
        {
            auto has = [&](Value v) { return batched.contains(v); };
            bool rowwise = false;
            if (isa<nova::MatmulOp>(op))
            {
                if (has(op->getOperand(1))) return std::nullopt;
                rowwise = has(op->getOperand(0));
            }
            else if (isa<nova::AddOp, nova::SubOp, nova::MulOp, nova::DivOp>(op))
            {
                rowwise = has(op->getOperand(0)) || has(op->getOperand(1));
                for (Value v : op->getOperands())
                {
                    if (rowwise && !has(v) && rowsOf(v) != 1) return std::nullopt;
                }
            }
            else if (isa<nova::TransposeOp, nova::SumRowsOp, nova::MseLossOp>(op))
            {
                bool any = llvm::any_of(op->getOperands(), has);
                if (any && op != def) return std::nullopt;  // they mix the rows, unless they make the loss
            }
            else
            {
                rowwise = has(op->getOperand(0));  // a number's ops, activations
            }
            if (!rowwise) continue;
            if (rowsOf(op->getResult(0)) != step.rows) return std::nullopt;
            batched.insert(op->getResult(0));
        }
        if (isa<nova::TransposeOp>(def)) return std::nullopt;
        if (!llvm::all_of(isa<nova::SumRowsOp, nova::MseLossOp>(def) ? def->getOperands() : ValueRange(loss),
                          [&](Value v) { return batched.contains(v); }))
        {
            return std::nullopt;
        }

        // What it reads is the same at its backward
        for (Operation* op = step.ops.front(); op != backward.getOperation(); op = op->getNextNode())
        {
            if (in.contains(op)) continue;
            if (llvm::any_of(leaves, [&](Value leaf) { return writes(op, leaf); })) return std::nullopt;
        }
        return step;
    }

    // Splits step into micro-batches of size rows: a loop over them up to row end, then, when tail, one of the rows
    // from end on. A loss used after backward is the micro-batches' losses, added up.
    void split(const Step& step, Value size, Value end, bool tail)
    {
        nova::BackwardOp backward = step.backward;
        Value loss = backward.getLoss();
        Location loc = backward.getLoc();
        Type type = loss.getType(), element = cast<nova::TensorType>(type).getElementType();
        OpBuilder b(backward);
        auto index = [&](int64_t i) { return b.create<arith::ConstantIndexOp>(loc, i).getResult(); };
        Value total;
        if (llvm::any_of(loss.getUsers(), [&](Operation* u) { return u != backward.getOperation(); }))
        {
            total = b.create<nova::ZerosOp>(loc, type, ValueRange{index(1), index(1)});
        }

        // One micro-batch: rows from to to of each data tensor, the step's ops on them, and backward
        auto micro = [&](Value from, Value to) {
            IRMapping map;
            for (Value d : step.data) map.map(d, b.create<nova::SliceRowsOp>(loc, type, d, from, to).getResult());
            for (Operation* op : step.ops) b.clone(*op, map);
            Value part = map.lookup(loss);
            if (step.mean)  // the mean of all the rows is the micro-batches' means, each times its share of the rows
            {
                Value count = b.create<arith::IndexCastOp>(loc, b.getI64Type(), b.create<arith::SubIOp>(loc, to, from));
                Value all = b.create<arith::ConstantOp>(loc, b.getFloatAttr(element, double(step.rows)));
                Value share = b.create<arith::DivFOp>(loc, b.create<arith::SIToFPOp>(loc, element, count), all);
                part = b.create<nova::ScaleOp>(loc, type, part, share);
            }
            b.create<nova::BackwardOp>(loc, part);
            if (!total) return;
            Value zero = index(0);
            Value sum = b.create<arith::AddFOp>(loc, b.create<nova::GetOp>(loc, element, total, ValueRange{zero, zero}),
                                                b.create<nova::GetOp>(loc, element, part, ValueRange{zero, zero}));
            b.create<nova::SetOp>(loc, sum, total, ValueRange{zero, zero});
        };
        auto loop = b.create<scf::ForOp>(loc, index(0), end, size);
        {
            OpBuilder::InsertionGuard inside(b);
            b.setInsertionPoint(loop.getBody()->getTerminator());
            Value from = loop.getInductionVar();
            micro(from, b.create<arith::AddIOp>(loc, from, size));
        }
        if (tail) micro(end, index(step.rows));
        if (total) loss.replaceUsesWithIf(total, [&](OpOperand& use) { return use.getOwner() != backward; });
        backward.erase();
        for (Operation* op : llvm::reverse(step.ops)) op->erase();
    }

    struct MicroBatch : PassWrapper<MicroBatch, OperationPass<ModuleOp>>
    {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MicroBatch)

        MicroBatch() = default;
        MicroBatch(const MicroBatch& other) : PassWrapper(other) {}
        explicit MicroBatch(int64_t bytes) { budget = bytes; }

        StringRef getArgument() const override { return "nova-micro-batch"; }
        StringRef getDescription() const override
        {
            return "Split training steps into micro-batches, where the program can need more than its budget";
        }
        void getDependentDialects(DialectRegistry& registry) const override
        {
            registry.insert<arith::ArithDialect, scf::SCFDialect>();
        }

        void runOnOperation() override
        {
            ModuleOp module = getOperation();
            auto main = module.lookupSymbol<func::FuncOp>("main");
            if (!main || main.isExternal() || budget < 0) return;

            // Nothing to do when it fits as it is
            OwningOpRef<ModuleOp> as = module.clone();
            if (fits(*as)) return;

            // The steps that can be split, in the program and in a copy
            SmallVector<nova::BackwardOp> backwards;
            main.walk([&](nova::BackwardOp b) { backwards.push_back(b); });
            nova::Symbols symbols(main);
            Shapes shapes(main, {}, &symbols, nullptr);
            SmallVector<std::pair<size_t, Step>> steps;
            for (size_t k = 0; k < backwards.size(); k++)
            {
                if (std::optional<Step> s = splittable(backwards[k], shapes)) steps.push_back({k, *s});
            }
            if (steps.empty()) return;

            // The copy split into micro-batches of b rows, each step's b an argument of main: a symbol
            OwningOpRef<ModuleOp> copy = module.clone();
            auto f = copy->lookupSymbol<func::FuncOp>("main");
            SmallVector<nova::BackwardOp> copied;
            f.walk([&](nova::BackwardOp b) { copied.push_back(b); });
            nova::Symbols copySymbols(f);
            Shapes copyShapes(f, {}, &copySymbols, nullptr);
            SmallVector<Step> copySteps;
            for (auto& [k, s] : steps)
            {
                std::optional<Step> c = splittable(copied[k], copyShapes);
                if (!c) return;
                copySteps.push_back(*c);
            }
            SmallVector<Value> sizes;
            for (Step& c : copySteps)
            {
                unsigned at = f.getNumArguments();
                (void)f.insertArgument(at, IndexType::get(&getContext()), {}, f.getLoc());
                OpBuilder b(c.backward);
                split(c, f.getArgument(at), b.create<arith::ConstantIndexOp>(f.getLoc(), c.rows), false);
                sizes.push_back(f.getArgument(at));
            }

            // The largest sizes that fit: at the first point over the budget, the first step whose size matters there
            // takes the largest that brings it under, or 1; until none is over, or none of the sizes helps
            std::map<int, int64_t> values;
            std::vector<SizeExpr> points;
            if (!peak(*copy, sizes, points)) return;
            for (size_t k = 0; k < steps.size(); k++) values[symbolOf(k)] = steps[k].second.rows;
            while (true)
            {
                const SizeExpr* over = nullptr;
                for (const SizeExpr& p : points)
                {
                    std::optional<int64_t> bytes = p.evaluate(values);
                    if (!bytes) return;  // a size other than the micro-batches'
                    if (*bytes > budget)
                    {
                        over = &p;
                        break;
                    }
                }
                if (!over || !lower(*over, values)) break;
            }

            // The program split with them
            for (size_t k = 0; k < steps.size(); k++)
            {
                Step& s = steps[k].second;
                int64_t size = values[symbolOf(k)];
                if (size >= s.rows) continue;
                OpBuilder b(s.backward);
                Location loc = s.backward.getLoc();
                int64_t whole = s.rows / size * size;
                int64_t most = 0;
                for (const SizeExpr& p : points) most = std::max(most, *p.evaluate(values));
                emitRemark(loc) << "backward runs on micro-batches of " << size << " of the batch's " << s.rows
                                << " rows, one after another, adding up their gradients, so the program can need "
                                << amount(most);
                split(s, b.create<arith::ConstantIndexOp>(loc, size), b.create<arith::ConstantIndexOp>(loc, whole),
                      whole < s.rows);
            }
        }

        // Whether m, prepared as the budget sees it, needs no more than the budget
        bool fits(ModuleOp m)
        {
            std::vector<SizeExpr> points;
            if (!peak(m, {}, points)) return false;
            return llvm::all_of(points, [&](const SizeExpr& p) {
                std::optional<int64_t> bytes = p.value();
                return bytes && *bytes <= budget;
            });
        }

        // The bytes at each point of m's peak, after the passes the budget runs first, with the symbols the arguments
        // sizes are (symbols, in order); false if the peak cannot be told
        bool peak(ModuleOp m, ArrayRef<Value> sizes, std::vector<SizeExpr>& points)
        {
            ScopedDiagnosticHandler quiet(&getContext(), [](Diagnostic&) { return success(); });  // a copy's errors
            PassManager pm(&getContext(), ModuleOp::getOperationName());
            nova::prepareForMemoryPasses(pm);
            if (failed(pm.run(m))) return false;
            auto f = m.lookupSymbol<func::FuncOp>("main");
            nova::Symbols symbols(f);
            Shapes shapes(f, {}, &symbols, nullptr);
            Peak found = PeakFinder().run(shapes);
            if (!found.unknown.empty()) return false;
            ids.clear();
            for (Value v : sizes) ids.push_back(symbols.id(v));
            for (const Point& p : found.points) points.push_back(p.bytes);
            return true;
        }

        int symbolOf(size_t k) const { return ids[k]; }

        // Lowers a size that over depends on, to the largest that brings it within the budget, or to 1; false if none
        // of them changes it
        bool lower(const SizeExpr& over, std::map<int, int64_t>& values)
        {
            for (int id : ids)
            {
                int64_t& size = values[id];
                auto at = [&](int64_t b) {
                    std::map<int, int64_t> with = values;
                    with[id] = b;
                    return *over.evaluate(with);
                };
                if (size <= 1 || at(1) >= at(size)) continue;
                int64_t lo = 1, hi = size - 1;  // the bytes grow with the size: the largest within the budget
                while (lo < hi)
                {
                    int64_t mid = lo + (hi - lo + 1) / 2;
                    if (at(mid) <= budget) lo = mid;
                    else hi = mid - 1;
                }
                size = lo;
                return true;
            }
            return false;
        }

        std::vector<int> ids;  // each step's size's symbol, in the copy
        Option<int64_t> budget{*this, "budget", llvm::cl::desc("The most bytes the program's tensors may need"),
                               llvm::cl::init(-1)};
    };

    // Each function's own budget, @memory(80 GiB) (docs/MEMORY_BUDGETS.md, 5.4): the most memory it may make while it
    // runs. Its tensor arguments are its caller's memory, not its own, as in its peak. A function is checked at each call
    // main makes of it, directly or through other functions, with that call's sizes; one main never calls (main itself,
    // or one only a call that cannot be followed reaches) is checked on its own, in its parameters' sizes. One error or
    // warning per function at most: the first. Tensors only: a function's qubits are the program's (--memory-budget).
    struct FunctionBudgets : PassWrapper<FunctionBudgets, OperationPass<ModuleOp>>
    {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FunctionBudgets)

        StringRef getArgument() const override { return "nova-function-budgets"; }
        StringRef getDescription() const override
        {
            return "An error where a function can need more memory than its @memory budget";
        }

        void runOnOperation() override
        {
            // Every call that can be followed from main, with its analysis
            SmallVector<std::pair<func::CallOp, Shapes*>> calls;
            auto main = getOperation().lookupSymbol<func::FuncOp>("main");
            std::optional<nova::Symbols> mainSymbols;
            std::optional<Shapes> top;
            if (main && !main.isExternal())
            {
                mainSymbols.emplace(main);
                top.emplace(main, ArrayRef<Argument>{}, &*mainSymbols, nullptr);
                collect(*top, calls);
            }
            for (auto f : getOperation().getOps<func::FuncOp>())
            {
                auto budget = f->getAttrOfType<IntegerAttr>("nova.memory");
                if (!budget || f.isExternal()) continue;
                bool called = false;
                for (auto [call, shapes] : calls)
                {
                    if (shapes->f != f) continue;
                    called = true;
                    if (check(f, budget.getInt(), *shapes, call)) break;
                }
                if (called) continue;
                nova::Symbols symbols(f);
                Shapes shapes(f, {}, &symbols, nullptr);
                check(f, budget.getInt(), shapes, nullptr);
            }
        }

        // The calls in shapes' function, and in the functions they call, that can be followed
        static void collect(Shapes& shapes, SmallVector<std::pair<func::CallOp, Shapes*>>& calls)
        {
            shapes.f.walk([&](func::CallOp call) {
                Shapes* inside = shapes.callee(call);
                if (!inside) return;
                calls.push_back({call, inside});
                collect(*inside, calls);
            });
        }

        // Whether f, in shapes (in call, if there is one), can need more than budget or cannot be told: an error or a
        // warning, the one f gets
        bool check(func::FuncOp f, int64_t budget, Shapes& shapes, func::CallOp call)
        {
            Peak peak = PeakFinder().run(shapes);
            std::string name = "'" + f.getSymName().str() + "'";
            for (Point& p : peak.points)
            {
                std::optional<int64_t> bytes = p.bytes.value();
                if (!bytes || *bytes <= budget) continue;
                InFlightDiagnostic error = emitError(p.at->getLoc()) << name << " can need " << amount(*bytes)
                                                                     << " here, over its budget of " << amount(budget);
                if (call) error.attachNote(call.getLoc()) << "in this call of " << name;
                noteTensors(error, p);
                signalPassFailure();
                return true;
            }
            std::string why = peak.unknown;
            Location at = call ? call.getLoc() : f.getLoc();
            for (const Point& p : peak.points)
            {
                if (!why.empty()) break;
                if (p.bytes.value()) continue;
                why = "the memory needed depends on sizes known only when it runs";
                if (!call) at = p.at->getLoc();
            }
            if (why.empty()) return false;
            emitWarning(at) << "cannot tell whether " << name << " fits its budget of " << amount(budget)
                            << (call ? " in this call: " : ": ") << why;
            return true;
        }
    };

    // Under ranks, only rank 0 prints: each print goes inside scf.if (nova.rank == 0)
    void onlyRankZeroPrints(ModuleOp module)
    {
        SmallVector<Operation*> prints;
        module.walk([&](Operation* op) {
            if (isa<nova::PrintOp, nova::PrintTextOp, nova::NewlineOp>(op)) prints.push_back(op);
        });
        for (Operation* print : prints)
        {
            OpBuilder b(print);
            Location loc = print->getLoc();
            Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
            Value first = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, b.create<nova::RankOp>(loc), zero);
            auto only = b.create<scf::IfOp>(loc, first, /*withElseRegion=*/false);
            print->moveBefore(only.thenBlock()->getTerminator());
        }
    }

    // Data parallelism (docs/DISTRIBUTED.md, P2). The program runs as N ranks, every one the whole of main, and each
    // training step that micro-batching could split (splittable, above) is split across them instead: rank r takes
    // rows r * k to (r + 1) * k of the step's data, k = rows / N, and runs the step's ops and backward on them. Its
    // gradients are then its rows' share, so their sum over the ranks is the whole batch's gradient: after the 
    // backward, nova.sync_grads sums each weight's gradient over the ranks, and every rank takes the same step. A 
    // loss that is a mean is scaled by k / rows first, as a micro-batch's is, and a loss used after backward is
    // summed over the ranks too (nova.all_reduce). Only rank 0 prints.
    //
    // The ranks must meet at every collective, in the same order: they do, since each runs the same program on the 
    // same numbers, but for its rows, until the loss and gradients are summed.
    struct DataParallel : PassWrapper<DataParallel, OperationPass<ModuleOp>>
    {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DataParallel)

        DataParallel() = default;
        DataParallel(const DataParallel& other) : PassWrapper(other) {}
        explicit DataParallel(int64_t n) { ranks = n; }

        StringRef getArgument() const override { return "nova-data-parallel"; }
        StringRef getDescription() const override
        {
            return "Split each training step's rows across ranks, summing the gradients over them";
        }
        void getDependentDialects(DialectRegistry& registry) const override
        {
            registry.insert<arith::ArithDialect, scf::SCFDialect>();
        }

        void runOnOperation() override
        {
            ModuleOp module = getOperation();
            auto main = module.lookupSymbol<func::FuncOp>("main");
            if (!main || main.isExternal() || ranks < 2) return;

            SmallVector<nova::BackwardOp> backwards;
            main.walk([&](nova::BackwardOp b) { backwards.push_back(b); });
            if (backwards.empty())
            {
                main.emitError() << "data parallelism splits training steps across ranks, and main has no backward";
                return signalPassFailure();
            }
            nova::Symbols symbols(main);
            Shapes shapes(main, {}, &symbols, nullptr);
            SmallVector<Step> steps;
            for (nova::BackwardOp b : backwards)
            {
                std::optional<Step> s = splittable(b, shapes);
                if (!s)
                {
                    b.emitError() << "this training step cannot be split across ranks: its loss must add up, or "
                                     "average, rows that stay apart from its data to the loss";
                    return signalPassFailure();
                }
                if (s->rows % ranks != 0)
                {
                    b.emitError() << "the batch's " << s->rows << " rows do not split evenly over " << int64_t(ranks)
                                  << " ranks";
                    return signalPassFailure();
                }
                steps.push_back(*s);
            }
            for (const Step& s : steps) shard(s);

            onlyRankZeroPrints(module);
            main->setAttr("nova.ranks", OpBuilder(main).getI64IntegerAttr(ranks));
        }

        // The step on this rank's rows, then its gradients summed over the ranks
        void shard(const Step& step)
        {
            nova::BackwardOp backward = step.backward;
            Value loss = backward.getLoss();
            Location loc = backward.getLoc();
            Type type = loss.getType(), element = cast<nova::TensorType>(type).getElementType();
            OpBuilder b(backward);
            int64_t share = step.rows / ranks;
            Value size = b.create<arith::ConstantIndexOp>(loc, share);
            Value from = b.create<arith::MulIOp>(loc, b.create<nova::RankOp>(loc), size);
            Value to = b.create<arith::AddIOp>(loc, from, size);

            IRMapping map;
            for (Value d : step.data) map.map(d, b.create<nova::SliceRowsOp>(loc, type, d, from, to).getResult());
            for (Operation* op : step.ops) b.clone(*op, map);
            Value part = map.lookup(loss);
            if (step.mean)  // the  mean of all the rows is the sum of each rank's mean times its share of the rows
            {
                Value scale = b.create<arith::ConstantOp>(loc, b.getFloatAttr(element, double(share) / double(step.rows)));
                part = b.create<nova::ScaleOp>(loc, type, part, scale);
            }
            b.create<nova::BackwardOp>(loc, part);

            // The weights: the tensors the step reads that requires_grad marks
            llvm::SetVector<Value> weights;
            for (Operation* op : step.ops)
            {
                for (Value v : op->getOperands())
                {
                    if (!isTensor(v) || step.data.contains(v)) continue;
                    Operation* def = v.getDefiningOp();
                    if (def && llvm::is_contained(step.ops, def)) continue;
                    if (llvm::any_of(v.getUsers(), [](Operation* u) { return isa<nova::RequiresGradOp>(u); }))
                    {
                        weights.insert(v);
                    }
                }
            }
            b.create<nova::SyncGradsOp>(loc, weights.getArrayRef());
            if (llvm::any_of(loss.getUsers(), [&](Operation* u) { return u != backward.getOperation(); }))
            {
                b.create<nova::AllReduceOp>(loc, part);
                loss.replaceUsesWithIf(part, [&](OpOperand& use) { return use.getOwner() != backward; });
            }
            backward.erase();
            for (Operation* op : llvm::reverse(step.ops)) op->erase();
        }

        Option<int64_t> ranks{*this, "ranks", llvm::cl::desc("How many ranks the program runs as"), llvm::cl::init(1)};
    };

    // ZeRO (docs/DISTRIBUTED.md, P3) shards what each weight's optimizer step needs: its sum's share, its state. So after
    // the sync (or the wait it becomes), each weight must have one optimizer step, nothing may read the weights from
    // the first of those steps to the last (on each rank a weight is new in its share only until they are gathered),
    // and nothing may read a gradient (tensor_grad, zero_grad). The steps, first to last; or why not.
    std::optional<std::pair<Operation*, Operation*>> optimizerSteps(Operation* sync, ValueRange weights, std::string& why)
    {
        for (Value w : weights)
        {
            for (Operation* u : w.getUsers())
            {
                if (isa<nova::GradOp, nova::ZeroGradOp>(u))
                {
                    why = "it reads a weight's gradient (tensor_grad or zero_grad), which each rank holds only a share of";
                    return std::nullopt;
                }
            }
        }
        Operation* first = nullptr, *last = nullptr;
        llvm::SmallPtrSet<Value, 8> stepped;
        for (Operation* op = sync->getNextNode(); op && stepped.size() < weights.size(); op = op->getNextNode())
        {
            if (isa<nova::BackwardOp, nova::SyncGradsOp, nova::GradsWaitOp>(op)) break;
            bool step = isa<nova::AdamStepOp, nova::GradStepOp>(op) && llvm::is_contained(weights, op->getOperand(0));
            if (step)
            {
                if (!stepped.insert(op->getOperand(0)).second)
                {
                    why = "a weight takes two optimizer steps after one backward";
                    return std::nullopt;
                }
                if (!first) first = op;
                last = op;
                continue;
            }
            bool reads = first && llvm::any_of(op->getOperands(), [&](Value v) { return llvm::is_contained(weights, v); });
            if (reads)
            {
                why = "a weight is read between the optimizer's steps, when each rank has updated only its share of it";
                return std::nullopt;
            }
        }
        if (stepped.size() < weights.size())
        {
            why = "a weight takes no optimizer step (adam_step or grad_step) after its backward, in the same block";
            return std::nullopt;
        }
        return std::make_pair(first, last);
    }

    // Gradient buckets (docs/DISTRIBUTED.md, P2), after --nova-autodiff, where each weight's gradient is a series of
    // nova.accumulate_grad and the last one is where it is final. Each nova.sync_grads becomes buckets: in the order
    // the gradients become final, they are gathered until a bucket holds `bytes`, and its sum over the ranks starts
    // there (nova.grads_all_reduce) while the rest of the backward pass runs; where nova.sync_grads was, the program
    // waits for all of them (nova.grads_wait). The last layer's gradients are final first, so its bucket goes first:
    // this is PyTorch DDP's schedule, which DDP finds by hooks as the program runs, read here off the IR.
    struct GradBuckets : PassWrapper<GradBuckets, OperationPass<ModuleOp>>
    {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GradBuckets)

        GradBuckets() = default;
        GradBuckets(const GradBuckets& other) : PassWrapper(other) {}
        explicit GradBuckets(int64_t size) { bytes = size; }

        StringRef getArgument() const override { return "nova-grad-buckets"; }
        StringRef getDescription() const override
        {
            return "Sum gradients over the ranks in buckets, each started where its gradients are final";
        }

        void runOnOperation() override
        {
            SmallVector<nova::SyncGradsOp> syncs;
            getOperation().walk([&](nova::SyncGradsOp s) { syncs.push_back(s); });
            llvm::DenseMap<Operation*, std::unique_ptr<Shapes>> shapes;  // each function's, as needed
            for (nova::SyncGradsOp sync : syncs)
            {
                auto f = sync->getParentOfType<func::FuncOp>();
                std::unique_ptr<Shapes>& s = shapes[f];
                if (!s)
                {
                    symbols.push_back(std::make_unique<nova::Symbols>(f));
                    s = std::make_unique<Shapes>(f, ArrayRef<Argument>(), symbols.back().get(), nullptr);
                }
                bucket(sync, *s);
            }
        }

        void bucket(nova::SyncGradsOp sync, const Shapes& shapes)
        {
            // Each weight's last nova.accumulate_grad before sync, back to the sync before it
            llvm::DenseMap<Value, Operation*> last;
            for (Operation* op = sync->getPrevNode(); op && !isa<nova::GradsWaitOp>(op); op = op->getPrevNode())
            {
                auto add = dyn_cast<nova::AccumulateGradOp>(op);
                if (add && llvm::is_contained(sync.getTensors(), add.getTensor())) last.try_emplace(add.getTensor(), op);
            }
            SmallVector<std::pair<Operation*, Value>> final;
            for (Value w : sync.getTensors())
            {
                if (auto it = last.find(w); it != last.end()) final.push_back({it->second, w});
            }
            llvm::sort(final, [](auto& a, auto& b) { return a.first->isBeforeInBlock(b.first); });

            SmallVector<Value> held;
            int64_t filled = 0, count = 0;
            auto start = [&](OpBuilder& b, Location loc, bool early) {
                b.create<nova::GradsAllReduceOp>(loc, held, b.getI64IntegerAttr(count));
                emitRemark(loc) << "gradient bucket " << count << ": " << held.size()
                                << (held.size() == 1 ? " tensor, " : " tensors, ") << amount(filled)
                                << ", summed over the ranks "
                                << (early ? "from here, while the backward pass goes on" : "after the backward pass");
                held.clear();
                filled = 0;
                count++;
            };
            for (auto [at, w] : final)
            {
                held.push_back(w);
                std::optional<SizeExpr> size = shapes.bytes(w);
                std::optional<int64_t> known = size ? size->value() : std::nullopt;
                filled += known.value_or(bytes);  // a size not known closes its bucket
                if (filled < bytes || at == final.back().first) continue;
                OpBuilder b(at->getContext());
                b.setInsertionPointAfter(at);
                start(b, at->getLoc(), true);
            }
            // What is left, and the weights the backward pass never reached (their gradients are zeros, still summed)
            for (Value w : sync.getTensors())
            {
                if (!last.count(w)) held.push_back(w);
            }
            OpBuilder b(sync);
            if (!held.empty()) start(b, sync.getLoc(), false);
            auto wait = b.create<nova::GradsWaitOp>(sync.getLoc(), sync.getTensors());
            sync.erase();

            // Under ZeRO, each rank's optimizer steps update its shares: the weights are gathered after the last one
            auto main = wait->getParentOfType<ModuleOp>().lookupSymbol<func::FuncOp>("main");
            auto zero = main ? main->getAttrOfType<IntegerAttr>("nova.zero") : IntegerAttr();
            if (!zero || zero.getInt() < 1) return;
            bool gather = zero.getInt() < 3;  // at stage 3 the weights stay sharded, gathered before each use instead
            std::string why;
            auto steps = optimizerSteps(wait, wait.getTensors(), why);
            if (!steps)
            {
                wait.emitError() << "ZeRO cannot shard this training step: " << why;
                return signalPassFailure();
            }
            if (!gather) return;
            OpBuilder after(steps->second->getContext());
            after.setInsertionPointAfter(steps->second);
            after.create<nova::ParamsAllGatherOp>(steps->second->getLoc(), wait.getTensors());
        }

        Option<int64_t> bytes{*this, "bytes", llvm::cl::desc("A bucket's size: its sum starts once it holds this"),
                              llvm::cl::init(int64_t(25) << 20)};
        std::vector<std::unique_ptr<nova::Symbols>> symbols;
    };
}

namespace 
{
    // The ops that take a weight as ZeRO's runtime holds it (a share, at stage 3) rather than its elements
    bool zeroAware(Operation* op)
    {
        return isa<nova::RequiresGradOp, nova::AccumulateGradOp, nova::AdamStepOp, nova::GradStepOp, nova::SyncGradsOp,
                   nova::GradsAllReduceOp, nova::GradsWaitOp, nova::ParamsAllGatherOp, nova::ShardWeightOp,
                   nova::GatherWeightOp, nova::RetainOp, nova::ReleaseOp>(op);
    }

    // ZeRO's stage 3 (docs/DISTRIBUTED.md, P3), after --nova-autodiff: each weight the ranks sum gradients for is
    // sharded right after its mark (nova.shard_weight), and every other op that reads it, in the forward pass or in 
    // the backward pass autodiff wrote, reads a gather of its own (nova.gather_weight) made just before it. The 
    // reference counting after (--nova-free-tensors) frees each gather after its op, so a weight is whole only around
    // its uses: gathered for the forward pass, freed, gathered again for the backward pass. That is ZeRO-3's schedule,
    // from SSA and reference counting. The weight's own gradient, a^T g (nova.matmul_grad_rhs), reads only its shape,
    // which a share keeps, so it gets no gather. It runs after autodiff, or the gradient would go to a gather and not
    // the weight.
    struct ShardWeights : PassWrapper<ShardWeights, OperationPass<ModuleOp>>
    {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ShardWeights)

        StringRef getArgument() const override { return "nova-shard-weights"; }
        StringRef getDescription() const override
        {
            return "ZeRO's stage 3: shard each weight after its mark and gather it before each use";
        }

        void runOnOperation() override
        {
            auto main = getOperation().lookupSymbol<func::FuncOp>("main");
            auto zero = main ? main->getAttrOfType<IntegerAttr>("nova.zero") : IntegerAttr();
            if (!zero || zero.getInt() < 3) return;
            llvm::SetVector<Value> weights;
            main.walk([&](Operation* op) {
                if (isa<nova::SyncGradsOp, nova::GradsWaitOp>(op)) weights.insert(op->getOperands().begin(), op->getOperands().end());
            });
            DominanceInfo dominance(main);
            for (Value w : weights)
            {
                Operation* mark = nullptr;
                for (Operation* u : w.getUsers())
                {
                    if (isa<nova::RequiresGradOp>(u)) mark = u;
                }
                if (!mark) continue;
                SmallVector<OpOperand*> uses;
                for (OpOperand& use : w.getUses())
                {
                    Operation* u = use.getOwner();
                    // The weight's own gradient (a^T g) reads only its shape, which a share keeps: no gather
                    if (isa<nova::MatmulGradRhsOp>(u) && use.getOperandNumber() == 2) continue;
                    if (!zeroAware(u) && dominance.properlyDominates(mark, u)) uses.push_back(&use);
                }
                OpBuilder b(mark->getContext());
                b.setInsertionPointAfter(mark);
                b.create<nova::ShardWeightOp>(mark->getLoc(), w);
                for (OpOperand* use : uses)
                {
                    OpBuilder before(use->getOwner());
                    use->set(before.create<nova::GatherWeightOp>(use->getOwner()->getLoc(), w.getType(), w));
                }
            }
        }
    };

    // ZeRO's stages, chosen by the budget (docs/DISTRIBUTED.md, P3). With ranks and a budget for each, a program over
    // its budget is tried at stage 1 (each rank keeps a share of the optimizer's state: Adam's two moments), then 2
    // (a share of the gradients too), then 3 (a share of the weights too, each gathered before its use), on copies 
    // whose peak the analysis reads, as micro-batching reads b's; the first that fits is the program's stage (main's 
    // nova.zero, which --nova-grad-buckets and the runtime read). Stages 1 and 2 communicate as much as without them 
    // (a reduce-scatter and an all-gather in place of each all-reduce); stage 3 half as much again.
    // --zero=N chooses a stage instead (stage, here).
    struct Zero : PassWrapper<Zero, OperationPass<ModuleOp>>
    {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Zero)

        Zero() = default;
        Zero(const Zero& other) : PassWrapper(other) {}
        Zero(int64_t bytes, int64_t chosen)
        {
            budget = bytes;
            stage = chosen;
        }

        StringRef getArgument() const override { return "nova-zero"; }
        StringRef getDescription() const override
        {
            return "Shard the optimizer's state and the gradients over the ranks (ZeRO) where the budget needs it";
        }

        void runOnOperation() override
        {
            ModuleOp module = getOperation();
            auto main = module.lookupSymbol<func::FuncOp>("main");
            if (!main || !main->hasAttr("nova.ranks")) return;
            int64_t ranks = main->getAttrOfType<IntegerAttr>("nova.ranks").getInt();
            std::string why = shardable(main), whyNot3 = why.empty() ? weightsWritten(main) : why;
            if (stage >= 0)  // chosen
            {
                if (stage > 0 && !why.empty())
                {
                    main.emitError() << "ZeRO cannot shard this program's training: " << why;
                    return signalPassFailure();
                }
                if (stage > 3)
                {
                    main.emitError() << "ZeRO's stages are 0, 1, 2 and 3";
                    return signalPassFailure();
                }
                if (stage == 3 && !whyNot3.empty())
                {
                    main.emitError() << "ZeRO's stage 3 cannot shard this program's weights: " << whyNot3;
                    return signalPassFailure();
                }
                if (stage > 0) main->setAttr("nova.zero", OpBuilder(main).getI64IntegerAttr(stage));
                return;
            }
            if (budget < 0) return;
            std::optional<int64_t> none = need(module, 0);
            if (!none || *none <= budget) return;
            Location loc = main.getLoc();
            main.walk([&](nova::SyncGradsOp s) { loc = s.getLoc(); });
            if (!why.empty())
            {
                emitRemark(loc) << "ZeRO cannot shard this training step over the ranks: " << why;
                return;
            }
            const char* what[] = {"", "the optimizer's state", "the optimizer's state and the gradients",
                                  "the optimizer's state, the gradients and the weights"};
            int64_t last = whyNot3.empty() ? 3 : 2;
            for (int64_t s = 1; s <= last; s++)
            {
                std::optional<int64_t> bytes = need(module, s);
                if (!bytes || *bytes > budget) continue;
                main->setAttr("nova.zero", OpBuilder(main).getI64IntegerAttr(s));
                InFlightDiagnostic remark = emitRemark(loc);
                remark << "each rank can need " << amount(*none) << ", over its budget of " << amount(budget)
                       << ": ZeRO's stage " << s << " shards " << what[s] << " over the " << ranks 
                       << " ranks, so each can need " << amount(*bytes);
                if (s < 3) remark << ", with the same communication (a reduce-scatter and an all-gather in place of "
                                     "each all-reduce)";
                else remark << "; each weight is gathered before each use, in the forward and the backward pass, "
                               "half as much communication again";
                return;
            }
            // None fits: the stage that needs least, and the passes after it (recomputation) go on from there
            int64_t best = 0;
            std::optional<int64_t> most = none;
            for (int64_t s = 1; s <= last; s++)
            {
                std::optional<int64_t> bytes = need(module, s);
                if (bytes && *bytes < *most) best = s, most = bytes;
            }
            if (best == 0) return;
            main->setAttr("nova.zero", OpBuilder(main).getI64IntegerAttr(best));
            emitRemark(loc) << "each rank can need " << amount(*none) << ", over its budget of " << amount(budget)
                            << ": ZeRO's stage " << best << " shards " << what[best] << " over the " << ranks 
                            << " ranks, and each can still need " << amount(*most);
        }

        // What keeps stage 3 from sharding the weights, or nothing: a weight written after its mark by anything but 
        // the optimizer (it would write a gathered copy, which is freed), or given to an op that cannot be told
        std::string weightsWritten(func::FuncOp main)
        {
            std::string why;
            DominanceInfo dominance(main);
            main.walk([&](nova::RequiresGradOp mark) {
                Value w = mark.getTensor();
                for (Operation* u : w.getUsers())
                {
                    if (!why.empty()) return;
                    if (zeroAware(u) || !dominance.properlyDominates(mark.getOperation(), u)) continue;
                    auto effects = dyn_cast<MemoryEffectOpInterface>(u);
                    SmallVector<MemoryEffects::EffectInstance> list;
                    if (effects) effects.getEffectsOnValue(w, list);
                    bool writes = !effects || llvm::any_of(list, [](MemoryEffects::EffectInstance& e) {
                        return isa<MemoryEffects::Write, MemoryEffects::Free>(e.getEffect());
                    });
                    if (writes) why = "a weight is changed after requires_grad other than by the optimizer, or given "
                                      "to a call or a loop, where a gathered copy would be changed instead";
                }
            });
            return why;
        }

        // What keeps the program's training from being sharded, or nothing
        std::string shardable(func::FuncOp main)
        {
            std::string why;
            main.walk([&](nova::SyncGradsOp sync) {
                if (why.empty()) optimizerSteps(sync, sync.getTensors(), why);
            });
            return why;
        }

        // The most each rank can need at stage s, if it can be told
        std::optional<int64_t> need(ModuleOp module, int64_t s)
        {
            OwningOpRef<ModuleOp> copy = module.clone();
            auto main = copy->lookupSymbol<func::FuncOp>("main");
            main->setAttr("nova.zero", OpBuilder(main).getI64IntegerAttr(s));
            ScopedDiagnosticHandler quiet(&getContext(), [](Diagnostic&) { return success(); });
            PassManager pm(&getContext(), ModuleOp::getOperationName());
            nova::prepareForMemoryPasses(pm);
            if (failed(pm.run(*copy))) return std::nullopt;
            auto f = copy->lookupSymbol<func::FuncOp>("main");
            nova::Symbols symbols(f);
            Shapes shapes(f, {}, &symbols, nullptr);
            Peak found = PeakFinder().run(shapes);
            if (!found.unknown.empty()) return std::nullopt;
            int64_t most = 0;
            for (const Point& p : found.points)
            { 
                std::optional<int64_t> bytes = p.bytes.value();
                if (!bytes) return std::nullopt;
                most = std::max(most, *bytes);
            }
            return most;
        }

        Option<int64_t> budget{*this, "budget", llvm::cl::desc("The most bytes each rank's tensors may need"),
                               llvm::cl::init(-1)};
        Option<int64_t> stage{*this, "stage", llvm::cl::desc("A stage chosen: 0 to 3 (-1: by the budget)"),
                              llvm::cl::init(-1)};
    };
}

std::unique_ptr<Pass> nova::createZeroPass(int64_t budget, int64_t stage)
{
    return std::make_unique<Zero>(budget, stage);
}

std::unique_ptr<Pass> nova::createShardWeightsPass() { return std::make_unique<ShardWeights>(); }

namespace
{
    // Tensor parallelism (docs/DISTRIBUTED.md, P4). Under --tensor-parallel=N every rank runs all of main, as with data
    // parallelism, but on blocks of some tensors rather than on some of the rows. Each value is whole on every rank,
    // split along a dimension (rank r has block r), or partial (the whole is the sum of the ranks' tensors). A 
    // propagation, before autodiff, works out each value's layout from its op's, in the order the program runs:
    //   a @ b      whole @ split columns: split columns, no communication (Megatron's column-parallel)
    //              split columns @ split rows: partial (row-parallel): the ranks' products add up to the whole
    //              split columns @ a weight not yet split: either split the weight along its rows (partial, summed
    //              where it is next needed whole: an all-reduce of the product) or gather a (an all-gather), the one
    //              that moves fewer bytes, which it explains
    //   relu, sigmoid, tanh_t, + a number: the layout of their tensor; * a number: also partial
    //   + - * /    the same split on both sides stays split; a split tensor and a weight split the weight to match
    //   anything else (losses, sums, reads, prints) takes whole tensors
    // Where an op needs a whole tensor and has a split one it gets nova.tp_all_gather, a partial one nova.tp_all_reduce,
    // once for all the ops after it. Autodiff then differentiates the program with its collectives (each is the 
    // other's adjoint), so each rank's weight gradients are those of its blocks, with no sum over the ranks.
    class Propagation 
    {
        public:
            enum class Kind { Whole, Split, Partial };
            struct Layout
            {
                Kind kind = Kind::Whole;
                int64_t dim = 0;
            };

            Propagation(func::FuncOp main, int64_t ranks, bool quiet)
                : main(main), ranks(ranks), quiet(quiet), symbols(main), sizes(main, {}, &symbols, nullptr),
                  dominance(main)
            {
            }

            // Every shard hint a split, then every op in order; false if it fails
            bool run()
            {
                SmallVector<nova::ShardHintOp> hints;
                main.walk([&](nova::ShardHintOp h) { hints.push_back(h); });
                for (nova::ShardHintOp hint : hints)
                {
                    OpBuilder b(hint);
                    auto slice = b.create<nova::TpSliceOp>(hint.getLoc(), hint.getType(), hint.getTensor(), hint.getDimAttr());
                    stands[slice.getResult()] = hint.getResult();
                    hint.getResult().replaceAllUsesWith(slice.getResult());
                    hint.erase();
                    layouts[slice.getResult()] = {Kind::Split, slice.getDim()};
                }
                SmallVector<Operation*> ops;
                main.walk<WalkOrder::PreOrder>([&](Operation* op) { ops.push_back(op); });
                for (Operation* op : ops) visit(op);
                return true;
            }

            // What a plan costs: the bytes each rank holds of the weights, and the bytes the collectives move in a 
            // training step (inside a loop) and outside one
            int64_t weightBytes()
            {
                int64_t total = 0;
                main.walk([&](nova::RequiresGradOp mark) {
                    std::optional<int64_t> b = bytes(mark.getTensor());
                    if (b) total += layout(mark.getTensor()).kind == Kind::Split ? *b / ranks : *b;
                });
                return total;
            }
            double stepBytes = 0, otherBytes = 0;

        private:
            Layout layout(Value v)
            {
                auto it = layouts.find(v);
                return it == layouts.end() ? Layout() : it->second;
            }

            // The bytes of v whole, if known: the program as written knows them, and an inserted value stands for one
            std::optional<int64_t> bytes(Value v)
            {
                if (auto it = stands.find(v); it != stands.end()) v = it->second;
                std::optional<SizeExpr> b = sizes.bytes(v);
                return b ? b->value() : std::nullopt;
            }

            void count(Operation* at, double moved)
            {
                bool step = at->getParentOfType<scf::ForOp>() || at->getParentOfType<scf::WhileOp>();
                (step ? stepBytes : otherBytes) += moved;
            }

            // Operand i of op made whole: a gather or a sum put in before it, or one already made that comes before it
            void makeWhole(Operation* op, unsigned i)
            {
                if (i >= op->getNumOperands()) return;
                Value v = op->getOperand(i);
                Layout l = layout(v);
                if (!isTensor(v) || l.kind == Kind::Whole) return;
                auto it = wholes.find(v);
                if (it != wholes.end() && dominance.properlyDominates(it->second.getDefiningOp(), op))
                {
                    op->setOperand(i, it->second);
                    return;
                }
                OpBuilder b(op);
                double n = double(ranks), whole = double(bytes(v).value_or(0));
                Value w;
                if (l.kind == Kind::Split)
                {
                    w = b.create<nova::TpAllGatherOp>(op->getLoc(), v.getType(), v, b.getI64IntegerAttr(l.dim)).getResult();
                    count(op, (n - 1) / n * whole);
                }
                else 
                {
                    w = b.create<nova::TpAllReduceOp>(op->getLoc(), v.getType(), v).getResult();
                    count(op, 2 * (n - 1) / n * whole);
                }
                stands[w] = stands.count(v) ? stands[v] : v;
                wholes[v] = w;
                op->setOperand(i, w);
            }

            void allWhole(Operation* op)
            {
                for (unsigned i = 0; i < op->getNumOperands(); i++) makeWhole(op, i);
            }

            // v's mark, if it is a weight not yet split: the tensor requires_grad marks
            nova::RequiresGradOp weightMark(Value v)
            {
                if (layout(v).kind != Kind::Whole) return nullptr;
                for (Operation* u : v.getUsers())
                {
                    if (auto mark = dyn_cast<nova::RequiresGradOp>(u)) return mark;
                }
                return nullptr;
            }

            // The weight w split along dim from its mark on: a slice just before the mark, which every use after takes
            void splitWeight(Value w, nova::RequiresGradOp mark, int64_t dim)
            {
                OpBuilder b(mark);
                auto slice = b.create<nova::TpSliceOp>(mark.getLoc(), w.getType(), w, b.getI64IntegerAttr(dim));
                w.replaceUsesWithIf(slice.getResult(), [&](OpOperand& use) {
                    return use.getOwner() != slice.getOperation() && dominance.dominates(slice.getOperation(), use.getOwner());
                });
                stands[slice.getResult()] = w;
                layouts[slice.getResult()] = {Kind::Split, dim};
            }

            void visit(Operation* op)
            {
                if (isa<nova::TpSliceOp, nova::TpAllGatherOp, nova::TpAllReduceOp>(op)) return;  // its own
                // A weight's own ops act on what the rank holds: its block, its block's gradient
                if (isa<nova::RequiresGradOp, nova::GradStepOp, nova::AdamStepOp, nova::ZeroGradOp>(op)) return;
                if (auto grad = dyn_cast<nova::GradOp>(op))
                {
                    layouts[grad.getResult()] = layout(grad.getTensor());
                    return;
                }
                if (op->getNumRegions() > 0) return allWhole(op);  // what goes into a loop or a branch is whole
                if (auto matmul = dyn_cast<nova::MatmulOp>(op)) return  visitMatmul(matmul);
                if (isa<nova::ScaleOp>(op))
                {
                    layouts[op->getResult(0)] = layout(op->getOperand(0));
                    return;
                }
                if (isa<nova::ReluOp, nova::SigmoidOp, nova::TanhOp, nova::AddScalarOp>(op))
                {
                    if (layout(op->getOperand(0)).kind == Kind::Partial) makeWhole(op, 0);
                    layouts[op->getResult(0)] = layout(op->getOperand(0));
                    return;
                }
                if (isa<nova::AddOp, nova::SubOp, nova::MulOp, nova::DivOp>(op)) return visitElementwise(op);
                allWhole(op);  // anything else takes whole tensors, and makes whole ones
            }

            void visitElementwise(Operation* op)
            {
                Layout a = layout(op->getOperand(0)), b = layout(op->getOperand(1));
                bool linear = isa<nova::AddOp, nova::SubOp>(op);
                if (a.kind == b.kind && a.dim == b.dim && (a.kind != Kind::Partial || linear))
                {
                    layouts[op->getResult(0)] = a;
                    return;
                }
                // A split tensor and a weight: the weight split to match
                for (unsigned i = 0; i < 2; i++)
                {
                    Layout mine = i ? b : a, other = i ? a : b;
                    if (other.kind != Kind::Split || mine.kind != Kind::Whole) continue;
                    if (nova::RequiresGradOp mark = weightMark(op->getOperand(i)))
                    {
                        splitWeight(op->getOperand(i), mark, other.dim);
                        layouts[op->getResult(0)] = other;
                        return;
                    }
                }
                allWhole(op);
            }

            void visitMatmul(nova::MatmulOp op)
            {
                if (layout(op.getLhs()).kind == Kind::Partial) makeWhole(op, 0);
                if (layout(op.getRhs()).kind == Kind::Partial) makeWhole(op, 1);
                Layout a = layout(op.getLhs()), b = layout(op.getRhs());
                auto set = [&](Layout l) { layouts[op.getResult()] = l; };
                if (a.kind == Kind::Whole && b.kind == Kind::Whole) return set({});
                if (a.kind == Kind::Whole && b.kind == Kind::Split && b.dim == 1) return set({Kind::Split, 1});
                if (a.kind == Kind::Split && a.dim == 1 && b.kind == Kind::Split && b.dim == 0) return set({Kind::Partial, 0});
                if (a.kind == Kind::Split && a.dim == 0 && b.kind == Kind::Whole) return set({Kind::Split, 0});
                if (a.kind == Kind::Split && a.dim == 1 && b.kind == Kind::Whole)
                {
                    // Split the weight along its rows (an all-reduce of the product, where it is next needed whole),
                    // or gather the left side (an all-gather of it): the fewer bytes
                    nova::RequiresGradOp mark = weightMark(op.getRhs());
                    std::optional<int64_t> product = bytes(op.getResult()), left = bytes(op.getLhs());
                    if (mark && product && left)
                    {
                        double n = double(ranks);
                        double reduce = 2.0 * (n - 1) / n * double(*product), gather = (n - 1) / n * double(*left);
                        if (reduce <= gather)
                        {
                            if (!quiet)
                            {
                                emitRemark(op.getLoc()) << "the weight of line " << lineOf(op.getRhs().getLoc())
                                                        << " is split along its rows, to match the left side, split "
                                                        << "along its columns: the ranks sum this product (an "
                                                        << "all-reduce of " << amount(*product) << ") instead of "
                                                        << "gathering the left side (" << amount(*left) << ")";
                            }
                            splitWeight(op.getRhs(), mark, 0);
                            return set({Kind::Partial, 0});
                        }
                        if (!quiet)
                        {
                            emitRemark(op.getLoc()) << "the left side, split along its columns, is gathered ("
                                                    << amount(*left) << ") rather than the weight of line "
                                                    << lineOf(op.getRhs().getLoc()) << " split along its rows: the "
                                                    << "ranks would sum this product, an all-reduce of "
                                                    << amount(*product);
                        }
                        makeWhole(op, 0);
                        return set({});
                    }
                    allWhole(op);
                    set({});
                }
            }

        public: 
            static int64_t lineOf(Location loc)
            {
                if (auto file = dyn_cast<FileLineColLoc>(loc)) return file.getLine();
                if (auto fused = dyn_cast<FusedLoc>(loc))
                {
                    for (Location l : fused.getLocations())
                    {
                        if (int64_t line = lineOf(l)) return line;
                    }
                }
                return 0;
            }

        private:
            func::FuncOp main;
            int64_t ranks;
            bool quiet;
            nova::Symbols symbols;
            Shapes sizes;  // of the program as written: the whole sizes, for the costs
            DominanceInfo dominance;
            llvm::DenseMap<Value, Layout> layouts;
            llvm::DenseMap<Value, Value> stands;  // an inserted value, and the one in the program as written it stands for
            llvm::DenseMap<Value, Value> wholes;  // a split or partial value, and its whole made last
    };

    // The pass: the layouts from the tensors shard() names; or, if it names none, from the split the compiler finds
    // best. It tries each weight (each tensor requires_grad marks) split along its rows and along its columns, where
    // the ranks divide them, propagates each on a copy of the program, and takes the plan that leaves each rank the 
    // least of the weights (tensor parallelism is for memory), and of those the one whose collectives move the fewest
    // bytes in a training step. Only rank 0 prints.
    struct TensorParallel : PassWrapper<TensorParallel, OperationPass<ModuleOp>>
    {
        MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TensorParallel)

        TensorParallel() = default;
        TensorParallel(const TensorParallel& other) : PassWrapper(other) {}
        explicit TensorParallel(int64_t n) { ranks = n; }

        StringRef getArgument() const override { return "nova-tensor-parallel"; }
        StringRef getDescription() const override
        {
            return "Split tensors over the ranks (those shard() names, or the best the compiler finds), with the "
                   "collectives their uses need";
        }
        void getDependentDialects(DialectRegistry& registry) const override
        {
            registry.insert<arith::ArithDialect, scf::SCFDialect>();
        }

        // Weight k (in walk order) of f, with its mark, as a shard hint along dim: the uses after the mark take it
        static bool hint(func::FuncOp f, size_t k, int64_t dim)
        {
            SmallVector<nova::RequiresGradOp> marks;
            f.walk([&](nova::RequiresGradOp m) { marks.push_back(m); });
            if (k >= marks.size()) return false;
            nova::RequiresGradOp mark = marks[k];
            Value w = mark.getTensor();
            DominanceInfo dominance(f);
            OpBuilder b(mark);
            auto h = b.create<nova::ShardHintOp>(mark.getLoc(), w.getType(), w, b.getI64IntegerAttr(dim));
            w.replaceUsesWithIf(h.getResult(), [&](OpOperand& use) {
                return use.getOwner() != h.getOperation() && dominance.dominates(h.getOperation(), use.getOwner());
            });
            return true;
        }

        void runOnOperation() override
        {
            ModuleOp module = getOperation();
            auto main = module.lookupSymbol<func::FuncOp>("main");
            if (!main || main.isExternal() || ranks < 2) return;
            bool named = main.walk([](nova::ShardHintOp) { return WalkResult::interrupt(); }).wasInterrupted();
            if (!named && failed(choose(module, main))) return signalPassFailure();
            Propagation(main, ranks, /*quiet=*/false).run();
            onlyRankZeroPrints(module);
            main->setAttr("nova.ranks", OpBuilder(main).getI64IntegerAttr(ranks));
        }

        // The best split of one weight, as a shard hint in main; or an error if no weight splits
        LogicalResult choose(ModuleOp module, func::FuncOp main)
        {
            SmallVector<nova::RequiresGradOp> marks;
            main.walk([&](nova::RequiresGradOp m) { marks.push_back(m); });
            nova::Symbols symbols(main);
            Shapes shapes(main, {}, &symbols, nullptr);
            struct Plan 
            {
                size_t weight;
                int64_t dim, held;
                double step, other;
            };
            std::optional<Plan> best;
            int64_t whole = 0;
            for (size_t k = 0; k < marks.size(); k++)
            {
                Shape s = shapes.shape(marks[k].getTensor());
                if (!s || s->size() != 2) continue;
                for (int64_t dim = 0; dim < 2; dim++)
                {
                    std::optional<int64_t> size = (*s)[dim].value();
                    if (!size || *size % ranks != 0) continue;
                    OwningOpRef<ModuleOp> copy = module.clone();
                    auto f = copy->lookupSymbol<func::FuncOp>("main");
                    if (!hint(f, k, dim)) continue;
                    Propagation trial(f, ranks, /*quiet=*/true);
                    trial.run();
                    Plan p{k, dim, trial.weightBytes(), trial.stepBytes, trial.otherBytes};
                    if (!best || std::tie(p.held, p.step, p.other) < std::tie(best->held, best->step, best->other))
                    {
                        best = p;
                    }
                }
                if (std::optional<SizeExpr> b = shapes.bytes(marks[k].getTensor()))
                {
                    if (std::optional<int64_t> v = b->value()) whole += *v;
                }
            }
            if (!best)
            {
                main.emitError() << "tensor parallelism found no weight (no tensor requires_grad marks) whose rows or "
                                    "columns split evenly over "
                                 << int64_t(ranks) << " ranks; shard(t, dim) names one";
                return failure();
            }
            nova::RequiresGradOp mark = marks[best->weight];
            emitRemark(mark.getLoc()) << "no tensor is named by shard(), so the compiler splits the weight of line "
                                      << Propagation::lineOf(mark.getTensor().getLoc()) << " along its "
                                      << (best->dim ? "columns" : "rows") << ": of the splits it tried, this one "
                                      << "leaves each rank the least of the weights (" << amount(best->held) << " of "
                                      << amount(whole) << ") and moves " << amount(int64_t(best->step + 0.5))
                                      << " in each training step";
            hint(main, best->weight, best->dim);
            return success();
        }

        Option<int64_t> ranks{*this, "ranks", llvm::cl::desc("How many ranks the program runs as"), llvm::cl::init(1)};
    };
}

std::unique_ptr<Pass> nova::createTensorParallelPass(int64_t ranks) { return std::make_unique<TensorParallel>(ranks); }

std::unique_ptr<Pass> nova::createDataParallelPass(int64_t ranks) { return std::make_unique<DataParallel>(ranks); }
std::unique_ptr<Pass> nova::createGradBucketsPass(int64_t bytes) { return std::make_unique<GradBuckets>(bytes); }

std::unique_ptr<Pass> nova::createMemoryReportPass() { return std::make_unique<MemoryReport>(); }

std::unique_ptr<Pass> nova::createMemoryBudgetPass(int64_t budget) { return std::make_unique<MemoryBudget>(budget); }

std::unique_ptr<Pass> nova::createFunctionBudgetsPass() { return std::make_unique<FunctionBudgets>(); }

std::unique_ptr<Pass> nova::createRecomputePass(int64_t budget) { return std::make_unique<Recompute>(budget); }
std::unique_ptr<Pass> nova::createMicroBatchPass(int64_t budget) { return std::make_unique<MicroBatch>(budget); }

// The analyses read the program as it will run: cleaned up as --nova-to-llvm does, then with the reference counting that 
// frees its tensors
void nova::prepareForMemoryPasses(OpPassManager& pm)
{
    pm.addPass(nova::createAutodiffPass());  // the backward pass, whose tensors count too
    pm.addPass(nova::createShardWeightsPass());  // ZeRO's stage 3: each weight's gathers, which count too
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    pm.addNestedPass<func::FuncOp>(nova::createFreeTensorsPass());
}

void nova::registerAnalysisPasses()
{
    PassRegistration<Recompute>();  // on its own, after --nova-free-tensors: --nova-recompute=budget=320000
    PassRegistration<MicroBatch>();  // on its own, before the others: --nova-micro-batch=budget=320000
    PassRegistration<DataParallel>();  // before --nova-autodiff: --nova-data-parallel=ranks=4
    PassRegistration<GradBuckets>();  // after it: --nova-grad-buckets=bytes=1024
    PassRegistration<Zero>();         // between them: --nova-zero=budget=60000, or stage=2
    PassRegistration<ShardWeights>();   // after autodiff, at stage 3: --nova-shard-weights
    PassRegistration<TensorParallel>();  // before autodiff: --nova-tensor-parallel=ranks=4
    PassPipelineRegistration<>("nova-memory-report", "Print each function's tensors, their sizes and its peak memory",
                               [](OpPassManager& pm) {
                                prepareForMemoryPasses(pm);
                                pm.addPass(createMemoryReportPass());
                               });
    PassPipelineRegistration<>("nova-function-budgets", "An error where a function can need more than its @memory budget",
                               [](OpPassManager& pm) {
                                prepareForMemoryPasses(pm);
                                pm.addPass(createFunctionBudgetsPass());
                               });
}