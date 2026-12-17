// Lowering the checked tree to MLIR (LowerTree.h). It covers numbers and bools, variables, arithmetic, comparisons,
// print, if / elif / else and and / or (as scf.if), while, do-while and for (as scf.while) with break and
// continue, functions and calls (func), and tensors: made, combined, and read and written by element (nova).
// Anything else stops lowering with an error that names it, as lower.cc's unlowered() does.
//
// SSA. A Nova variable is assigned many times; an SSA value is defined once. Lowering keeps, for each variable, the
// SSA value it holds at this point of the program ('values'): a declaration or an assignment makes a new value and
// points the variable at it, and a use of the variable reads the value it points at. In straight-line code that is
// all SSA construction is.
//
// Where branches join, a variable can hold a different value depending on the branch taken. LLVM IR writes that
// as a phi; MLIR's structured scf.if writes it as the op's results: each branch ends in scf.yield with the values
// its variables hold, and after the scf.if the variables hold its results.
//
// A loop is a join too: at the top of an iteration a variable holds either its value from before the loop or the
// one the last iteration left. scf.while writes that as block arguments: the loop's operands are the first values,
// and each iteration ends by passing the next ones back to the top.
//
// break and continue. scf ops have no jumps: a region always runs to its end. So a loop with a break carries one
// more variable, a flag that break sets: the code after a statement that may set it runs only if it is not set
// (an scf.if), and the loop tests it with its condition. continue sets a second flag, cleared at the start of
// each iteration, which skips the rest of the body but not for's step. The flags live in 'values' like variables
// (flag()), so if and loop pass them out the same way.
//
// Functions. Each becomes a func.func, its parameters the entry block's arguments, and a call a func.call. return
// is a jump too: it sets the function's return flag and one slot per value returned; the code it skips tests the
// flag, every loop around it ends, and the func.return at the end returns the slots.
//
// Tensors. A Nova Tensor is a reference to doubles whose shape is known only at run time: !nova.tensor<f64>.
// zeros(...) is nova.zeros, its sizes cast to index (MLIR's type for sizes and subscripts); a @ b and matmul(a, b)
// are nova.matmul; print(t) is nova.print. A tensor variable or return slot with no value yet holds ub.poison:
// there is no tensor to start from, and no path reads it before something is assigned. t[i, j] is nova.get and
// t[i, j] = x nova.set: a write changes the tensor in place, so it is an effect, not a new SSA value for t.
// + - * / of two tensors are nova.add, sub, mul and div; a tensor and a number are nova.scale or nova.add_scalar,
// in the forms the interpreter computes (tensor_arith()), so both give the same doubles, rounding and all.
//
// Generic functions. A function with an untyped parameter has no one type for it, and a func.func needs one. The
// check pass has already made a copy of it for each set of argument types a call passes (check.h's Instance), with
// the copy's own types for every node and variable in its body, and which copy each call in it calls. So each copy
// is lowered as a func.func of its own, named as messages name it: @"scale<int, int>". That is monomorphization,
// as C++ does for templates: no type is left to decide at run time.
#include "Nova/LowerTree.h"

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

#include "check.h"  // the front end: the parse tree and the check pass's result
#include "diagnostics.h"
#include "interner.h"  // names: a string literal's text
#include "lexer.h"  // token kinds

#include "Nova/NovaOps.h"
#include "QNova/QNovaOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "Tile/TileOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

// No 'using namespace mlir': the check pass has its own Type (check.h), so mlir::Type is always written out.
namespace
{
class Lowerer
{
    public:
        Lowerer(mlir::MLIRContext& context, const ParseTree& tree, const CheckResult& checked, const std::string& file)
            : builder(&context), tree(tree), in(checked), file(file) {}

        mlir::OwningOpRef<mlir::ModuleOp> run(std::string& error);

    private:
        mlir::OpBuilder builder;  // creates ops at its insertion point
        const ParseTree& tree;
        const CheckResult& in;
        std::string file;
        llvm::DenseMap<uint32_t, mlir::Value> values;  // by entity: the SSA value a variable holds at this point
        llvm::DenseMap<uint32_t, uint32_t> owner;      // by break or continue node: the loop it leaves
        llvm::SmallVector<mlir::Type> results;         // the result types of the function being lowered
        std::string error;                             // the first thing not lowered; once set, lowering stops
        uint32_t copy = NoInstance;                    // the generic function's copy being lowered, if one is

        bool ok() const { return error.empty(); }
        mlir::Value fail(uint32_t n, const std::string& what);
        mlir::Location loc(uint32_t n);
        mlir::Type type(TypeId t);  // null if lowering has no type for it yet
        mlir::Type type_of(uint32_t n) { return type(node_type(n)); }
        // The check pass's types; in a copy, the copy's own (check.h's Instance)
        TypeId node_type(uint32_t n);
        TypeId var_type(uint32_t entity);
        const Signature& signature(uint32_t fn, uint32_t c);  // function fn's, or its copy c's
        uint32_t called_copy(uint32_t call);                  // the copy a call calls, or NoInstance
        std::string symbol(uint32_t fn, uint32_t c);          // the func.func's name: main, scale, scale<int, int>
        bool lower_types(uint32_t n, const std::vector<TypeId>& from, llvm::SmallVector<mlir::Type>& to);
        mlir::Value initial(uint32_t n, mlir::Type t);  // what a variable holds before anything is assigned

        uint32_t first(uint32_t n) { return n + 1 - tree.nodes[n].size; }  // n's subtree is [first(n), n]
        // a loop's break flag and continue flag: keys in 'values' past the last entity, so never a variable's
        uint32_t flag(uint32_t loop, bool cont) { return uint32_t(in.entities.size()) + 2 * loop + cont; }
        // the function's return flag, then its return slots: keys past every loop's flags
        uint32_t ret_flag() { return uint32_t(in.entities.size() + 2 * tree.nodes.size()); }
        uint32_t ret_value(size_t k) { return ret_flag() + 1 + uint32_t(k); }
        bool is_flag(uint32_t key) { return key >= in.entities.size() && key <= ret_flag(); }
        bool contains(uint32_t n, NodeKind k);  // whether n's subtree has a node of kind k
        void find_loops(uint32_t n, uint32_t loop);

        void function(uint32_t d, uint32_t body, const std::vector<uint32_t>& params, const Signature& sig);

        // A @kernel (docs/KERNELS.md): the tile dialect, in Triton's types (int i32, float f32, Tensor !tile.ptr<f32>)
        bool is_kernel(uint32_t d);
        void kernel(uint32_t d, uint32_t body, const std::vector<uint32_t>& params, const Signature& sig);
        void kernel_statement(uint32_t n);
        mlir::Value kernel_expr(uint32_t n);
        mlir::Value kernel_binary(uint32_t n, TokenType op, mlir::Value l, mlir::Value r);
        mlir::Value kernel_call(uint32_t n);
        mlir::Type kernel_type(uint32_t n, TypeId t);
        void kernel_loop(uint32_t n);
        mlir::Value kernel_broadcast(uint32_t n, mlir::Value v, mlir::RankedTensorType to);
        bool kernel_common(uint32_t n, llvm::MutableArrayRef<mlir::Value> vs);  // all broadcast to one shape

        void block(uint32_t n);
        void statements(const std::vector<uint32_t>& list, size_t i);
        void unless(const std::vector<uint32_t>& flags, const std::vector<uint32_t>& list, size_t i);
        void statement(uint32_t n);
        void assign(uint32_t target, mlir::Value value);

        std::vector<uint32_t> assigned(uint32_t from, uint32_t to);  // the live variables nodes [from, to) may assign
        std::vector<uint32_t> jumps(uint32_t n);                     // the flags n may set
        void if_chain(const std::vector<uint32_t>& parts, size_t i, const std::vector<uint32_t>& vars);
        void enter(mlir::Block* b);  // put the builder in a branch: before its scf.yield if it has one
        void yield(uint32_t n, const std::vector<uint32_t>& vars);
        llvm::SmallVector<mlir::Value> current(const std::vector<uint32_t>& vars);  // the values they hold here
        void loop(uint32_t n, uint32_t cond, uint32_t body, uint32_t step, bool bodyFirst);
        void iteration(mlir::Region& r, const std::vector<uint32_t>& vars, uint32_t n);
        mlir::Value condition(uint32_t cond);
        mlir::Value any(uint32_t n, const std::vector<uint32_t>& flags);  // flag or flag ...

        mlir::Value expr(uint32_t n);
        mlir::Value literal(uint32_t n);
        mlir::Value unary(uint32_t n);
        mlir::Value binary(uint32_t n);
        mlir::Value logical(uint32_t n);
        mlir::Value arithmetic(uint32_t n, TokenType op, mlir::Value left, mlir::Value right, mlir::Type t);
        mlir::Value compare(uint32_t n, TokenType op, mlir::Value left, mlir::Value right);
        mlir::Value int_divide(uint32_t n, mlir::Value a, mlir::Value b, bool remainder);  // a / b or a % b
        mlir::Value tensor_arith(uint32_t n, TokenType op, mlir::Value left, mlir::Value right);  // a tensor on a side
        mlir::Value negate(uint32_t n, mlir::Value t);  // -t, a new tensor
        llvm::SmallVector<mlir::Value> call(uint32_t n);  // the values it gives: none, one, or several
        llvm::SmallVector<mlir::Value> builtin(uint32_t n, llvm::StringRef name, const std::vector<uint32_t>& args);
        llvm::SmallVector<mlir::Value> vdb(uint32_t n, llvm::StringRef name, const std::vector<uint32_t>& args);
        llvm::SmallVector<mlir::Value> quantum(uint32_t n, llvm::StringRef gate, const std::vector<uint32_t>& args);
        bool qpu_call(uint32_t n);  // whether n is a call qpu.gate(...)
        bool subscript(uint32_t n, mlir::Value& t, llvm::SmallVector<mlir::Value>& at);  // t[i, j]: t, and i, j
        mlir::Value to_index(uint32_t n, mlir::Value v);  // an int as a size or subscript
        mlir::Value convert(uint32_t n, mlir::Value v, mlir::Type to);
        mlir::Value truth(uint32_t n, mlir::Value v);  // v != 0, as an i1
};

mlir::Value Lowerer::fail(uint32_t n, const std::string& what)
{
    if (ok())
    {
        error = "nova-lower cannot lower " + what + " yet";
        report_node(tree, n, DiagCode::NotLowered, error);
    }
    return nullptr;
}

// Every op records the Nova line it came from: MLIR's errors cite it, and --mlir-print-debuginfo prints it
mlir::Location Lowerer::loc(uint32_t n)
{
    PresumedLoc p = sourceManager.presumed(tree.token(n).loc);
    return mlir::FileLineColLoc::get(builder.getContext(), file, tree.token(n).line, p.column > 0 ? p.column : 1);
}

// Nova's types as MLIR's builtin ones (docs/DESIGN.md, C2): int is i32, as the interpreter's int is
mlir::Type Lowerer::type(TypeId t)
{
    switch (in.types[t].kind)
    {
        case TypeKind::Int:     return builder.getI32Type();
        case TypeKind::Float:   return builder.getF32Type();
        case TypeKind::Double:  return builder.getF64Type();
        case TypeKind::Bool:    return builder.getI1Type();
        case TypeKind::Tensor:  return nova::TensorType::get(builder.getContext(), builder.getF64Type());
        case TypeKind::Qubit:   return qnova::QubitType::get(builder.getContext());
        default:                return nullptr;
    }
}

// A copy's body has its own types; the check pass's nodeTypes holds only the last copy checked's
TypeId Lowerer::node_type(uint32_t n)
{
    if (copy == NoInstance) return in.nodeTypes[n];
    auto it = in.instances[copy].nodeTypes.find(n);
    return it == in.instances[copy].nodeTypes.end() ? TypeTable::Unknown : it->second;
}

// A copy's parameters and untyped locals have its types; a typed variable has the one it was declared with
TypeId Lowerer::var_type(uint32_t entity)
{
    if (copy != NoInstance)
    {
        auto it = in.instances[copy].varTypes.find(entity);
        if (it != in.instances[copy].varTypes.end()) return it->second;
    }
    return in.entities[entity].type;
}

const Signature& Lowerer::signature(uint32_t fn, uint32_t c)
{
    return c == NoInstance ? in.signatures.at(fn) : in.instances[c].signatures.at(fn);
}

// The copy a call to a generic function calls, as the check pass chose it: by the call node, in the body being
// lowered (a call in a copy is in the copy's table: sum_sq<int, int> calls sq<int>, sum_sq<float, float> sq<float>)
uint32_t Lowerer::called_copy(uint32_t call)
{
    const std::unordered_map<uint32_t, uint32_t>& calls = copy == NoInstance ? in.calls : in.instances[copy].calls;
    auto it = calls.find(call);
    return it == calls.end() ? NoInstance : it->second;
}

// A copy's name is the function's with its argument types, as the interpreter's messages write it. It is not a
// valid identifier, so MLIR prints it quoted: @"scale<int, int>".
std::string Lowerer::symbol(uint32_t fn, uint32_t c)
{
    if (tree.kind(fn) == NodeKind::Ignite) return "main";
    std::string s(tree.spelling(fn));
    if (c == NoInstance) return s;
    const std::vector<TypeId>& args = in.instances[c].args;
    for (size_t k = 0; k < args.size(); k++) s += (k == 0 ? "<" : ", ") + type_name(in, args[k]);
    return s + ">";
}

// A number starts at zero, as the interpreter's do. A tensor has no zero to start from (zeros of what shape?), so
// it starts as ub.poison: a value of the type that is not any tensor, and that nothing reads.
mlir::Value Lowerer::initial(uint32_t n, mlir::Type t)
{
    if (llvm::isa<nova::TensorType>(t)) return builder.create<mlir::ub::PoisonOp>(loc(n), t);
    return builder.create<mlir::arith::ConstantOp>(loc(n), builder.getZeroAttr(t));
}

// Several types at once, as for a function's parameters or results; false (and lowering stops) at the first one
// lowering has no type for
bool Lowerer::lower_types(uint32_t n, const std::vector<TypeId>& from, llvm::SmallVector<mlir::Type>& to)
{
    for (TypeId t : from)
    {
        mlir::Type m = type(t);
        if (!m)
        {
            fail(n, "a value of type " + type_name(in, t));
            return false;
        }
        to.push_back(m);
    }
    return true;
}

mlir::OwningOpRef<mlir::ModuleOp> Lowerer::run(std::string& errorOut)
{
    mlir::OwningOpRef<mlir::ModuleOp> module = mlir::ModuleOp::create(loc(tree.root()));
    builder.setInsertionPointToEnd(module->getBody());
    find_loops(tree.root(), 0);
    for (uint32_t d : tree.children(tree.root()))
    {
        std::vector<uint32_t> kids = tree.children(d);
        if (tree.kind(d) == NodeKind::Ignite) function(d, kids[0], {}, Signature{});  // func.func @main()
        else if (tree.kind(d) == NodeKind::FunctionDecl && is_kernel(d))
            kernel(d, kids.back(), tree.children(kids[0]), in.signatures.at(d));
        else if (tree.kind(d) == NodeKind::FunctionDecl)  // children: ParamList, ReturnTypes if written, Block
        {
            if (!in.signatures.at(d).generic) function(d, kids.back(), tree.children(kids[0]), in.signatures.at(d));
            for (uint32_t c = 0; c < in.instances.size() && ok(); c++)  // a generic one: each copy the check pass
            {                                                            // made (one no call makes is never lowered)
                if (in.instances[c].decl != d) continue;
                copy = c;
                builder.setInsertionPointToEnd(module->getBody());
                function(d, kids.back(), tree.children(kids[0]), signature(d, c));
                copy = NoInstance;
            }
        }
        else fail(d, "this declaration");
        if (!ok()) break;
        builder.setInsertionPointToEnd(module->getBody());
    }
    if (!ok())
    {
        errorOut = error;
        return nullptr;
    }
    return module;
}

// A function (or ignite, as main): a func.func whose entry block's arguments are the parameters. Its variables
// start afresh: a function sees only its parameters. If it has a return, the return flag starts false; the return
// slots start at zero, so every path has a value to return, and the func.return at the end returns them.
void Lowerer::function(uint32_t d, uint32_t body, const std::vector<uint32_t>& params, const Signature& sig)
{
    llvm::SmallVector<mlir::Type> ins;
    results.clear();
    if (!lower_types(d, sig.params, ins) || !lower_types(d, sig.returns, results)) return;
    auto f = builder.create<mlir::func::FuncOp>(loc(d), symbol(d, copy), builder.getFunctionType(ins, results));
    for (uint32_t k : tree.children(d))  // @memory(80 GiB): its bytes, for --nova-function-budgets (the parser checked them)
    {
        if (tree.kind(k) == NodeKind::Memory)
            f->setAttr("nova.memory", builder.getI64IntegerAttr(*memory_bytes(*tree.tokens, tree.nodes[k].token)));
        if (tree.kind(k) == NodeKind::Fidelity)  // @fidelity(0.9): for --atom-fidelity
            f->setAttr("nova.fidelity", builder.getF64FloatAttr(*fidelity_value(*tree.tokens, tree.nodes[k].token)));
    }
    mlir::Block* entry = f.addEntryBlock();
    builder.setInsertionPointToStart(entry);

    values.clear();
    for (size_t k = 0; k < params.size(); k++) values[in.refs[params[k]]] = entry->getArgument(k);
    if (contains(body, NodeKind::Return))
        values[ret_flag()] = builder.create<mlir::arith::ConstantOp>(loc(d), builder.getBoolAttr(false));
    for (size_t k = 0; k < results.size(); k++)
        values[ret_value(k)] = initial(d, results[k]);

    block(body);
    if (!ok()) return;
    llvm::SmallVector<mlir::Value> out;
    for (size_t k = 0; k < results.size(); k++) out.push_back(values[ret_value(k)]);
    builder.create<mlir::func::ReturnOp>(loc(d), out);
}

// ---------------------------------------------------------------------------------------------------------------
// @kernel functions (docs/KERNELS.md). A kernel runs on a GPU, compiled by Triton, so it is lowered in Triton's
// terms: a func.func marked tile.kernel; Tensor parameters are pointers to their f32 data, int is i32 and float f32
// (Triton's index and value types; a double literal in a kernel is f32 too). A Block<T> is a builtin tensor of the
// block's size, which tile.arange fixes; a scalar meeting a block is splat to it, and blocks of shapes N x 1 and 1 x M
// are broadcast to N x M. A for loop counting up by a step is an scf.for that carries the variables its body
// assigns (the accumulator of a matmul), as Triton's loops are.

bool Lowerer::is_kernel(uint32_t d)
{
    for (uint32_t k : tree.children(d))
        if (tree.kind(k) == NodeKind::Kernel) return true;
    return false;
}

mlir::Type Lowerer::kernel_type(uint32_t n, TypeId t)
{
    const Type& ty = in.types[t];
    switch (ty.kind)
    {
        case TypeKind::Int:     return builder.getI32Type();
        case TypeKind::Float:
        case TypeKind::Double:  return builder.getF32Type();
        case TypeKind::Bool:    return builder.getI1Type();
        case TypeKind::Tensor:  return tile::PtrType::get(builder.getContext(), builder.getF32Type());
        default:                fail(n, "a value of type " + type_name(in, t) + " in a kernel"); return nullptr;
    }
}

void Lowerer::kernel(uint32_t d, uint32_t body, const std::vector<uint32_t>& params, const Signature& sig)
{
    llvm::SmallVector<mlir::Type> ins;
    for (size_t k = 0; k < sig.params.size(); k++)
    {
        mlir::Type t = kernel_type(params[k], sig.params[k]);
        if (!t) return;
        ins.push_back(t);
    }
    auto f = builder.create<mlir::func::FuncOp>(loc(d), symbol(d, NoInstance), builder.getFunctionType(ins, {}));
    f->setAttr("tile.kernel", builder.getUnitAttr());
    mlir::Block* entry = f.addEntryBlock();
    builder.setInsertionPointToStart(entry);
    values.clear();
    for (size_t k = 0; k < params.size(); k++) values[in.refs[params[k]]] = entry->getArgument(k);
    for (uint32_t s : tree.children(body))
    {
        kernel_statement(s);
        if (!ok()) return;
    }
    builder.create<mlir::func::ReturnOp>(loc(d));
}

void Lowerer::kernel_statement(uint32_t n)
{
    std::vector<uint32_t> kids = tree.children(n);
    switch (tree.kind(n))
    {
        case NodeKind::VarDecl:  // Block<int> offsets = ...: a value, as any variable
        {
            if (kids.size() != 2)
            {
                fail(n, "a kernel variable without a value");
                return;
            }
            mlir::Value v = kernel_expr(kids[1]);
            if (ok()) values[in.refs[n]] = v;
            return;
        }
        case NodeKind::Assign:
            if (tree.kind(kids[0]) != NodeKind::Name)
            {
                fail(n, "this assignment in a kernel");
                return;
            }
            if (mlir::Value v = kernel_expr(kids[1]); ok()) values[in.refs[kids[0]]] = v;
            return;
        case NodeKind::CompoundAssign:  // x += v is x = x + v
        {
            static const TokenType ops[] = {PLUS, MINUS, MULT, DIV};
            if (tree.kind(kids[0]) != NodeKind::Name)
            {
                fail(n, "this assignment in a kernel");
                return;
            }
            mlir::Value old = kernel_expr(kids[0]), v = kernel_expr(kids[1]);
            if (!ok()) return;
            mlir::Value now = kernel_binary(n, ops[tree.token(n).kind - PLUSEQ], old, v);
            if (ok()) values[in.refs[kids[0]]] = now;
            return;
        }
        case NodeKind::For:
            kernel_loop(n);
            return;
        case NodeKind::ExprStatement:
            kernel_expr(kids[0]);
            return;
        case NodeKind::Pass:
            return;
        default:
            fail(n, "this statement in a kernel (for loops counting up, assignments, tile calls)");
            return;
    }
}

mlir::Value Lowerer::kernel_expr(uint32_t n)
{
    if (!ok()) return nullptr;
    std::vector<uint32_t> kids = tree.children(n);
    std::string text(tree.spelling(n));
    switch (tree.kind(n))
    {
        case NodeKind::IntLiteral:
            return builder.create<mlir::arith::ConstantOp>(loc(n), builder.getI32IntegerAttr(int32_t(std::strtoll(text.c_str(), nullptr, 10))));
        case NodeKind::FloatLiteral:
            return builder.create<mlir::arith::ConstantOp>(loc(n), builder.getF32FloatAttr(float(std::strtod(text.c_str(), nullptr))));
        case NodeKind::BoolLiteral:
            return builder.create<mlir::arith::ConstantOp>(loc(n), builder.getBoolAttr(tree.token(n).kind == TRUE));
        case NodeKind::Name:
        {
            auto v = values.find(in.refs[n]);
            if (v == values.end()) return fail(n, "'" + text + "' here");
            return v->second;
        }
        case NodeKind::Paren:
            return kernel_expr(kids[0]);
        case NodeKind::Unary:
        {
            mlir::Value x = kernel_expr(kids[0]);
            if (!ok()) return nullptr;
            if (tree.token(n).kind == NOT) return fail(n, "'not' in a kernel");
            mlir::Type e = mlir::getElementTypeOrSelf(x.getType());
            if (e.isF32()) return builder.create<mlir::arith::NegFOp>(loc(n), x);
            mlir::Value zero = builder.create<mlir::arith::ConstantOp>(loc(n), builder.getI32IntegerAttr(0));
            return kernel_binary(n, MINUS, zero, x);
        }
        case NodeKind::Binary:
        {
            mlir::Value l = kernel_expr(kids[0]);
            mlir::Value r = kernel_expr(kids[1]);
            if (!ok()) return nullptr;
            return kernel_binary(n, tree.token(n).kind, l, r);
        }
        case NodeKind::Call:
            return kernel_call(n);
        default:
            return fail(n, "this expression in a kernel");
    }
}

// for (int k = a; k < b; k += step): an scf.for on i32 from a to b, the variables the body assigns carried through it
void Lowerer::kernel_loop(uint32_t n)
{
    std::vector<uint32_t> kids = tree.children(n);  // the start, the condition, the step, Block
    uint32_t start = kids[0], cond = kids[1], step = kids[2], body = kids[3];
    std::vector<uint32_t> c = tree.children(cond), s = tree.children(step);
    bool counting = tree.kind(start) == NodeKind::VarDecl && tree.children(start).size() == 2 &&
                    tree.kind(cond) == NodeKind::Binary && tree.token(cond).kind == LESS &&
                    tree.kind(c[0]) == NodeKind::Name && in.refs[c[0]] == in.refs[start] &&
                    tree.kind(step) == NodeKind::CompoundAssign && tree.token(step).kind == PLUSEQ &&
                    tree.kind(s[0]) == NodeKind::Name && in.refs[s[0]] == in.refs[start];
    if (!counting)
    {
        fail(n, "this loop in a kernel: a kernel's loop counts up, for (int k = a; k < b; k += step)");
        return;
    }
    mlir::Value lb = kernel_expr(tree.children(start)[1]), ub = kernel_expr(c[1]), st = kernel_expr(s[1]);
    if (!ok()) return;
    std::vector<uint32_t> vars = assigned(first(body), body + 1);  // the variables from before the loop it changes
    llvm::SmallVector<mlir::Value> inits;
    for (uint32_t v : vars) inits.push_back(values[v]);
    auto loop = builder.create<mlir::scf::ForOp>(loc(n), lb, ub, st, inits);
    mlir::Block* b = loop.getBody();
    mlir::OpBuilder::InsertionGuard guard(builder);
    if (b->mightHaveTerminator()) builder.setInsertionPoint(b->getTerminator());
    else builder.setInsertionPointToEnd(b);
    values[in.refs[start]] = loop.getInductionVar();
    for (size_t i = 0; i < vars.size(); i++) values[vars[i]] = loop.getRegionIterArgs()[i];
    for (uint32_t st2 : tree.children(body))
    {
        kernel_statement(st2);
        if (!ok()) return;
    }
    if (!vars.empty())
    {
        llvm::SmallVector<mlir::Value> out;
        for (uint32_t v : vars) out.push_back(values[v]);
        builder.create<mlir::scf::YieldOp>(loc(n), out);
    }
    for (size_t i = 0; i < vars.size(); i++) values[vars[i]] = loop.getResult(i);
    values.erase(in.refs[start]);  // k is the loop's own
}

// v as a block of shape 'to': a scalar splat, a block's axes of size 1 broadcast
mlir::Value Lowerer::kernel_broadcast(uint32_t n, mlir::Value v, mlir::RankedTensorType to)
{
    auto from = llvm::dyn_cast<mlir::RankedTensorType>(v.getType());
    mlir::Type element = mlir::getElementTypeOrSelf(v.getType());
    auto target = mlir::RankedTensorType::get(to.getShape(), element);
    if (!from) return builder.create<tile::SplatOp>(loc(n), target, v);
    if (from.getShape() == to.getShape()) return v;
    return builder.create<tile::BroadcastOp>(loc(n), target, v);
}

// Several values broadcast to one block shape, each axis the largest of theirs (1 broadcasts); scalars splat
bool Lowerer::kernel_common(uint32_t n, llvm::MutableArrayRef<mlir::Value> vs)
{
    llvm::SmallVector<int64_t> shape;
    for (mlir::Value v : vs)
    {
        auto t = llvm::dyn_cast<mlir::RankedTensorType>(v.getType());
        if (!t) continue;
        if (shape.empty()) shape.assign(t.getShape().begin(), t.getShape().end());
        else if (int64_t(shape.size()) != t.getRank())
        {
            fail(n, "blocks of different ranks (make a 1D block 2D with tile.column or tile.row)");
            return false;
        }
        else
            for (int64_t i = 0; i < t.getRank(); i++)
            {
                int64_t a = shape[i], b = t.getDimSize(i);
                if (a != b && a != 1 && b != 1)
                {
                    fail(n, "blocks whose shapes do not broadcast (" + std::to_string(a) + " and " + std::to_string(b) + ")");
                    return false;
                }
                shape[i] = std::max(a, b);
            }
    }
    if (shape.empty()) return true;
    auto to = mlir::RankedTensorType::get(shape, builder.getF32Type());
    for (mlir::Value& v : vs) v = kernel_broadcast(n, v, to);
    return true;
}

// Elementwise, a scalar splat to the block's shape and N x 1 with 1 x M broadcast to N x M; int ops are signed
// (Triton's ints are i32)
mlir::Value Lowerer::kernel_binary(uint32_t n, TokenType op, mlir::Value l, mlir::Value r)
{
    auto lb = llvm::dyn_cast<mlir::RankedTensorType>(l.getType()), rb = llvm::dyn_cast<mlir::RankedTensorType>(r.getType());
    if (lb && rb && lb.getShape() != rb.getShape())
    {
        if (lb.getRank() != rb.getRank()) return fail(n, "blocks of different ranks (make a 1D block 2D with tile.column or tile.row)");
        llvm::SmallVector<int64_t> shape;
        for (int64_t i = 0; i < lb.getRank(); i++)
        {
            int64_t a = lb.getDimSize(i), b = rb.getDimSize(i);
            if (a != b && a != 1 && b != 1) return fail(n, "blocks whose shapes do not broadcast (" + std::to_string(a) + " and " + std::to_string(b) + ")");
            shape.push_back(std::max(a, b));
        }
        lb = mlir::RankedTensorType::get(shape, lb.getElementType());
    }
    mlir::RankedTensorType shape = lb ? lb : rb;
    if (shape)
    {
        l = kernel_broadcast(n, l, shape);
        r = kernel_broadcast(n, r, shape);
    }
    mlir::Location at = loc(n);
    bool f = mlir::getElementTypeOrSelf(l.getType()).isF32();
    using namespace mlir::arith;
    switch (op)
    {
        case PLUS:  return f ? (mlir::Value)builder.create<AddFOp>(at, l, r) : builder.create<AddIOp>(at, l, r);
        case MINUS: return f ? (mlir::Value)builder.create<SubFOp>(at, l, r) : builder.create<SubIOp>(at, l, r);
        case MULT:  return f ? (mlir::Value)builder.create<MulFOp>(at, l, r) : builder.create<MulIOp>(at, l, r);
        case DIV:   return f ? (mlir::Value)builder.create<DivFOp>(at, l, r) : builder.create<DivSIOp>(at, l, r);
        case MOD:   return builder.create<RemSIOp>(at, l, r);
        case AND:   return builder.create<AndIOp>(at, l, r);
        case OR:    return builder.create<OrIOp>(at, l, r);
        case EQEQ: case NOTEQUAL: case LESS: case GREATER: case LESSEQ: case GREATEREQ:
        {
            if (f)
            {
                CmpFPredicate p = op == EQEQ ? CmpFPredicate::OEQ : op == NOTEQUAL ? CmpFPredicate::UNE :
                                  op == LESS ? CmpFPredicate::OLT : op == GREATER ? CmpFPredicate::OGT :
                                  op == LESSEQ ? CmpFPredicate::OLE : CmpFPredicate::OGE;
                return builder.create<CmpFOp>(at, p, l, r);
            }
            CmpIPredicate p = op == EQEQ ? CmpIPredicate::eq : op == NOTEQUAL ? CmpIPredicate::ne :
                              op == LESS ? CmpIPredicate::slt : op == GREATER ? CmpIPredicate::sgt :
                              op == LESSEQ ? CmpIPredicate::sle : CmpIPredicate::sge;
            return builder.create<CmpIOp>(at, p, l, r);
        }
        default:    return fail(n, "this operator in a kernel");
    }
}

// tile.program_id, tile.arange, tile.load, tile.store; and float(x), int(x)
mlir::Value Lowerer::kernel_call(uint32_t n)
{
    std::vector<uint32_t> kids = tree.children(n);
    uint32_t callee = kids[0];
    std::vector<uint32_t> args(kids.begin() + 1, kids.end());
    mlir::Location at = loc(n);
    if (tree.kind(callee) == NodeKind::TypeName && args.size() == 1)  // float(i), int(x)
    {
        mlir::Value x = kernel_expr(args[0]);
        if (!ok()) return nullptr;
        bool toFloat = tree.token(callee).kind == FLOAT_TYPE || tree.token(callee).kind == DOUBLE_TYPE;
        mlir::Type e = mlir::getElementTypeOrSelf(x.getType());
        mlir::Type to = toFloat ? (mlir::Type)builder.getF32Type() : builder.getI32Type();
        if (e == to) return x;
        if (auto b = llvm::dyn_cast<mlir::RankedTensorType>(x.getType())) to = mlir::RankedTensorType::get(b.getShape(), to);
        if (toFloat) return builder.create<mlir::arith::SIToFPOp>(at, to, x);
        return builder.create<mlir::arith::FPToSIOp>(at, to, x);
    }
    if (tree.kind(callee) != NodeKind::Member || tree.spelling(tree.children(callee)[0]) != "tile")
        return fail(n, "this call in a kernel (tile.* and conversions only, for now)");
    std::string method(tree.spelling(callee));
    auto constant = [&](uint32_t a) { return int32_t(std::strtoll(std::string(tree.spelling(a)).c_str(), nullptr, 10)); };
    if (method == "program_id")
        return builder.create<tile::ProgramIdOp>(at, builder.getI32Type(), builder.getI32IntegerAttr(constant(args[0])));
    if (method == "arange")
    {
        int32_t start = constant(args[0]), end = constant(args[1]);
        int64_t size = int64_t(end) - start;
        if (size <= 0 || (size & (size - 1)) != 0)
            return fail(n, "a block of " + std::to_string(size) + " (tile.arange's size is a power of two, as Triton's)");
        auto t = mlir::RankedTensorType::get({size}, builder.getI32Type());
        return builder.create<tile::ArangeOp>(at, t, builder.getI32IntegerAttr(start), builder.getI32IntegerAttr(end));
    }
    if (method == "column" || method == "row")  // N -> N x 1, or 1 x N: tt.expand_dims
    {
        mlir::Value b = kernel_expr(args[0]);
        if (!ok()) return nullptr;
        auto t = llvm::dyn_cast<mlir::RankedTensorType>(b.getType());
        if (!t || t.getRank() != 1) return fail(n, "tile." + method + " of a block that is not 1D");
        int32_t axis = method == "column" ? 1 : 0;
        llvm::SmallVector<int64_t> shape(t.getShape());
        shape.insert(shape.begin() + axis, 1);
        return builder.create<tile::ExpandDimsOp>(at, mlir::RankedTensorType::get(shape, t.getElementType()), b,
                                                  builder.getI32IntegerAttr(axis));
    }
    if (method == "zeros")
    {
        llvm::SmallVector<int64_t> shape;
        for (uint32_t a : args) shape.push_back(constant(a));
        auto t = mlir::RankedTensorType::get(shape, builder.getF32Type());
        return builder.create<mlir::arith::ConstantOp>(at, mlir::DenseElementsAttr::get(t, builder.getF32FloatAttr(0).getValue()));
    }
    if (method == "dot" || method == "dot_tf32" || method == "dot_tf32x3")
    {
        mlir::Value a = kernel_expr(args[0]), b = kernel_expr(args[1]), acc = kernel_expr(args[2]);
        if (!ok()) return nullptr;
        auto d = builder.create<tile::DotOp>(at, acc.getType(), a, b, acc,
                                             method == "dot_tf32" ? builder.getUnitAttr() : nullptr,
                                             method == "dot_tf32x3" ? builder.getUnitAttr() : nullptr);
        if (mlir::failed(mlir::verify(d)))
        {
            d.erase();
            return fail(n, "tile." + method + " of these blocks");
        }
        return d;
    }
    if (method == "max" || method == "sum")  // along an axis, which the result loses
    {
        mlir::Value b = kernel_expr(args[0]);
        if (!ok()) return nullptr;
        auto t = llvm::dyn_cast<mlir::RankedTensorType>(b.getType());
        int32_t axis = constant(args[1]);
        if (!t || axis < 0 || axis >= t.getRank()) return fail(n, "tile." + method + " along an axis the block does not have");
        llvm::SmallVector<int64_t> shape(t.getShape());
        shape.erase(shape.begin() + axis);
        auto r = mlir::RankedTensorType::get(shape, t.getElementType());
        return builder.create<tile::ReduceOp>(at, r, b, builder.getStringAttr(method), builder.getI32IntegerAttr(axis));
    }
    if (method == "trans")  // a 2-D block's axes swapped (tt.trans)
    {
        mlir::Value b = kernel_expr(args[0]);
        if (!ok()) return nullptr;
        auto t = llvm::dyn_cast<mlir::RankedTensorType>(b.getType());
        if (!t || t.getRank() != 2) return fail(n, "tile.trans of a block that is not 2-D (it swaps two axes)");
        auto r = mlir::RankedTensorType::get({t.getDimSize(1), t.getDimSize(0)}, t.getElementType());
        return builder.create<tile::TransOp>(at, r, b);
    }
    if (method == "exp" || method == "sqrt")
    {
        mlir::Value b = kernel_expr(args[0]);
        if (!ok()) return nullptr;
        if (!llvm::isa<mlir::RankedTensorType>(b.getType()))
            return fail(n, "tile." + method + " of a number (it takes a block)");
        if (method == "sqrt") return builder.create<tile::SqrtOp>(at, b.getType(), b);
        return builder.create<tile::ExpOp>(at, b.getType(), b);
    }
    if (method == "maximum" || method == "where")
    {
        llvm::SmallVector<mlir::Value> v;
        for (uint32_t a : args) v.push_back(kernel_expr(a));
        if (!ok()) return nullptr;
        if (method == "maximum")
        {
            if (!kernel_common(n, v)) return nullptr;
            return builder.create<mlir::arith::MaxNumFOp>(at, v[0], v[1]);
        }
        // where(mask, a, b): the values to one shape, then the mask to theirs
        llvm::SmallVector<mlir::Value> all = {v[0], v[1], v[2]};
        if (!kernel_common(n, llvm::MutableArrayRef<mlir::Value>(all).drop_front())) return nullptr;
        auto shape = llvm::dyn_cast<mlir::RankedTensorType>(all[1].getType());
        if (!shape) return fail(n, "tile.where of numbers alone (it chooses between blocks)");
        all[0] = kernel_broadcast(n, all[0], shape);
        if (!kernel_common(n, all)) return nullptr;
        return builder.create<mlir::arith::SelectOp>(at, all[0], all[1], all[2]);
    }
    if (method == "load" || method == "store" || method == "load_int" || method == "load_bf16")
    {
        llvm::SmallVector<mlir::Value> v;
        for (uint32_t a : args) v.push_back(kernel_expr(a));
        if (!ok()) return nullptr;
        auto offsets = llvm::dyn_cast<mlir::RankedTensorType>(v[1].getType());
        if (!offsets) return fail(args[1], "offsets that are not a block");
        // The mask (and a stored value) to the offsets' shape: a 64 x 1 mask of rows covers a 64 x 64 block
        size_t mask = method == "store" ? 3 : 2;
        for (size_t i = 2; i < v.size(); i++)
        {
            auto t = llvm::dyn_cast<mlir::RankedTensorType>(v[i].getType());
            if (t && t.getShape() == offsets.getShape()) continue;
            if (t && t.getRank() != offsets.getRank()) return fail(args[i], "a block of another rank than the offsets");
            if (t)
                for (int64_t d = 0; d < t.getRank(); d++)
                    if (t.getDimSize(d) != 1 && t.getDimSize(d) != offsets.getDimSize(d))
                        return fail(args[i], "a block that does not broadcast to the offsets' shape");
            v[i] = kernel_broadcast(n, v[i], offsets);
        }
        (void)mask;
        if (method == "load")
        {
            auto t = mlir::RankedTensorType::get(offsets.getShape(), builder.getF32Type());
            return builder.create<tile::LoadOp>(at, t, v[0], v[1], v.size() > 2 ? v[2] : mlir::Value());
        }
        if (method == "load_int")  // the same address as int32 (tt.bitcast), then a load
        {
            auto i32 = builder.getI32Type();
            mlir::Value p = builder.create<tile::PtrCastOp>(at, tile::PtrType::get(builder.getContext(), i32), v[0]);
            auto t = mlir::RankedTensorType::get(offsets.getShape(), i32);
            return builder.create<tile::LoadOp>(at, t, p, v[1], v.size() > 2 ? v[2] : mlir::Value());
        }
        if (method == "load_bf16")  // the same address as bf16 (tt.bitcast), a load, then each widened to f32
        {
            auto bf16 = builder.getBF16Type();
            mlir::Value p = builder.create<tile::PtrCastOp>(at, tile::PtrType::get(builder.getContext(), bf16), v[0]);
            auto t = mlir::RankedTensorType::get(offsets.getShape(), bf16);
            mlir::Value x = builder.create<tile::LoadOp>(at, t, p, v[1], v.size() > 2 ? v[2] : mlir::Value());
            auto f = mlir::RankedTensorType::get(offsets.getShape(), builder.getF32Type());
            return builder.create<mlir::arith::ExtFOp>(at, f, x);
        }
        builder.create<tile::StoreOp>(at, v[0], v[1], v[2], v.size() > 3 ? v[3] : mlir::Value());
        return nullptr;
    }
    return fail(n, "tile." + method);
}

bool Lowerer::contains(uint32_t n, NodeKind k)
{
    for (uint32_t m = first(n); m <= n; m++)
        if (tree.kind(m) == k) return true;
    return false;
}

// The loop each break and continue leaves: the innermost one around it. (The check pass has made sure there is one.)
void Lowerer::find_loops(uint32_t n, uint32_t loop)
{
    NodeKind k = tree.kind(n);
    if (k == NodeKind::Break || k == NodeKind::Continue) owner[n] = loop;
    if (k == NodeKind::While || k == NodeKind::DoWhile || k == NodeKind::For) loop = n;
    for (uint32_t c : tree.children(n)) find_loops(c, loop);
}

void Lowerer::block(uint32_t n)
{
    statements(tree.children(n), 0);
}

// The statements from list[i] on. After one that may break or continue, the rest run only if it did not.
void Lowerer::statements(const std::vector<uint32_t>& list, size_t i)
{
    for (; i < list.size(); i++)
    {
        statement(list[i]);
        if (!ok()) return;
        std::vector<uint32_t> flags = jumps(list[i]);
        if (!flags.empty() && i + 1 < list.size())
        {
            unless(flags, list, i + 1);
            return;
        }
    }
}

// The statements from list[i] on, run only when none of 'flags' is set: scf.if (not (flag or flag ...)). Like an if
// with no else, it passes out the variables they may assign, and the flags they may set.
void Lowerer::unless(const std::vector<uint32_t>& flags, const std::vector<uint32_t>& list, size_t i)
{
    if (flags.empty()) return statements(list, i);
    uint32_t n = list[i];
    mlir::Value jumped = any(n, flags);
    mlir::Value one = builder.create<mlir::arith::ConstantOp>(loc(n), builder.getBoolAttr(true));
    mlir::Value go = builder.create<mlir::arith::XOrIOp>(loc(n), jumped, one);

    std::vector<uint32_t> vars = assigned(first(n), list.back() + 1);
    llvm::SmallVector<mlir::Type> types;
    for (uint32_t v : vars) types.push_back(values[v].getType());
    auto op = builder.create<mlir::scf::IfOp>(loc(n), types, go, !vars.empty());

    llvm::DenseMap<uint32_t, mlir::Value> before = values;
    enter(op.thenBlock());
    statements(list, i);
    yield(n, vars);
    values = before;
    if (!vars.empty() && ok())
    {
        enter(op.elseBlock());  // skipped: everything keeps its value
        yield(n, vars);
    }
    if (!ok()) return;
    builder.setInsertionPointAfter(op);
    for (size_t k = 0; k < vars.size(); k++) values[vars[k]] = op.getResult(k);
}

void Lowerer::statement(uint32_t n)
{
    std::vector<uint32_t> kids = tree.children(n);
    switch (tree.kind(n))
    {
        case NodeKind::VarDecl:  // int x = 10: x's first value; int x alone starts at zero
        {
            uint32_t var = in.refs[n];
            mlir::Type t = type(var_type(var));
            if (!t) { fail(n, "a variable of type " + type_name(in, var_type(var))); return; }
            mlir::Value v = kids.size() == 2 ? convert(n, expr(kids[1]), t) : initial(n, t);
            if (ok()) values[var] = v;
            return;
        }
        case NodeKind::MultiDecl:  // int q, int r = divmod(17, 5): children: VarDecl..., then the call
        {
            llvm::SmallVector<mlir::Value> got = call(kids.back());
            for (size_t k = 0; k + 1 < kids.size() && ok(); k++)
            {
                uint32_t var = in.refs[kids[k]];
                mlir::Type t = type(var_type(var));
                if (!t) { fail(kids[k], "a variable of type " + type_name(in, var_type(var))); return; }
                values[var] = convert(kids[k], got[k], t);
            }
            return;
        }
        case NodeKind::Return:  // children: the values. Fills the return slots and sets the return flag.
        {
            for (size_t k = 0; k < kids.size(); k++)
            {
                mlir::Value v = convert(kids[k], expr(kids[k]), results[k]);
                if (!ok()) return;
                values[ret_value(k)] = v;
            }
            values[ret_flag()] = builder.create<mlir::arith::ConstantOp>(loc(n), builder.getBoolAttr(true));
            return;
        }
        case NodeKind::Assign:  // x = value: x now holds a new value
            assign(kids[0], expr(kids[1]));
            return;
        case NodeKind::CompoundAssign:  // x += value is x = x + value
        {
            static const TokenType ops[] = {PLUS, MINUS, MULT, DIV};
            TokenType op = ops[tree.token(n).kind - PLUSEQ];  // PLUSEQ, MINUSEQ, MULTEQ, DIVEQ, in that order
            if (tree.kind(kids[0]) == NodeKind::Index)  // t[i, j] += x: get, then set; t and i, j are lowered once
            {
                mlir::Value t;
                llvm::SmallVector<mlir::Value> at;
                if (!subscript(kids[0], t, at)) return;
                mlir::Type element = llvm::cast<nova::TensorType>(t.getType()).getElementType();
                mlir::Value old = builder.create<nova::GetOp>(loc(n), element, t, at);
                mlir::Value now = arithmetic(n, op, old, convert(n, expr(kids[1]), element), element);
                if (ok()) builder.create<nova::SetOp>(loc(n), now, t, at);
                return;
            }
            mlir::Value old = expr(kids[0]);
            mlir::Value value = expr(kids[1]);
            if (!ok()) return;
            if (llvm::isa<nova::TensorType>(old.getType()))  // t += u, t *= k: a new tensor, which t then names
                assign(kids[0], tensor_arith(n, op, old, value));
            else assign(kids[0], arithmetic(n, op, old, convert(n, value, old.getType()), old.getType()));
            return;
        }
        case NodeKind::ExprStatement:
            expr(kids[0]);
            return;
        case NodeKind::Pass:
            return;
        case NodeKind::If:  // children: the condition, Block, then Elif... and Else
            if_chain(kids, 0, assigned(first(n), n));
            return;
        case NodeKind::While:    // children: the condition, Block
            loop(n, kids[0], kids[1], 0, false);
            return;
        case NodeKind::DoWhile:  // children: Block, the condition. The body runs before the first test.
            loop(n, kids[1], kids[0], 0, true);
            return;
        case NodeKind::For:      // children: the start, the condition, the step (each may be Empty), Block
            // the start runs once, in the enclosing scope: for (int i = 0; ...) declares an i that outlives the loop
            if (tree.kind(kids[0]) != NodeKind::Empty) statement(kids[0]);
            loop(n, kids[1], kids[3], kids[2], false);
            return;
        case NodeKind::Break:    // sets its loop's flag; what it skips tests the flag (statements(), loop())
        case NodeKind::Continue:
            values[flag(owner[n], tree.kind(n) == NodeKind::Continue)] =
                builder.create<mlir::arith::ConstantOp>(loc(n), builder.getBoolAttr(true));
            return;
        default:                 fail(n, "this statement");  return;
    }
}

// target = value, for a variable: an element (a[i] = v) or a field (p.x = v) is memory, not an SSA value
void Lowerer::assign(uint32_t target, mlir::Value value)
{
    if (!ok()) return;
    if (tree.kind(target) == NodeKind::Index)  // t[i, j] = x changes the tensor t names, not which tensor that is
    {
        mlir::Value t;
        llvm::SmallVector<mlir::Value> at;
        if (!subscript(target, t, at)) return;
        mlir::Value v = convert(target, value, llvm::cast<nova::TensorType>(t.getType()).getElementType());
        if (ok()) builder.create<nova::SetOp>(loc(target), v, t, at);
        return;
    }
    if (tree.kind(target) != NodeKind::Name) { fail(target, "an assignment to a field"); return; }
    uint32_t var = in.refs[target];
    mlir::Value v = convert(target, value, type(var_type(var)));
    if (ok()) values[var] = v;
}

// The variables an if, a loop or the code after a break must pass out: those the nodes [from, to) may assign that
// are live here, so declared before them. One declared inside is gone after it (block scope), so it is not passed
// out. A break or continue assigns its loop's flag, which is live only inside that loop, and a return the return
// flag and slots. The tree is in postorder, so a subtree, or a run of sibling statements with their subtrees, is a
// range of nodes: one pass, in source order.
std::vector<uint32_t> Lowerer::assigned(uint32_t from, uint32_t to)
{
    std::vector<uint32_t> vars;
    llvm::DenseSet<uint32_t> seen;
    for (uint32_t m = from; m < to; m++)
    {
        llvm::SmallVector<uint32_t, 4> keys;
        NodeKind k = tree.kind(m);
        if (k == NodeKind::Break || k == NodeKind::Continue) keys.push_back(flag(owner[m], k == NodeKind::Continue));
        else if (k == NodeKind::Return)
        {
            keys.push_back(ret_flag());
            for (size_t r = 0; r < results.size(); r++) keys.push_back(ret_value(r));
        }
        else if (k == NodeKind::Assign || k == NodeKind::CompoundAssign)
        {
            uint32_t target = tree.children(m)[0];
            if (tree.kind(target) == NodeKind::Name) keys.push_back(in.refs[target]);
        }
        else if (qpu_call(m))  // a gate gives its qubit variables new values, as an assignment does
        {
            std::vector<uint32_t> kids = tree.children(m);
            for (size_t a = 1; a < kids.size(); a++)
                if (tree.kind(kids[a]) == NodeKind::Name && var_type(in.refs[kids[a]]) == TypeTable::Qubit)
                    keys.push_back(in.refs[kids[a]]);
        }
        for (uint32_t key : keys)
            if (values.count(key) && seen.insert(key).second) vars.push_back(key);
    }
    return vars;
}

// The flags statement n may set: the return flag, and those of the loops around it, not of loops inside it (theirs
// are not live here)
std::vector<uint32_t> Lowerer::jumps(uint32_t n)
{
    std::vector<uint32_t> flags;
    for (uint32_t key : assigned(first(n), n + 1))
        if (is_flag(key)) flags.push_back(key);
    return flags;
}

// parts[i] is a condition and parts[i + 1] its block; after them come the Elif and Else nodes. One scf.if per
// condition: 'if a: A elif b: B else: C' is 'if a: A else: (if b: B else: C)'. The scf.if gives one result per
// variable in 'vars'; each branch yields what they hold at its end, and after it they hold its results.
void Lowerer::if_chain(const std::vector<uint32_t>& parts, size_t i, const std::vector<uint32_t>& vars)
{
    uint32_t cond = parts[i], body = parts[i + 1];
    mlir::Value c = convert(cond, expr(cond), builder.getI1Type());
    if (!ok()) return;

    llvm::SmallVector<mlir::Type> types;
    for (uint32_t v : vars) types.push_back(values[v].getType());
    size_t rest = i + 2;  // the next Elif or Else, if any
    bool otherwise = rest < parts.size() || !vars.empty();  // a branch with results needs both sides
    auto op = builder.create<mlir::scf::IfOp>(loc(cond), types, c, otherwise);

    llvm::DenseMap<uint32_t, mlir::Value> before = values;  // each side starts from the values before the if
    enter(op.thenBlock());
    block(body);
    yield(body, vars);
    values = before;
    if (otherwise && ok())
    {
        enter(op.elseBlock());
        if (rest < parts.size() && tree.kind(parts[rest]) == NodeKind::Elif)
        {
            std::vector<uint32_t> elif = tree.children(parts[rest]);  // the condition, Block
            std::vector<uint32_t> next = {elif[0], elif[1]};
            next.insert(next.end(), parts.begin() + rest + 1, parts.end());
            if_chain(next, 0, vars);
        }
        else if (rest < parts.size()) block(tree.children(parts[rest])[0]);  // Else: its Block
        yield(rest < parts.size() ? parts[rest] : cond, vars);
        values = before;
    }
    if (!ok()) return;
    builder.setInsertionPointAfter(op);
    for (size_t k = 0; k < vars.size(); k++) values[vars[k]] = op.getResult(k);
}

// An scf.if without results gets its scf.yield when it is made; one with results gets it from yield()
void Lowerer::enter(mlir::Block* b)
{
    if (!b->empty() && b->back().hasTrait<mlir::OpTrait::IsTerminator>()) builder.setInsertionPoint(&b->back());
    else builder.setInsertionPointToEnd(b);
}

void Lowerer::yield(uint32_t n, const std::vector<uint32_t>& vars)
{
    if (!ok() || vars.empty()) return;
    builder.create<mlir::scf::YieldOp>(loc(n), current(vars));
}

llvm::SmallVector<mlir::Value> Lowerer::current(const std::vector<uint32_t>& vars)
{
    llvm::SmallVector<mlir::Value> out;
    for (uint32_t v : vars) out.push_back(values[v]);
    return out;
}

// while (cond): body, with for's step after the body; with bodyFirst, do: body while (cond). One scf.while:
//
//   %results = scf.while (%a = <values before the loop>) {     the 'before' region: is there another iteration?
//     scf.condition(%cond) <values>                            false: they are the loop's results
//   } do {                                                     true: they go to the 'after' region
//   ^bb0(%b):
//     <body, step>
//     scf.yield <values>                                       back to the top, as the next iteration's %a
//   }
//
// The before region may do work ahead of the test, so a do-while's body goes there and its after region only
// passes the values back.
//
// With a break, the break flag starts false and is carried like a variable; the condition becomes
// 'brk ? false : cond' (an scf.if, so cond is not run after a break), and for's step runs only without a break.
// A return in the body ends the loop the same way, with the return flag. With a continue, the continue flag is
// false at the start of each body and only skips the rest of it.
void Lowerer::loop(uint32_t n, uint32_t cond, uint32_t body, uint32_t step, bool bodyFirst)
{
    uint32_t brk = flag(n, false), cont = flag(n, true);
    bool breaks = false, continues = false;
    for (uint32_t m = first(body); m < body; m++)
    {
        if (tree.kind(m) == NodeKind::Break && owner[m] == n) breaks = true;
        if (tree.kind(m) == NodeKind::Continue && owner[m] == n) continues = true;
    }
    std::vector<uint32_t> stops;  // the flags that end the loop early
    if (breaks) stops.push_back(brk);
    if (contains(body, NodeKind::Return)) stops.push_back(ret_flag());
    mlir::Value no;  // false: the flags' first value, and the condition once one of 'stops' is set
    if (continues || !stops.empty()) no = builder.create<mlir::arith::ConstantOp>(loc(n), builder.getBoolAttr(false));
    if (breaks) values[brk] = no;

    std::vector<uint32_t> vars = assigned(first(n), n);  // with brk, if there is a break
    llvm::SmallVector<mlir::Type> types;
    for (uint32_t v : vars) types.push_back(values[v].getType());
    auto op = builder.create<mlir::scf::WhileOp>(loc(n), types, current(vars));
    llvm::DenseMap<uint32_t, mlir::Value> before = values;

    auto run_body = [&]
    {
        if (continues) values[cont] = no;
        block(body);
        values.erase(cont);  // the continue flag lives in the body only
    };

    iteration(op.getBefore(), vars, n);
    if (bodyFirst) run_body();
    mlir::Value c;
    if (!stops.empty() && ok())
    {
        auto test = builder.create<mlir::scf::IfOp>(loc(n), mlir::TypeRange{builder.getI1Type()}, any(n, stops), true);
        builder.setInsertionPointToEnd(test.thenBlock());
        builder.create<mlir::scf::YieldOp>(loc(n), no);
        builder.setInsertionPointToEnd(test.elseBlock());
        mlir::Value more = condition(cond);
        if (ok()) builder.create<mlir::scf::YieldOp>(loc(n), more);
        builder.setInsertionPointAfter(test);
        c = test.getResult(0);
    }
    else c = condition(cond);
    if (!ok()) return;
    builder.create<mlir::scf::ConditionOp>(loc(n), c, current(vars));

    iteration(op.getAfter(), vars, n);
    if (!bodyFirst) run_body();
    if (step && tree.kind(step) != NodeKind::Empty)
        unless(stops, {step}, 0);
    if (!ok()) return;
    builder.create<mlir::scf::YieldOp>(loc(n), current(vars));

    values = before;
    builder.setInsertionPointAfter(op);
    for (size_t k = 0; k < vars.size(); k++) values[vars[k]] = op.getResult(k);
    values.erase(brk);  // the break flag ends with the loop
}

mlir::Value Lowerer::any(uint32_t n, const std::vector<uint32_t>& flags)
{
    mlir::Value v = values[flags[0]];
    for (size_t k = 1; k < flags.size(); k++) v = builder.create<mlir::arith::OrIOp>(loc(n), v, values[flags[k]]);
    return v;
}

// A loop's condition as an i1. A for with none, for (;;), tests true.
mlir::Value Lowerer::condition(uint32_t cond)
{
    if (tree.kind(cond) == NodeKind::Empty)
        return builder.create<mlir::arith::ConstantOp>(loc(cond), builder.getBoolAttr(true));
    return convert(cond, expr(cond), builder.getI1Type());
}

// One of scf.while's regions: a block with an argument per variable, which the variables hold inside it.
// createBlock also puts the builder at the block's end.
void Lowerer::iteration(mlir::Region& r, const std::vector<uint32_t>& vars, uint32_t n)
{
    llvm::SmallVector<mlir::Type> types;
    for (uint32_t v : vars) types.push_back(values[v].getType());
    llvm::SmallVector<mlir::Location> locs(vars.size(), loc(n));
    mlir::Block* b = builder.createBlock(&r, {}, types, locs);
    for (size_t k = 0; k < vars.size(); k++) values[vars[k]] = b->getArgument(k);
}

mlir::Value Lowerer::expr(uint32_t n)
{
    if (!ok()) return nullptr;
    switch (tree.kind(n))
    {
        case NodeKind::IntLiteral:
        case NodeKind::FloatLiteral:
        case NodeKind::BoolLiteral:  return literal(n);
        case NodeKind::Name:         // the value the variable holds here
        {
            auto v = values.find(in.refs[n]);
            if (v == values.end()) return fail(n, "'" + std::string(tree.spelling(n)) + "' as a value");
            return v->second;
        }
        case NodeKind::Paren:        return expr(tree.children(n)[0]);
        case NodeKind::Unary:        return unary(n);
        case NodeKind::Binary:       return binary(n);
        case NodeKind::Index:        // t[i, j]: one element
        {
            mlir::Value t;
            llvm::SmallVector<mlir::Value> at;
            if (!subscript(n, t, at)) return nullptr;
            mlir::Type element = llvm::cast<nova::TensorType>(t.getType()).getElementType();
            return builder.create<nova::GetOp>(loc(n), element, t, at);
        }
        case NodeKind::Call:         // as a value: its one result (a call that gives none is a statement)
        {
            llvm::SmallVector<mlir::Value> got = call(n);
            return got.empty() ? nullptr : got[0];
        }
        case NodeKind::Member:       // t.T, a tensor's transpose (its other members, and fields, are not lowered yet)
        {
            if (tree.spelling(n) != "T") return fail(n, "'." + std::string(tree.spelling(n)) + "'");
            mlir::Value t = expr(tree.children(n)[0]);
            if (!t) return nullptr;
            if (!llvm::isa<nova::TensorType>(t.getType())) return fail(n, "'.T' of a value that is not a tensor");
            return builder.create<nova::TransposeOp>(loc(n), t.getType(), t);
        }
        default:                     return fail(n, "this expression");
    }
}

// 10, 2.5, true: an arith.constant of the literal's type
mlir::Value Lowerer::literal(uint32_t n)
{
    mlir::Type t = type_of(n);
    std::string text(tree.spelling(n));
    mlir::TypedAttr value;
    switch (tree.kind(n))
    {
        case NodeKind::IntLiteral:    value = builder.getIntegerAttr(t, std::strtoll(text.c_str(), nullptr, 10)); break;
        case NodeKind::FloatLiteral:  value = builder.getFloatAttr(t, std::strtod(text.c_str(), nullptr)); break;
        default:                      value = builder.getIntegerAttr(t, tree.token(n).kind == TRUE); break;
    }
    return builder.create<mlir::arith::ConstantOp>(loc(n), value);
}

// not x; -x. arith has no negation for integers (0 - x) and no 'not' (x xor true).
mlir::Value Lowerer::unary(uint32_t n)
{
    mlir::Value x = expr(tree.children(n)[0]);
    if (!ok()) return nullptr;
    if (llvm::isa<nova::TensorType>(x.getType()) && tree.token(n).kind != NOT) return negate(n, x);
    if (tree.token(n).kind == NOT)
    {
        mlir::Value one = builder.create<mlir::arith::ConstantOp>(loc(n), builder.getBoolAttr(true));
        return builder.create<mlir::arith::XOrIOp>(loc(n), truth(n, x), one);
    }
    if (llvm::isa<mlir::FloatType>(x.getType())) return builder.create<mlir::arith::NegFOp>(loc(n), x);
    mlir::Value zero = builder.create<mlir::arith::ConstantOp>(loc(n), builder.getZeroAttr(x.getType()));
    return builder.create<mlir::arith::SubIOp>(loc(n), zero, x);
}

mlir::Value Lowerer::binary(uint32_t n)
{
    TokenType op = tree.token(n).kind;
    if (op == AND || op == OR) return logical(n);
    std::vector<uint32_t> kids = tree.children(n);
    mlir::Value left = expr(kids[0]);
    mlir::Value right = expr(kids[1]);
    if (!ok()) return nullptr;
    if (op == AT) return builder.create<nova::MatmulOp>(loc(n), left.getType(), left, right);
    bool tensors = llvm::isa<nova::TensorType>(left.getType()) || llvm::isa<nova::TensorType>(right.getType());
    switch (op)
    {
        case EQEQ: case NOTEQUAL: case LESS: case GREATER: case LESSEQ: case GREATEREQ:
            if (tensors) return fail(n, "a comparison of tensors");
            return compare(n, op, left, right);
        default:
        {
            if (tensors) return tensor_arith(n, op, left, right);
            mlir::Type t = type_of(n);  // the check pass's: int with int, or the wider of float and double
            if (!t) return fail(n, "arithmetic on " + type_name(in, node_type(n)));
            return arithmetic(n, op, convert(n, left, t), convert(n, right, t), t);
        }
    }
}

// a and b; a or b. The right side runs only when the left does not decide (short-circuit), so it is control flow,
// not arith.andi: 'a and b' is scf.if a { yield b } else { yield false }, and 'a or b' is scf.if a { yield true }
// else { yield b }.
mlir::Value Lowerer::logical(uint32_t n)
{
    bool isAnd = tree.token(n).kind == AND;
    std::vector<uint32_t> kids = tree.children(n);
    mlir::Value left = convert(kids[0], expr(kids[0]), builder.getI1Type());
    if (!ok()) return nullptr;
    auto op = builder.create<mlir::scf::IfOp>(loc(n), mlir::TypeRange{builder.getI1Type()}, left, true);

    builder.setInsertionPointToEnd(isAnd ? op.thenBlock() : op.elseBlock());  // where the right side decides
    mlir::Value right = convert(kids[1], expr(kids[1]), builder.getI1Type());
    if (!ok()) return nullptr;
    builder.create<mlir::scf::YieldOp>(loc(n), right);

    builder.setInsertionPointToEnd(isAnd ? op.elseBlock() : op.thenBlock());  // where the left side decides
    mlir::Value decided = builder.create<mlir::arith::ConstantOp>(loc(n), builder.getBoolAttr(!isAnd));
    builder.create<mlir::scf::YieldOp>(loc(n), decided);

    builder.setInsertionPointAfter(op);
    return op.getResult(0);
}

// One arith op per operator and kind of number. Integer division and remainder are signed (divsi, remsi), as C's.
mlir::Value Lowerer::arithmetic(uint32_t n, TokenType op, mlir::Value l, mlir::Value r, mlir::Type t)
{
    if (!ok()) return nullptr;
    mlir::Location at = loc(n);
    if (llvm::isa<mlir::FloatType>(t))
    {
        switch (op)
        {
            case PLUS:   return builder.create<mlir::arith::AddFOp>(at, l, r);
            case MINUS:  return builder.create<mlir::arith::SubFOp>(at, l, r);
            case MULT:   return builder.create<mlir::arith::MulFOp>(at, l, r);
            case DIV:    return builder.create<mlir::arith::DivFOp>(at, l, r);
            default:     return fail(n, "this operator on floats");
        }
    }
    switch (op)
    {
        case PLUS:   return builder.create<mlir::arith::AddIOp>(at, l, r);
        case MINUS:  return builder.create<mlir::arith::SubIOp>(at, l, r);
        case MULT:   return builder.create<mlir::arith::MulIOp>(at, l, r);
        case DIV:    return int_divide(n, l, r, false);
        case MOD:    return int_divide(n, l, r, true);
        default:     return fail(n, "this operator");
    }
}

// a / b and a % b on ints, as the interpreter computes them. Dividing by zero stops the program with an error
// (nova.check_divisor), where arith.divsi would be undefined. INT_MIN / -1 is INT_MIN, wrapping as the hardware
// would, where LLVM's sdiv is undefined too: so the divisor is 1 in that one case, and INT_MIN / 1 is INT_MIN. And
// a % b is a - (a / b) * b, the interpreter's form, with its wrapping (INT_MIN % -1 is 0).
mlir::Value Lowerer::int_divide(uint32_t n, mlir::Value a, mlir::Value b, bool remainder)
{
    mlir::Location at = loc(n);
    mlir::Type t = a.getType();
    auto constant = [&](int64_t v) {
        return builder.create<mlir::arith::ConstantOp>(at, builder.getIntegerAttr(t, v)).getResult();
    };
    builder.create<nova::CheckDivisorOp>(at, b);
    int64_t min = llvm::APInt::getSignedMinValue(t.getIntOrFloatBitWidth()).getSExtValue();
    mlir::Value isMin = builder.create<mlir::arith::CmpIOp>(at, mlir::arith::CmpIPredicate::eq, a, constant(min));
    mlir::Value isMinusOne = builder.create<mlir::arith::CmpIOp>(at, mlir::arith::CmpIPredicate::eq, b, constant(-1));
    mlir::Value overflow = builder.create<mlir::arith::AndIOp>(at, isMin, isMinusOne);
    mlir::Value divisor = builder.create<mlir::arith::SelectOp>(at, overflow, constant(1), b);
    mlir::Value quotient = builder.create<mlir::arith::DivSIOp>(at, a, divisor);
    if (!remainder) return quotient;
    mlir::Value product = builder.create<mlir::arith::MulIOp>(at, quotient, b);
    return builder.create<mlir::arith::SubIOp>(at, a, product);
}

// a < b and the rest give an i1. Both sides become one type first: the wider float if either is one, else i32.
// Floats compare 'ordered' (olt, ...): false when either side is NaN, as C's < is.
mlir::Value Lowerer::compare(uint32_t n, TokenType op, mlir::Value l, mlir::Value r)
{
    mlir::Type lt = l.getType(), rt = r.getType();
    mlir::Location at = loc(n);
    if (llvm::isa<mlir::FloatType>(lt) || llvm::isa<mlir::FloatType>(rt))
    {
        mlir::Type t = (lt.isF64() || rt.isF64()) ? builder.getF64Type() : builder.getF32Type();
        mlir::arith::CmpFPredicate p;
        switch (op)
        {
            case EQEQ:      p = mlir::arith::CmpFPredicate::OEQ; break;
            case NOTEQUAL:  p = mlir::arith::CmpFPredicate::UNE; break;  // NaN != x is true
            case LESS:      p = mlir::arith::CmpFPredicate::OLT; break;
            case GREATER:   p = mlir::arith::CmpFPredicate::OGT; break;
            case LESSEQ:    p = mlir::arith::CmpFPredicate::OLE; break;
            default:        p = mlir::arith::CmpFPredicate::OGE; break;
        }
        return builder.create<mlir::arith::CmpFOp>(at, p, convert(n, l, t), convert(n, r, t));
    }
    mlir::Type t = lt == rt ? lt : builder.getI32Type();  // a bool with an int: the bool widens to 0 or 1
    mlir::arith::CmpIPredicate p;
    switch (op)
    {
        case EQEQ:      p = mlir::arith::CmpIPredicate::eq;  break;
        case NOTEQUAL:  p = mlir::arith::CmpIPredicate::ne;  break;
        case LESS:      p = mlir::arith::CmpIPredicate::slt; break;
        case GREATER:   p = mlir::arith::CmpIPredicate::sgt; break;
        case LESSEQ:    p = mlir::arith::CmpIPredicate::sle; break;
        default:        p = mlir::arith::CmpIPredicate::sge; break;
    }
    return builder.create<mlir::arith::CmpIOp>(at, p, convert(n, l, t), convert(n, r, t));
}

// + - * / with a tensor on a side; the check pass has allowed only these: two tensors, t * k and k * t, t / k, and
// t + k, k + t, t - k and k - t. Two tensors are an element-wise op. With a number, the forms are the interpreter's
// (lower.cc's tensor_binary): t / k is t * (1 / k), t - k is t + -k, and k - t is -t + k. Dividing each element by
// k would round differently from multiplying it by 1 / k, and the two lowerings are to give the same doubles.
mlir::Value Lowerer::tensor_arith(uint32_t n, TokenType op, mlir::Value l, mlir::Value r)
{
    if (!ok()) return nullptr;
    mlir::Location at = loc(n);
    bool lT = llvm::isa<nova::TensorType>(l.getType()), rT = llvm::isa<nova::TensorType>(r.getType());
    if (lT && rT)
    {
        switch (op)
        {
            case PLUS:   return builder.create<nova::AddOp>(at, l.getType(), l, r);
            case MINUS:  return builder.create<nova::SubOp>(at, l.getType(), l, r);
            case MULT:   return builder.create<nova::MulOp>(at, l.getType(), l, r);
            default:     return builder.create<nova::DivOp>(at, l.getType(), l, r);
        }
    }
    mlir::Value t = lT ? l : r;
    mlir::Type element = llvm::cast<nova::TensorType>(t.getType()).getElementType();
    mlir::Value k = convert(n, lT ? r : l, element);  // the number, as the tensor's element type
    if (!ok()) return nullptr;
    if (op == MULT) return builder.create<nova::ScaleOp>(at, t.getType(), t, k);
    if (op == DIV)
    {
        mlir::Value one = builder.create<mlir::arith::ConstantOp>(at, builder.getFloatAttr(element, 1.0));
        mlir::Value inverse = builder.create<mlir::arith::DivFOp>(at, one, k);
        return builder.create<nova::ScaleOp>(at, t.getType(), t, inverse);
    }
    if (op == MINUS && lT) k = builder.create<mlir::arith::NegFOp>(at, k);  // t - k: t + -k
    if (op == MINUS && rT) t = negate(n, t);                                 // k - t: -t + k
    return builder.create<nova::AddScalarOp>(at, t.getType(), t, k);
}

// -t is t * -1, a new tensor, as the interpreter computes it
mlir::Value Lowerer::negate(uint32_t n, mlir::Value t)
{
    mlir::Type element = llvm::cast<nova::TensorType>(t.getType()).getElementType();
    mlir::Value minusOne = builder.create<mlir::arith::ConstantOp>(loc(n), builder.getFloatAttr(element, -1.0));
    return builder.create<nova::ScaleOp>(loc(n), t.getType(), t, minusOne);
}

// A call to one of the program's functions: func.call, each argument converted to its parameter's type. A call to
// a generic function calls the copy the check pass chose for it, by that copy's name. A built-in is its nova op
// (builtin()).
llvm::SmallVector<mlir::Value> Lowerer::call(uint32_t n)
{
    std::vector<uint32_t> kids = tree.children(n);
    uint32_t callee = kids[0];
    if (qpu_call(n))  // qpu.h(q), qpu.cx(a, b), ...: the qnova dialect
        return quantum(n, tree.spelling(callee), std::vector<uint32_t>(kids.begin() + 1, kids.end()));
    uint32_t e = tree.kind(callee) == NodeKind::Name ? in.refs[callee] : NoEntity;
    EntityKind kind = e == NoEntity ? EntityKind::None : in.entities[e].kind;
    if (kind == EntityKind::Builtin)
        return builtin(n, tree.spelling(callee), std::vector<uint32_t>(kids.begin() + 1, kids.end()));
    if (kind != EntityKind::Function)
    {
        fail(n, "a call to '" + std::string(tree.spelling(callee)) + "'");
        return {};
    }

    uint32_t fn = in.entities[e].decl, c = called_copy(n);
    const Signature& sig = signature(fn, c);
    llvm::SmallVector<mlir::Type> params, returns;
    if (!lower_types(n, sig.params, params) || !lower_types(n, sig.returns, returns)) return {};
    llvm::SmallVector<mlir::Value> args;
    for (size_t k = 1; k < kids.size(); k++) args.push_back(convert(kids[k], expr(kids[k]), params[k - 1]));
    if (!ok()) return {};
    auto op = builder.create<mlir::func::CallOp>(loc(n), symbol(fn, c), returns, args);
    return llvm::SmallVector<mlir::Value>(op.getResults());
}

bool Lowerer::qpu_call(uint32_t n)
{
    if (tree.kind(n) != NodeKind::Call) return false;
    uint32_t callee = tree.children(n)[0];
    if (tree.kind(callee) != NodeKind::Member) return false;
    uint32_t base = tree.children(callee)[0];
    uint32_t e = tree.kind(base) == NodeKind::Name ? in.refs[base] : NoEntity;
    return e != NoEntity && in.entities[e].kind == EntityKind::Module && tree.spelling(base) == "qpu";
}

// Quantum circuits written in Nova: the qnova dialect (docs/QUANTUM.md). In Nova a gate changes the qubit variables
// it is given, qpu.h(q), as Python libraries write it; in qnova a qubit is an SSA value each gate consumes and
// produces, %q1 = qnova.h %q0. The same SSA construction that gives a variable a new value at each assignment gives a
// qubit variable the gate's new value: values[q] is the qubit's current wire. A loop or an if that applies a gate
// carries the qubit like any variable it assigns (assigned()), so the circuit's wires go through scf as block
// arguments and results. qpu.probs is a qubit's last use: the variable holds no value after it.
llvm::SmallVector<mlir::Value> Lowerer::quantum(uint32_t n, llvm::StringRef gate, const std::vector<uint32_t>& args)
{
    mlir::Location at = loc(n);
    if (gate == "alloc") return {builder.create<qnova::AllocOp>(at).getQubit()};

    // The qubits: each argument a qubit variable, its current value; then the angles, as f64
    llvm::SmallVector<uint32_t> vars;
    llvm::SmallVector<mlir::Value> qubits, angles;
    for (uint32_t a : args)
    {
        if (tree.kind(a) == NodeKind::Name && var_type(in.refs[a]) == TypeTable::Qubit)
        {
            auto v = values.find(in.refs[a]);
            if (v == values.end() || !v->second)
            {
                fail(a, "a qubit after qpu.probs, its last use");
                return {};
            }
            vars.push_back(in.refs[a]);
            qubits.push_back(v->second);
        }
        else angles.push_back(convert(a, expr(a), builder.getF64Type()));
    }
    if (!ok()) return {};

    mlir::Operation* op = nullptr;
    if (gate == "h") op = builder.create<qnova::HOp>(at, qubits[0]);
    else if (gate == "x") op = builder.create<qnova::XOp>(at, qubits[0]);
    else if (gate == "y") op = builder.create<qnova::YOp>(at, qubits[0]);
    else if (gate == "z") op = builder.create<qnova::ZOp>(at, qubits[0]);
    else if (gate == "s") op = builder.create<qnova::SOp>(at, qubits[0]);
    else if (gate == "t") op = builder.create<qnova::TOp>(at, qubits[0]);
    else if (gate == "rx") op = builder.create<qnova::RxOp>(at, qubits[0], angles[0]);
    else if (gate == "ry") op = builder.create<qnova::RyOp>(at, qubits[0], angles[0]);
    else if (gate == "rz") op = builder.create<qnova::RzOp>(at, qubits[0], angles[0]);
    else if (gate == "cx") op = builder.create<qnova::CxOp>(at, qubits[0], qubits[1]);
    else if (gate == "cz") op = builder.create<qnova::CzOp>(at, qubits[0], qubits[1]);
    else if (gate == "swap") op = builder.create<qnova::SwapOp>(at, qubits[0], qubits[1]);
    else if (gate == "cp") op = builder.create<qnova::CpOp>(at, qubits[0], qubits[1], angles[0]);
    else if (gate == "measure")
    {
        auto m = builder.create<qnova::MeasureOp>(at, qubits[0]);
        values[vars[0]] = m.getOut();  // the qubit after, collapsed
        return {m.getBit()};
    }
    else if (gate == "expect")
    {
        auto e = builder.create<qnova::ExpectOp>(at, qubits[0]);
        values[vars[0]] = e.getOut();
        return {e.getValue()};
    }
    else if (gate == "gradient")  // the call lowered as usual, then made the gradient of its function
    {
        auto call = angles.empty() ? nullptr : angles[0].getDefiningOp<mlir::func::CallOp>();
        if (!call)
        {
            fail(n, "qpu.gradient of something other than a call of a Nova function");
            return {};
        }
        auto g = builder.create<qnova::GradientOp>(at, builder.getF64Type(), call.getCalleeAttr(), call.getOperands());
        call.erase();
        return {g.getValue()};
    }
    else if (gate == "probs")
    {
        builder.create<qnova::ProbsOp>(at, qubits);
        for (uint32_t v : vars) values.erase(v);  // used up
        return {};
    }
    else
    {
        fail(n, "qpu." + gate.str());
        return {};
    }

    // The gate's results are its qubits' new values, in the order it was given them
    for (size_t k = 0; k < vars.size(); k++) values[vars[k]] = op->getResult(k);
    return {};
}

// The built-ins the nova dialect has ops for: print and tensor_print, zeros and ones (tensor_zeros, tensor_ones),
// matmul, tensor_T, relu, sigmoid, tanh_t, tensor_sum_rows, tensor_slice_rows, mse_loss, tensor_add, _sub, _mul,
// _div and _scale, tensor_get and tensor_set, and autograd's requires_grad, backward, tensor_grad, zero_grad and
// grad_step. The check pass has checked their arguments' number and types; the rest of the built-ins come with their
// ops.
llvm::SmallVector<mlir::Value> Lowerer::builtin(uint32_t n, llvm::StringRef name, const std::vector<uint32_t>& args)
{
    if (name == "print" || name == "tensor_print")
    {
        // print(a, b, ...), as Python's: a nova.print per value, each but the last followed by a space (continues);
        // a string literal is nova.print_text, its text as written (Nova has no escapes); print() prints an empty line
        if (args.empty()) builder.create<nova::NewlineOp>(loc(n));
        for (size_t k = 0; k < args.size(); k++)
        {
            bool continues = k + 1 < args.size();
            if (tree.kind(args[k]) == NodeKind::StringLiteral)
            {
                std::string text(names.text(tree.token(args[k]).symbol));
                builder.create<nova::PrintTextOp>(loc(n), builder.getStringAttr(text), continues);
                continue;
            }
            mlir::Value v = expr(args[k]);
            if (!ok()) return {};
            builder.create<nova::PrintOp>(loc(n), v, continues);
        }
        return {};  // print gives nothing
    }
    if (name.starts_with("vdb_")) return vdb(n, name, args);
    llvm::SmallVector<mlir::Value> vals;
    for (uint32_t a : args) vals.push_back(expr(a));
    if (!ok()) return {};
    bool zeros = name == "zeros" || name == "tensor_zeros";
    if (zeros || name == "ones" || name == "tensor_ones")  // zeros(rows, cols), or one size per dimension
    {
        llvm::SmallVector<mlir::Value> sizes;
        for (size_t k = 0; k < vals.size(); k++) sizes.push_back(to_index(args[k], vals[k]));
        if (!ok()) return {};
        mlir::Type t = type(TypeTable::Tensor);
        if (zeros) return {builder.create<nova::ZerosOp>(loc(n), t, sizes)};
        return {builder.create<nova::OnesOp>(loc(n), t, sizes)};
    }
    if (name == "matmul") return {builder.create<nova::MatmulOp>(loc(n), vals[0].getType(), vals[0], vals[1])};
    if (name == "tensor_T") return {builder.create<nova::TransposeOp>(loc(n), vals[0].getType(), vals[0])};
    mlir::Type type = vals.empty() ? mlir::Type() : vals[0].getType();
    if (name == "relu") return {builder.create<nova::ReluOp>(loc(n), type, vals[0])};
    if (name == "sigmoid") return {builder.create<nova::SigmoidOp>(loc(n), type, vals[0])};
    if (name == "tanh_t") return {builder.create<nova::TanhOp>(loc(n), type, vals[0])};
    if (name == "tensor_sum_rows") return {builder.create<nova::SumRowsOp>(loc(n), type, vals[0])};
    if (name == "mse_loss") return {builder.create<nova::MseLossOp>(loc(n), type, vals[0], vals[1])};
    if (name == "shard")  // shard(t, dim): a copy of t, split along dim over the ranks under --tensor-parallel (P4)
    {
        auto dim = vals[1].getDefiningOp<mlir::arith::ConstantOp>();
        auto value = dim ? llvm::dyn_cast<mlir::IntegerAttr>(dim.getValue()) : mlir::IntegerAttr();
        if (!value || value.getInt() < 0 || value.getInt() > 1)
        {
            fail(n, "a shard whose dimension is not the number 0 (rows) or 1 (columns)");
            return {};
        }
        return {builder.create<nova::ShardHintOp>(loc(n), type, vals[0], builder.getI64IntegerAttr(value.getInt()))};
    }
    if (name == "tensor_slice_rows")  // tensor_slice_rows(t, start, end): rows start to end - 1
    {
        mlir::Value start = to_index(args[1], vals[1]), end = to_index(args[2], vals[2]);
        if (!ok()) return {};
        return {builder.create<nova::SliceRowsOp>(loc(n), type, vals[0], start, end)};
    }
    if (name == "tensor_add" || name == "tensor_sub" || name == "tensor_mul" || name == "tensor_div" ||
        name == "tensor_scale")  // the operators' ops: tensor_add(a, b) is a + b, tensor_scale(t, k) is t * k
    {
        TokenType op = name == "tensor_add" ? PLUS : name == "tensor_sub" ? MINUS : name == "tensor_div" ? DIV : MULT;
        return {tensor_arith(n, op, vals[0], vals[1])};
    }
    if (name == "tensor_get" || name == "tensor_set")  // tensor_get(t, i, j); tensor_set(t, i, j, x)
    {
        bool set = name == "tensor_set";
        llvm::SmallVector<mlir::Value> at;
        for (size_t k = 1; k + set < vals.size(); k++) at.push_back(to_index(args[k], vals[k]));
        if (!ok()) return {};
        mlir::Type element = llvm::cast<nova::TensorType>(vals[0].getType()).getElementType();
        if (!set) return {builder.create<nova::GetOp>(loc(n), element, vals[0], at)};
        mlir::Value v = convert(args.back(), vals.back(), element);
        if (ok()) builder.create<nova::SetOp>(loc(n), v, vals[0], at);
        return {};
    }
    if (name == "requires_grad" || name == "backward" || name == "zero_grad")  // statements: they give nothing
    {
        if (name == "requires_grad") builder.create<nova::RequiresGradOp>(loc(n), vals[0]);
        else if (name == "backward") builder.create<nova::BackwardOp>(loc(n), vals[0]);
        else builder.create<nova::ZeroGradOp>(loc(n), vals[0]);
        return {};
    }
    if (name == "tensor_grad") return {builder.create<nova::GradOp>(loc(n), vals[0].getType(), vals[0])};
    if (name == "grad_step" || name == "adam_step")  // each changes w in place and gives w back, as the interpreter's does
    {
        mlir::Type element = llvm::cast<nova::TensorType>(vals[0].getType()).getElementType();
        mlir::Value rate = convert(args[1], vals[1], element);
        if (ok() && name == "grad_step") builder.create<nova::GradStepOp>(loc(n), vals[0], rate);
        else if (ok()) builder.create<nova::AdamStepOp>(loc(n), vals[0], rate);
        return {vals[0]};
    }
    fail(n, "a call to '" + name.str() + "'");
    return {};
}

// NovaDB's built-ins (vdb_*), each one nova.vdb op: the runtime's nova_vdb_<fn>(line, texts..., args...). What each
// argument is ('i' an int, 'd' a double, 'T' a tensor, 's' a text, which compiled code takes as a literal) and what it
// gives back ('i', 'd', 'T', or '-' nothing). An ef a search was not given is -1: the runtime's default.
llvm::SmallVector<mlir::Value> Lowerer::vdb(uint32_t n, llvm::StringRef name, const std::vector<uint32_t>& args)
{
    struct Call
    {
        const char* name;
        const char* args;
        char result;
    };
    static const Call calls[] = {
        {"vdb_flat", "is", 'i'},         {"vdb_hnsw", "is", 'i'},        {"vdb_open", "s", 'i'},
        {"vdb_load", "s", 'i'},          {"vdb_add", "iT", 'i'},         {"vdb_search", "iTii", 'T'},
        {"vdb_save", "is", '-'},         {"vdb_len", "i", 'i'},          {"vdb_free", "i", '-'},
        {"vdb_auto", "isdd", 'i'},       {"vdb_budget", "id", '-'},      {"vdb_bytes", "i", 'd'},
        {"vdb_delete", "ii", '-'},       {"vdb_live", "i", 'i'},         {"vdb_set_tag", "iii", '-'},
        {"vdb_search_tagged", "iTiii", 'T'}, {"vdb_quantize", "i", '-'},
    };
    const Call* call = nullptr;
    for (const Call& c : calls)
    {
        if (name == c.name) call = &c;
    }
    if (!call)
    {
        fail(n, "a call to '" + name.str() + "'");
        return {};
    }
    llvm::StringRef kinds = call->args;
    llvm::SmallVector<mlir::Attribute> texts;
    llvm::SmallVector<mlir::Value> operands;
    mlir::Type tensor = nova::TensorType::get(builder.getContext(), builder.getF64Type());
    auto kind = [&](char c) -> mlir::Type {
        if (c == 'T') return tensor;
        if (c == 'd') return builder.getF64Type();
        return builder.getI32Type();
    };
    for (size_t k = 0; k < kinds.size(); k++)
    {
        if (k >= args.size())  // only a search's ef may be left out (the check pass made sure)
        {
            operands.push_back(builder.create<mlir::arith::ConstantOp>(loc(n), builder.getI32IntegerAttr(-1)));
            continue;
        }
        if (kinds[k] == 's')
        {
            if (tree.kind(args[k]) != NodeKind::StringLiteral)
            {
                fail(args[k], "a vdb_* text that is not a literal (compiled code takes the metric and the path as "
                              "written)");
                return {};
            }
            texts.push_back(builder.getStringAttr(names.text(tree.token(args[k]).symbol)));
            continue;
        }
        mlir::Value v = expr(args[k]);
        if (!ok()) return {};
        mlir::Type want = kind(kinds[k]);
        if (kinds[k] == 'i' && llvm::isa<mlir::FloatType>(v.getType()))
        {
            v = builder.create<mlir::arith::FPToSIOp>(loc(args[k]), want, v);
        }
        operands.push_back(convert(args[k], v, want));
        if (!ok()) return {};
    }
    llvm::SmallVector<mlir::Type> results;
    if (call->result != '-')
    {
        results.push_back(kind(call->result));
    }
    auto op = builder.create<nova::VdbOp>(loc(n), results, builder.getStringAttr(name.drop_front(4)),
                                          builder.getArrayAttr(texts), operands);
    return llvm::SmallVector<mlir::Value>(op->getResults());
}

// t[i, j], to read or write: the tensor, then each subscript as an index. Only a tensor's elements so far.
bool Lowerer::subscript(uint32_t n, mlir::Value& t, llvm::SmallVector<mlir::Value>& at)
{
    std::vector<uint32_t> kids = tree.children(n);  // the tensor, then the subscripts
    t = expr(kids[0]);
    if (!ok()) return false;
    if (!llvm::isa<nova::TensorType>(t.getType())) { fail(n, "an element of this type"); return false; }
    for (size_t k = 1; k < kids.size(); k++) at.push_back(to_index(kids[k], expr(kids[k])));
    return ok();
}

// Sizes and subscripts are index, MLIR's type for them (as wide as a pointer, chosen when lowering to LLVM)
mlir::Value Lowerer::to_index(uint32_t n, mlir::Value v)
{
    if (!ok()) return nullptr;
    if (!v.getType().isInteger(32)) return fail(n, "a size or subscript that is not an int");
    return builder.create<mlir::arith::IndexCastOp>(loc(n), builder.getIndexType(), v);
}

// The conversions the check pass allows without a cast: a float to a double, a bool to an int, an int to a float
// (in a comparison), and a number to a bool where a condition is wanted
mlir::Value Lowerer::convert(uint32_t n, mlir::Value v, mlir::Type to)
{
    if (!ok()) return nullptr;
    mlir::Type from = v.getType();
    if (from == to) return v;
    mlir::Location at = loc(n);
    if (to.isInteger(1)) return truth(n, v);
    if (from.isInteger(1) && to.isInteger(32)) return builder.create<mlir::arith::ExtUIOp>(at, to, v);
    if (from.isF32() && to.isF64()) return builder.create<mlir::arith::ExtFOp>(at, to, v);
    if (from.isInteger(32) && llvm::isa<mlir::FloatType>(to)) return builder.create<mlir::arith::SIToFPOp>(at, to, v);
    return fail(n, "a conversion between these types");
}

mlir::Value Lowerer::truth(uint32_t n, mlir::Value v)
{
    mlir::Type t = v.getType();
    if (t.isInteger(1)) return v;
    if (!t.isIntOrFloat()) return fail(n, "a tensor as a condition");
    mlir::Location at = loc(n);
    mlir::Value zero = builder.create<mlir::arith::ConstantOp>(at, builder.getZeroAttr(t));
    if (llvm::isa<mlir::FloatType>(t))
        return builder.create<mlir::arith::CmpFOp>(at, mlir::arith::CmpFPredicate::UNE, v, zero);
    return builder.create<mlir::arith::CmpIOp>(at, mlir::arith::CmpIPredicate::ne, v, zero);
}
}  // namespace

mlir::OwningOpRef<mlir::ModuleOp> nova::lower_to_mlir(mlir::MLIRContext& context, const ParseTree& tree,
                                                      const CheckResult& checked, const std::string& file,
                                                      std::string& error)
{
    return Lowerer(context, tree, checked, file).run(error);
}

// The front end as the interpreter's driver runs it (main.cc), without imports for now, then lowering, then MLIR's
// verifier as a last check on lowering itself
mlir::OwningOpRef<mlir::ModuleOp> nova::lower_file(mlir::MLIRContext& context, const std::string& path,
                                                   std::string& error)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        error = "cannot open '" + path + "'";
        diagnostics.report_at(DiagCode::FileNotFound, path, 0, error);
        return nullptr;
    }
    std::stringstream source;
    source << file.rdbuf();

    // Errors go to the diagnostics engine (the caller prints them); a run with errors stops before lowering
    std::vector<LexToken> tokens = scan_program(source.str(), path);
    ParseTree tree = build_parse_tree(tokens);
    CheckResult checked;
    if (!diagnostics.has_errors()) checked = check_tree(tree);
    if (diagnostics.has_errors())
    {
        error = "the program has errors";
        return nullptr;
    }

    // The dialects lowering writes: their ops can be made only once they are loaded
    context.loadDialect<nova::NovaDialect, qnova::QNovaDialect, tile::TileDialect, mlir::arith::ArithDialect, mlir::func::FuncDialect,
                        mlir::scf::SCFDialect, mlir::ub::UBDialect>();
    mlir::OwningOpRef<mlir::ModuleOp> module = lower_to_mlir(context, tree, checked, path, error);
    if (!module) return nullptr;
    // Every op's own verifier, and SSA's rule that a value is defined before it is used. A failure here is a bug
    // in LowerTree.cpp, not in the program.
    if (mlir::failed(mlir::verify(*module)))
    {
        error = "lowering made invalid MLIR (a bug in nova-lower)";
        return nullptr;
    }
    return module;
}
