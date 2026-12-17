// nova-compile: a Nova program, or a circuit written in MLIR, to a native executable, through MLIR and LLVM, in one
// process.
//
//   nova-compile prog.nova -o prog              the executable (clang links it with Nova's C runtime)
//   nova-compile circuit.qasm -o circuit        an OpenQASM 3 (or 2) circuit, read as qnova, then as below
//   nova-compile circuit.mlir -o circuit        a qnova circuit: compiled for a neutral-atom machine (decomposed into
//                                               its native gates, optimized, routed and scheduled), then run on the
//                                               runtime's simulator; --logical runs it as written instead
//   nova-compile prog.nova --emit=mlir          the program as nova-lower writes it
//   nova-compile prog.nova --emit=llvm-dialect  after --nova-to-llvm
//   nova-compile prog.nova --emit=llvm-ir       the LLVM IR clang compiles
//   nova-compile prog.nova --emit=ttir [--kernel=NAME] -o k.ttir   a @kernel as Triton IR, for Triton's compiler
//                                               (docs/KERNELS.md); without it, kernels are left out of the program
//   --qnova-stats                               print each circuit's gates, moves and depth as compiled
//   --memory-report                             print each function's tensors, their sizes and its peak memory, as
//                                               predicted before running
//   --memory-budget=8GiB                        an error if the program can need more memory than that for its tensors
//   --machine=m.json                            the neutral-atom machine to compile for (docs/QUANTUM_MACHINE.md)
//   --hardware                                  compile a circuit down to the machine's timed instructions (the atom
//                                               dialect), which the simulator runs by site; with --qnova-stats, it
//                                               prints their run time too, and their estimated fidelity
//   --fidelity-budget=0.9                       an error if a circuit's estimated fidelity on the machine is under
//                                               that (a function's @fidelity(0.9) is checked always)
//   --data-parallel=4                           run main as 4 ranks (threads), each training step's rows split across
//                                               them and its gradients summed over them (docs/DISTRIBUTED.md, P2)
//   --bucket=25MiB                              with it, how many bytes of gradients each sum over the ranks takes
//                                               With --memory-budget too, the budget is each rank's, and a program over
//                                               it is sharded by ZeRO's stage 1, 2 or 3 where that fits (P3)
//   --zero=2                                    with it, shard at this ZeRO stage (0 to 3) whatever the budget
//   --tensor-parallel=4                         run main as 4 ranks, each holding blocks of the tensors shard() names
//                                               (or, if none, of the split the compiler finds best), with the
//                                               collectives their uses need put in (docs/DISTRIBUTED.md, P4)
//   --run                                       compile in memory (LLVM's JIT) and run at once: no file written, no
//                                               clang (the IDE's sandbox runs programs this way)
//   --gpu                                       link with the GPU runtime (runtime/gpu: make there first), so the
//                                               circuits run on the GPU simulator; NOVA_GPU_RUNTIME and CUDA_HOME
//                                               override where it and CUDA are
//
// It is nova-lower | nova-opt --nova-to-llvm | mlir-translate --mlir-to-llvmir | clang, without the text in between:
// the module stays in memory, so every op keeps the Nova line it came from, which the runtime's error messages
// print. clang then optimizes (-O2 unless -O0 is given) and links.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "Nova/LowerTree.h"
#include "diagnostics.h"
#include "Nova/NovaDialect.h"
#include "Nova/Passes.h"
#include "QNova/QNovaDialect.h"
#include "QNova/QNovaPasses.h"
#include "QASM/OpenQASM.h"
#include "Atom/AtomDialect.h"
#include "Atom/AtomPasses.h"
#include "Tile/TileDialect.h"
#include "Tile/TileOps.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Parser/Parser.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/Mangling.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

namespace cl = llvm::cl;

static cl::opt<std::string> input(cl::Positional, cl::desc("<file.nova or file.mlir>"), cl::Required);
static cl::opt<std::string> output("o", cl::desc("The executable to write"), cl::value_desc("file"), cl::init("a.out"));
static cl::opt<std::string> emit("emit", cl::desc("Stop early and print: mlir, llvm-dialect, llvm-ir; or ttir, the kernels"),
                                 cl::init(""));
static cl::opt<std::string> kernelName("kernel", cl::desc("With --emit=ttir, the @kernel to write (Triton compiles one "
                                                          "kernel at a time)"),
                                       cl::init(""));
static cl::opt<bool> noOptimize("O0", cl::desc("Have clang compile without optimizing"));
static cl::opt<bool> logical("logical", cl::desc("Run a circuit as written, without compiling it for the machine"));
static cl::opt<bool> stats("qnova-stats", cl::desc("Print each circuit's gates, moves and depth as compiled"));
static cl::opt<bool> hardware("hardware", cl::desc("Compile a circuit down to the machine's timed instructions"));
static cl::opt<std::string> machine("machine", cl::desc("A neutral-atom machine description (JSON, docs/QUANTUM_MACHINE.md)"),
                                    cl::init(""));
static cl::opt<double> fidelityBudget("fidelity-budget",
                                      cl::desc("An error if a circuit's estimated fidelity on the machine is under this"),
                                      cl::init(0));
static cl::opt<bool> run("run", cl::desc("Compile in memory (JIT) and run, writing nothing"));
static cl::opt<bool> gpu("gpu", cl::desc("Link with the GPU runtime (runtime/gpu): circuits run on the GPU"));
static cl::opt<bool> memoryReport("memory-report", cl::desc("Print each function's tensors and its peak memory"));
static cl::opt<std::string> memoryBudget("memory-budget", cl::desc("An error if the tensors can need more than this"),
                                          cl::value_desc("8GiB"));
static cl::opt<int> dataParallel("data-parallel", cl::desc("Run main as this many ranks, splitting each training "
                                                           "step's rows across them"),
                                cl::init(1));
static cl::opt<int> tensorParallel("tensor-parallel", cl::desc("Run main as this many ranks, splitting tensors "
                                                               "across them: those shard() names, or the compiler's "
                                                               "choice"),
                                   cl::init(1));
static cl::opt<std::string> bucket("bucket", cl::desc("With --data-parallel, the bytes of gradients in each sum over "
                                                      "the ranks"),
                                    cl::value_desc("25MiB"), cl::init("25MiB"));
static cl::opt<int> zeroStage("zero", cl::desc("With --data-parallel, ZeRO's stage: 0, 1 (the optimizer's state "
                              "sharded), 2 (the gradients too) or 3 (the weights too); by the "
                              "budget if not given"),
                              cl::init(-1));
// 8GiB, 512MiB, 100KiB or a number of bytes; nullopt if text is none of these
static std::optional<int64_t> parseSize(llvm::StringRef text)
{
    int shift = text.consume_back("GiB") ? 30 : text.consume_back("MiB") ? 20 : text.consume_back("KiB") ? 10 : 0;
    int64_t n;
    if (text.getAsInteger(10, n) || n < 0 || n > (INT64_MAX >> shift)) return std::nullopt;
    return n << shift;
}

#if defined(__MINGW32__)
// The __main the JIT's code calls on MinGW (see --run below): there is nothing left for it to do
static void nova_jit_main_hook() {}
// libgcc's stack probe, which code with a stack frame larger than a page calls; linked into this program
extern "C" void ___chkstk_ms();
#endif

int main(int argc, char** argv)
{
    cl::ParseCommandLineOptions(argc, argv, "nova-compile: a Nova program to a native executable\n");

    // A .nova program goes through the front end; a .mlir file (a qnova circuit, or any nova program as MLIR) is
    // parsed as it is
    mlir::DialectRegistry registry;
    registry.insert<nova::NovaDialect, qnova::QNovaDialect, atom::AtomDialect, mlir::arith::ArithDialect,
                    mlir::func::FuncDialect, mlir::scf::SCFDialect, mlir::ub::UBDialect, tile::TileDialect>();
    mlir::MLIRContext context(registry);
    context.printOpOnDiagnostic(false);  // a pass's error names its line; the op printed after it is noise
    // MLIR's own errors (a circuit that does not import, an op that does not verify) read file:line:col: error: ...,
    // with the source line, as the front end's do; an editor reads them the same way
    llvm::SourceMgr sourceMgr;
    mlir::SourceMgrDiagnosticHandler diagnosticHandler(sourceMgr, &context);
    std::string error;
    mlir::OwningOpRef<mlir::ModuleOp> module;
    if (llvm::StringRef(input).ends_with(".mlir"))
    {
        module = mlir::parseSourceFile<mlir::ModuleOp>(input, &context);
        if (!module) return 1;  // the parser has reported why
    }
    else if (llvm::StringRef(input).ends_with(".qasm"))  // an OpenQASM circuit, from another toolchain
    {
        auto buffer = llvm::MemoryBuffer::getFile(input);
        if (!buffer)
        {
            llvm::errs() << "nova-compile: error: cannot open '" << input << "'\n";
            return 1;
        }
        module = qasm::importOpenQASM((*buffer)->getBuffer(), input, &context);
        if (!module) return 1;  // the importer has reported why
    }
    else
    {
        diagnostics.set_warnings(false);
        diagnostics.set_output(false, stderr_supports_color());
        module = nova::lower_file(context, input, error);
        if (!module)
        {
            if (!diagnostics.all().empty()) diagnostics.print(stderr);
            else llvm::errs() << "nova-compile: error: " << error << "\n";
            return 1;
        }
    }

    std::optional<int64_t> bucketBytes = parseSize(bucket);
    if (!bucketBytes || *bucketBytes == 0 || dataParallel < 1)
    {
        llvm::errs() << "nova-compile: error: " << (dataParallel < 1 ? "--data-parallel takes a number of ranks, 1 or more"
                                                                    : "--bucket takes a size such as 25MiB or 1KiB")
                                                << "\n";
            return 1;
    }

    // Tensor parallelism (P4), first, like data parallelism; the two together are not built yet
    if (tensorParallel > 1)
    {
        if (dataParallel > 1)
        {
            llvm::errs() << "nova-compile: error: --tensor-parallel and --data-parallel together are not built yet\n";
            return 1;
        }
        mlir::PassManager split(&context, mlir::ModuleOp::getOperationName());
        split.addPass(nova::createTensorParallelPass(tensorParallel));
        if (mlir::failed(split.run(*module))) return 1;
    }

    // Data parallelism (docs/DISTRIBUTED.md, P2), first: every pass after sees one rank's share of each step
    if (dataParallel > 1)
    {
        mlir::PassManager split(&context, mlir::ModuleOp::getOperationName());
        split.addPass(nova::createDataParallelPass(dataParallel));
        if (mlir::failed(split.run(*module))) return 1;
    }

    std::optional<int64_t> budget = parseSize(memoryBudget);
    if (!memoryBudget.empty() && !budget)
    {
        llvm::errs() << "nova-compile: error: --memory-budget takes a size such as 8GiB, 512MiB or 100KiB\n";
        return 1;
    }

    // ZeRO (P3): the stage given, or the first at which each rank fits its budget
    if (dataParallel > 1 && (zeroStage >= 0 || budget))
    {
        mlir::PassManager zero(&context, mlir::ModuleOp::getOperationName());
        zero.addPass(nova::createZeroPass(budget ? *budget : -1, zeroStage));
        if (mlir::failed(zero.run(*module))) return 1;
    }

    // @kernel functions run on a GPU (docs/KERNELS.md): --emit=ttir writes them as Triton IR, for Triton's compiler;
    // otherwise the program is compiled without them (launching them from Nova comes later)
    {
        llvm::SmallVector<mlir::func::FuncOp> kernels;
        module->walk([&](mlir::func::FuncOp f) {
            if (f->hasAttr("tile.kernel")) kernels.push_back(f);
        });
        if (emit == "ttir")
        {
            if (kernels.empty())
            {
                llvm::errs() << "nova-compile: error: --emit=ttir writes @kernel functions, and " << input << " has none\n";
                return 1;
            }
            // One kernel: Triton compiles a module of one
            std::string names;
            mlir::func::FuncOp chosen;
            for (mlir::func::FuncOp k : kernels)
            {
                names += (names.empty() ? "" : ", ") + k.getSymName().str();
                if (kernelName.empty() ? kernels.size() == 1 : k.getSymName() == kernelName) chosen = k;
            }
            if (!chosen)
            {
                std::string why = kernelName.empty() ? "--emit=ttir writes one kernel, and " + input + " has several"
                                                     : "no @kernel '" + kernelName + "'";
                llvm::errs() << "nova-compile: error: " << why << " (" << names << "): choose one with --kernel=NAME\n";
                return 1;
            }
            // Common subexpressions merged first: a kernel written plainly repeats tile.column(rm) and the like
            mlir::PassManager tidy(&context, mlir::ModuleOp::getOperationName());
            tidy.addNestedPass<mlir::func::FuncOp>(mlir::createCSEPass());
            if (mlir::failed(tidy.run(*module))) return 1;
            std::error_code ec;
            llvm::raw_fd_ostream out(output.getNumOccurrences() ? std::string(output) : "-", ec);
            if (ec)
            {
                llvm::errs() << "nova-compile: error: cannot write " << output << ": " << ec.message() << "\n";
                return 1;
            }
            return mlir::failed(tile::exportTritonIR(*module, out, chosen.getSymName())) ? 1 : 0;
        }
        for (mlir::func::FuncOp k : kernels) k.erase();
    }

    // qpu.gradient written out as runs of its circuit (the parameter-shift rule, QUANTUM_MACHINE.md QM5), first: the
    // runs are calls like any other to every pass after
    {
        mlir::PassManager shift(&context, mlir::ModuleOp::getOperationName());
        shift.addPass(qnova::createParameterShiftPass());
        if (mlir::failed(shift.run(*module))) return 1;
    }

    // The qubits against the simulator's limit, on a copy cleaned up as it will run, so a qubit never used is not
    // counted. Before the circuit is compiled for the machine: --hardware turns each alloc into an atom.
    int64_t state = 0;  // the bytes of their state, which the runtime's budget for tensors leaves out
    {
        mlir::OwningOpRef<mlir::ModuleOp> copy = module->clone();
        mlir::PassManager qubits(&context, mlir::ModuleOp::getOperationName());
        nova::prepareForMemoryPasses(qubits);
        qubits.addPass(qnova::createQubitLimitPass(gpu ? 32 : 30));  // the runtimes' limits: 16 GiB, 64 GiB
        if (mlir::failed(qubits.run(*copy))) return 1;
        auto main = copy->lookupSymbol<mlir::func::FuncOp>("main");
        if (main && !main.isExternal()) state = qnova::stateBytes(qnova::countQubits(main).most.value_or(0));
    }

    if (fidelityBudget < 0 || fidelityBudget > 1)
    {
        llvm::errs() << "nova-compile: error: --fidelity-budget takes a fidelity between 0 and 1, such as 0.9\n";
        return 1;
    }
    // Fidelity budgets (a function's @fidelity, or --fidelity-budget), on a copy compiled down to the machine's timed
    // instructions, whatever this compile is for: the estimate is of the circuit on the machine (QUANTUM_MACHINE.md)
    bool fidelityBudgets = fidelityBudget > 0;
    module->walk([&](mlir::func::FuncOp f) { fidelityBudgets |= f->hasAttr("nova.fidelity"); });
    if (fidelityBudgets && !(hardware && !logical))
    {
        mlir::OwningOpRef<mlir::ModuleOp> copy = module->clone();
        mlir::PassManager check(&context, mlir::ModuleOp::getOperationName());
        qnova::buildToNativePipeline(check, machine);
        check.addNestedPass<mlir::func::FuncOp>(atom::createQNovaToAtomPass(/*skipUnscheduled=*/true, machine));
        check.addNestedPass<mlir::func::FuncOp>(atom::createFidelityPass(machine, fidelityBudget));
        if (mlir::failed(check.run(*copy))) return 1;
    }

    // A circuit compiled for the machine: decomposed, optimized, routed and scheduled (--qnova-to-native)
    mlir::PassManager native(&context, mlir::ModuleOp::getOperationName());
    if (!logical) qnova::buildToNativePipeline(native, machine);
    if (stats) native.addNestedPass<mlir::func::FuncOp>(qnova::createStatsPass());
    if (hardware && !logical)
    {
        native.addNestedPass<mlir::func::FuncOp>(atom::createQNovaToAtomPass(/*skipUnscheduled=*/true, machine));
        if (stats) native.addNestedPass<mlir::func::FuncOp>(atom::createTimingPass());
        if (stats || fidelityBudgets)
            native.addNestedPass<mlir::func::FuncOp>(atom::createFidelityPass(machine, fidelityBudget, stats));
    }
    if (mlir::failed(native.run(*module)))
    {
        llvm::errs() << "nova-compile: error: compiling the circuit failed\n";
        return 1;
    }
    if (emit == "mlir")
    {
        module->print(llvm::outs());
        return 0;
    }

    // A program over its budget made to fit where it can: first by running training steps on micro-batches (no
    // arithmetic added), then by making tensors again instead of holding them. On the module itself, since the program
    // that runs is the one changed; --nova-to-llvm below finds its reference counting done.
    if (budget && *budget > state)
    {
        mlir::PassManager fit(&context, mlir::ModuleOp::getOperationName());
        fit.addPass(nova::createMicroBatchPass(*budget - state));
        nova::prepareForMemoryPasses(fit);
        fit.addPass(nova::createRecomputePass(*budget - state));
        if (mlir::failed(fit.run(*module))) return 1;
    }

    // The tensors' report and budgets, on a copy (these passes change the module), after the circuit's pipeline: the
    // program runs with its clean-up too. A function's own budget, @memory(80 GiB), is always checked.
    bool functionBudgets = llvm::any_of(module->getOps<mlir::func::FuncOp>(),
                                        [](mlir::func::FuncOp f) { return f->hasAttr("nova.memory"); });
    if (memoryReport || budget || functionBudgets)
    {
        mlir::OwningOpRef<mlir::ModuleOp> copy = module->clone();
        mlir::PassManager memory(&context, mlir::ModuleOp::getOperationName());
        nova::prepareForMemoryPasses(memory);
        if (memoryReport) memory.addPass(nova::createMemoryReportPass());
        if (budget) memory.addPass(nova::createMemoryBudgetPass(*budget));
        if (functionBudgets) memory.addPass(nova::createFunctionBudgetsPass());
        if (mlir::failed(memory.run(*copy))) return 1;
    }

    // With ranks, the backward pass is written out first, so the gradients can be summed in buckets, each started
    // where its gradients are final; the pipeline's own --nova-autodiff then finds nothing left to do
    if (dataParallel > 1)
    {
        mlir::PassManager buckets(&context, mlir::ModuleOp::getOperationName());
        buckets.addPass(nova::createAutodiffPass());
        buckets.addPass(nova::createGradBucketsPass(*bucketBytes));
        buckets.addPass(nova::createShardWeightsPass());  // ZeRO's stage 3, if chosen
        if (mlir::failed(buckets.run(*module))) return 1;
    }

    // nova, arith, scf and func to the llvm dialect: the --nova-to-llvm pipeline, as nova-opt runs it. The pass
    // manager is anchored on the module, so the pipeline's passes run on this module, not on modules nested in it.
    mlir::PassManager pm(&context, mlir::ModuleOp::getOperationName());
    nova::buildNovaToLLVMPipeline(pm);
    if (mlir::failed(pm.run(*module)))
    {
        llvm::errs() << "nova-compile: error: lowering to LLVM failed\n";
        return 1;
    }
    if (emit == "llvm-dialect")
    {
        module->print(llvm::outs());
        return 0;
    }

    // Each function with a budget of its own, @memory(80 GiB), tells the runtime as it starts (nova_budget_enter, with its 
    // budget and name) and before it returns (nova_budget_exit). A tensor made in the meantime that would take it past
    // its budget stops the program at its line (R0012): the check for the calls the compiler could not tell.
    llvm::SmallVector<mlir::LLVM::LLVMFuncOp> budgeted;
    for (auto f : module->getOps<mlir::LLVM::LLVMFuncOp>())
    {
        if (f->hasAttr("nova.memory") && !f.getBody().empty()) budgeted.push_back(f);
    }
    if (!budgeted.empty())
    {
        mlir::MLIRContext* ctx = &context;
        auto ptr = mlir::LLVM::LLVMPointerType::get(ctx);
        auto i64 = mlir::IntegerType::get(ctx, 64);
        auto none = mlir::LLVM::LLVMVoidType::get(ctx);
        mlir::OpBuilder top = mlir::OpBuilder::atBlockEnd(module->getBody());
        top.create<mlir::LLVM::LLVMFuncOp>(module->getLoc(), "nova_budget_enter",
                                           mlir::LLVM::LLVMFunctionType::get(none, {i64, ptr}));
        top.create<mlir::LLVM::LLVMFuncOp>(module->getLoc(), "nova_budget_exit", mlir::LLVM::LLVMFunctionType::get(none, {}));
        for (size_t k = 0; k < budgeted.size(); k++)
        {
            mlir::LLVM::LLVMFuncOp f = budgeted[k];
            mlir::Location loc = f.getLoc();
            std::string name = f.getSymName().str(), global = "nova_budget_name_" + std::to_string(k);
            auto text = mlir::LLVM::LLVMArrayType::get(mlir::IntegerType::get(ctx, 8), name.size() + 1);
            top.create<mlir::LLVM::GlobalOp>(loc, text, /*isConstant=*/true, mlir::LLVM::Linkage::Internal, global,
                                             top.getStringAttr(name + std::string(1, '\0')));
            mlir::OpBuilder entry(&f.getBody().front(), f.getBody().front().begin());
            int64_t limit = f->getAttrOfType<mlir::IntegerAttr>("nova.memory").getInt();
            mlir::Value bytes = entry.create<mlir::LLVM::ConstantOp>(loc, i64, entry.getI64IntegerAttr(limit));
            mlir::Value label = entry.create<mlir::LLVM::AddressOfOp>(loc, ptr, global);
            entry.create<mlir::LLVM::CallOp>(loc, mlir::TypeRange{}, "nova_budget_enter", mlir::ValueRange{bytes, label});
            f.walk([&](mlir::LLVM::ReturnOp ret) {
                mlir::OpBuilder before(ret);
                before.create<mlir::LLVM::CallOp>(ret.getLoc(), mlir::TypeRange{}, "nova_budget_exit", mlir::ValueRange{});
            });
            f->removeAttr("nova.memory");  // done with: LLVM IR has no place for it
        }
    }

    // With a budget, main's first act is to give the runtime what it leaves the tensors (nova_set_budget): a tensor that
    // would take them past it stops the program at its line (R0012), before memory runs out. This is the check for 
    // sizes the compiler could not tell; one it could, it has checked already.
    if (budget)
    {
        auto main  = module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("main");
        if (main && !main.getBody().empty())
        {
            mlir::Location loc = main.getLoc();
            auto i64 = mlir::IntegerType::get(&context, 64);
            if (!module->lookupSymbol("nova_set_budget"))
            {
                mlir::OpBuilder top = mlir::OpBuilder::atBlockEnd(module->getBody());
                auto type = mlir::LLVM::LLVMFunctionType::get(mlir::LLVM::LLVMVoidType::get(&context), {i64});
                top.create<mlir::LLVM::LLVMFuncOp>(loc, "nova_set_budget", type);
            }
            mlir::OpBuilder entry(&main.getBody().front(), main.getBody().front().begin());
            int64_t tensors = std::max<int64_t>(*budget - state, 1);  // 0 would mean no budget
            mlir::Value bytes = entry.create<mlir::LLVM::ConstantOp>(loc, i64, entry.getI64IntegerAttr(tensors));
            entry.create<mlir::LLVM::CallOp>(loc, mlir::TypeRange{}, "nova_set_budget", mlir::ValueRange{bytes});
        }
    }

    // With ranks, main is the ranks' program, renamed, and a new main runs it as that many ranks (nova_spmd, in
    // runtime/nova_ranks.c). After main's budget, which each rank has, as each GPU has its memory; before its file,
    // which the new main tells the runtime once.
    if (auto main = module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("main"); main && main->hasAttr("nova.ranks"))
    {
        mlir::MLIRContext* ctx = &context;
        mlir::Location loc = main.getLoc();
        int64_t ranks = main->getAttrOfType<mlir::IntegerAttr>("nova.ranks").getInt();
        auto zero = main->getAttrOfType<mlir::IntegerAttr>("nova.zero");
        main->removeAttr("nova.ranks");
        main->removeAttr("nova.zero");
        main.setSymName("nova_rank_main");
        auto ptr = mlir::LLVM::LLVMPointerType::get(ctx);
        auto i32 = mlir::IntegerType::get(ctx, 32), i64 = mlir::IntegerType::get(ctx, 64);
        mlir::OpBuilder top = mlir::OpBuilder::atBlockEnd(module->getBody());
        top.create<mlir::LLVM::LLVMFuncOp>(loc, "nova_spmd", mlir::LLVM::LLVMFunctionType::get(i32, {i64, ptr}));
        auto spmd = top.create<mlir::LLVM::LLVMFuncOp>(loc, "main", main.getFunctionType());
        mlir::OpBuilder body = mlir::OpBuilder::atBlockBegin(spmd.addEntryBlock(top));
        if (zero)  // ZeRO's stage, which the runtime's buckets and optimizer steps follow
        {
            auto none = mlir::LLVM::LLVMVoidType::get(ctx);
            top.create<mlir::LLVM::LLVMFuncOp>(loc, "nova_set_zero", mlir::LLVM::LLVMFunctionType::get(none, {i64}));
            mlir::Value stage = body.create<mlir::LLVM::ConstantOp>(loc, i64, body.getI64IntegerAttr(zero.getInt()));
            body.create<mlir::LLVM::CallOp>(loc, mlir::TypeRange{}, "nova_set_zero", mlir::ValueRange{stage});
        }
        mlir::Value n = body.create<mlir::LLVM::ConstantOp>(loc, i64, body.getI64IntegerAttr(ranks));
        mlir::Value program = body.create<mlir::LLVM::AddressOfOp>(loc, ptr, "nova_rank_main");
        auto status = body.create<mlir::LLVM::CallOp>(loc, mlir::TypeRange{i32}, "nova_spmd", mlir::ValueRange{n, program});
        body.create<mlir::LLVM::ReturnOp>(loc, status.getResult());
    }

    // A runtime error names the file, as the interpreter's does: main's first act is to tell the runtime which file
    // it was compiled from (nova_set_source_file). Executables and --run both take this path.
    if (llvm::StringRef(input).ends_with(".nova") || llvm::StringRef(input).ends_with(".csl"))
    {
        auto main = module->lookupSymbol<mlir::LLVM::LLVMFuncOp>("main");
        if (main && !main.getBody().empty())
        {
            mlir::Location loc = main.getLoc();
            mlir::MLIRContext* ctx = &context;
            auto ptr = mlir::LLVM::LLVMPointerType::get(ctx);
            std::string path = input;
            mlir::OpBuilder top = mlir::OpBuilder::atBlockEnd(module->getBody());
            auto text = mlir::LLVM::LLVMArrayType::get(mlir::IntegerType::get(ctx, 8), path.size() + 1);
            top.create<mlir::LLVM::GlobalOp>(loc, text, /*isConstant=*/true, mlir::LLVM::Linkage::Internal,
                                             "nova_source_file_name", top.getStringAttr(path + std::string(1, '\0')));
            if (!module->lookupSymbol("nova_set_source_file"))
            {
                auto type = mlir::LLVM::LLVMFunctionType::get(mlir::LLVM::LLVMVoidType::get(ctx), {ptr});
                top.create<mlir::LLVM::LLVMFuncOp>(loc, "nova_set_source_file", type);
            }
            mlir::OpBuilder entry(&main.getBody().front(), main.getBody().front().begin());
            mlir::Value name = entry.create<mlir::LLVM::AddressOfOp>(loc, ptr, "nova_source_file_name");
            entry.create<mlir::LLVM::CallOp>(loc, mlir::TypeRange{}, "nova_set_source_file", mlir::ValueRange{name});
        }
    }

    // The llvm dialect to LLVM IR, as mlir-translate --mlir-to-llvmir does
    mlir::registerBuiltinDialectTranslation(context);
    mlir::registerLLVMDialectTranslation(context);

    // --run: compile the module to machine code in this process (LLVM's ORC JIT, through MLIR's ExecutionEngine) and
    // call its main. The runtime's functions are linked into this program and exported (-rdynamic; a .def file on
    // Windows), so the JIT finds them in the process. Nothing is written to disk and no compiler or linker runs: the
    // IDE's sandbox, a read-only container whose /tmp cannot hold executables, can run it.
    if (run)
    {
        llvm::InitializeNativeTarget();
        llvm::InitializeNativeTargetAsmPrinter();
        mlir::ExecutionEngineOptions options;
        options.transformer = mlir::makeOptimizingTransformer(noOptimize ? 0 : 2, 0, nullptr);
        auto engine = mlir::ExecutionEngine::create(*module, options);
        if (!engine)
        {
            llvm::errs() << "nova-compile: error: compiling to machine code failed: " << llvm::toString(engine.takeError()) << "\n";
            return 1;
        }
#if defined(__MINGW32__)
        // On MinGW, LLVM's code for a function named main begins with a call to __main, GCC's hook that runs the
        // program's global constructors. This program has run its own, and the JIT runs the module's, so the JIT is
        // given an empty __main. Code with a large stack frame calls libgcc's stack probe, which is given too.
        (*engine)->registerSymbols([](llvm::orc::MangleAndInterner interner) {
            llvm::orc::SymbolMap symbols;
            symbols[interner("__main")] = {llvm::orc::ExecutorAddr::fromPtr(&nova_jit_main_hook),
                                           llvm::JITSymbolFlags::Exported};
            symbols[interner("___chkstk_ms")] = {llvm::orc::ExecutorAddr::fromPtr(&___chkstk_ms),
                                                 llvm::JITSymbolFlags::Exported};
            return symbols;
        });
#endif
        int32_t status = 0;
        llvm::SmallVector<void*> packed{&status};  // the packed wrapper's arguments: main has none, then its result
        if (llvm::Error e = (*engine)->invokePacked("main", packed))
        {
            llvm::errs() << "nova-compile: error: running main failed: " << llvm::toString(std::move(e)) << "\n";
            return 1;
        }
        fflush(stdout);
        return status;
    }
    llvm::LLVMContext llvmContext;
    std::unique_ptr<llvm::Module> ir = mlir::translateModuleToLLVMIR(*module, llvmContext, input);
    if (!ir)
    {
        llvm::errs() << "nova-compile: error: translating to LLVM IR failed\n";
        return 1;
    }
    if (emit == "llvm-ir")
    {
        ir->print(llvm::outs(), nullptr);
        return 0;
    }
    if (!emit.empty())
    {
        llvm::errs() << "nova-compile: error: --emit takes mlir, llvm-dialect, llvm-ir or ttir\n";
        return 1;
    }

    // clang compiles the IR and links it with the runtime. The IR goes to a temporary file next to the output.
    std::string ll = output + ".ll";
    {
        std::error_code ec;
        llvm::raw_fd_ostream file(ll, ec, llvm::sys::fs::OF_Text);
        if (ec)
        {
            llvm::errs() << "nova-compile: error: cannot write '" << ll << "': " << ec.message() << "\n";
            return 1;
        }
        ir->print(file, nullptr);
    }
    llvm::StringRef clang = NOVA_CLANG;  // set by CMake: LLVM's clang, and the runtime library this build made
    llvm::SmallVector<std::string> args{clang.str(), noOptimize ? "-O0" : "-O2", "-Wno-override-module", ll};
    if (gpu)  // the GPU runtime (runtime/gpu, built by its Makefile) and CUDA's runtime library
    {
        const char* runtime = std::getenv("NOVA_GPU_RUNTIME");
        const char* cuda = std::getenv("CUDA_HOME");
        args.push_back(runtime ? runtime : NOVA_GPU_RUNTIME);
        args.push_back(std::string("-L") + (cuda ? cuda : "/usr/local/cuda") + "/lib64");
        args.push_back("-lcudart");
        args.push_back("-lstdc++");
    }
    else
        args.push_back(NOVA_RUNTIME);
#ifdef NOVA_NATIVE
    for (const char* a : {NOVA_NATIVE, "-lpthread", "-ldl"}) args.push_back(a);  // NovaDB, behind the vdb_* calls
#endif
    for (const char* a : {"-lpthread", "-lm", "-o"}) args.push_back(a);  // threads: a program's ranks
    args.push_back(output);
    llvm::SmallVector<llvm::StringRef> argRefs(args.begin(), args.end());
    std::string message;
    int status = llvm::sys::ExecuteAndWait(clang, argRefs, std::nullopt, {}, 0, 0, &message);
    llvm::sys::fs::remove(ll);
    if (status != 0)
    {
        llvm::errs() << "nova-compile: error: clang failed" << (message.empty() ? "" : ": " + message) << "\n";
        return 1;
    }
    return 0;
}
