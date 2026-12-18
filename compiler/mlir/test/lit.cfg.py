# lit's configuration for the nova dialect's tests: every .mlir and .nova file here is a test, and its RUN lines are
# shell commands whose output FileCheck matches against its CHECK lines
import os

import lit.formats
from lit.llvm import llvm_config

# lit runs this file with 'config' (a lit.TestingConfig, filled in by lit.site.cfg.py) already defined. Naming it
# here changes nothing for lit, but lets editors and type checkers see where it comes from.
config = globals()["config"]

config.name = "NOVA"
config.test_format = lit.formats.ShTest(execute_external=False)  # lit's own shell runs the RUN lines
config.suffixes = [".mlir", ".nova", ".qasm"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.nova_obj_root, "test")
config.excludes = ["CMakeLists.txt", "lit.cfg.py", "lit.site.cfg.py", "Inputs"]  # Inputs: files the tests read

llvm_config.use_default_substitutions()
llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)
llvm_config.add_tool_substitutions(
    ["nova-opt", "nova-lower", "nova-compile", "nova-translate"], [config.nova_tools_dir, config.llvm_tools_dir]
)

# A test that compiles a program to a binary and runs it: mlir-translate and clang come with LLVM, and
# %nova_runtime is the runtime library the binary links with
llvm_config.add_tool_substitutions(["mlir-translate", "clang"], [config.llvm_tools_dir])
config.substitutions.append(("%nova_runtime", os.path.join(config.nova_lib_dir, "libnova_runtime.a")))

# REQUIRES: novadb, for tests of the vdb_* built-ins in compiled code (NovaDB linked in when cargo was found)
if getattr(config, "nova_native", False):
    config.available_features.add("novadb")

# REQUIRES: triton, for tests that give Nova's Triton IR to Triton's own compiler (docs/KERNELS.md): NOVA_TRITON_PYTHON
# names a Python with Triton installed (no GPU needed: Triton compiles to PTX without one); %compile_ttir runs it
triton_python = os.environ.get("NOVA_TRITON_PYTHON")
if triton_python:
    config.available_features.add("triton")
    script = os.path.join(config.test_source_root, "..", "..", "kernels", "nova", "compile_ttir.py")
    config.substitutions.append(("%compile_ttir", triton_python + " -I " + os.path.normpath(script)))
    interp = os.path.join(config.test_source_root, "..", "..", "kernels", "nova", "ttir_interp.py")
    config.substitutions.append(("%ttir_interp", triton_python + " -I " + os.path.normpath(interp)))
    check = os.path.join(config.test_source_root, "..", "..", "kernels", "nova", "llama_check.py")
    config.substitutions.append(("%llama_check", triton_python + " -I " + os.path.normpath(check)))

# REQUIRES: novalm, for tests that check Nova's kernels against NovaLM's forward pass: NOVALM_BIN names NovaLM's
# command-line tool (cargo build --release in compiler/third_party/NovaLM)
novalm_bin = os.environ.get("NOVALM_BIN")
if novalm_bin:
    config.available_features.add("novalm")
    config.substitutions.append(("%novalm", novalm_bin))
