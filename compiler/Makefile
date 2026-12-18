## Nova compiler build/test Makefile
##   make                 build build/nova
##   make test            build, then run the golden tests in tests/ (FILTER=name to narrow)
##   make lsp             build build/nova-lsp, the language server (make lsp-test: its protocol tests)
##   make CXX=clang++ CXXFLAGS="-O1 -g -fsanitize=address,undefined"   any compiler/flags
## libssh2 is optional: SOL/SSH support is enabled only when pkg-config finds it
## (apt-get install libssh2-1-dev).
## NovaDB and NovaLM (the vdb_* and lm_* built-ins) are built in from the third_party submodules when cargo is
## installed (git submodule update --init; NATIVE=0 leaves them out).

CXXFLAGS ?= -O2
CPPFLAGS += -std=c++17 -Iinclude -pthread $(shell pkg-config --cflags libssh2 2>/dev/null)  # -pthread: the debugger's reader thread
LDLIBS   += $(shell pkg-config --libs libssh2 2>/dev/null)

ifeq ($(OS),Windows_NT)
EXE := .exe
endif

SRCS := src/driver/main.cc src/driver/repl.cc src/driver/debugger.cc \
        src/frontend/source.cc src/frontend/diagnostics.cc src/frontend/interner.cc src/frontend/lexer.cc src/frontend/imports.cc \
        src/frontend/parse.cc src/frontend/parse_tree.cc src/frontend/check.cc src/frontend/check_types.cc src/frontend/lower.cc \
        src/frontend/builtins.cc \
        src/runtime/state.cc src/runtime/memory.cc src/runtime/tensor.cc src/runtime/interpreter.cc \
        src/runtime/interp_core.cc src/runtime/interp_calls.cc src/runtime/interp_tensor.cc \
        src/runtime/interp_integrations.cc src/runtime/interp_containers.cc src/runtime/interp_objects.cc \
        src/runtime/memoize.cc src/runtime/errors.cc \
        src/codegen/cuda.cc \
        src/opt/constant_fold.cc src/opt/copy_propagation.cc src/opt/dead_code.cc \
        src/opt/licm.cc src/opt/inline.cc src/opt/tensor_release.cc \
        src/regalloc/liveness.cc \
        src/ir/dump.cc \
        src/integrations/sol.cc src/integrations/hf.cc \
        src/runtime/autograd.cc src/runtime/vdb.cc src/runtime/lm.cc
HDRS := $(wildcard include/*.h src/*/*.h)

BUILD  := build
BIN    := $(BUILD)/nova$(EXE)
LSP    := $(BUILD)/nova-lsp$(EXE)

# Nova's native libraries, in Rust: NovaDB (the vdb_* built-ins) and NovaLM (the lm_* built-ins), the submodules
# third_party/NovaDB and third_party/NovaLM. cargo builds them as one static library (third_party/nova-native: two Rust
# static libraries in one program would each bring Rust's standard library). Linked in when the submodules are
# checked out and cargo is installed (not on Windows yet: its MinGW build would need Rust's GNU target). Otherwise Nova
# builds without them, and a vdb_* or lm_* call stops the program (R0013, R0014), saying so. NATIVE=0 leaves them out.
NATIVE_DIR := third_party/nova-native
NATIVE_LIB := $(BUILD)/native/release/libnova_native.a
NATIVE_SRCS := $(wildcard $(NATIVE_DIR)/Cargo.toml $(NATIVE_DIR)/src/*.rs third_party/NovaDB/Cargo.toml \
               third_party/NovaDB/src/*.rs third_party/NovaLM/Cargo.toml third_party/NovaLM/src/*.rs)
ifneq ($(NATIVE),0)
ifneq ($(OS),Windows_NT)
ifneq ($(wildcard third_party/NovaDB/Cargo.toml),)
ifneq ($(wildcard third_party/NovaLM/Cargo.toml),)
ifneq ($(shell command -v cargo 2>/dev/null),)
WITH_NATIVE := 1
CPPFLAGS += -DNOVA_WITH_NOVADB -DNOVA_WITH_NOVALM -Ithird_party/NovaDB/include -Ithird_party/NovaLM/include
NATIVE_LINK := $(NATIVE_LIB) -ldl -lm
endif
endif
endif
endif
endif

# The language server: the front end (no interpreter) and lsp/
LSP_SRCS := lsp/server.cc lsp/analysis.cc lsp/json.cc \
            src/frontend/source.cc src/frontend/diagnostics.cc src/frontend/interner.cc src/frontend/lexer.cc \
            src/frontend/imports.cc src/frontend/parse.cc src/frontend/parse_tree.cc src/frontend/check.cc \
            src/frontend/check_types.cc src/frontend/builtins.cc

export NOVA_HOME := $(CURDIR)

.PHONY: all build test clean lsp lsp-test debug-test

all: build

build: $(BIN)

lsp: $(LSP)

lsp-test: $(LSP)
	node lsp/test/run.js $(CURDIR)/$(LSP)

$(LSP): $(LSP_SRCS) $(HDRS) $(wildcard lsp/*.h)
	@mkdir -p $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ $(LSP_SRCS)

$(BIN): $(SRCS) $(HDRS) $(if $(WITH_NATIVE),$(NATIVE_LIB))
	@mkdir -p $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ $(SRCS) $(NATIVE_LINK) $(LDLIBS)

$(NATIVE_LIB): $(NATIVE_SRCS)
	+cargo build --release --quiet --manifest-path $(NATIVE_DIR)/Cargo.toml --target-dir $(BUILD)/native

test: build
	NOVA_COMPILER_PATH=$(CURDIR)/$(BIN) node tests/run.js $(FILTER)

# The step debugger (nova --debug): whole sessions, their stops, frames and values
debug-test: build
	NOVA_COMPILER_PATH=$(CURDIR)/$(BIN) node tests/debugger/run.js

clean:
	rm -rf $(BUILD) _test_*
