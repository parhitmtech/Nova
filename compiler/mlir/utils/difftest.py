#!/usr/bin/env python3
"""Differential testing: every Nova program, compiled to native code and interpreted, must behave the same.

    difftest.py --build ~/nova-build --interpreter compiler/build/nova compiler/tests compiler/benchmarks/compare

For each .nova file (or each in a directory), nova-compile builds a native executable through MLIR and LLVM, and
both it and the interpreter run with the program's .input file (if any) on stdin. Their stdout, stderr and exit
status must match: the runtime prints and fails as the interpreter does, so any difference is a bug in one of the
two lowerings. A runtime error matches when both report the same line, code and message: the interpreter also shows
the column, the source line and the calls that led there, which the native runtime does not.

A program nova-compile does not lower yet (strings, classes, containers, ...) is counted, with the reason, but is
not a failure: the report says how much of the language the native path covers. A program the front end rejects is
skipped (both paths share the front end). A quantum program, which the interpreter does not run, is counted as
native only. A program whose comment header has a "# difftest: skip (reason)" line tests what only the compiler does
(memory budgets) and is skipped. Exit status 1 if any compiled program differs.
"""
import argparse
import collections
import os
import re
import subprocess
import sys
import tempfile


# A runtime error's header, "file:line[:column]: runtime error[R0001]: message" (or "line N: ..." from a native
# program that does not know its file): (line, code, message), or None
RUNTIME_ERROR = re.compile(r"^(?:.*?:|line )(\d+)(?::\d+)?: runtime error\[(R\d+)\]: (.*)$")


def runtime_error(stderr):
    for line in stderr.decode("utf-8", errors="replace").splitlines():
        m = RUNTIME_ERROR.match(line)
        if m:
            return m.groups()
    return None


def same(native, interp):
    """The same exit status and output, and the same error: the same runtime error, or the same stderr"""
    if native[0] != interp[0] or native[1] != interp[1]:
        return False
    a, b = runtime_error(native[2]), runtime_error(interp[2])
    if a or b:
        return a == b
    return native[2] == interp[2]


def run(cmd, stdin_path, timeout):
    with open(stdin_path or os.devnull, "rb") as stdin:
        try:
            p = subprocess.run(cmd, stdin=stdin, capture_output=True, timeout=timeout)
            return p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired:
            return "timeout", b"", b""


# A program whose comment header has "# difftest: skip (why)": it tests something only the compiler does, such as
# a memory budget, so the interpreter's behaviour is not the reference
def opts_out(src):
    with open(src, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                return False
            if line.startswith("# difftest: skip"):
                return True
    return False


def programs(paths):
    for path in paths:
        if os.path.isdir(path):
            for name in sorted(os.listdir(path)):
                if name.endswith(".nova"):
                    yield os.path.join(path, name)
        else:
            yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", required=True, help="the MLIR build directory (bin/nova-compile)")
    parser.add_argument("--interpreter", required=True, help="the interpreter, compiler/build/nova")
    parser.add_argument("--timeout", type=float, default=20)
    parser.add_argument("--verbose", action="store_true", help="list every program and its outcome")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()

    compile_tool = os.path.join(args.build, "bin", "nova-compile")
    env_home = os.path.dirname(os.path.abspath(args.interpreter.rstrip("/")))
    os.environ.setdefault("NOVA_HOME", os.path.dirname(env_home))  # compiler/, for the interpreter's stdlib

    match, differ, unlowered, rejected, skipped, native_only = [], [], [], [], [], []
    reasons = collections.Counter()
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "program")
        for src in programs(args.paths):
            base = src[: -len(".nova")]
            if os.path.exists(base + ".args"):  # a test of a compiler flag (--dump-tree, ...), not of the program
                skipped.append(src)
                continue
            if opts_out(src):  # a test of what only the compiler does (budgets), marked "# difftest: skip"
                skipped.append(src)
                if args.verbose:
                    print(f"  skipped       {os.path.basename(src)}")
                continue
            stdin_path = base + ".input" if os.path.exists(base + ".input") else None
            c = subprocess.run([compile_tool, src, "-o", exe], capture_output=True, text=True)
            if c.returncode != 0:
                message = c.stderr.strip().splitlines()[0] if c.stderr.strip() else "no message"
                lowering = re.search(r"nova-lower cannot lower (.*) yet", message)
                legalize = re.search(r"failed to legalize operation '([^']*)'", c.stderr)
                if lowering:
                    reason = re.sub(r"'[^']*'", "'...'", lowering.group(1))  # "a call to 'f'" counts once
                    unlowered.append(src)
                    reasons[reason] += 1
                elif legalize:
                    unlowered.append(src)
                    reasons["op " + legalize.group(1)] += 1
                else:  # the front end's own errors: a program the interpreter rejects too
                    rejected.append(src)
                if args.verbose:
                    print(f"  not compiled  {os.path.basename(src)}: {message}")
                continue
            native = run([exe], stdin_path, args.timeout)
            interp = run([args.interpreter, src], stdin_path, args.timeout)
            if interp[0] == 1 and b"run only in native code" in interp[2]:  # a quantum program: no interpreter
                native_only.append(src)
                if args.verbose:
                    print(f"  native only   {os.path.basename(src)}")
                continue
            if same(native, interp):
                match.append(src)
                if args.verbose:
                    print(f"  same          {os.path.basename(src)}")
            else:
                differ.append(src)
                print(f"DIFFERS: {src}")
                print(f"  exit: native {native[0]}, interpreter {interp[0]}")
                for label, a, b in (("stdout", native[1], interp[1]), ("stderr", native[2], interp[2])):
                    if a != b:
                        print(f"  {label}, native:      {a[:300]!r}")
                        print(f"  {label}, interpreter: {b[:300]!r}")

    total = len(match) + len(differ) + len(unlowered) + len(rejected) + len(native_only)
    print(f"\n{total} programs: {len(match) + len(differ)} compiled natively, {len(match)} same as the interpreter, "
          f"{len(differ)} different; {len(unlowered)} not lowered yet; {len(rejected)} rejected by the front end"
          + (f"; {len(native_only)} quantum, native only" if native_only else "")
          + (f"; {len(skipped)} flag and compiler-only tests skipped" if skipped else ""))
    if reasons:
        print("Not lowered yet, by first reason:")
        for reason, count in reasons.most_common():
            print(f"  {count:4}  {reason}")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
