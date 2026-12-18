#!/usr/bin/env node
//
// NovaComp Test Runner
// Usage:  node tests/run.js [filter]   (or: make test FILTER=...)
//   filter  optional substring to match test file names, e.g. node tests/run.js queue
//
// Test layout (all inside compiler/tests/, next to this file):
//   foo.nova          — source file
//   foo.expected      — expected stdout, one value per line
//   foo.input         — (optional) stdin inputs, one value per line
//   foo.error         — instead of .expected: the program must fail, and stderr must contain each line
//   foo.warnings      — instead of .expected: the program must succeed, and stderr must contain each line
//   foo.args          — (optional) compiler flags for this test, e.g. --dump-tree
//

const { spawn }   = require("child_process");
const fs          = require("fs");
const path        = require("path");

const COMPILER_ROOT = path.resolve(__dirname, "..");  // compiler/: holds build/ and stdlib/
const BINARY      = process.env.NOVA_COMPILER_PATH || path.join(COMPILER_ROOT, "build", process.platform === "win32" ? "nova.exe" : "nova");
// Extra compiler flags for every test, e.g. NOVA_TEST_ARGS=--optimize to check the optimizer.
const EXTRA_ARGS  = (process.env.NOVA_TEST_ARGS || "").split(/\s+/).filter(Boolean);
const TESTS_DIR   = __dirname;
const TIMEOUT_MS  = 10000;
const filter      = process.argv[2] || "";

// ── helpers ───────────────────────────────────────────────────────────────────

// Temp files must live inside the project dir so stdlib/ imports resolve correctly.
function writeTempFile(source) {
  const tmpDir = fs.mkdtempSync(path.join(COMPILER_ROOT, '_test_'));
  const tmpFile = path.join(tmpDir, 'program.csl');
  fs.writeFileSync(tmpFile, source + "\n", "utf8");
  return { tmpDir, tmpFile };
}

function cleanup(_tmpFile, tmpDir) {
  try { fs.rmSync(tmpDir, { recursive: true, force: true }); } catch (_) {}
}

function runCompiler(source, inputs, args = []) {
  return new Promise((resolve) => {
    const { tmpDir, tmpFile } = writeTempFile(source);
    let stdout = "", stderr = "";

    const child = spawn(BINARY, [...EXTRA_ARGS, ...args, tmpFile], {
      stdio: ["pipe", "pipe", "pipe"],
      env: { ...process.env, NOVA_HOME: COMPILER_ROOT },
    });
    child.stdout.on("data", d => { stdout += d.toString(); });
    child.stderr.on("data", d => { stderr += d.toString(); });

    if (inputs && inputs.trim().length > 0)
      child.stdin.write(inputs.trim() + "\n");
    child.stdin.end();

    const timer = setTimeout(() => {
      child.kill();
      cleanup(tmpFile, tmpDir);
      resolve({ ok: false, reason: "TIMEOUT" });
    }, TIMEOUT_MS);

    child.on('error', error => {
      clearTimeout(timer);
      cleanup(tmpFile, tmpDir);
      resolve({ ok: false, reason: 'COMPILER_ERROR', detail: `Compiler could not start: ${error.message}. Run npm run build:compiler.` });
    });
    child.stdin.on('error', () => {});
    child.on("close", code => {
      clearTimeout(timer);
      cleanup(tmpFile, tmpDir);
      if (code !== 0 || stderr.trim()) resolve({ ok: false, reason: "COMPILER_ERROR", detail: stderr.trim() || `Compiler exited with status ${code}`, code, stderr });
      else               resolve({ ok: true,  output: stdout, code, stderr });
    });
  });
}

function normalise(s) {
  // Trim each line and drop trailing blank lines so formatting doesn't matter.
  return s.split("\n").map(l => l.trim()).filter((l, i, a) => {
    // keep interior blank lines but drop trailing ones
    if (l === "") return i < a.length - 1 && a.slice(i + 1).some(x => x !== "");
    return true;
  }).join("\n");
}

// ── the error codes and their documentation ───────────────────────────────────

// Every code in include/diagnostic_codes.def has an entry in docs/ERRORS.md, and every entry there is a code: a code
// the compiler prints can always be looked up.
function checkErrorDocs() {
  const defPath  = path.join(COMPILER_ROOT, "include", "diagnostic_codes.def");
  const docsPath = path.resolve(COMPILER_ROOT, "..", "docs", "ERRORS.md");
  if (!fs.existsSync(docsPath)) return [];  // the compiler built on its own, outside the repository
  const codes = [...fs.readFileSync(defPath, "utf8").matchAll(/^DIAG\(\w+,\s*"([EW]\d{4})"/gm)].map(m => m[1]);
  const documented = [...fs.readFileSync(docsPath, "utf8").matchAll(/^### ([EW]\d{4}):/gm)].map(m => m[1]);
  const problems = [];
  for (const c of codes) if (!documented.includes(c)) problems.push(`${c} has no entry in docs/ERRORS.md`);
  for (const c of documented) if (!codes.includes(c)) problems.push(`docs/ERRORS.md documents ${c}, which is not a code`);
  for (const c of new Set(codes)) if (codes.filter(x => x === c).length > 1) problems.push(`${c} is used twice`);
  return problems;
}

// ── collect tests ─────────────────────────────────────────────────────────────

const docProblems = checkErrorDocs();

const novaFiles = fs.readdirSync(TESTS_DIR)
  .filter(f => f.endsWith(".nova") && (!filter || f.includes(filter)))
  .sort();

if (novaFiles.length === 0) {
  console.log("No test files found" + (filter ? ` matching '${filter}'` : "") + " in ./tests/");
  process.exit(0);
}

// ── run tests ─────────────────────────────────────────────────────────────────

const GREEN  = "\x1b[32m";
const RED    = "\x1b[31m";
const YELLOW = "\x1b[33m";
const RESET  = "\x1b[0m";
const BOLD   = "\x1b[1m";

let passed = 0, failed = 0, skipped = 0;

// Whether the binary has NovaDB and NovaLM built in: without them, any vdb_* or lm_* call says so
let native;
async function hasNative() {
  if (native === undefined) {
    const probe = await runCompiler("ignite:\n    print(vdb_len(0))", "", []);
    native = !(probe.stderr || "").includes("built without NovaDB");
  }
  return native;
}

(async () => {
  const flags = EXTRA_ARGS.length ? `  flags: ${EXTRA_ARGS.join(" ")}` : "";
  console.log(`\n${BOLD}NovaComp Test Runner${RESET}  (${novaFiles.length} test${novaFiles.length !== 1 ? "s" : ""})${flags}\n`);

  for (const file of novaFiles) {
    const base     = file.replace(/\.nova$/, "");
    const srcPath  = path.join(TESTS_DIR, file);
    const expPath  = path.join(TESTS_DIR, base + ".expected");
    const inpPath  = path.join(TESTS_DIR, base + ".input");
    const errPath  = path.join(TESTS_DIR, base + ".error");
    const argPath  = path.join(TESTS_DIR, base + ".args");
    const args     = fs.existsSync(argPath) ? fs.readFileSync(argPath, "utf8").split(/\s+/).filter(Boolean) : [];

    // The vdb* and lm* tests need NovaDB and NovaLM built in (the third_party submodules, built when cargo is installed)
    if ((base.startsWith("vdb") || base.startsWith("lm")) && !(await hasNative())) {
      console.log(`  ${YELLOW}SKIP${RESET}  ${base}  (this Nova was built without NovaDB and NovaLM)`);
      skipped++;
      continue;
    }

    // Error test: the program must fail (non-zero exit) and stderr must contain every line of .error.
    if (fs.existsSync(errPath)) {
      const wanted = fs.readFileSync(errPath, "utf8").split(/\r?\n/).map(l => l.trim()).filter(Boolean);
      const inputs = fs.existsSync(inpPath) ? fs.readFileSync(inpPath, "utf8") : "";
      const result = await runCompiler(fs.readFileSync(srcPath, "utf8"), inputs, args);
      const missing = result.reason === "TIMEOUT" ? ["(timed out)"]
        : result.code === 0 ? ["(exited with status 0)"]
        : wanted.filter(w => !(result.stderr || "").includes(w));
      if (missing.length === 0) {
        console.log(`  ${GREEN}PASS${RESET}  ${base}  (expected error)`);
        passed++;
      } else {
        console.log(`  ${RED}FAIL${RESET}  ${base}`);
        for (const m of missing) console.log(`        ${RED}→ stderr lacks: ${m}${RESET}`);
        failed++;
      }
      continue;
    }

    // Warnings test: the program must succeed (exit 0) and stderr must contain every line of .warnings.
    const warnPath = path.join(TESTS_DIR, base + ".warnings");
    if (fs.existsSync(warnPath)) {
      const wanted = fs.readFileSync(warnPath, "utf8").split(/\r?\n/).map(l => l.trim()).filter(Boolean);
      const inputs = fs.existsSync(inpPath) ? fs.readFileSync(inpPath, "utf8") : "";
      const result = await runCompiler(fs.readFileSync(srcPath, "utf8"), inputs, args);
      const missing = result.reason === "TIMEOUT" ? ["(timed out)"]
        : result.code !== 0 ? [`(exited with status ${result.code}: ${(result.stderr || "").trim()})`]
        : wanted.filter(w => !(result.stderr || "").includes(w));
      if (missing.length === 0) {
        console.log(`  ${GREEN}PASS${RESET}  ${base}  (expected warnings)`);
        passed++;
      } else {
        console.log(`  ${RED}FAIL${RESET}  ${base}`);
        for (const m of missing) console.log(`        ${RED}→ stderr lacks: ${m}${RESET}`);
        failed++;
      }
      continue;
    }

    if (!fs.existsSync(expPath)) {
      console.log(`  ${YELLOW}SKIP${RESET}  ${base}  (no .expected or .error file)`);
      skipped++;
      continue;
    }

    const source   = fs.readFileSync(srcPath,  "utf8");
    const expected = fs.readFileSync(expPath,  "utf8");
    const inputs   = fs.existsSync(inpPath) ? fs.readFileSync(inpPath, "utf8") : "";

    const result = await runCompiler(source, inputs, args);

    if (!result.ok) {
      const detail = result.reason === "TIMEOUT"
        ? "execution timed out"
        : result.detail.split("\n")[0];
      console.log(`  ${RED}FAIL${RESET}  ${base}`);
      console.log(`        ${RED}→ ${detail}${RESET}`);
      failed++;
      continue;
    }

    const got  = normalise(result.output);
    const want = normalise(expected);

    if (got === want) {
      console.log(`  ${GREEN}PASS${RESET}  ${base}`);
      passed++;
    } else {
      console.log(`  ${RED}FAIL${RESET}  ${base}`);
      const wantLines = want.split("\n");
      const gotLines  = got.split("\n");
      const maxLen    = Math.max(wantLines.length, gotLines.length);
      for (let i = 0; i < maxLen; i++) {
        const w = wantLines[i] ?? "(missing)";
        const g = gotLines[i]  ?? "(missing)";
        if (w !== g)
          console.log(`        line ${i+1}: expected ${BOLD}${w}${RESET}  got ${RED}${g}${RESET}`);
      }
      failed++;
    }
  }

  for (const p of docProblems) {
    console.log(`  ${RED}FAIL${RESET}  error codes: ${p}`);
    failed++;
  }

  console.log(`\n${BOLD}Results:${RESET}  ${GREEN}${passed} passed${RESET}  ${failed > 0 ? RED : ""}${failed} failed${RESET}  ${skipped > 0 ? YELLOW : ""}${skipped} skipped${RESET}\n`);
  process.exit(failed > 0 ? 1 : 0);
})();
