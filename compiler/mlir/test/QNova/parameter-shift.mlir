// RUN: nova-opt %s --qnova-parameter-shift --split-input-file --verify-diagnostics --mlir-print-op-on-diagnostic=false | FileCheck %s
//
// qnova.gradient written out (docs/QUANTUM_MACHINE.md, QM5): f.shift adds the shift to gate k's angle and returns
// dtheta_k/dx beside f's result; the gradient is 2K runs of it, each between nova_q_mark and nova_q_rewind.

// The copy, placed before f: gate 0 (ry, angle 2x) and gate 1 (rz, angle x) each get the shift when chosen
// CHECK-LABEL: func.func private @f.shift(
// CHECK-SAME: %{{.*}}: f64, %[[K:.*]]: i64, %[[S:.*]]: f64) -> (f64, f64) attributes {qnova.shift_gates = 2 : i64}
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f64
// CHECK: %[[ONE:.*]] = arith.constant 1.000000e+00 : f64
// d(2x)/dx = 1 * 2 + x * 0
// CHECK: %[[T:.*]] = arith.addf
// CHECK: %[[IS0:.*]] = arith.cmpi eq, %[[K]], %{{.*}}
// CHECK: %[[BY0:.*]] = arith.select %[[IS0]], %[[S]], %[[ZERO]]
// CHECK: %[[A0:.*]] = arith.addf %{{.*}}, %[[BY0]]
// CHECK: %[[W0:.*]] = arith.select %[[IS0]], %[[T]], %[[ZERO]]
// A barrier before each shiftable gate, its live qubits through it: the runtime keeps or resumes the state there
// CHECK: %[[P0:.*]] = qnova.point 0(%{{.*}}) : !qnova.qubit
// CHECK: qnova.ry %[[P0]], %[[A0]]
// CHECK: %[[IS1:.*]] = arith.cmpi eq, %[[K]], %{{.*}}
// CHECK: %[[W1:.*]] = arith.select %[[IS1]], %[[ONE]], %[[W0]]
// CHECK: qnova.point 1
// CHECK: qnova.rz
// CHECK: return %{{.*}}, %[[W1]] : f64, f64
// CHECK-LABEL: func.func @f(
func.func @f(%x: f64) -> f64 {
  %two = arith.constant 2.0 : f64
  %q = qnova.alloc
  %a = arith.mulf %x, %two : f64
  %q1 = qnova.ry %q, %a
  %q2 = qnova.rz %q1, %x
  %e, %q3 = qnova.expect %q2
  qnova.probs %q3
  return %e : f64
}

// CHECK-LABEL: func.func @main()
// CHECK: call @nova_q_cache_begin()
// CHECK: call @nova_q_mark()
// CHECK: call @nova_q_run(
// CHECK: call @f.shift(%{{.*}}) {qnova.rewound}
// CHECK: call @nova_q_rewind(
// CHECK-COUNT-3: call @f.shift(
// CHECK: call @nova_q_cache_end()
// CHECK-NOT: qnova.gradient
func.func @main() -> f64 {
  %x = arith.constant 0.5 : f64
  %g = qnova.gradient @f(%x) : (f64) -> f64
  return %g : f64
}

// -----

// x reaching anything but gate angles is an error, never a wrong number
func.func @g(%x: f64) -> f64 {
  %q = qnova.alloc
  %q1 = qnova.ry %q, %x
  %e, %q2 = qnova.expect %q1
  qnova.probs %q2
  %r = arith.addf %e, %x : f64
  // expected-note @+1 {{here}}
  return %r : f64
}

func.func @main() -> f64 {
  %x = arith.constant 0.5 : f64
  // expected-error @+1 {{qpu.gradient of 'g': its first argument may reach only gate angles (rx, ry, rz, cp), through + - * and /; here it reaches 'func.return'}}
  %g = qnova.gradient @g(%x) : (f64) -> f64
  return %g : f64
}

// -----

// A measurement before the shifted gate: a run resumed past it would not measure, so no points and no cache
// CHECK-LABEL: func.func private @m.shift(
// CHECK-NOT: qnova.point
// CHECK-LABEL: func.func @m(
func.func @m(%x: f64) -> f64 {
  %q = qnova.alloc
  %bit, %q1 = qnova.measure %q
  %q2 = qnova.ry %q1, %x
  %e, %q3 = qnova.expect %q2
  qnova.probs %q3
  return %e : f64
}

// CHECK-LABEL: func.func @main()
// CHECK-NOT: nova_q_cache_begin
// CHECK: call @m.shift(
func.func @main() -> f64 {
  %x = arith.constant 0.5 : f64
  %g = qnova.gradient @m(%x) : (f64) -> f64
  return %g : f64
}
