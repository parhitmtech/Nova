// RUN: nova-opt %s --nova-memory-report -o /dev/null 2>&1 | FileCheck %s

// The peak: the most bytes alive at once. A tensor is alive from the op that makes it to its last use, and an op's
// operands and its result are alive together. Each line below is captured ([[A:...]]) and checked in the peak's list
// of the tensors alive there.

// matmul needs both of its operands and its result at once: 2 n x n tensors at its line
// CHECK-LABEL: nova-memory @product: 2 tensors allocated
// CHECK-NEXT: line [[A:[0-9]+]]: nova.zeros
// CHECK-NEXT: line [[C:[0-9]+]]: nova.matmul
// CHECK-NEXT: peak: 16*%arg0^2 bytes, at line [[C]] (alive: line [[A]], line [[C]])
func.func @product(%n: index) {
    %a = nova.zeros %n, %n : !nova.tensor<f64>
    %c = nova.matmul %a, %a : !nova.tensor<f64>
    nova.print %c : !nova.tensor<f64>
    return
}

// Each tensor in a chain is freed once the next is made from it, so 4 tensors made never take more than 2 at once
// CHECK-LABEL: nova-memory @chain: 4 tensors allocated
// CHECK-NEXT: line [[A:[0-9]+]]: nova.zeros
// CHECK-NEXT: line [[B:[0-9]+]]: nova.scale
// CHECK-NEXT: nova.scale
// CHECK-NEXT: nova.scale
// CHECK-NEXT: peak: 16*%arg0^2 bytes, at line [[B]] (alive: line [[A]], line [[B]])
func.func @chain(%n: index) {
    %k = arith.constant 2.0 : f64
    %a = nova.zeros %n, %n : !nova.tensor<f64>
    %b = nova.scale %a, %k : !nova.tensor<f64>
    %c = nova.scale %b, %k : !nova.tensor<f64>
    %d = nova.scale %c, %k : !nova.tensor<f64>
    nova.print %d : !nova.tensor<f64>
    return
}

// A tensor made and freed in a loop's body is made again each iteration in the memory the last one freed: the loop's
// peak is one iteration's, n x n for w and n x n for t, whatever the trip count
// CHECK-LABEL: nova-memory @loop: 2 tensors allocated
// CHECK-NEXT: line [[W:[0-9]+]]: nova.ones
// CHECK-NEXT: line [[T:[0-9]+]]: nova.add (in a loop)
// CHECK-NEXT: peak: 16*%arg0^2 bytes, at line [[T]] (alive: line [[W]], line [[T]])
func.func @loop(%n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %w = nova.ones %n, %n : !nova.tensor<f64>
    scf.for %i = %c0 to %n step %c1 {
        %t = nova.add %w, %w : !nova.tensor<f64>
        nova.print %t : !nova.tensor<f64>
    }
    return
}

// Two tensors never alive together, of sizes in different unknowns: which is larger depends on m and n, so the peak
// is the larger of the two
// CHECK-LABEL: nova-memory @either: 2 tensors allocated
// CHECK-NEXT: line [[A:[0-9]+]]: nova.zeros
// CHECK-NEXT: line [[B:[0-9]+]]: nova.zeros
// CHECK-NEXT: peak: the largest of
// CHECK-NEXT: 8*%arg0^2 bytes, at line [[A]] (alive: line [[A]])
// CHECK-NEXT: 8*%arg1^2 bytes, at line [[B]] (alive: line [[B]])
func.func @either(%m: index, %n: index) {
    %a = nova.zeros %m, %m : !nova.tensor<f64>
    nova.print %a : !nova.tensor<f64>
    %b = nova.zeros %n, %n : !nova.tensor<f64>
    nova.print %b : !nova.tensor<f64>
    return
}

// 10 - n rows can be more than 10 (n can be negative), so neither tensor's size covers the other's
// CHECK-LABEL: nova-memory @signs: 2 tensors allocated
// CHECK: peak: the largest of
// CHECK-NEXT: -8*%arg0 + 80 bytes
// CHECK-NEXT: 80 bytes
func.func @signs(%n: index) {
    %c1 = arith.constant 1 : index
    %c10 = arith.constant 10 : index
    %rows = arith.subi %c10, %n : index
    %a = nova.zeros %rows, %c1 : !nova.tensor<f64>
    nova.print %a : !nova.tensor<f64>
    %b = nova.zeros %c10, %c1 : !nova.tensor<f64>
    nova.print %b : !nova.tensor<f64>
    return
}

// A returned tensor is alive to the end
// CHECK-LABEL: nova-memory @kept: 2 tensors allocated
// CHECK-NEXT: line [[A:[0-9]+]]: nova.zeros
// CHECK-NEXT: line [[B:[0-9]+]]: nova.ones
// CHECK-NEXT: peak: 16*%arg0^2 bytes, at line [[B]] (alive: line [[A]], line [[B]])
func.func @kept(%n: index) -> !nova.tensor<f64> {
    %a = nova.zeros %n, %n : !nova.tensor<f64>
    %b = nova.ones %n, %n : !nova.tensor<f64>
    nova.print %b : !nova.tensor<f64>
    return %a : !nova.tensor<f64>
}

// A loop that carries a tensor: the old one and the new one at once, however many times it runs. (What a loop carries is
// listed by the loop's line.)
// CHECK-LABEL: nova-memory @carried
// CHECK: peak: 16*%arg0^2 bytes
func.func @carried(%n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %init = nova.zeros %n, %n : !nova.tensor<f64>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%t = %init) -> (!nova.tensor<f64>) {
        %next = nova.add %t, %t : !nova.tensor<f64>
        scf.yield %next : !nova.tensor<f64>
    }
    nova.print %r : !nova.tensor<f64>
    return
}

// A loop whose tensor grows: no one size describes it
// CHECK-LABEL: nova-memory @grows
// CHECK: peak: unknown, {{.*}}: a tensor whose size is unknown
func.func @grows(%n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %init = nova.zeros %c1, %c1 : !nova.tensor<f64>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%t = %init) -> (!nova.tensor<f64>) {
        nova.print %t : !nova.tensor<f64>
        %next = nova.zeros %i, %i : !nova.tensor<f64>
        scf.yield %next : !nova.tensor<f64>
    }
    nova.print %r : !nova.tensor<f64>
    return
}

// A call: the callee's two tensors on top of the caller's one, in the caller's sizes
func.func @callee(%t: !nova.tensor<f64>, %m: index) -> !nova.tensor<f64> {
    %a = nova.zeros %m, %m : !nova.tensor<f64>
    %b = nova.add %a, %t : !nova.tensor<f64>
    return %b : !nova.tensor<f64>
}
// CHECK-LABEL: nova-memory @caller
// CHECK: peak: 24*%arg0^2 bytes
func.func @caller(%n: index) {
    %a = nova.zeros %n, %n : !nova.tensor<f64>
    %b = func.call @callee(%a, %n) : (!nova.tensor<f64>, index) -> !nova.tensor<f64>
    nova.print %b : !nova.tensor<f64>
    return
}

// The larger branch of an if
// CHECK-LABEL: nova-memory @branches
// CHECK: peak: 240 bytes
func.func @branches(%c: i1) {
    %c1 = arith.constant 1 : index
    %c10 = arith.constant 10 : index
    scf.if %c {
        %a = nova.ones %c10, %c1 : !nova.tensor<f64>
        %b = nova.add %a, %a : !nova.tensor<f64>
        %d = nova.add %a, %b : !nova.tensor<f64>
        nova.print %d : !nova.tensor<f64>
        nova.print %b : !nova.tensor<f64>
    } else {
        %a = nova.ones %c10, %c1 : !nova.tensor<f64>
        nova.print %a : !nova.tensor<f64>
    }
    return
}

// CHECK-LABEL: nova-memory @recursive
// CHECK: peak: unknown, {{.*}}: a call that cannot be followed
func.func @recursive(%n: index) {
    %a = nova.zeros %n, %n : !nova.tensor<f64>
    func.call @recursive(%n) : (index) -> ()
    nova.print %a : !nova.tensor<f64>
    return
}

// CHECK-LABEL: nova-memory @unknown
// CHECK: peak: unknown, line [[@LINE+2]]: a tensor whose size is unknown
func.func @unknown(%t: !nova.tensor<f64>) {
    %p = nova.matmul %t, %t : !nova.tensor<f64>
    nova.print %p : !nova.tensor<f64>
    return
}
