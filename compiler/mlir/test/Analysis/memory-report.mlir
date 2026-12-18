// RUN: nova-opt %s --nova-memory-report -o /dev/null 2>&1 | FileCheck %s

// --nova-memory-report lists each function's tensor allocations in order, with their lines and their sizes as
// formulas in the values only known at run time (printed as the IR names them: %arg0 is the first argument). Every
// element takes 8 bytes, as the runtime stores it. Reads, writes and prints allocate nothing; a function that
// allocates nothing prints nothing.

// CHECK-LABEL: nova-memory @product: 2 tensors allocated
func.func @product(%n: index) {
    // CHECK-NEXT: line [[@LINE+1]]: nova.zeros: 8*%arg0^2 bytes
    %a = nova.zeros %n, %n : !nova.tensor<f64>
    // CHECK-NEXT: line [[@LINE+1]]: nova.matmul: 8*%arg0^2 bytes
    %c = nova.matmul %a, %a : !nova.tensor<f64>
    nova.print %c : !nova.tensor<f64>
    return
}

// A transpose swaps its two dimensions; a matmul's gradients take the shapes of the operands they are for
// CHECK-LABEL: nova-memory @gradients: 5 tensors allocated
func.func @gradients(%n: index, %k: index) {
    // CHECK-NEXT: line [[@LINE+1]]: nova.zeros: 8*%arg0*%arg1 bytes
    %a = nova.zeros %n, %k : !nova.tensor<f64>
    // CHECK-NEXT: line [[@LINE+1]]: nova.transpose: 8*%arg0*%arg1 bytes
    %t = nova.transpose %a : !nova.tensor<f64>
    // CHECK-NEXT: line [[@LINE+1]]: nova.matmul: 8*%arg0^2 bytes
    %c = nova.matmul %a, %t : !nova.tensor<f64>
    // CHECK-NEXT: line [[@LINE+1]]: nova.matmul_grad_lhs: 8*%arg0*%arg1 bytes
    %ga = nova.matmul_grad_lhs %c, %a, %t : !nova.tensor<f64>
    // CHECK-NEXT: line [[@LINE+1]]: nova.matmul_grad_rhs: 8*%arg0*%arg1 bytes
    %gt = nova.matmul_grad_rhs %c, %a, %t : !nova.tensor<f64>
    nova.print %ga : !nova.tensor<f64>
    nova.print %gt : !nova.tensor<f64>
    return
}

// An activation keeps its operand's shape; a sum of rows is 1 x cols, and a loss 1 x 1
// CHECK-LABEL: nova-memory @activations: 4 tensors allocated
func.func @activations(%n: index, %k: index) {
    // CHECK-NEXT: line [[@LINE+1]]: nova.zeros: 8*%arg0*%arg1 bytes
    %a = nova.zeros %n, %k : !nova.tensor<f64>
    // CHECK-NEXT: line [[@LINE+1]]: nova.sigmoid: 8*%arg0*%arg1 bytes
    %s = nova.sigmoid %a : !nova.tensor<f64>
    // CHECK-NEXT: line [[@LINE+1]]: nova.sum_rows: 8*%arg1 bytes
    %r = nova.sum_rows %s : !nova.tensor<f64>
    // CHECK-NEXT: line [[@LINE+1]]: nova.mse_loss: 8 bytes
    %l = nova.mse_loss %r, %r : !nova.tensor<f64>
    nova.print %l : !nova.tensor<f64>
    return
}

// CHECK-NOT: nova-memory @reads
func.func @reads(%t: !nova.tensor<f64>, %i: index, %x: f64) -> f64 {
    nova.set %x, %t[%i] : !nova.tensor<f64>
    %r = nova.get %t[%i] : !nova.tensor<f64>
    return %r : f64
}

// A tensor made in a loop is a new tensor every iteration
// CHECK-LABEL: nova-memory @fresh: 2 tensors allocated
func.func @fresh(%n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    // CHECK-NEXT: line [[@LINE+1]]: nova.ones: 8*%arg0^2 bytes
    %w = nova.ones %n, %n : !nova.tensor<f64>
    scf.for %i = %c0 to %n step %c1 {
        // CHECK-NEXT: line [[@LINE+1]]: nova.add (in a loop): 8*%arg0^2 bytes
        %t = nova.add %w, %w : !nova.tensor<f64>
        nova.print %t : !nova.tensor<f64>
    }
    return
}

// A batched product: (b, m, k) @ (k, n) is (b, m, n)
// CHECK-LABEL: nova-memory @batched: 3 tensors allocated
func.func @batched(%b: index, %m: index, %k: index, %n: index) {
    // CHECK-NEXT: nova.zeros: 8*%arg0*%arg1*%arg2 bytes
    %x = nova.zeros %b, %m, %k : !nova.tensor<f64>
    // CHECK-NEXT: nova.zeros: 8*%arg2*%arg3 bytes
    %w = nova.zeros %k, %n : !nova.tensor<f64>
    // CHECK-NEXT: nova.matmul: 8*%arg0*%arg1*%arg3 bytes
    %y = nova.matmul %x, %w : !nova.tensor<f64>
    nova.print %y : !nova.tensor<f64>
    return
}

// Constants fold and arithmetic on sizes is followed. An f32 tensor still takes 8 bytes an element.
// CHECK-LABEL: nova-memory @folded: 4 tensors allocated
func.func @folded(%n: index) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    // CHECK-NEXT: nova.zeros: 48 bytes
    %a = nova.zeros %c2, %c3 : !nova.tensor<f32>
    %twice = arith.muli %n, %c2 : index
    %rows = arith.addi %twice, %c1 : index
    // CHECK-NEXT: nova.zeros: 16*%arg0^2 + 8*%arg0 bytes
    %b = nova.zeros %rows, %n : !nova.tensor<f64>
    // CHECK-NEXT: nova.ones: 8*%arg0 bytes
    %row = nova.ones %c1, %n : !nova.tensor<f64>
    // A 1 x n row added to a (2n + 1) x n matrix broadcasts to the matrix's shape
    // CHECK-NEXT: nova.add: 16*%arg0^2 + 8*%arg0 bytes
    %sum = nova.add %b, %row : !nova.tensor<f64>
    nova.print %a : !nova.tensor<f32>
    nova.print %sum : !nova.tensor<f64>
    return
}

// A tensor that comes in as an argument has no shape the analysis can see, so neither has a product of it
// CHECK-LABEL: nova-memory @unknown: 3 tensors allocated
func.func @unknown(%t: !nova.tensor<f64>, %m: index, %n: index) {
    // CHECK-NEXT: nova.matmul: size unknown
    %p = nova.matmul %t, %t : !nova.tensor<f64>
    // CHECK-NEXT: nova.zeros: 8*%arg1*%arg2 bytes
    %z = nova.zeros %m, %n : !nova.tensor<f64>
    // CHECK-NEXT: nova.add: 8*%arg1*%arg2 bytes
    %s = nova.add %z, %z : !nova.tensor<f64>
    nova.print %p : !nova.tensor<f64>
    nova.print %s : !nova.tensor<f64>
    return
}