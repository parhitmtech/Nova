// RUN: nova-opt %s --nova-autodiff | FileCheck %s
//
// --nova-autodiff writes each nova.backward out as the backward pass: from the loss's gradient (ones), each active op's
// derivative in reverse order, added to the marked tensors' gradients. A tensor that is not marked is a constant.

// CHECK-LABEL: func.func @product
// CHECK: %[[Y:.*]] = nova.mul %arg0, %arg1
// CHECK-NEXT: %[[G:.*]] = nova.ones_like %[[Y]]
// CHECK-NEXT: %[[D:.*]] = nova.mul %[[G]], %arg1
// CHECK-NEXT: nova.accumulate_grad %arg0, %[[D]]
// CHECK-NEXT: return
func.func @product(%w: !nova.tensor<f64>, %x: !nova.tensor<f64>) {
    nova.requires_grad %w : !nova.tensor<f64>
    %y = nova.mul %w, %x : !nova.tensor<f64>
    nova.backward %y : !nova.tensor<f64>
    return
}

// An intermediate used twice gets the sum of both gradients before its own derivative
// CHECK-LABEL: func.func @square
// CHECK: %[[A:.*]] = nova.scale %arg0, %arg1
// CHECK: %[[G:.*]] = nova.ones_like
// CHECK-NEXT: %[[L:.*]] = nova.mul %[[G]], %[[A]]
// CHECK-NEXT: %[[R:.*]] = nova.mul %[[G]], %[[A]]
// CHECK-NEXT: %[[S:.*]] = nova.add %[[L]], %[[R]]
// CHECK-NEXT: %[[D:.*]] = nova.scale %[[S]], %arg1
// CHECK-NEXT: nova.accumulate_grad %arg0, %[[D]]
func.func @square(%w: !nova.tensor<f64>, %k: f64) {
    nova.requires_grad %w : !nova.tensor<f64>
    %a = nova.scale %w, %k : !nova.tensor<f64>
    %y = nova.mul %a, %a : !nova.tensor<f64>
    nova.backward %y : !nova.tensor<f64>
    return
}

// A bias row: its gradient is the loss's summed to its shape
// CHECK-LABEL: func.func @bias
// CHECK: %[[G:.*]] = nova.ones_like
// CHECK-NEXT: %[[D:.*]] = nova.sum_to %[[G]], %arg1
// CHECK-NEXT: nova.accumulate_grad %arg1, %[[D]]
func.func @bias(%x: !nova.tensor<f64>, %b: !nova.tensor<f64>) {
    nova.requires_grad %b : !nova.tensor<f64>
    %y = nova.add %x, %b : !nova.tensor<f64>
    nova.backward %y : !nova.tensor<f64>
    return
}

// Through @ and .T: a matmul's operands get matmul_grad_lhs and _rhs of its gradient, a transpose's the gradient
// transposed. x is not marked, so it gets none.
// CHECK-LABEL: func.func @layer
// CHECK: %[[T:.*]] = nova.transpose %arg0
// CHECK-NEXT: %[[Y:.*]] = nova.matmul %arg1, %[[T]]
// CHECK-NEXT: %[[G:.*]] = nova.ones_like %[[Y]]
// CHECK-NEXT: %[[GT:.*]] = nova.matmul_grad_rhs %[[G]], %arg1, %[[T]]
// CHECK-NEXT: %[[D:.*]] = nova.transpose %[[GT]]
// CHECK-NEXT: nova.accumulate_grad %arg0, %[[D]]
// CHECK-NEXT: return
func.func @layer(%w: !nova.tensor<f64>, %x: !nova.tensor<f64>) {
    nova.requires_grad %w : !nova.tensor<f64>
    %t = nova.transpose %w : !nova.tensor<f64>
    %y = nova.matmul %x, %t : !nova.tensor<f64>
    nova.backward %y : !nova.tensor<f64>
    return
}

// One tensor on both sides: the left side's gradient is added first, as the interpreter adds it
// CHECK-LABEL: func.func @both
// CHECK: %[[G:.*]] = nova.ones_like
// CHECK-NEXT: %[[L:.*]] = nova.matmul_grad_lhs %[[G]], %arg0, %arg0
// CHECK-NEXT: nova.accumulate_grad %arg0, %[[L]]
// CHECK-NEXT: %[[R:.*]] = nova.matmul_grad_rhs %[[G]], %arg0, %arg0
// CHECK-NEXT: nova.accumulate_grad %arg0, %[[R]]
func.func @both(%w: !nova.tensor<f64>) {
    nova.requires_grad %w : !nova.tensor<f64>
    %y = nova.matmul %w, %w : !nova.tensor<f64>
    nova.backward %y : !nova.tensor<f64>
    return
}

// relu's gradient reads its input; sigmoid's and tanh's their own result, as the interpreter's do
// CHECK-LABEL: func.func @activations
// CHECK: %[[R:.*]] = nova.relu %arg0
// CHECK-NEXT: %[[S:.*]] = nova.sigmoid %[[R]]
// CHECK-NEXT: %[[T:.*]] = nova.tanh %[[S]]
// CHECK-NEXT: %[[G:.*]] = nova.ones_like %[[T]]
// CHECK-NEXT: %[[DT:.*]] = nova.tanh_grad %[[G]], %[[T]]
// CHECK-NEXT: %[[DS:.*]] = nova.sigmoid_grad %[[DT]], %[[S]]
// CHECK-NEXT: %[[DR:.*]] = nova.relu_grad %[[DS]], %arg0
// CHECK-NEXT: nova.accumulate_grad %arg0, %[[DR]]
func.func @activations(%x: !nova.tensor<f64>) {
    nova.requires_grad %x : !nova.tensor<f64>
    %r = nova.relu %x : !nova.tensor<f64>
    %s = nova.sigmoid %r : !nova.tensor<f64>
    %t = nova.tanh %s : !nova.tensor<f64>
    nova.backward %t : !nova.tensor<f64>
    return
}

// A sum of rows sends its row back to every row; mse_loss's gradient is for the prediction only
// CHECK-LABEL: func.func @loss
// CHECK: %[[S:.*]] = nova.sum_rows %arg0
// CHECK-NEXT: %[[L:.*]] = nova.mse_loss %[[S]], %arg1
// CHECK-NEXT: %[[G:.*]] = nova.ones_like %[[L]]
// CHECK-NEXT: %[[DS:.*]] = nova.mse_loss_grad %[[G]], %[[S]], %arg1
// CHECK-NEXT: %[[D:.*]] = nova.broadcast_rows %[[DS]], %arg0
// CHECK-NEXT: nova.accumulate_grad %arg0, %[[D]]
// CHECK-NEXT: return
func.func @loss(%x: !nova.tensor<f64>, %y: !nova.tensor<f64>) {
    nova.requires_grad %x : !nova.tensor<f64>
    nova.requires_grad %y : !nova.tensor<f64>
    %s = nova.sum_rows %x : !nova.tensor<f64>
    %l = nova.mse_loss %s, %y : !nova.tensor<f64>
    nova.backward %l : !nova.tensor<f64>
    return
}

// A tensor marked only after the backward is a constant at it, as in the interpreter: no gradient, and no error. (A
// function's argument is not narrowed so: a caller may give one that carries a gradient.)
// CHECK-LABEL: func.func @marked_later
// CHECK: %[[B:.*]] = nova.zeros
// CHECK: %[[G:.*]] = nova.ones_like
// CHECK-NEXT: %[[D:.*]] = nova.mul %[[G]], %[[B]]
// CHECK-NEXT: nova.accumulate_grad %arg0, %[[D]]
// CHECK-NEXT: nova.requires_grad %[[B]]
func.func @marked_later(%a: !nova.tensor<f64>, %n: index) {
    %b = nova.zeros %n, %n : !nova.tensor<f64>
    nova.requires_grad %a : !nova.tensor<f64>
    %y = nova.mul %a, %b : !nova.tensor<f64>
    nova.backward %y : !nova.tensor<f64>
    nova.requires_grad %b : !nova.tensor<f64>
    %z = nova.mul %a, %b : !nova.tensor<f64>
    nova.backward %z : !nova.tensor<f64>
    return
}
