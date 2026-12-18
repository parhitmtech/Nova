// RUN: nova-opt %s --split-input-file --verify-diagnostics | FileCheck %s
//
// The tile dialect (docs/KERNELS.md): a kernel's ops on blocks, printed and parsed back; and its verifier's errors.

// CHECK-LABEL: func.func @add
// CHECK: tile.program_id 0
// CHECK: tile.arange 0 to 1024 : tensor<1024xi32>
// CHECK: tile.splat %{{.*}} : i32 -> tensor<1024xi32>
// CHECK: tile.load %arg0[%{{.*}}] mask %{{.*}} : !tile.ptr<f32>, tensor<1024xi32>, tensor<1024xi1> -> tensor<1024xf32>
// CHECK: tile.store %arg1[%{{.*}}], %{{.*}} : !tile.ptr<f32>, tensor<1024xi32>, tensor<1024xf32>
func.func @add(%x: !tile.ptr<f32>, %out: !tile.ptr<f32>, %n: i32) attributes {tile.kernel} {
  %pid = tile.program_id 0
  %r = tile.arange 0 to 1024 : tensor<1024xi32>
  %s = tile.splat %pid : i32 -> tensor<1024xi32>
  %o = arith.addi %s, %r : tensor<1024xi32>
  %ns = tile.splat %n : i32 -> tensor<1024xi32>
  %m = arith.cmpi slt, %o, %ns : tensor<1024xi32>
  %v = tile.load %x[%o] mask %m : !tile.ptr<f32>, tensor<1024xi32>, tensor<1024xi1> -> tensor<1024xf32>
  tile.store %out[%o], %v : !tile.ptr<f32>, tensor<1024xi32>, tensor<1024xf32>
  return
}

// -----

func.func @not_power_of_two() {
  // expected-error @+1 {{is 1000 ints long: a block's size is a power of two}}
  %r = tile.arange 0 to 1000 : tensor<1000xi32>
  return
}

// -----

func.func @wrong_length() {
  // expected-error @+1 {{gives 16 ints, so its type is tensor<16xi32>}}
  %r = tile.arange 0 to 16 : tensor<8xi32>
  return
}

// -----

func.func @shapes(%x: !tile.ptr<f32>, %o: tensor<16xi32>, %m: tensor<8xi1>) {
  // expected-error @+1 {{has offsets and mask of different shapes}}
  %v = tile.load %x[%o] mask %m : !tile.ptr<f32>, tensor<16xi32>, tensor<8xi1> -> tensor<16xf32>
  return
}

// -----

func.func @element(%x: !tile.ptr<f32>, %o: tensor<16xi32>, %v: tensor<16xi32>) {
  // expected-error @+1 {{stores 'f32' elements through its pointer}}
  tile.store %x[%o], %v : !tile.ptr<f32>, tensor<16xi32>, tensor<16xi32>
  return
}

// -----

// 2D blocks and the block product
// CHECK-LABEL: func.func @product
// CHECK: tile.expand_dims %{{.*}} {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
// CHECK: tile.broadcast %{{.*}} : tensor<64x1xi32> -> tensor<64x32xi32>
// CHECK: tile.dot %{{.*}}, %{{.*}}, %{{.*}} {tf32} : tensor<64x32xf32> * tensor<32x64xf32> -> tensor<64x64xf32>
// CHECK: tile.dot %{{.*}}, %{{.*}}, %{{.*}} {tf32x3} : tensor<64x32xf32> * tensor<32x64xf32> -> tensor<64x64xf32>
func.func @product(%r: tensor<64xi32>, %a: tensor<64x32xf32>, %b: tensor<32x64xf32>, %c: tensor<64x64xf32>) {
  %col = tile.expand_dims %r {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
  %wide = tile.broadcast %col : tensor<64x1xi32> -> tensor<64x32xi32>
  %d = tile.dot %a, %b, %c {tf32} : tensor<64x32xf32> * tensor<32x64xf32> -> tensor<64x64xf32>
  %e = tile.dot %a, %b, %c {tf32x3} : tensor<64x32xf32> * tensor<32x64xf32> -> tensor<64x64xf32>
  return
}

// -----

func.func @inner(%a: tensor<64x32xf32>, %b: tensor<16x64xf32>, %c: tensor<64x64xf32>) {
  // expected-error @+1 {{multiplies M x K by K x N: the K differ}}
  %d = tile.dot %a, %b, %c : tensor<64x32xf32> * tensor<16x64xf32> -> tensor<64x64xf32>
  return
}

// -----

func.func @small(%a: tensor<8x32xf32>, %b: tensor<32x64xf32>, %c: tensor<8x64xf32>) {
  // expected-error @+1 {{needs each side at least 16, as Triton's tl.dot does}}
  %d = tile.dot %a, %b, %c : tensor<8x32xf32> * tensor<32x64xf32> -> tensor<8x64xf32>
  return
}

// -----

func.func @repeat(%x: tensor<64x2xi32>) {
  // expected-error @+1 {{repeats only axes of size 1}}
  %b = tile.broadcast %x : tensor<64x2xi32> -> tensor<64x32xi32>
  return
}

// -----

// The softmax ops
// CHECK-LABEL: func.func @softmax
// CHECK: tile.reduce "max" %{{.*}} {axis = 1 : i32} : tensor<64x32xf32> -> tensor<64xf32>
// CHECK: tile.exp %{{.*}} : tensor<64x32xf32>
func.func @softmax(%s: tensor<64x32xf32>) {
  %m = tile.reduce "max" %s {axis = 1 : i32} : tensor<64x32xf32> -> tensor<64xf32>
  %e = tile.exp %s : tensor<64x32xf32>
  return
}

// -----

func.func @reduce_kind(%s: tensor<64x32xf32>) {
  // expected-error @+1 {{reduces by max or sum, not min}}
  %m = tile.reduce "min" %s {axis = 1 : i32} : tensor<64x32xf32> -> tensor<64xf32>
  return
}

// -----

func.func @reduce_shape(%s: tensor<64x32xf32>) {
  // expected-error @+1 {{gives the block without axis 0}}
  %m = tile.reduce "sum" %s {axis = 0 : i32} : tensor<64x32xf32> -> tensor<64xf32>
  return
}
