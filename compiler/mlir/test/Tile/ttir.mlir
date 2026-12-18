// RUN: nova-translate --tile-to-ttir %s | FileCheck %s
//
// A kernel as Triton IR (docs/KERNELS.md), in the forms Triton's own dumps have: tt.func with !tt.ptr arguments,
// a load or store as tt.splat of the pointer, tt.addptr of the offsets, then tt.load (0 where masked) or tt.store.

// CHECK: module {
// CHECK-NEXT: tt.func public @scale(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: f32, %arg3: i32) attributes {noinline = false} {
// CHECK-NEXT: %0 = tt.get_program_id x : i32
// CHECK-NEXT: %1 = arith.constant 256 : i32
// CHECK-NEXT: %2 = arith.muli %0, %1 : i32
// CHECK-NEXT: %3 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
// CHECK-NEXT: %4 = tt.splat %2 : i32 -> tensor<256xi32>
// CHECK-NEXT: %5 = arith.addi %4, %3 : tensor<256xi32>
// CHECK-NEXT: %6 = tt.splat %arg3 : i32 -> tensor<256xi32>
// CHECK-NEXT: %7 = arith.cmpi slt, %5, %6 : tensor<256xi32>
// CHECK-NEXT: %8 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
// CHECK-NEXT: %9 = tt.addptr %8, %5 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
// CHECK-NEXT: %10 = arith.constant dense<0.000000e+00> : tensor<256xf32>
// CHECK-NEXT: %11 = tt.load %9, %7, %10 : tensor<256x!tt.ptr<f32>>
// CHECK-NEXT: %12 = tt.splat %arg2 : f32 -> tensor<256xf32>
// CHECK-NEXT: %13 = arith.mulf %11, %12 : tensor<256xf32>
// CHECK-NEXT: %14 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
// CHECK-NEXT: %15 = tt.addptr %14, %5 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
// CHECK-NEXT: tt.store %15, %13, %7 : tensor<256x!tt.ptr<f32>>
// CHECK-NEXT: tt.return
// CHECK-NEXT: }
// CHECK-NEXT: }
func.func @scale(%x: !tile.ptr<f32>, %out: !tile.ptr<f32>, %k: f32, %n: i32) attributes {tile.kernel} {
  %pid = tile.program_id 0
  %c = arith.constant 256 : i32
  %base = arith.muli %pid, %c : i32
  %r = tile.arange 0 to 256 : tensor<256xi32>
  %s = tile.splat %base : i32 -> tensor<256xi32>
  %o = arith.addi %s, %r : tensor<256xi32>
  %ns = tile.splat %n : i32 -> tensor<256xi32>
  %m = arith.cmpi slt, %o, %ns : tensor<256xi32>
  %v = tile.load %x[%o] mask %m : !tile.ptr<f32>, tensor<256xi32>, tensor<256xi1> -> tensor<256xf32>
  %ks = tile.splat %k : f32 -> tensor<256xf32>
  %w = arith.mulf %v, %ks : tensor<256xf32>
  tile.store %out[%o], %w mask %m : !tile.ptr<f32>, tensor<256xi32>, tensor<256xf32>, tensor<256xi1>
  return
}

// A function not marked tile.kernel is not a kernel: not written
// CHECK-NOT: @host
func.func @host() {
  return
}
