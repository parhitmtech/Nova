// RUN: nova-opt %s --split-input-file --verify-diagnostics

// A Rydberg pulse drives pairs of neighbouring atoms: a pair two sites apart is not in its interaction radius
func.func @far() {
  // expected-error @+1 {{'atom.rydberg' op pairs atoms that are not within the interaction radius: (0, 0) and (2, 0)}}
  atom.rydberg [0, 0, 2, 0] at 0 for 400
  return
}

// -----

func.func @odd() {
  // expected-error @+1 {{'atom.rydberg' op needs pairs of sites, four numbers each}}
  atom.rydberg [0, 0, 1] at 0 for 400
  return
}

// -----

func.func @crossing() {
  // A sweep whose columns would cross: the tweezers move columns as wholes, in order
  // expected-error @+1 {{'atom.sweep' op would cross the tweezers' rows or columns: (0, 0) to (2, 0) and (1, 0) to (0, 0)}}
  atom.sweep [0, 0, 1, 0] to [2, 0, 0, 0] at 0 for 1000
  return
}

// -----

func.func @same_site() {
  // expected-error @+1 {{'atom.sweep' op moves two atoms from one site, or to one site}}
  atom.sweep [0, 0, 1, 0] to [2, 2, 2, 2] at 0 for 1000
  return
}
