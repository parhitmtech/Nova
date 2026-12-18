// A neutral-atom machine's description (docs/QUANTUM_MACHINE.md, QM1): its grid, zones, radii, tweezer (AOD)
// limits, timings and error rates, from a JSON file (--machine=) or the default, which is the model the passes have
// always used. The scheduler, the lowering to timed instructions and the fidelity estimate read it.
#ifndef QNOVA_MACHINE_H
#define QNOVA_MACHINE_H

#include <cstdint>
#include <string>
#include <vector>

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

namespace qnova
{
// A band of rows with one role: storage (atoms wait), entangling (the Rydberg pulse reaches it) or readout
struct Zone
{
    std::string name;
    int64_t first_row = 0, last_row = 0;  // inclusive
    bool rydberg = false;                  // the global Rydberg pulse reaches it
};

struct Machine
{
    std::string name = "default";
    int64_t width = 0, height = 0;  // sites; 0: sized to the circuit (twice as many sites as qubits)
    std::vector<Zone> zones;        // none: one zone, the whole grid, which the pulse reaches
    int64_t interaction_radius = 1; // a cz's atoms at most this far apart (Chebyshev distance, in sites)
    int64_t blockade_radius = 2;    // two cz in one pulse: no atom of one this close to an atom of the other
    // The tweezers: an AOD sweep selects rows and columns (0: no limit) and carries them at move_site_ns a site,
    // after pickup_ns to pick the atoms up and set them down
    int64_t aod_max_rows = 0, aod_max_cols = 0;
    int64_t move_site_ns = 10000, pickup_ns = 15000;
    // Times, in ns: a Raman rotation by pi, a light-shift rotation by pi, a Rydberg pulse, imaging
    int64_t raman_pi_ns = 1000, shift_pi_ns = 500, rydberg_ns = 400, measure_ns = 1000000;
    // The probability each operation is error-free, and the coherence time an idle atom loses phase over
    double f_one_qubit = 0.9995, f_cz = 0.995, f_move = 0.999, f_measure = 0.99, t2_s = 1.0;

    // The machine in a JSON file: every field optional, a default where it is missing; an error that names the field
    // when a value is of the wrong type, out of range, or the zones overlap
    static llvm::Expected<Machine> load(llvm::StringRef path);
    static llvm::Expected<Machine> parse(llvm::StringRef json);

    // The zone a row is in (null when there are no zones)
    const Zone* zone_of(int64_t row) const;
    // Whether the Rydberg pulse reaches a row: every row when there are no zones
    bool rydberg_row(int64_t row) const;
};

// The machine --machine names, or the default when it names none; the error is the pass's to report
llvm::Expected<Machine> machineFor(llvm::StringRef path);
}  // namespace qnova

#endif  // QNOVA_MACHINE_H
