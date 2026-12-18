// --qnova-schedule: a native circuit placed, routed and scheduled for a neutral-atom machine.
//
// The machine model (docs/QUANTUM.md): atoms sit at the sites of a square grid, one per site. A cz acts on two atoms
// within the interaction radius, here neighbouring sites (Chebyshev distance 1, diagonals included). Unlike a
// superconducting chip, whose qubits are fixed and talk through chains of SWAP gates, a neutral-atom machine can
// carry an atom to another site with an optical tweezer, its state intact. So routing is moving:
//
// The machine (QNova/Machine.h, --machine=): the grid's width, the interaction and blockade radii.
//
//   1. Placement. The qubits go, in the order they are allocated, to the black squares of a checkerboard on a grid
//      w sites wide (--width, or one with about twice as many sites as qubits, as a real array has spare sites):
//      each atom then has four diagonal neighbours to interact with and four free sites beside it.
//   2. Routing. Before a cz whose atoms are not neighbours, the second atom moves to the free site next to the
//      first that is nearest to where it is (or the first to the second, if the first is boxed in): a qnova.move
//      {to = [x, y]} on its qubit, before the cz.
//   3. Scheduling. The machine runs the circuit as a sequence of layers, each one kind of operation for many atoms
//      at once: a Raman layer (r, rz), a Rydberg layer (cz), a move layer, a measurement layer. Each op goes to the
//      earliest layer after the ops it depends on (its operands' definitions: SSA def-use is the dependence graph)
//      of its kind. A Rydberg layer drives every atom pair within the blockade radius, so two cz in one layer must
//      be far apart: no atom of one within distance 2 of an atom of the other, or they wait for a later layer.
//
// Each op gets {layer = n}; each function gets qnova.depth (layers), qnova.moves and qnova.move_distance (in sites).
//
// A zoned machine (one whose description has a Rydberg zone and a zone it does not reach, docs/QUANTUM_MACHINE.md
// QM3) is register allocation instead. The entangling zone's slots (pairs of sites, each pair farther than the blockade
// radius from the next) are the registers, the storage zone the memory. Each atom has a home site in storage. Between
// gates a slot holds at most one atom, its resident, so the global pulse never pairs two atoms that are only parked.
// A cz brings its atoms into one slot: the partner joins a resident; if neither is resident, a slot is allocated: a
// free one, or the one whose resident's next cz is furthest away (Belady's rule), that atom going home. After the cz,
// the atom whose next cz is sooner stays and the other goes home (--zone-policy=return: both go home, the baseline).
// The circuit is SSA, so an atom's next use is the next cz on its chain.
#include "QNova/QNovaPasses.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>

#include "QNova/Machine.h"
#include "QNova/QNovaOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"

using namespace mlir;
using namespace qnova;

namespace
{
using Site = std::pair<int64_t, int64_t>;  // (x, y)

int64_t chebyshev(Site a, Site b) { return std::max(std::abs(a.first - b.first), std::abs(a.second - b.second)); }
double euclid(Site a, Site b) { return std::hypot(double(a.first - b.first), double(a.second - b.second)); }

enum class Kind { Raman, Rydberg, Move, Measure };

struct Layer
{
    Kind kind;
    std::vector<std::pair<Site, Site>> pairs;  // a Rydberg layer's cz, by their atoms' sites
};

struct Schedule : PassWrapper<Schedule, OperationPass<func::FuncOp>>
{
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Schedule)

    Schedule() = default;
    Schedule(const Schedule& other) : PassWrapper(other) {}

    Option<int64_t> width{*this, "width", llvm::cl::desc("Sites per row of the atom grid (0: the machine's, or twice the "
                                                         "qubits)"),
                          llvm::cl::init(0)};
    Option<std::string> zonePolicy{*this, "zone-policy",
                                   llvm::cl::desc("On a zoned machine, which atoms stay in the entangling zone after a cz: "
                                                  "belady (the one used sooner; evict the one used furthest away) or "
                                                  "return (none)"),
                                   llvm::cl::init("belady")};
    Option<std::string> machine{*this, "machine",
                                llvm::cl::desc("A machine description (JSON, docs/QUANTUM_MACHINE.md); none: the default"),
                                llvm::cl::init("")};

    StringRef getArgument() const override { return "qnova-schedule"; }
    StringRef getDescription() const override
    {
        return "Place atoms on a grid, move them next to their cz partners, and schedule ops into hardware layers";
    }

    // Scheduling into layers (step 3 below), shared by both models
    void layer(func::FuncOp f, llvm::DenseMap<Value, Site>& site, int64_t blockade, int64_t moves, double distance)
    {
        OpBuilder b(&getContext());
        // 3. Scheduling into layers. Data dependence is SSA def-use; but routing chose each move's site in program
        // order, when the site was free because another atom had moved out of it, and that is a dependence too: on
        // the site, a resource no SSA value carries. So a move to a site waits for the layer after the move that left
        // it, or the two atoms would meet. (Running the timed instructions by site on the simulator found this.)
        std::vector<Layer> layers;
        llvm::DenseMap<Operation*, int64_t> layerOf;
        std::map<Site, int64_t> vacated;  // the layer of the last move out of each site
        f.walk([&](Operation* op) {
            if (isa<PointOp>(op))  // no layer of its own: what comes after waits for what came before
            {
                int64_t after = -1;
                for (Value v : op->getOperands())
                    if (Operation* def = v.getDefiningOp(); def && layerOf.count(def)) after = std::max(after, layerOf[def]);
                layerOf[op] = after;
                return;
            }
            std::optional<Kind> kind;
            if (isa<ROp, RzOp, HOp, XOp, YOp, ZOp, SOp, TOp, RxOp, RyOp>(op)) kind = Kind::Raman;
            else if (isa<CzOp, CxOp, CpOp, SwapOp>(op)) kind = Kind::Rydberg;
            else if (isa<MoveOp>(op)) kind = Kind::Move;
            else if (isa<MeasureOp, ExpectOp>(op)) kind = Kind::Measure;
            if (!kind) return;
            int64_t earliest = 0;  // after every op that gives this one a qubit
            for (Value v : op->getOperands())
                if (Operation* def = v.getDefiningOp(); def && layerOf.count(def))
                    earliest = std::max(earliest, layerOf[def] + 1);
            auto move = dyn_cast<MoveOp>(op);
            if (move)
            {
                auto left = vacated.find({move.getTo()[0], move.getTo()[1]});
                if (left != vacated.end()) earliest = std::max(earliest, left->second + 1);
            }
            std::pair<Site, Site> pair;
            if (*kind == Kind::Rydberg) pair = {site.lookup(op->getOperand(0)), site.lookup(op->getOperand(1))};
            auto fits = [&](const Layer& l) {
                if (l.kind != *kind) return false;
                if (*kind != Kind::Rydberg) return true;
                for (auto& [p, q] : l.pairs)  // no other gate's atoms within the blockade of this one's
                    for (Site s : {p, q})
                        if (chebyshev(s, pair.first) <= blockade || chebyshev(s, pair.second) <= blockade) return false;
                return true;
            };
            int64_t at = earliest;
            while (at < int64_t(layers.size()) && !fits(layers[at])) at++;
            if (at == int64_t(layers.size())) layers.push_back(Layer{*kind, {}});
            if (*kind == Kind::Rydberg) layers[at].pairs.push_back(pair);
            if (move) vacated[site.lookup(move.getIn())] = at;
            layerOf[op] = at;
            op->setAttr("layer", b.getI64IntegerAttr(at));
        });

        f->setAttr("qnova.depth", b.getI64IntegerAttr(int64_t(layers.size())));
        f->setAttr("qnova.moves", b.getI64IntegerAttr(moves));
        f->setAttr("qnova.move_distance", b.getF64FloatAttr(std::round(distance * 1000) / 1000));
    }

    void zoned(func::FuncOp f, std::vector<AllocOp>& allocs, const Machine& m)
    {
        OpBuilder b(&getContext());
        if (zonePolicy != "belady" && zonePolicy != "return")
        {
            f.emitError("--zone-policy is belady or return, not '") << zonePolicy << "'";
            return signalPassFailure();
        }
        int64_t height = m.height;
        for (const Zone& z : m.zones) height = std::max(height, z.last_row + 1);
        int64_t n = int64_t(allocs.size());
        int64_t w = width > 0 ? int64_t(width) : m.width > 0 ? m.width : std::max<int64_t>(2, n);
        // Home sites: the zone named storage (or every zone the pulse does not reach), row by row
        bool named = llvm::any_of(m.zones, [](const Zone& z) { return z.name == "storage"; });
        std::vector<Site> homes;
        for (int64_t y = 0; y < height && int64_t(homes.size()) < n; y++)
        {
            const Zone* z = m.zone_of(y);
            if (!z || z->rydberg || (named && z->name != "storage")) continue;
            for (int64_t x = 0; x < w && int64_t(homes.size()) < n; x++) homes.push_back({x, y});
        }
        if (int64_t(homes.size()) < n)
        {
            f.emitError("the storage zone has room for ") << homes.size() << " atoms, not " << n;
            return signalPassFailure();
        }
        // Slots: two neighbouring sites, the next slot beyond the blockade radius
        std::vector<std::array<Site, 2>> slots;
        for (const Zone& z : m.zones)
            if (z.rydberg)
                for (int64_t y = z.first_row; y <= z.last_row; y += m.blockade_radius + 1)
                    for (int64_t x = 0; x + 1 < w; x += m.blockade_radius + 2) slots.push_back({Site{x, y}, Site{x + 1, y}});
        if (slots.empty())
        {
            f.emitError("the entangling zone has no room for a pair of atoms on a grid ") << w << " sites wide";
            return signalPassFailure();
        }

        // Atoms by number, each qubit value's atom, and the positions (in program order) of each atom's cz
        llvm::DenseMap<Value, Site> site;
        llvm::DenseMap<Value, int64_t> atomOf;
        std::vector<Value> current(n);
        for (int64_t k = 0; k < n; k++)
        {
            Value q = allocs[k].getQubit();
            site[q] = homes[k];
            atomOf[q] = k;
            current[k] = q;
            allocs[k]->setAttr("site", b.getDenseI64ArrayAttr({homes[k].first, homes[k].second}));
        }
        std::vector<Operation*> ops;
        f.walk([&](Operation* op) { ops.push_back(op); });
        // Each qubit an op gives is the atom of its operand in the same place
        auto follow = [&](Operation* op, auto&& each) {
            unsigned i = 0;
            std::vector<Value> inputs;
            for (Value v : op->getOperands())
                if (isa<QubitType>(v.getType())) inputs.push_back(v);
            for (Value r : op->getResults())
                if (isa<QubitType>(r.getType()))
                {
                    if (i < inputs.size()) each(r, inputs[i]);
                    i++;
                }
        };
        std::vector<std::vector<int64_t>> uses(n);
        {
            llvm::DenseMap<Value, int64_t> atom = atomOf;
            for (int64_t i = 0; i < int64_t(ops.size()); i++)
            {
                if (auto cz = dyn_cast<CzOp>(ops[i]))
                    for (Value v : {cz.getA(), cz.getB()}) uses[atom.lookup(v)].push_back(i);
                follow(ops[i], [&](Value r, Value in) { atom[r] = atom.lookup(in); });
            }
        }
        constexpr int64_t never = std::numeric_limits<int64_t>::max();
        auto nextUse = [&](int64_t a, int64_t after) {
            auto it = std::upper_bound(uses[a].begin(), uses[a].end(), after);
            return it == uses[a].end() ? never : *it;
        };

        std::vector<int64_t> resident(slots.size(), -1), slotOf(n, -1);
        int64_t moves = 0;
        double distance = 0;
        // Atom 'a' (its value now 'v') carried to 'to': a qnova.move before or after 'at'; later uses take the move's
        auto carry = [&](int64_t a, Value v, Site to, Operation* at, bool after) {
            Site from = site.lookup(v);
            if (after) b.setInsertionPointAfter(at);
            else b.setInsertionPoint(at);
            auto mv = b.create<MoveOp>(at->getLoc(), v, b.getDenseI64ArrayAttr({to.first, to.second}));
            v.replaceAllUsesExcept(mv.getOut(), mv);
            site[mv.getOut()] = to;
            atomOf[mv.getOut()] = a;
            current[a] = mv.getOut();
            moves++;
            distance += euclid(from, to);
        };
        auto leave = [&](int64_t a, Operation* at, bool after) {
            if (slotOf[a] >= 0) resident[slotOf[a]] = -1;
            slotOf[a] = -1;
            carry(a, current[a], homes[a], at, after);
        };
        for (int64_t i = 0; i < int64_t(ops.size()); i++)
        {
            Operation* op = ops[i];
            auto cz = dyn_cast<CzOp>(op);
            if (cz)
            {
                int64_t a = atomOf.lookup(cz.getA()), c = atomOf.lookup(cz.getB());
                // Which atom holds the slot, and which joins it
                int64_t holder = slotOf[a] >= 0 ? a : slotOf[c] >= 0 ? c : -1;
                if (holder < 0)
                {
                    // A free slot, nearest the first atom; or evict the resident used furthest in the future
                    int64_t s = -1;
                    for (int64_t k = 0; k < int64_t(slots.size()); k++)
                        if (resident[k] < 0 && (s < 0 || euclid(slots[k][0], site.lookup(cz.getA())) <
                                                             euclid(slots[s][0], site.lookup(cz.getA()))))
                            s = k;
                    if (s < 0)
                    {
                        for (int64_t k = 0; k < int64_t(slots.size()); k++)
                            if (s < 0 || nextUse(resident[k], i) > nextUse(resident[s], i)) s = k;
                        leave(resident[s], op, false);
                    }
                    holder = a;
                    carry(a, cz.getA(), slots[s][0], op, false);
                    resident[s] = a;
                    slotOf[a] = s;
                }
                int64_t joiner = holder == a ? c : a;
                int64_t s = slotOf[holder];
                if (slotOf[joiner] >= 0) resident[slotOf[joiner]] = -1, slotOf[joiner] = -1;
                Site there = site.lookup(holder == a ? cz.getA() : cz.getB());
                Site partner = there == slots[s][0] ? slots[s][1] : slots[s][0];
                carry(joiner, joiner == a ? cz.getA() : cz.getB(), partner, op, false);
            }
            follow(op, [&](Value r, Value in) {
                site[r] = site.lookup(in);
                atomOf[r] = atomOf.lookup(in);
                current[atomOf[r]] = r;
            });
            if (cz)
            {
                // One stays (the one used sooner), the other goes home; or both go home
                int64_t a = atomOf.lookup(cz.getA()), c = atomOf.lookup(cz.getB());
                int64_t s = slotOf[a] >= 0 ? slotOf[a] : slotOf[c];
                int64_t stay = nextUse(a, i) <= nextUse(c, i) ? a : c, go = stay == a ? c : a;
                resident[s] = stay;
                slotOf[stay] = s;
                slotOf[go] = -1;
                leave(go, op, true);
                if (zonePolicy == "return") leave(stay, op, true);
            }
        }
        layer(f, site, m.blockade_radius, moves, distance);
    }

    void runOnOperation() override
    {
        func::FuncOp f = getOperation();
        std::vector<AllocOp> allocs;
        f.walk([&](AllocOp a) { allocs.push_back(a); });
        if (allocs.empty()) return;
        // Only straight-line circuits for now: one with control flow (a gate in an if or a loop, as a program with
        // classical feedback has) is left unscheduled, its gates decomposed and optimized but not placed in layers
        bool controlFlow = false;
        f.walk([&](Operation* op) { controlFlow |= op != f.getOperation() && op->getNumRegions() > 0; });
        if (controlFlow) return;
        llvm::Expected<Machine> loaded = machineFor(machine);
        if (!loaded)
        {
            f.emitError(llvm::toString(loaded.takeError()));
            return signalPassFailure();
        }
        const Machine& m = *loaded;
        const int64_t reach = m.interaction_radius, blockade = m.blockade_radius;
        bool hasRydberg = false, hasStorage = false;
        for (const Zone& z : m.zones) (z.rydberg ? hasRydberg : hasStorage) = true;
        if (hasRydberg && hasStorage) return zoned(f, allocs, m);
        // A w x w grid with about twice as many sites as atoms, as a real array has spare sites to move atoms to
        int64_t n = int64_t(allocs.size());
        int64_t w = width > 0    ? int64_t(width)
                    : m.width > 0 ? m.width
                                  : std::max<int64_t>(2, int64_t(std::ceil(std::sqrt(2.0 * n))));
        OpBuilder b(&getContext());

        // 1. Placement: on a checkerboard, so each atom has four diagonal neighbours to interact with at once and
        // four free sites beside it for a partner to move to. A grid too narrow for that is filled row by row.
        std::vector<Site> sites;
        for (int64_t y = 0; int64_t(sites.size()) < n && y < 4 * n; y++)
            for (int64_t x = 0; x < w && int64_t(sites.size()) < n; x++)
                if ((x + y) % 2 == 0 || w * w < 2 * n) sites.push_back({x, y});
        int64_t h = sites.back().second + 1;
        llvm::DenseMap<Value, Site> site;  // where each qubit value's atom is
        std::set<Site> occupied;
        for (int64_t k = 0; k < n; k++)
        {
            site[allocs[k].getQubit()] = sites[k];
            occupied.insert(sites[k]);
            allocs[k]->setAttr("site", b.getDenseI64ArrayAttr({sites[k].first, sites[k].second}));
        }

        // The free site on the grid next to the atom at 'to' nearest the atom at 'from', if there is one
        auto free_next_to = [&](Site to, Site from) -> std::optional<Site> {
            std::optional<Site> best;
            for (int64_t dx = -reach; dx <= reach; dx++)
                for (int64_t dy = -reach; dy <= reach; dy++)
                {
                    Site s{to.first + dx, to.second + dy};
                    bool onGrid = s.first >= 0 && s.first < w && s.second >= 0 && s.second < std::max(h, w);
                    if ((dx || dy) && onGrid && !occupied.count(s) && (!best || euclid(s, from) < euclid(*best, from)))
                        best = s;
                }
            return best;
        };

        // 2. Routing, in program order (a topological order of the circuit)
        int64_t moves = 0;
        double distance = 0;
        std::vector<Operation*> ops;
        f.walk([&](Operation* op) { ops.push_back(op); });
        for (Operation* op : ops)
        {
            if (auto cz = dyn_cast<CzOp>(op))
            {
                // Operand 'which' of the cz (0: a, 1: b) carried to site 'to', by a qnova.move just before the cz
                auto move = [&](unsigned which, Site to) {
                    mlir::OpOperand& operand = cz->getOpOperand(which);
                    Site from = site.lookup(operand.get());
                    b.setInsertionPoint(cz);
                    auto m = b.create<MoveOp>(cz.getLoc(), operand.get(),
                                              b.getDenseI64ArrayAttr({to.first, to.second}));
                    operand.set(m.getOut());
                    occupied.erase(from);
                    occupied.insert(to);
                    site[m.getOut()] = to;
                    moves++;
                    distance += euclid(from, to);
                };
                Site sa = site.lookup(cz.getA()), sb = site.lookup(cz.getB());
                if (chebyshev(sa, sb) > reach)
                {
                    // The second atom moves next to the first; if the first is boxed in, the first next to the
                    // second; if both are, the first moves to the free site nearest the second that has room beside
                    // it, and the second joins it there
                    if (std::optional<Site> to = free_next_to(sa, sb)) move(1, *to);
                    else if (std::optional<Site> to = free_next_to(sb, sa)) move(0, *to);
                    else
                    {
                        std::optional<Site> park;
                        for (int64_t x = 0; x < w; x++)
                            for (int64_t y = 0; y < std::max(h, w); y++)
                            {
                                Site s{x, y};
                                if (occupied.count(s) || (park && euclid(s, sb) >= euclid(*park, sb))) continue;
                                occupied.insert(s);  // as if the first atom were there: is there room beside it?
                                bool room = free_next_to(s, sb).has_value();
                                occupied.erase(s);
                                if (room) park = s;
                            }
                        if (!park)
                        {
                            cz.emitError("the atom grid is too full to bring these two atoms together");
                            return signalPassFailure();
                        }
                        move(0, *park);
                        move(1, *free_next_to(*park, sb));
                    }
                }
            }
            // Each qubit an op gives is where its operand was (a move set its own above)
            unsigned qubitIndex = 0;
            std::vector<Value> inputs;
            for (Value v : op->getOperands())
                if (isa<QubitType>(v.getType())) inputs.push_back(v);
            for (Value r : op->getResults())
            {
                if (!isa<QubitType>(r.getType()) || site.count(r)) continue;
                if (qubitIndex < inputs.size()) site[r] = site.lookup(inputs[qubitIndex]);
                qubitIndex++;
            }
        }

        layer(f, site, blockade, moves, distance);
    }
};
}  // namespace

std::unique_ptr<Pass> qnova::createSchedulePass(llvm::StringRef machine)
{
    auto pass = std::make_unique<Schedule>();
    pass->machine = machine.str();
    return pass;
}
