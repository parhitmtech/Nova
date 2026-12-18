// The machine description (include/QNova/Machine.h): JSON, read with LLVM's parser, checked field by field
#include "QNova/Machine.h"

#include <cstdio>

#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

using namespace qnova;

namespace
{
llvm::Error bad(const llvm::Twine& why) { return llvm::createStringError(llvm::inconvertibleErrorCode(), why); }

// Reads an optional number field of an object into out: an error if it is there and not a number, or out of range
llvm::Error number(const llvm::json::Object* o, llvm::StringRef path, llvm::StringRef key, int64_t& out, int64_t least)
{
    if (!o) return llvm::Error::success();
    const llvm::json::Value* v = o->get(key);
    if (!v) return llvm::Error::success();
    std::optional<int64_t> n = v->getAsInteger();
    if (!n) return bad(path + "." + key + " must be a whole number");
    if (*n < least) return bad(path + "." + key + " must be at least " + llvm::Twine(least));
    out = *n;
    return llvm::Error::success();
}

llvm::Error real(const llvm::json::Object* o, llvm::StringRef path, llvm::StringRef key, double& out, double low,
                 double high)
{
    if (!o) return llvm::Error::success();
    const llvm::json::Value* v = o->get(key);
    if (!v) return llvm::Error::success();
    std::optional<double> n = v->getAsNumber();
    if (!n) return bad(path + "." + key + " must be a number");
    if (*n < low || *n > high)
    {
        char range[64];
        snprintf(range, sizeof range, "%g and %g", low, high);
        return bad(path + "." + key + " must be between " + range);
    }
    out = *n;
    return llvm::Error::success();
}

const llvm::json::Object* object(const llvm::json::Object& o, llvm::StringRef key) { return o.getObject(key); }
}  // namespace

llvm::Expected<Machine> Machine::parse(llvm::StringRef text)
{
    llvm::Expected<llvm::json::Value> json = llvm::json::parse(text);
    if (!json) return json.takeError();
    const llvm::json::Object* root = json->getAsObject();
    if (!root) return bad("a machine description is a JSON object");
    Machine m;
    if (std::optional<llvm::StringRef> name = root->getString("name")) m.name = name->str();
    const llvm::json::Object* grid = object(*root, "grid");
    const llvm::json::Object* aod = object(*root, "aod");
    const llvm::json::Object* time = object(*root, "time_ns");
    const llvm::json::Object* fidelity = object(*root, "fidelity");
    if (llvm::Error e = number(grid, "grid", "width", m.width, 0)) return std::move(e);
    if (llvm::Error e = number(grid, "grid", "height", m.height, 0)) return std::move(e);
    if (llvm::Error e = number(root, "machine", "interaction_radius", m.interaction_radius, 1)) return std::move(e);
    if (llvm::Error e = number(root, "machine", "blockade_radius", m.blockade_radius, 1)) return std::move(e);
    if (llvm::Error e = number(aod, "aod", "max_rows", m.aod_max_rows, 0)) return std::move(e);
    if (llvm::Error e = number(aod, "aod", "max_cols", m.aod_max_cols, 0)) return std::move(e);
    if (llvm::Error e = number(aod, "aod", "move_site_ns", m.move_site_ns, 1)) return std::move(e);
    if (llvm::Error e = number(aod, "aod", "pickup_ns", m.pickup_ns, 0)) return std::move(e);
    if (llvm::Error e = number(time, "time_ns", "raman_pi", m.raman_pi_ns, 1)) return std::move(e);
    if (llvm::Error e = number(time, "time_ns", "shift_pi", m.shift_pi_ns, 1)) return std::move(e);
    if (llvm::Error e = number(time, "time_ns", "rydberg", m.rydberg_ns, 1)) return std::move(e);
    if (llvm::Error e = number(time, "time_ns", "measure", m.measure_ns, 1)) return std::move(e);
    for (auto [key, out] : {std::pair<const char*, double*>{"one_qubit", &m.f_one_qubit}, {"cz", &m.f_cz},
                            {"move", &m.f_move}, {"measure", &m.f_measure}})
    {
        if (llvm::Error e = real(fidelity, "fidelity", key, *out, 0.0, 1.0)) return std::move(e);
    }
    if (llvm::Error e = real(fidelity, "fidelity", "t2_s", m.t2_s, 1e-9, 1e9)) return std::move(e);
    if (m.blockade_radius < m.interaction_radius)
    {
        return bad("blockade_radius must be at least interaction_radius: a cz's own atoms are within its blockade");
    }

    if (const llvm::json::Array* zones = root->getArray("zones"))
    {
        for (size_t i = 0; i < zones->size(); i++)
        {
            const llvm::json::Object* z = (*zones)[i].getAsObject();
            std::string path = "zones[" + std::to_string(i) + "]";
            if (!z) return bad(path + " must be an object");
            Zone zone;
            std::optional<llvm::StringRef> name = z->getString("name");
            if (!name) return bad(path + ".name is missing");
            zone.name = name->str();
            const llvm::json::Array* rows = z->getArray("rows");
            std::optional<int64_t> first = rows && rows->size() == 2 ? (*rows)[0].getAsInteger() : std::nullopt;
            std::optional<int64_t> last = rows && rows->size() == 2 ? (*rows)[1].getAsInteger() : std::nullopt;
            if (!first || !last || *first < 0 || *last < *first)
            {
                return bad(path + ".rows must be [first, last], whole numbers, first <= last");
            }
            zone.first_row = *first;
            zone.last_row = *last;
            zone.rydberg = z->getBoolean("rydberg").value_or(false);
            for (const Zone& other : m.zones)
            {
                if (zone.first_row <= other.last_row && other.first_row <= zone.last_row)
                {
                    return bad(path + " overlaps zone '" + other.name + "'");
                }
            }
            if (m.height > 0 && zone.last_row >= m.height) return bad(path + " is past the grid's last row");
            m.zones.push_back(zone);
        }
        bool pulse = false;
        for (const Zone& z : m.zones) pulse |= z.rydberg;
        if (!m.zones.empty() && !pulse) return bad("no zone is reached by the Rydberg pulse: no cz could run");
    }
    return m;
}

llvm::Expected<Machine> Machine::load(llvm::StringRef path)
{
    llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> file = llvm::MemoryBuffer::getFile(path);
    if (!file) return bad("cannot read the machine description '" + path + "': " + file.getError().message());
    llvm::Expected<Machine> m = parse((*file)->getBuffer());
    if (!m) return bad(path + ": " + llvm::toString(m.takeError()));
    return m;
}

const Zone* Machine::zone_of(int64_t row) const
{
    for (const Zone& z : zones)
    {
        if (row >= z.first_row && row <= z.last_row) return &z;
    }
    return nullptr;
}

bool Machine::rydberg_row(int64_t row) const
{
    if (zones.empty()) return true;
    const Zone* z = zone_of(row);
    return z && z->rydberg;
}

llvm::Expected<Machine> qnova::machineFor(llvm::StringRef path)
{
    if (path.empty()) return Machine();
    return Machine::load(path);
}
