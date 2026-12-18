// Sizes as formulas (docs/MEMORY_BUDGETS.md, 5.1). A tensor's size is its element size times the product of its
// dimensions, and a dimension is often known only at run time: a function's argument, a value the program computes.
// A SizeExpr is a polynomial in those unknowns with integer coefficients: 8*%arg0^2, 8*%arg0*%arg1 + 16.
//
// Each unknown is a symbol, numbered by a Symbols table in the order the analysis first meets it. A term keeps its
// symbols sorted, and terms are kept in one order, so equal polynomials have one form and compare equal: that is 
// what lets shape analysis see that two dimensions are the same.
#ifndef NOVA_ANALYSIS_SIZEEXPR_H
#define NOVA_ANALYSIS_SIZEEXPR_H

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "mlir/IR/AsmState.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/MathExtras.h"

namespace nova 
{
    // The unknowns of one function: each integer value the analysis cannot evaluate gets a number, and the name the IR
    // prints it by (%arg0, %3)
    class Symbols
    {
        public:
            explicit Symbols(mlir::Operation* scope) : state(scope) {}

            int id(mlir::Value v)
            {
                auto [it, inserted] = ids.try_emplace(v, (int)names.size());
                if (inserted)
                {
                    std::string name;
                    llvm::raw_string_ostream os(name);
                    v.printAsOperand(os, state);
                    names.push_back(os.str());
                }
                return it->second;
            }
            const std::string& name(int id) const { return names[id]; }

        private:
            mlir::AsmState state;  // numbers the values as the printer does, so %3 here is %3 in the printed IR
            llvm::DenseMap<mlir::Value, int> ids;
            std::vector<std::string> names;

    };

    class SizeExpr
    {
        public:
            using Term = std::vector<int>;  // the symbols multiplied, sorted; empty for the constant term

            static SizeExpr constant(int64_t c)
            {
                SizeExpr e;
                if (c != 0) e.terms[{}] = c;
                return e;
            }
            static SizeExpr symbol(int id)
            {
                SizeExpr e;
                e.terms[{id}] = 1;
                return e;
            }

            SizeExpr operator+(const SizeExpr& o) const 
            {
                SizeExpr r = *this;
                for (const auto& [term, c] : o.terms) r.add(term, c);
                return r;
            }
            SizeExpr operator-(const SizeExpr& o) const { return *this + o * constant(-1); }
            SizeExpr operator*(const SizeExpr& o) const 
            {
                SizeExpr r;
                for (const auto& [a, ca] : terms)
                {
                    for (const auto& [b, cb] : o.terms)
                    {
                        Term t = a;
                        t.insert(t.end(), b.begin(), b.end());
                        std::sort(t.begin(), t.end());
                        r.add(t, multiply(ca, cb));
                    }
                }
                return r;
            }
            bool operator==(const SizeExpr& o) const { return terms == o.terms; }

            // The number, when there are no symbols
            std::optional<int64_t> value() const 
            {
                if (terms.empty()) return 0;
                if (terms.size() == 1 && terms.begin()->first.empty()) return terms.begin()->second;
                return std::nullopt;
            }

            // The number it is when each symbol has its value in values; none when it has a symbol values does not
            std::optional<int64_t> evaluate(const std::map<int, int64_t>& values) const
            {
                int64_t total = 0;
                for (const auto& [term, c] : terms)
                {
                    int64_t product = c;
                    for (int id : term)
                    {
                        auto it = values.find(id);
                        if (it == values.end()) return std::nullopt;
                        product = multiply(product, it->second);
                    }
                    int64_t sum;
                    total = llvm::AddOverflow(total, product, sum) ? (product > 0 ? INT64_MAX : -INT64_MAX) : sum;
                }
                return total;
            }

            // 16*%arg0^2 + 8*%arg1 - 4: higher-degree terms first, the constant last
            void print(llvm::raw_ostream& os, const Symbols& symbols) const 
            {
                if (terms.empty())
                {
                    os << "0";
                    return;
                }
                bool first = true;
                for (const auto& [term, c] : terms)
                {
                    os << (first ? (c < 0 ? "-" : "") : (c < 0 ? " - " : " + "));
                    first = false;
                    int64_t magnitude = c < 0 ? -c : c;
                    bool coefficient = magnitude != 1 || term.empty();
                    if (coefficient) os << magnitude;
                    for (size_t i = 0; i < term.size();)
                    {
                        size_t j = i;
                        while (j < term.size() && term[j] == term[i]) j++;  // a symbol repeated is a power
                        os << (coefficient || i > 0 ? "*" : "") << symbols.name(term[i]);
                        if (j - i > 1) os << "^" << (j - i);
                        i = j;
                    }
                }
            }
        
        private:
            // A number too large for 64 bits stays at the largest there is, so a huge size never looks small
            static int64_t multiply(int64_t a, int64_t b)
            {
                int64_t r;
                if (!llvm::MulOverflow(a, b, r)) return r;
                return (a < 0) == (b < 0) ? INT64_MAX : -INT64_MAX;
            }
            void add(const Term& t, int64_t c)
            {
                int64_t& slot = terms[t];
                int64_t sum;
                slot = llvm::AddOverflow(slot, c, sum) ? (c > 0 ? INT64_MAX : -INT64_MAX) : sum;
                if (slot == 0) terms.erase(t);
            }

            // Higher degree first, then by the symbols' numbers: the order terms print in
            struct Order 
            {
                bool operator()(const Term& a, const Term& b) const { return a.size() != b.size() ? a.size() > b.size() : a < b; }
            };
            std::map<Term, int64_t, Order> terms;  // nonzero coefficients only
    };
}   // namespace nova

#endif  // NOVA_ANALYSIS_SIZEEXPR_H