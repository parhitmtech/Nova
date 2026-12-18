// The parse tree's navigation and its printed form (--dump-tree). The parser that builds it is parse.cc.
#include <algorithm>
#include <cstdlib>
#include <string>
#include "parse_tree.h"

using namespace std;

// Each kind's name; whether its token says something (a name, a literal, an operator), so the printed form shows
// it; and whether it starts its own line there (definitions and statements).
static const struct { const char* name; bool spelled; bool ownLine; } kinds[] = {
    {"File", false, true},          {"FunctionDecl", true, true},  {"ParamList", false, false},
    {"Param", true, false},        {"ReturnTypes", false, false}, {"Memory", true, false},
    {"Kernel", false, false},       {"Fidelity", true, false},
    {"StructDecl", true, true},
    {"ClassDecl", true, true},      {"TypeParams", false, false},  {"TypeParam", true, false},
    {"Extends", false, false},      {"FieldDecl", true, true},     {"Ignite", false, true},
    {"TypeName", true, false},      {"GenericType", true, false},
    {"Block", false, true},         {"VarDecl", true, true},        {"MultiDecl", false, true},
    {"ExprStatement", false, true}, {"Assign", false, true},        {"CompoundAssign", true, true},
    {"If", false, true},            {"Elif", false, true},          {"Else", false, true},
    {"While", false, true},         {"DoWhile", false, true},       {"For", false, true},
    {"Switch", false, true},        {"Case", false, true},          {"Default", false, true},
    {"Return", false, true},        {"Break", false, true},         {"Continue", false, true},
    {"Pass", false, true},          {"Empty", false, false},        {"KeywordArg", true, false},
    {"IntLiteral", true, false},    {"FloatLiteral", true, false},  {"StringLiteral", true, false},
    {"BoolLiteral", true, false},   {"Name", true, false},          {"Self", false, false},
    {"Paren", false, false},        {"Unary", true, false},         {"Binary", true, false},
    {"Call", false, false},         {"Index", false, false},        {"Member", true, false},
    {"Error", false, true},
};
static_assert(sizeof(kinds) / sizeof(kinds[0]) == (size_t)NodeKind::Error + 1, "kinds must list every NodeKind");

string_view ParseTree::spelling(uint32_t n) const 
{
    const LexToken& t = token(n);
    return string_view(sourceManager.text_at(t.loc), t.length);
}

SourceRange ParseTree::range(uint32_t n) const
{
    uint32_t first = n + 1 - nodes[n].size;
    uint32_t lo = nodes[n].token, hi = nodes[n].token;
    for (uint32_t i = first; i < n; i++)
    {
        lo = min(lo, nodes[i].token);
        hi = max(hi, nodes[i].token);
    }
    const LexToken& a = (*tokens)[lo];
    const LexToken& b = (*tokens)[hi];
    return SourceRange{a.loc, b.loc + (b.length ? b.length : 1)};
}

// The last child is the node just before n; each earlier one ends just before the subtree of the one after it.
vector<uint32_t> ParseTree::children(uint32_t n) const 
{
    vector<uint32_t> out;
    uint32_t first = n + 1 - nodes[n].size;  // where n's subtree starts
    for (uint32_t c = n; c > first; c -= nodes[c - 1].size) out.push_back(c - 1);
    reverse(out.begin(), out.end());
    return out;
}

static void print_node(const ParseTree& tree, uint32_t n, int depth, ostream& out)
{
    const auto& k = kinds[(int)tree.kind(n)];
    out << '(' << k.name;
    if (k.spelled) out << ' ' << tree.spelling(n);
    for (uint32_t c : tree.children(n))
    {
        if (kinds[(int)tree.kind(c)].ownLine) out << '\n' << string(2 * (depth + 1), ' ');
        else out << ' ';
        print_node(tree, c, depth + 1, out);
    }
    out << ')';
}

//  (FunctionDecl add (ParamList (Param a (TypeName int)) (Param b (TypeName int))) (ReturnTypes (TypeName int))
//    (Block
//      (Return (Binary + (Name a) (Name b)))))
void ParseTree::print(ostream& out) const
{
    print_node(*this, root(), 0, out);
    out << '\n';
}

optional<double> fidelity_value(const vector<LexToken>& tokens, uint32_t number)
{
    string text(sourceManager.text_at(tokens[number].loc), tokens[number].length);
    char* end = nullptr;
    double p = strtod(text.c_str(), &end);
    if (end != text.c_str() + text.size() || !(p > 0 && p <= 1)) return nullopt;
    return p;
}

optional<int64_t> memory_bytes(const vector<LexToken>& tokens, uint32_t amount)
{
    auto text = [&](uint32_t i) { return string_view(sourceManager.text_at(tokens[i].loc), tokens[i].length); };
    string_view unit = amount + 1 < tokens.size() && tokens[amount + 1].kind == ID ? text(amount + 1) : "B";
    int shift = unit == "B" ? 0 : unit == "KiB" ? 10 : unit == "MiB" ? 20 : unit == "GiB" ? 30 : unit == "TiB" ? 40 : -1;
    if (shift < 0) return nullopt;
    int64_t n = 0;
    for (char c : text(amount))
    {
        if (c < '0' || c > '9' || n > (INT64_MAX - (c - '0')) / 10) return nullopt;
        n = n * 10 + (c - '0');
    }
    if (n > (INT64_MAX >> shift)) return nullopt;
    return n << shift;
}
