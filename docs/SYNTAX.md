# Nova syntax (target design, draft 3)

> The grammar as the compiler implements it today, complete and in EBNF, is [GRAMMAR.md](GRAMMAR.md). This page
> is the design that led to it.

Status: draft for review. This is where the syntax is heading. The current parser gets there in
small steps (see "Migration order" at the end); each step converts every test, example and stdlib
file, so there is only ever one syntax.

Design rule: keep every keyword and control structure Nova has today (`for`, `while`, `do`-`while`,
`switch` / `case` / `default`, `struct`, `class`, `extends`, `self`, ...), replace braces and
semicolons with indentation, and make tensors a real type with operators. Types always come first
(`int x`, `Tensor<float> W`), in variables, parameters and fields alike, with C++-style type
arguments in angle brackets.

## 1. Example

```python
orbit novatorch.nn

ignite:
    Tensor X = zeros(4, 2)
    X[1, 1] = 1.0
    X[2, 0] = 1.0
    X[3, 0] = 1.0
    X[3, 1] = 1.0
    Tensor Y = zeros(4, 1)
    Y[1, 0] = 1.0
    Y[2, 0] = 1.0

    Linear layer1 = Linear(2, 4)
    Linear layer2 = Linear(4, 1)
    double lr = 0.5
    int epoch = 0

    while (epoch < 10_000):
        Tensor pred = sigmoid(layer2.forward(sigmoid(layer1.forward(X))))
        Tensor loss = mse_loss(pred, Y)
        backward(loss)
        layer1.W -= lr * layer1.W.grad
        layer2.W -= lr * layer2.W.grad
        epoch += 1

    print(pred)
```

## 2. Lexical structure

- **Blocks by indentation.** A line ending in `:` opens a block; the block is the following lines
  indented further (any consistent amount; 4 spaces by convention). Indent with spaces: tabs are an
  error, to avoid mixed widths. A block whose body is one statement can stay on its line:
  `if (x > 0): print(x)`. An empty block is written `pass`.
- **Newlines end statements.** No semicolons, except as separators inside a `for (...)` header. A
  newline inside `( )` or `[ ]` does not end a statement, so long calls can wrap freely, and the
  continuation lines may be indented however you like.
- **Comments:** `# ...` to end of line. A comment's indentation does not matter. (`//` is an error.)
- **How it is implemented:** a layout pass in the lexer turns `:` into `{`, a return to a smaller
  indentation into `}`, and each line end into `;`, so the parser reads the same token stream as
  before. A `case` / `default` label keeps its `:`.
- **Literals:** integers `42`, `10_000`; floats `0.5`, `1e-3`; strings `"..."` with `\n`, `\t`,
  `\"`, `\\`; booleans `true`, `false`.
- **Identifiers:** letters, digits, `_`; not starting with a digit.

## 3. Types

| Type | Meaning |
|---|---|
| `int` | integers |
| `float`, `double` | floating point |
| `bool`, `string` | booleans, strings |
| `Tensor<float>` | N-D tensor (1 to 6 dimensions) of fp32 elements |
| `Tensor<double>`, `Tensor<int>` | fp64 tensor (e.g. gradient checks); integer tensor (e.g. token ids) |
| `Tensor` | short for `Tensor<float>`, the default dtype |
| `Tensor<float, [B, T, C]>` | later: tensor with a symbolic shape, checked at compile time |
| `vector<int>`, `map<string, int>` | built-in containers (section 10) |
| `array` | fixed-size int array (as today) |
| user `struct` / `class` names | records and classes; `class Box<T>` for generic classes |

`Tensor` is built into the language, not a library type: the compiler has to understand tensor ops
for autodiff, fusion and GPU code generation. Containers and algorithms live in `std`.

After a known type name (`Tensor`, `vector`, `map`, a generic class), `<` starts type arguments;
anywhere else it is less-than. This is how C++ resolves the same ambiguity.

## 4. Variables

Declarations stay as today, type first, without the semicolon:

```python
int x = 5
double y = 0.0
Tensor w = zeros(2, 3)              # Tensor<float>
Tensor<int> ids = zeros(16)
Point p = Point(1, 2)
vector<int> v = vector<int>()
```

Variables are block-scoped: a variable declared inside a block (an `if` / `elif` / `else`, loop or `case`
body) is not visible after it, and the same name can be declared again in a later block, even with
another type. A name that is already visible (an outer variable or a parameter) cannot be declared again
in an inner block: there is no shadowing. A declaration runs every time its block does, so `int n` in a
loop body starts at 0 on every pass.

## 5. Functions

```python
def add(int a, int b) -> int:      # typed: parameter types first, return type after ->
    return a + b

def forward(Tensor<float> x) -> Tensor<float>:
    return relu(x)

def scale(x, k):                   # loose: types are inferred from each call
    return x * k

ignite:                            # entry point: runs when this file is the program
    print(add(1, 2))
    print(scale(2.0, 3.0))         # compiles a double version of scale
```

- Every function is a `def`. Parameter types and the `-> type` return type may each be written or
  left out. Nova is compiled, so leaving them out is not dynamic: the compiler makes one specialized
  copy per distinct combination of argument types a function is called with (like C++ templates),
  and type errors are still compile errors.
- **Entry point:** the `ignite` block. It comes after the definitions (Nova is one-pass, so a
  function must be defined before it is called), and a file has at most one. A file without an
  `ignite` block may define `def main()` instead. When a file is pulled in with `orbit`, its
  `ignite` block does not run, so a library file can carry its own demo or quick test, like Python's
  `if __name__ == "__main__":`.

## 6. Structs and classes

```python
struct Point:
    int x
    int y

class Linear:
    Tensor W
    Tensor b

    def init(self, int in_f, int out_f):       # constructor: Linear(2, 4) calls init
        self.W = xavier(in_f, out_f)
        self.b = zeros(1, out_f)

    def forward(self, Tensor x) -> Tensor:
        return x @ self.W + self.b

class Tanh extends Activation:
    def forward(self, Tensor x) -> Tensor:
        return tanh(x)

class Box<T>:                                 # generic class: one compiled copy per T used
    T value

    def init(self, T v):
        self.value = v
```

`Point(1, 2)` builds a struct from its fields in order. `self` is always the first parameter of a
method and has no type written.

An object is a reference: `Linear l = Linear(2, 4)` creates a new object, and `l` refers to it. A method
works on the object it is called on, so `self.W = ...` changes `l`'s field. Objects can be passed and
returned (`def step(Linear l, Tensor x) -> Linear`), and `m = l` makes both names refer to one object, so
a function that changes its parameter's fields changes the caller's object. `Point(1, 2)` is an expression:
`f(Point(1, 2))`, `return Point(x, y)`. A subclass goes wherever its parent is expected (`Animal a = Dog(3)`),
and a method call runs the version the object's own class has (`a.speak()` runs Dog's): an override must
take and return the same types as the method it overrides. A subclass without `init` runs its parent's.
An object is freed when nothing refers to it any more (a Tensor taken from its fields stays valid).

A field can hold an object (`Node next`, `Layer a`; a class can name itself), and so can a container
(`vector<Tree> kids`, `map<string, Layer>`) and a generic class (`Box<Layer>`). An object field starts as
`none` (no object) until it is assigned; `none` goes wherever an object of any class does (`self.head = none`,
`return none`), and `==` / `!=` compare objects by identity (`while (cur != none)`). Using `none` as an
object is a runtime error. `.x` and `.m()` work on any object value, so `l.head.next.value`, `make().x`,
`t.kids[0].value = 10`, `self.total()`, `return self` and `t.add(a).add(b)` all work, and a method can call
itself. Objects have no order: a `vector<P>` has `contains` and `index_of` (by identity) but not `sort`,
`min`, `max`, `sum` or `binary_search`.

## 7. Statements

All of today's control structures stay, with indentation instead of braces:

```python
if (x > 0):
    ...
elif (x == 0):
    ...
else:
    ...

while (i < n):
    i += 1

for (i = 0; i < n; i += 1):
    if (i == 3):
        continue              # new: skip to the next iteration
    if (i == 7):
        break                 # new: leave the loop
    ...

do:
    i += 1
while (i < n)

switch (x):
    case 1:
        print(10)
    case 2:
        print(20)
    default:
        print(0)
```

Also: `return`, assignment `=`, compound `+= -= *= /=` (new), and `print(...)`, `input()` as today.
`break` and `continue` work in `for`, `while` and `do`-`while`, like Python.

## 8. Expressions

Precedence, lowest to highest:

| Level | Operators |
|---|---|
| 1 | `or` |
| 2 | `and` |
| 3 | `not` |
| 4 | `==  !=  <  >  <=  >=` |
| 5 | `+  -` |
| 6 | `*  /  %  @` |
| 7 | unary `-` |
| 8 | call `f(x)`, index `t[i, j]`, attribute `a.b`, `t.T` |

On tensors: `+ - * /` are element-wise on tensors of the same shape (an MxN matrix `+` or `-` a 1xN row
broadcasts the row, e.g. a bias; `+` takes the row on either side), `@` is matmul, `t[i, j, k]` reads or
writes one element, `t.T` is the transpose, `t.shape` and `t.rank` give the shape. These work on fields
too: `self.W.T`, `layer.W[0, 1] = v`. A tensor and a number combine with `+ - *` in either order
(`lr * dW`, `t + 1.0`, `1.0 - t`) and with `/` when the number is on the right.

## 9. Built-ins

`print` works as Python's: `print("total:", total)` prints its values with a space between them, then a newline,
and `print()` prints an empty line. A tensor prints as its rows and ends its own line, so a value after it starts the
next one: `print("W =", W)`.

Tensor built-ins lose the `tensor_` prefix: `zeros`, `ones`, `randn`, `xavier`, `reshape`, `relu`,
`sigmoid`, `tanh`, `softmax`, `matmul`, `mse_loss`, `cross_entropy_loss`, `requires_grad`,
`backward`, ... Method forms are also available: `t.sum(0)`, `t.reshape(6, -1)`, `t.grad`.
`hf.*` and `sol.*` stay as they are.

The vector database, NovaDB (`compiler/third_party/NovaDB`), for retrieval: an index is an `int` handle, and a vector
or a query is a tensor of `dim` elements.

```
int db = vdb_hnsw(384, "cosine")       # or vdb_flat(dim, metric): exact; metrics "l2", "ip", "cosine"
int id = vdb_add(db, embedding)         # its id: the number of vectors before it
Tensor hits = vdb_search(db, q, 10)     # 10 x 2: each row an id and its distance, nearest first
Tensor more = vdb_search(db, q, 10, 200)  # ef, HNSW's beam while searching (64 unless given): recall for speed
vdb_save(db, "docs.nvdb")               # one file, replaced atomically
int file = vdb_open("docs.nvdb")        # mapped read-only: opened in milliseconds, searched in place
int again = vdb_load("docs.nvdb")       # read into memory, to add to
print(vdb_len(db))
vdb_free(db)
```

Budgets, the choice of index, deletes, tags and quantization (NovaDB V4 and V5):

```
int db = vdb_auto(384, "cosine", 100000, 50000)  # flat or HNSW, whichever costs fewer distances for that many
vdb_budget(db, 64000000)                          # an add that would pass 64 MB stops the program (R0013)
double bytes = vdb_bytes(db)
vdb_delete(db, id)                                # never returned again; vdb_live(db) counts the rest
vdb_set_tag(db, id, 7)                            # a number a search can be limited to
Tensor mine = vdb_search_tagged(db, q, 10, 7)     # among tag 7's vectors only
vdb_quantize(db)                                  # one byte an element: a quarter of the vectors' bytes
```

Compiled code (nova-compile) runs the same built-ins as `nova.vdb` ops, calls of NovaDB through the runtime; its
metrics and paths must be string literals there. A failure (an unknown metric, a vector of the wrong size, a missing
or damaged file, a freed handle, an add past the budget or to a quantized index) stops the program with R0013. NovaDB is built in when the compiler is built with Rust's cargo installed; without it, every `vdb_*` call
stops with R0013 saying so.

Language models, NovaLM (`compiler/third_party/NovaLM`): a model is an `int` handle, opened from a Nova weights file
(`novalm convert` makes one from a model on the Hugging Face Hub; Llama-architecture models, such as SmolLM2).

```
int lm = lm_open("smollm2-135m.nvw")             # mapped: opened in milliseconds
string answer = lm_generate(lm, prompt, 64)      # the greedy continuation, up to 64 tokens
Tensor e = lm_embed(lm, "a passage")             # 1 x hidden: for vdb_add and vdb_search, in retrieval
int n = lm_tokens(lm, text)                      # how many tokens the text is
int t = lm_budget_tokens(lm, 1073741824)         # tokens of keys and values a 1 GiB budget holds beside the weights
lm_free(lm)
```

`examples/rag.nova` puts the two together: passages embedded and stored in NovaDB, the nearest retrieved for a
question, and the model asked to answer with it in front. A failure (a missing or damaged model file, a prompt past
the model's context, a freed handle) stops the program with R0014.

## 10. Modules

One keyword, `orbit`, for both the standard library and your own files:

```python
orbit novatorch.nn      # stdlib: $NOVA_HOME/stdlib/novatorch.nn.nova
orbit model             # your own model.nova, next to this file
orbit utils.metrics     # your own utils/metrics.nova
```

The compiler looks next to the current file first, then in the stdlib. Everything the orbited file
defines becomes visible (as with today's `import`). A file is only loaded once. If two orbited
modules define the same name, write the full path for that name: `std.collections.vector<int>`.

The containers `vector<T>` and `map<K, V>` are built in, like `Tensor` (no `orbit` needed). The compiler
knows their element types, so every access is type-checked:

```python
vector<int> ids = vector<int>()     # or: vector<int> ids
ids.push(3)
ids[0] = 9                          # v[i] reads or writes an existing element (bounds-checked)
print(ids.size())
int last = ids.pop()

map<string, int> vocab = map<string, int>()
vocab["a"] = 0                      # adds or replaces
if (vocab.has("a")):
    print(vocab["a"])               # a missing key is a runtime error
vocab.remove("a")
```

Elements are `int`, `float`, `double`, `bool`, `string` or `Tensor`; map keys are `int` or `string`.

A container is a reference, as in Python and Java: passing it to a function, returning it or assigning it
(`w = v`) shares the one container, so a function that pushes to its parameter changes the caller's vector.
Parameters and return types name the full type, and a generic function gets a copy per container type:

```python
def total(vector<int> v) -> int:
    ...
def make(int n) -> vector<int>:
    ...
def size_of(v):               # size_of<vector<int>>, size_of<vector<string>>, ...
    return v.size()

print(make(5).size())         # [i] and methods work on any container value
```

A class can have container fields. Each object starts with new, empty ones, and `self.ids` / `obj.ids` is
the container itself:

```python
class Vocab:
    map<string, int> ids
    vector<string> words

    def all_words() -> vector<string>:      # methods take and return containers too
        return self.words
```

A container can also be a generic class's type argument: `Box<vector<int>>`, `Pair<map<string, int>, int>`.

A vector also has the usual algorithms as methods (`v.sort()`, `v.reverse()`, `v.contains(x)`,
`v.index_of(x)`, `v.binary_search(x)`, `v.min()`, `v.max()`, `v.sum()`). Strings compare by their text; a
`vector<Tensor>` cannot be sorted or searched.

The rest of the standard library lives under `std`, written in Nova:

```python
orbit std.math              # abs, min, max, clamp: generic, for int, float and double
```

ML libraries stay under `novatorch` (`orbit novatorch.nn`, `orbit novatorch.optim`).

Quantum circuits use the built-in `qpu` module and the `qubit` type, and compile to native code only
(`nova-compile`; [QUANTUM.md](QUANTUM.md)):

```python
qubit a = qpu.alloc()            # a fresh qubit, |0>
qubit b = qpu.alloc()
qpu.h(a)                         # gates change the qubits they are given: h x y z s t, rx ry rz (q, angle),
qpu.cx(a, b)                     #   cx cz swap (a, b), cp (a, b, angle)
bool m = qpu.measure(a)
if (m):
    qpu.x(b)
qpu.probs(b)                     # prints each basis state's probability: |0>: 0.5000 ...
```

A qubit cannot be copied (no-cloning): it starts from `qpu.alloc()`, is never assigned, and is not passed to
functions; a gate takes each qubit once.

## 11. Today -> target

| Today | Target |
|---|---|
| `main() { ... }` | `ignite:` + indented block (or `def main():`) |
| `int x = 5 ;` | `int x = 5` |
| `int t = tensor_zeros(2, 3) ;` | `Tensor t = zeros(2, 3)` |
| `def f(double x) -> double {` | `def f(double x) -> double:` |
| `def forward(int x) -> int {` (tensor as `int`) | `def forward(Tensor x) -> Tensor:` |
| `for(i = 1 ; i < n ; i = i + 1) {` | `for (i = 1; i < n; i += 1):` |
| `do { ... } while c ;` | `do:` + block, then `while (c)` |
| `switch(x) { case 1: {...} default: {...} }` | `switch (x):` / `case 1:` / `default:` |
| `struct P { int x ; }` | `struct P:` / `int x` |
| `class A extends B {` | `class A extends B:` |
| `Linear l ; l.init(2, 4) ;` | `Linear l = Linear(2, 4)` |
| `a <> b` | `a != b` |
| `(0.0 - 2.0)` | `-2.0` |
| `tensor_get(t, i, j)`, `tensor_set(t, i, j, v)` | `t[i, j]`, `t[i, j] = v` |
| `tensor_add(a, b)`, `matmul(a, b)` | `a + b`, `a @ b` |
| `import <novatorch.nn> ;`, `import "model.nova" ;` | `orbit novatorch.nn`, `orbit model` |
| `// comment` | `# comment` |

## Migration order

Each step keeps `make test` green and converts all tests, examples and stdlib files in the same
commit.

1. Operators and conditions (done): `!=`, `<=`, `>=`, `%`, unary minus, `+= -= *= /=`;
   conditions of `if` / `elif` / `while` / `do`-`while` / `switch` in mandatory parentheses;
   comparisons and `and` / `or` / `not` are expressions, so any expression is a condition.
2. Entry point (done): `ignite { ... }` replaces `main() { ... }`; `def main()` is also accepted; an
   imported file's `ignite` block does not run.
3. Indentation (done): `:` blocks with indented bodies, one-line bodies, `pass`; no braces, no
   semicolons, `#` comments only; the REPL reads a block until a blank line.
4. `break` and `continue` (done): in `for`, `while` and `do`-`while`; inside a `switch` they act on the
   enclosing loop (cases never fall through, so a switch needs no `break` of its own).
5. `Tensor` as a real type (done): variables, parameters, returns, fields and multiple returns; tensor ops
   check their arguments; a tensor is no longer an `int`; `Tensor h` declares one to assign later.
   `Tensor<dtype>` waits for fp32 storage (M1 stage 4). Also: `nova --check` (type-check only) and
   correct line numbers after an import.
6. Tensor operators (done): `a @ b`, element-wise `a + b`, `a - b`, `a * b` (+ and - broadcast a 1xN
   row), `k * a` / `a * k` / `a / k` scale, `-a`; `t[i, j]` reads and `t[i, j] = v` writes one element;
   `t.T`, `t.rows`, `t.cols`, `t.rank`; short names `zeros`, `ones`, `randn`, `xavier`, `reshape`.
   Follow-up (done): `t + k`, `k + t`, `t - k`, `k - t`; element-wise `a / b` (and `tensor_div`); postfixes
   and element stores on fields (`self.W.T`, `self.W[i, j] = v`, `obj.W[0, 0]`); shape mismatches are a
   runtime error instead of reading past the end. Not yet: `k / t`, methods like `t.sum()`.
7. Constructors and modules (done): `Linear l = Linear(2, 4)` runs init (`Linear l` runs a no-argument
   init); `Point p = Point(3, 4)`; `orbit a.b` loads a/b.nova next to the file, else a.b.nova from the
   stdlib; `import` is an error. Field syntax (`int x` under `struct P:`) already came with step 3.
8. Block scoping (done): a name declared in a block ends with it; a later block can declare it again;
   no shadowing (redeclaring a visible name is an error, for every type, struct and object); a
   declaration without a value resets on every pass. The debugger lists only the top-level names.
9. Generics: loose `def` and `class Box<T>` (one compiled copy per type used), then the generic
   `std.collections` (`vector<T>`, `map<K, V>`, ...) and `std.algo` written in Nova.
   - 9a (done): loose `def`. A function with an untyped parameter is compiled per call signature, as
     `f<double, int>`; a function without `-> type` takes its return type from its first `return` (a
     recursive one that calls itself first must write it if it is not int). A generic function is only
     type-checked when called. Several return values still need `->` and typed parameters. Also: a
     function's locals now leave every name table (two functions can each declare an object `p`).
   - 9b (done): `class Box<T>` (and `class Pair<A, B>`). `Box<int>` compiles a copy of the class with every
     `T` token replaced by `int`, named `Box<int>`; a declaration writes the type arguments in both places:
     `Box<int> b = Box<int>(5)`. Type arguments are built-in types for now (an object is not yet a value
     that can be passed or stored in a field).
   - 9c (done): built-in `vector<T>` and `map<K, V>` (section 10), compiled to container ops the runtime
     keeps in a container heap; a Tensor element is reference-counted. Containers are local variables for
     now. Also: a method's locals leave every name table (as a function's do since 9a).
   - 9d (done): the algorithms are vector methods (`sort`, `reverse`, `contains`, `index_of`,
     `binary_search`, `min`, `max`, `sum`), since a container could not be passed to a function then;
     `orbit std.math` gives generic `abs`, `min`, `max`, `clamp` written in Nova (the int-only `math`
     module stays for existing code).
   - A1 (done): containers as values: parameters, return types, generic copies per container type,
     sharing on assignment, `vector<int>()` as an expression, and postfixes on any container value.
   - A2 (done): container fields (created empty with each object, inherited), and container method
     parameters and returns. Also: a method's return nested in an `if` wrote into the surrounding function's
     return slot when the class was a generic copy compiled inside a function.
   - A3 (done): container type arguments (`Box<vector<int>>`). A copy is compiled from the class's tokens with
     each type parameter replaced by its argument's tokens, appended after the program's tokens and removed once
     compiled, so an argument can be several tokens. The constructor checks container arguments' full types.
   - B1 (done): objects as references. An object lives in a runtime object heap and a variable holds its
     handle; a method gets the handle as a hidden first parameter, so `self.x` reads and writes that object's
     field (it used to copy every field in and out on each call). Each object has its own arrays; float and
     double fields (also inherited ones) now keep their values. An object is freed when its declaration runs
     again (a loop body) or when the function that created it returns. Also: returning from a function put
     its local slots on the free list, so a later `array(n)` could overlap that function's locals.
   - B2 (done): objects as parameters, return values and in assignment (`q = p` shares the object), with
     class types in signatures (`def f(Point p) -> Point`, `Box<int> b`) and generic copies per class
     (`getx<Point>`). `Point(1, 2)` is an expression. Objects are reference-counted: each call owns the
     references its variables, parameters and temporaries hold, and drops them when it returns.
   - B3 (done): objects in fields (references, not flattened copies; a class can name itself), in
     containers (`vector<P>`, `map<K, P>`) and as type arguments (`Box<P>`, `Box<vector<P>>`); `.x` / `.m()`
     on any object value, `self.m()` and `return self`; recursive methods (a method call now saves and
     restores the method's slots, as a function call does). Fields and elements count references too.
   - B4 (done): containers are reference-counted like objects and freed, with their elements' references,
     when nothing refers to them (a container made in a loop used to keep its elements alive for good).
   - `none` (done): no object, of no class, accepted wherever an object is; an unset object field is `none`;
     `==` / `!=` compare objects by identity (`<` on objects, or an object against a number, is an error).
     `none` is a name, not a keyword, so a variable can still be called `none`.
   - Subclasses (done): a subclass goes wherever its parent is expected, and method calls are virtual: each
     object records its class, and a call runs that class's method (its own or inherited), so an override
     runs through the parent's type and from the parent's own methods. Overrides keep the signature; a
     subclass without `init` runs its parent's. See [ROADMAP.md](ROADMAP.md).
10. Later, with the Tensor IR: shape types `Tensor<float, [B, T, C]>`.
