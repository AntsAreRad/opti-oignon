"""Cutting a file into parts by its syntax, with what each part defines and what it names.

A part is the unit the Mycelium finds and cites: (kind, symbol, first line, last line), its definitions (symbols
another part may name) and its references (names it uses: calls, imports, setting keys in string literals, routes,
identifiers between backticks). The map (``graph``) is the join of references and definitions, so nothing is
resolved at cutting time and a changed file never leaves a stale link behind.

  Python      by ``ast``: the module's head (docstring, imports, constants) and every run of module-level code
              between definitions, each function, each class head, each method, and the comments that stand alone
              between two of them; nothing of a file is left out.
  Markdown    by headings (a section's symbol is its heading path).
  YAML        by top-level key, WITH the comment block above it (oo's config files are commented in prose).
  TS, JS (.tsx, .jsx), Svelte, Rust, Go   by top-level declarations, braces counted.
  Java, Kotlin, C#   the same, the members of a top-level type too.
  anything else          windows of WINDOW lines overlapping by OVERLAP.
A unit longer than MAX_LINES is cut into windows, prose or plain text into runs of at most MAX_CHARS too, code into
runs of at most MAX_CODE; its first window carries its definitions and references. One line of prose longer than that
is several parts, each a run of its sentences: all cite the line, each is found by its own words (``body_of``)."""
import ast
import re
from dataclasses import dataclass, field

# New-module safety rule: any change this module drives through the system
# must checkpoint first. Hardcoded, never overridable.
checkpoint_before_apply = True

WINDOW, OVERLAP, MAX_LINES = 40, 10, 60
# A part shorter than this is merged with its short neighbours (up to WINDOW lines): a one-line key or a three-line
# getter is too little to find by its words, and its vector matches any question.
MIN_LINES = 6
# Raised when what a part is or holds changes: a store cut by another version cuts its files again (its vectors stay
# for every text that did not change).
# 8: a long line of prose found by all its sentences, code cut past MAX_CODE, comments standing alone kept, a lone
# carriage return ends a line, Go, Java, Kotlin and C# read; 7: no heading inside a fence, prose cut by its size too, .tsx and .jsx read as TypeScript, a file's byte order mark
# and the older Western encoding read (``index.text_of``); 6: the network's records (below); `import a.b` binds `a` to `a`
CHUNKER_VERSION = 8
# The most characters a part of prose or plain text holds: an encoder reads 1 024 tokens and drops what follows, and a
# document that keeps a paragraph on one line passes that long before MAX_LINES. Code is cut by its syntax, and only a
# unit twice as long is cut by its size too: what an encoder would drop most of.
MAX_CHARS, MAX_CODE = 3200, 6000
# A line is prose when it has a space in every WORD_ROOM characters or so: not minified code, not a line of data.
WORD_ROOM = 12
# The records the network resolves (``links.py``), besides those every reader joins by name: what an import brings
# (``imodule``, ``ifrom``), a name read that an import bound (``bound``), a chain read on one (``dotted``), and the
# module's own namespace (``binds``: its imports' bindings, ``assign``: its other names). Their names start with "="
# or hold a dot, which no definition's name can: no join by name, and no reader of the store but the network, sees
# them. Off, the cutter records what it recorded before them (a contract compares the two on the package's code).
NETWORK = True
LOG_METHODS = {"debug", "info", "warning", "warn", "error", "exception", "critical", "fatal", "log"}
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
BACKTICK = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*)(?:\(\))?`")
KEYLIKE = re.compile(r"^[a-z][a-z0-9_]{2,63}$")
ROUTE = re.compile(r"^/api/[A-Za-z0-9_\-/{}.$:]*$")


@dataclass
class Part:
    kind: str
    symbol: str
    first: int
    last: int
    defines: list = field(default_factory=list)     # (name, qualname, kind)
    refs: list = field(default_factory=list)        # (name, kind, module)
    said: list = field(default_factory=list)        # what the part says to a person: raised, logged, printed


def lines_of(text):
    """The lines of a text, as every reader of the Mycelium counts them: a line ends at a line feed, or at a carriage
    return alone; one before a line feed stays at its line's end."""
    return re.split(r"\n|\r(?!\n)", text)


def language(path):
    p = path.lower()
    for suffix, lang in ((".py", "python"), (".md", "markdown"), (".yaml", "yaml"), (".yml", "yaml"),
                         (".ts", "ts"), (".tsx", "ts"), (".js", "ts"), (".jsx", "ts"), (".mjs", "ts"), (".cjs", "ts"), (".svelte", "svelte"),
                         (".rs", "rust"), (".go", "go"), (".java", "java"), (".kt", "java"), (".cs", "java"),
                         (".docx", "markdown")):
        if p.endswith(suffix):
            return lang
    return "text"


def windows(first, last):
    out, start = [], first
    while start <= last:
        end = min(last, start + WINDOW - 1)
        out.append((start, end))
        if end == last:
            break
        start = end - OVERLAP + 1
    return out


def route_of(text):
    """A route path, its parameters written ``{}`` whatever their spelling (`{id}`, `${id}`, `:id`)."""
    # [^{}]: a scan stops at the next brace, so no two attempts read the same text (linear on any input).
    text = re.sub(r"\$\{[^{}]*\}|\{[^{}]*\}|:[A-Za-z_]\w*", "{}", text.split("?")[0])
    return text.rstrip("/") or "/"


def module_name(path):
    """`opti_oignon/memory/peels.py` -> `opti_oignon.memory.peels`; a package's `__init__.py` -> the package."""
    name = path[:-3].replace("/", ".")
    return name[:-len(".__init__")] if name.endswith(".__init__") else name


def _resolve(module, level, path):
    """The absolute module of a ``from`` import written in ``path``."""
    if not level:
        return module or ""
    package = module_name(path).split(".")
    if not path.endswith("__init__.py"):
        package = package[:-1]
    base = package[:len(package) - (level - 1)] if level > 1 else package
    return ".".join(base + ([module] if module else []))


class _Refs(ast.NodeVisitor):
    """The references of a subtree: calls by name, imported names, key-like strings, routes, backticked names."""

    def __init__(self, path, imported, bound, scope=False):
        self.path, self.imported, self.bound, self.out = path, imported, bound, {}
        # ``scope``: the subtree's statements are the module's own (its namespace: ``binds``, ``assign``); a function's
        # or a class's body inside them is not. ``head``: the name now visited heads a chain (no ``bound`` of its own).
        self.scope, self.head = scope, False

    def add(self, name, kind, module=""):
        self.out.setdefault((name, kind, module))

    def visit_Call(self, node):
        target = node.func
        if isinstance(target, ast.Name):
            self.add(target.id, "call", self.imported.get(target.id, ""))
        elif isinstance(target, ast.Attribute):
            self.add(target.attr, "call", "")
        self.generic_visit(node)

    def visit_Attribute(self, node):
        # A chain of attributes read on an imported name (`np.linalg.norm`, a class's base `views.View`), as written
        # and once -- its whole length, never its shorter heads --, with the dotted name its head is bound to: the
        # network resolves it (``links.py``); its dot keeps it out of every join by name (a definition's name has
        # none). What a write goes through (`a.b` of `a.b.c = 1`) is read: its own chain. Inside a chain, what is not
        # an attribute (its head, a call, a subscript) is visited as any node is.
        if not NETWORK:
            self.generic_visit(node)
            return
        if not isinstance(node.ctx, ast.Load):
            self.visit(node.value)
            return
        chain, head = [], node
        while isinstance(head, ast.Attribute):
            chain.append(head.attr)
            head = head.value
        if isinstance(head, ast.Name) and head.id in self.bound:
            self.add(".".join([head.id, *reversed(chain)]), "dotted", self.bound[head.id])
        self.head = True
        self.visit(head)
        self.head = False

    def visit_Name(self, node):
        # An imported name used without a call (passed, compared, asserted): a use of what it names.
        if isinstance(node.ctx, ast.Load) and node.id in self.imported:
            self.add(node.id, "use", self.imported[node.id])
        # For the network, a name an import bound, read on its own (the head of a chain is the chain's).
        if NETWORK and isinstance(node.ctx, ast.Load) and node.id in self.bound and not self.head:
            self.add(f"={node.id}", "bound", self.bound[node.id])
        self.head = False

    def visit_Import(self, node):
        for alias in node.names:
            self.add(alias.name.split(".")[-1], "import", alias.name)
            if NETWORK:
                # What the statement imports (the module named), and, at the module's level, what it binds.
                self.add(f"={alias.name}", "imodule", alias.name)
                if self.scope:
                    head = alias.name.split(".")[0]
                    self.add(f"={alias.asname or head}", "binds", alias.name if alias.asname else head)

    def visit_ImportFrom(self, node):
        module = _resolve(node.module, node.level, self.path)
        for alias in node.names:
            self.add(alias.name, "import", module)
            if not NETWORK:
                continue
            if alias.name == "*":
                self.add(f"={module}.*", "imodule", module)
                if self.scope:
                    self.add("=*", "binds", module)
                continue
            target = f"{module}:{alias.name}" if module else alias.name     # the module by its path, then the name
            self.add(f"={target}", "ifrom", target)
            if self.scope:
                self.add(f"={alias.asname or alias.name}", "binds", target)
        if module:
            self.add(module.split(".")[-1], "import", module)

    def _inner(self, node):
        # A function's, a class's or a lambda's body: not the module's namespace.
        held, self.scope = self.scope, False
        self.generic_visit(node)
        self.scope = held

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = _inner

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            text = node.value
            if KEYLIKE.match(text):
                self.add(text, "string")
            elif ROUTE.match(text):
                self.add(route_of(text), "route")
            elif "\n" in text or " " in text:
                for name in BACKTICK.findall(text):
                    self.add(name.split(".")[-1], "mention")

    def visit_JoinedStr(self, node):
        literal = "".join(v.value if isinstance(v, ast.Constant) and isinstance(v.value, str) else "{}"
                          for v in node.values)
        if ROUTE.match(literal):
            self.add(route_of(literal), "route")
        self.generic_visit(node)


def _imports(tree, path):
    """{local name: absolute module} of a module's imports, for resolving calls."""
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = _resolve(node.module, node.level, path)
            for alias in node.names:
                found[alias.asname or alias.name] = module
        elif isinstance(node, ast.Import):
            # `import a.b` binds `a` to the package `a` (version 6; it was the last `import a.x` read), `import a.b as
            # x` binds `x` to `a.b`.
            for alias in node.names:
                head = alias.name.split(".")[0]
                found[alias.asname or head] = alias.name if alias.asname else head
    return found


def _bindings(tree, path):
    """{local name: what the import binds it to}, as the interpreter binds it: ``import a.b`` binds ``a`` to the
    module ``a``, ``import a.b as x`` binds ``x`` to the module ``a.b``, ``from m import n as k`` binds ``k`` to
    ``m:n`` -- the module ``m`` by its path (a relative one resolved as ``_resolve`` does), then the name ``n`` read on
    it."""
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                head = alias.name.split(".")[0]
                found[alias.asname or head] = alias.name if alias.asname else head
        elif isinstance(node, ast.ImportFrom):
            module = _resolve(node.module, node.level, path)
            for alias in node.names:
                if alias.name != "*":
                    found[alias.asname or alias.name] = f"{module}:{alias.name}" if module else alias.name
    return found


def _refs(nodes, path, imported, bound, scope=False):
    visitor = _Refs(path, imported, bound, scope)
    for node in nodes:
        visitor.visit(node)
    if NETWORK and scope:
        for name in _namespace(nodes):
            visitor.add(f"={name}", "assign")
    return list(visitor.out)


def _namespace(nodes):
    """The names the module's own statements bind other than by import: assignments (plain, annotated, augmented,
    unpacked), the targets of ``for`` and ``with ... as``, functions and classes defined inside a block -- through
    ``if``, ``try``, ``with``, ``for`` and ``while``, never into a function's or a class's body."""
    found = []

    def targets(node):
        if isinstance(node, ast.Name):
            found.append(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for item in node.elts:
                targets(item)
        elif isinstance(node, ast.Starred):
            targets(node.value)

    def walk(statements):
        for node in statements:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                found.append(node.name)
                continue
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    targets(target)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                targets(node.target)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                targets(node.target)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None:
                        targets(item.optional_vars)
            for block in ("body", "orelse", "finalbody"):
                walk(getattr(node, block, []) or [])
            for handler in getattr(node, "handlers", []) or []:
                walk(handler.body)

    walk(nodes)
    return list(dict.fromkeys(found))


def _literal(node):
    """The text of a string literal or f-string (its holes written {}), else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return _written(node.value)
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) and isinstance(v.value, str) else "{}"
                       for v in node.values)
    return None


def _written(text):
    """A string a source spells with half a character alone (an escaped surrogate), as one that can be kept."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _said(nodes):
    """What a subtree says to a person: the strings of what it raises, logs, prints, warns, or answers as an HTTP
    error's detail. A user reports a bug by these words, not by the code's."""
    out = []

    def keep(node):
        text = _literal(node)
        if text and len(text.strip()) >= 6 and text not in out:
            out.append(text.strip())

    for root in nodes:
        for node in ast.walk(root):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                for arg in node.exc.args[:2]:
                    keep(arg)
                for kw in node.exc.keywords:
                    if kw.arg in ("detail", "message", "msg", "reason"):
                        keep(kw.value)
            elif isinstance(node, ast.Call):
                f = node.func
                name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
                if name in LOG_METHODS or name in ("print", "warn", "HTTPException", "JSONResponse"):
                    for arg in node.args[:2]:
                        keep(arg)
                    for kw in node.keywords:
                        if kw.arg in ("detail", "message", "msg", "content"):
                            keep(kw.value)
    return out


def _route_defs(node):
    """The routes a decorated function serves: `@router.get("/api/x/{id}")` -> `/api/x/{}`."""
    found = []
    for deco in getattr(node, "decorator_list", []):
        if isinstance(deco, ast.Call) and deco.args and isinstance(deco.args[0], ast.Constant) \
                and isinstance(deco.args[0].value, str) and deco.args[0].value.startswith("/"):
            route = _written(route_of(deco.args[0].value))
            found.append((route, route, "route"))
    return found


def python_parts(path, lines):
    try:
        tree = ast.parse("\n".join(lines))
    except (SyntaxError, ValueError):
        return None
    imported = _imports(tree, path)
    bound = _bindings(tree, path)
    module = module_name(path)
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

    def start(node):
        """A definition's first line: its decorators, and the comment lines right above them."""
        first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        while first > 1 and lines[first - 2].strip().startswith("#"):
            first -= 1
        return first

    out, run = [], []

    def flush(next_start):
        if not run:
            return
        first = 1 if not out else start(run[0])
        last = next_start - 1
        while last > first and not lines[last - 1].strip():
            last -= 1
        head = not out
        doc = run[0] if head and isinstance(run[0], ast.Expr) and isinstance(getattr(run[0], "value", None),
                                                                              ast.Constant) \
            and isinstance(run[0].value.value, str) else None
        if doc is not None:
            # A module's docstring is a part of its own: it is often the design of the module, and mixed with the
            # imports and constants it says less to a search for how something works.
            out.append(Part("doc", module, 1, doc.end_lineno, defines=[(module.split(".")[-1], module, "module")],
                            refs=_refs([doc], path, imported, bound, scope=True)))
            rest = run[1:]
            if rest:
                first_rest = start(rest[0])
                while last > first_rest and not lines[last - 1].strip():
                    last -= 1
                out.append(Part("module", f"{module}:imports", first_rest, last,
                                refs=_refs(rest, path, imported, bound, scope=True),
                                said=_said(rest)))
            run.clear()
            return
        out.append(Part("module" if head else "code", module if head else f"{module}:{first}", first, last,
                        defines=[(module.split(".")[-1], module, "module")] if head else [],
                        refs=_refs(run, path, imported, bound, scope=True), said=_said(run)))
        run.clear()

    for node in tree.body:
        if isinstance(node, defs):
            flush(start(node))
            if not out and start(node) > 1:     # only comments or blank lines above the first definition
                out.append(Part("module", module, 1, start(node) - 1))
            if isinstance(node, ast.ClassDef):
                methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
                head_end = (start(methods[0]) - 1) if methods else node.end_lineno
                before = [n for n in node.body if n.lineno <= head_end and n not in methods]
                heading = node.bases + node.decorator_list + before
                out.append(Part("class", node.name, start(node), max(start(node), head_end),
                                defines=[(node.name, node.name, "class")],
                                refs=_refs(heading, path, imported, bound), said=_said(heading)))
                # The class body's statements between and after its methods (constants, aliases): their own parts.
                group = []

                def close(until):
                    if group:
                        last = until
                        while last > group[0].lineno and not lines[last - 1].strip():
                            last -= 1
                        out.append(Part("code", f"{node.name}:{group[0].lineno}", group[0].lineno, last,
                                        refs=_refs(group, path, imported, bound), said=_said(group)))
                        group.clear()

                for item in node.body:
                    if item in methods:
                        close(start(item) - 1)
                        out.append(Part("method", f"{node.name}.{item.name}", start(item), item.end_lineno,
                                        defines=[(item.name, f"{node.name}.{item.name}", "method")]
                                        + _route_defs(item), refs=_refs([item], path, imported, bound), said=_said([item])))
                    elif item.lineno > head_end:
                        group.append(item)
                close(node.end_lineno)
            else:
                out.append(Part("function", node.name, start(node), node.end_lineno,
                                defines=[(node.name, node.name, "function")] + _route_defs(node),
                                refs=_refs([node], path, imported, bound), said=_said([node])))
        else:
            run.append(node)
    flush(len(lines) + 1)
    if not out:
        out.append(Part("module", module, 1, max(1, len(lines))))
    # The module's own name is defined once, by its docstring or head, or by its first part when it opens on a
    # definition.
    holder = next((p for p in out if p.kind in ("doc", "module")), out[0])
    if not any(kind == "module" for _n, _q, kind in holder.defines):
        holder.defines.insert(0, (module.split(".")[-1], module, "module"))
    return out + _alone(module, lines, out)


def _alone(module, lines, parts):
    """The lines no part holds that are not blank -- comments a blank line sets apart from what follows --: a short run
    goes with the part it stands just above, a longer one, or one above nothing, is a part of its own."""
    begins = {part.first: part for part in reversed(parts)}
    held = [False] * (len(lines) + 2)
    for part in parts:
        for n in range(part.first, min(part.last, len(lines)) + 1):
            held[n] = True
    out, first = [], None
    for n in range(1, len(lines) + 2):
        if n <= len(lines) and not held[n] and lines[n - 1].strip():
            first = n if first is None else first
        elif first is not None:
            below = next((begins[at] for at in range(n, n + 4) if at in begins), None)
            if below is not None and n - first < MIN_LINES:
                below.first = min(first, below.first)
            else:
                out.append(Part("comment", f"{module}:{first}", first, n - 1))
            first = None
    return out


def fenced(lines):
    """The lines (from 0) inside a Markdown code fence, its marks included; a fence never closed holds nothing."""
    inside, start, mark = set(), None, ""
    for i, line in enumerate(lines):
        found = re.match(r" {0,3}(`{3,}|~{3,})(.*)", line)
        if found is None:
            continue
        run, rest = found.group(1), found.group(2)
        if start is None:
            if run[0] == "~" or "`" not in rest:
                start, mark = i, run
        elif run[0] == mark[0] and len(run) >= len(mark) and not rest.strip():
            inside.update(range(start, i + 1))
            start = None
    return inside


def markdown_parts(path, lines):
    code = fenced(lines)
    heads = [i + 1 for i, line in enumerate(lines) if i not in code and re.match(r"#{1,6} ", line)]
    bounds = ([1] if not heads or heads[0] > 1 else []) + heads
    out, trail = [], []
    for n, first in enumerate(bounds):
        last = (bounds[n + 1] - 1) if n + 1 < len(bounds) else len(lines)
        line = lines[first - 1]
        match = re.match(r"(#{1,6}) (.*)", line)
        if match:
            depth = len(match.group(1))
            trail = trail[:depth - 1] + [match.group(2).strip()]
            symbol = " > ".join(trail)
        else:
            symbol = "(head)"
        text = "\n".join(lines[first - 1:last])
        refs = {}
        for name in BACKTICK.findall(text):
            refs.setdefault((name.split(".")[-1], "mention", ""))
        for route in re.findall(r"/api/[A-Za-z0-9_\-/{}.$:]+", text):
            refs.setdefault((route_of(route), "route", ""))
        out.append(Part("section", symbol, first, last, refs=list(refs)))
    return out


def yaml_parts(path, lines):
    """By top-level key, the comment block just above a key going with it."""
    stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    keys = [i + 1 for i, line in enumerate(lines) if re.match(r"[A-Za-z_][\w\-]*\s*:", line)]
    if not keys:
        return [Part("text", stem, 1, max(1, len(lines)))]
    starts = []
    for k in keys:
        s = k
        while s > 1 and lines[s - 2].startswith("#"):
            s -= 1
        starts.append(s)
    out = []
    if starts[0] > 1:
        out.append(Part("head", stem, 1, starts[0] - 1))
    for n, (s, k) in enumerate(zip(starts, keys)):
        last = (starts[n + 1] - 1) if n + 1 < len(starts) else len(lines)
        while last > k and not lines[last - 1].strip():
            last -= 1
        top = re.match(r"([A-Za-z_][\w\-]*)", lines[k - 1]).group(1)
        defines = {(top, f"{stem}.{top}", "setting"): None}
        for line in lines[k:last]:
            nested = re.match(r"\s+([A-Za-z_][\w\-]*)\s*:", line)
            if nested:
                defines.setdefault((nested.group(1), f"{stem}.{top}.{nested.group(1)}", "setting"))
        out.append(Part("setting", f"{stem}.{top}", s, last, defines=list(defines)))
    return out


DECL = {
    "ts": re.compile(r"^(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:async\s+)?"
                     r"(function\*?|class|interface|type|enum|const|let|var)\s+([A-Za-z_$][\w$]*)"),
    "rust": re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?"
                       r"(fn|struct|enum|trait|impl|mod|type|const|static|macro_rules!)\s*([A-Za-z_][\w]*)?"),
    "go": re.compile(r"^(func|type|const|var)\s+(?:\([^()]*\)\s*)?([A-Za-z_]\w*)?"),
}
# Java, Kotlin, C#: a type, or a member one level in: its modifiers, then `class Name`, `fun name(`, or `Type name(`.
MODIFIERS = {"public", "private", "protected", "internal", "static", "final", "abstract", "sealed", "open", "override",
             "virtual", "async", "synchronized", "default", "native", "partial", "data", "suspend", "inline", "readonly"}
TYPES = {"class", "interface", "enum", "record", "struct", "object"}
MEMBER = re.compile(r"(?<!\w)([A-Za-z_]\w*)\s*\(")


def _java_like(line):
    """(kind, name) of what a line of Java, Kotlin or C# declares at the top or one level in, or None."""
    depth = len(line) - len(line.lstrip())
    if depth > (1 if line.startswith("\t") else 4) or line.rstrip().endswith(";") and "(" not in line:
        return None
    words = line.split("(")[0].split()
    begins = next((n for n, word in enumerate(words) if word not in MODIFIERS and word[0] != "@"), len(words))
    words = words[begins:]
    if len(words) > 1 and words[0] in TYPES:
        return ("type", re.split(r"\W", words[1])[0]) if re.match(r"[A-Za-z_]", words[1]) else None
    found = MEMBER.search(line) if (depth or words[:1] == ["fun"]) and line.rstrip()[-1:] in "{,(=)" and words else None
    if found is None or found.group(1) in KEYWORDS or words[0] in KEYWORDS | {"else", "throw", "var", "val"} \
            or (line.rstrip().endswith(")") and len(words) < 2) or "=" in line[:found.start()] or "." in line[:found.start()].split("<")[0]:
        return None
    return "method", found.group(1)


# A name starts where no name character precedes it, and a brace list stops at the next brace: each run of text is
# read by one attempt, never by one per position inside it (pattern_cost_guard: linear on any input).
CALL = re.compile(r"(?<![\w$])([A-Za-z_$][\w$]*)\s*\(")
SAYS = re.compile(r"(?:throw\s+new\s+\w*Error|console\.(?:error|warn|log)|(?<!\w)toast\w*|alert|panic!|eprintln!|"
                  r"\.expect)\s*\(\s*['\"`]([^'\"`\n]{6,200})['\"`]")
TS_IMPORT = re.compile(r"import\s+(?:type\s+)?\{([^{}]*)\}\s+from\s+['\"]([^'\"]+)['\"]")
STRING = re.compile(r"['\"`]([^'\"`\n]{3,200})['\"`]")
KEYWORDS = {"if", "for", "while", "switch", "catch", "function", "return", "typeof", "await", "new", "match", "fn",
            "Some", "Ok", "Err", "vec", "println", "format", "assert", "assert_eq", "super", "self", "async"}


def _code_said(text):
    return list(dict.fromkeys(m.strip() for m in SAYS.findall(text)))


def _code_refs(text):
    refs = {}
    add = refs.setdefault

    for names, source in TS_IMPORT.findall(text):
        for name in names.split(","):
            name = name.strip().split(" as ")[0].strip()
            if name:
                add((name, "import", source))
    for name in CALL.findall(text):
        if name not in KEYWORDS:
            add((name, "call", ""))
    for literal in STRING.findall(text):
        if ROUTE.match(literal):
            add((route_of(literal), "route", ""))
        elif KEYLIKE.match(literal):
            add((literal, "string", ""))
    return list(refs)


def brace_parts(path, lines, lang):
    """Top-level declarations, each until the next one; for Svelte, the script block's declarations (indented by
    at most one level) and the markup in windows."""
    pattern = DECL.get(lang, DECL["ts"])
    region = range(1, len(lines) + 1)
    markup = []
    if lang == "svelte":
        opens = [i + 1 for i, line in enumerate(lines) if re.match(r"\s*<script\b", line)]
        closes = [i + 1 for i, line in enumerate(lines) if re.match(r"\s*</script>", line)]
        if opens and closes and closes[0] > opens[0]:
            region = range(opens[0] + 1, closes[0])
            if closes[-1] < len(lines):
                markup = [(closes[-1] + 1, len(lines))]
            if opens[0] > 1:
                markup.insert(0, (1, opens[0] - 1))
        else:
            region, markup = range(0), [(1, len(lines))]
    starts = []
    for n in region:
        line = lines[n - 1]
        stripped = line[1:] if lang == "svelte" and line.startswith("\t") else line
        stripped = stripped[2:] if lang == "svelte" and stripped.startswith("  ") else stripped
        if lang == "java":
            found = _java_like(line)
            if found is not None:
                while n - 1 > (starts[-1][0] if starts else 0) and lines[n - 2].strip().startswith(("@", "[")):
                    n -= 1      # its annotations go with it
                starts.append((n, *found))
            continue
        match = pattern.match(stripped)
        if match and stripped == stripped.lstrip():
            starts.append((n, match.group(1), match.group(2) or match.group(1)))
    out = []
    lo, hi = (region.start, region.stop - 1) if len(region) else (1, 0)
    if starts and starts[0][0] > lo:
        text = "\n".join(lines[lo - 1:starts[0][0] - 1])
        out.append(Part("head", path.rsplit("/", 1)[-1], lo, starts[0][0] - 1, refs=_code_refs(text),
                        said=_code_said(text)))
    for n, (first, kind, name) in enumerate(starts):
        last = (starts[n + 1][0] - 1) if n + 1 < len(starts) else hi
        while last > first and not lines[last - 1].strip():
            last -= 1
        text = "\n".join(lines[first - 1:last])
        out.append(Part(kind.rstrip("!*"), name, first, last, defines=[(name, name, kind.rstrip("!*"))],
                        refs=_code_refs(text), said=_code_said(text)))
    if not starts and len(region):
        text = "\n".join(lines[lo - 1:hi])
        out.append(Part("text", path.rsplit("/", 1)[-1], lo, hi, refs=_code_refs(text), said=_code_said(text)))
    for first, last in markup:
        text = "\n".join(lines[first - 1:last])
        out.append(Part("markup", path.rsplit("/", 1)[-1], first, last, refs=_code_refs(text),
                        said=_code_said(text)))
    return _merge_small(out)


SMALL_KINDS = {"let", "const", "var", "type", "static"}


def _merge_small(parts):
    """Runs of short declarations (a Svelte component's `export let` props, a block of constants) as one part of
    at most WINDOW lines: a one-line part is too little to find, and too many to rank."""
    out = []
    for part in parts:
        last = out[-1] if out else None
        small = part.kind in SMALL_KINDS and part.last - part.first < 3
        if small and last is not None and last.kind == "decls" and part.last - last.first < WINDOW \
                and part.first - last.last <= 3:
            last.last = part.last
            last.defines.extend(part.defines)
            last.refs.extend(r for r in part.refs if r not in last.refs)
            last.said.extend(t for t in part.said if t not in last.said)
            last.symbol = f"{last.symbol.split(' +')[0]} +{len(last.defines) - 1}"
        elif small:
            out.append(Part("decls", part.symbol, part.first, part.last, defines=list(part.defines),
                            refs=list(part.refs), said=list(part.said)))
        else:
            out.append(part)
    return out


def _by_size(lines, first, last, most):
    """``first``..``last`` in runs of whole lines of at most ``most`` characters each; a longer line stands alone."""
    out, start, size = [], first, 0
    for n in range(first, last + 1):
        here = len(lines[n - 1]) + 1
        if size and size + here > most:
            out.append((start, n - 1))
            start, size = n, 0
        size += here
    return out + [(start, last)]


def is_prose(line):
    """Whether a line reads as words: not minified code, not a row of data."""
    return line.count(" ") * WORD_ROOM >= len(line)


def _runs(line):
    """A line in runs of at most MAX_CHARS characters, each ended at a sentence's end, else between two words."""
    out, start = [], 0
    while len(line) - start > MAX_CHARS:
        room = line[start:start + MAX_CHARS]
        at = max(room.rfind(end) for end in (". ", "? ", "! ")) + 2
        if at < MAX_CHARS // 2:
            at = room.rfind(" ") + 1
        start_next = start + (at if at >= MAX_CHARS // 2 else MAX_CHARS)
        out.append((start, start_next))
        start = start_next
    return out + [(start, len(line))]


def run_of(kind):
    """(first, last) character of the run of one long line a part is, read from its kind (``text~3@3200-6400``), or
    None: a part is its lines, whole."""
    _name, sep, run = kind.partition("@")
    first, dash, last = run.partition("-")
    return (int(first), int(last)) if sep and dash and first.isdigit() and last.isdigit() else None


def body_of(kind, lines, first, last):
    """The text a part is found by: its lines, or the run of its one long line (``run_of``)."""
    body, run = "\n".join(lines[first - 1:last]), run_of(kind)
    return body if run is None else body[run[0]:run[1]]


def cut(path, lines, plain=False):
    """The parts of a file: by its syntax -- by its lines alone when ``plain`` --, then long units cut into windows,
    empty ones dropped."""
    lang = "text" if plain else language(path)
    units = None
    if lang == "python":
        try:
            units = python_parts(path, lines)
        except RecursionError:
            units = None        # too deep for the parser: cut as plain text below
    elif lang == "markdown":
        units = markdown_parts(path, lines)
    elif lang == "yaml":
        units = yaml_parts(path, lines)
    elif lang in ("ts", "svelte", "rust", "go", "java"):
        units = brace_parts(path, lines, lang)
    if not units:
        units = [Part("text", path.rsplit("/", 1)[-1], 1, max(1, len(lines)))]
    out = []
    for unit in _merge_short(sorted(units, key=lambda u: (u.first, u.last))):
        if unit.last < unit.first:
            continue
        pieces = windows(unit.first, unit.last) if unit.last - unit.first + 1 > MAX_LINES else [(unit.first,
                                                                                                unit.last)]
        most = MAX_CHARS if lang in ("markdown", "text") else MAX_CODE
        pieces = [(*run, "") for a, b in pieces for run in _by_size(lines, a, b, most)]
        if lang in ("markdown", "text"):
            pieces = [(a, b, "" if whole else f"@{start}-{end}") for a, b, _run in pieces
                      for whole in (a != b or len(lines[a - 1]) <= MAX_CHARS or not is_prose(lines[a - 1]),)
                      for start, end in ([(0, 0)] if whole else _runs(lines[a - 1]))]
        for n, (a, b, run) in enumerate(pieces):
            if not any(line.strip() for line in lines[a - 1:b]):
                continue
            # A window carries the messages its own lines hold; the first one the unit's definitions and names.
            here = body_of(run, lines, a, b)
            said = unit.said if len(pieces) == 1 else [t for t in unit.said if t.split("{}")[0][:40] in here]
            out.append(Part(unit.kind if len(pieces) == 1 else f"{unit.kind}~{n + 1}{run}", unit.symbol, a, b,
                            defines=unit.defines if n == 0 else [], refs=unit.refs if n == 0 else [], said=said))
    return out


def _merge_short(units):
    """Runs of short units (under MIN_LINES each, at most 3 lines apart) as one part of at most WINDOW lines, its
    symbol the first one's with how many more it holds; a long unit is never merged."""
    out = []
    for unit in units:
        size = unit.last - unit.first + 1
        last = out[-1] if out else None
        # a component's markup and its script never share a part
        joinable = (last is not None and getattr(last, "_short", False) and size < MIN_LINES
                    and unit.first - last.last <= 3 and unit.last - last.first + 1 <= WINDOW
                    and (unit.kind == "markup") == getattr(last, "_markup", False))
        if joinable:
            last.last = unit.last
            last.defines = list(dict.fromkeys(last.defines + unit.defines))
            last.refs = list(dict.fromkeys(last.refs + unit.refs))
            last.said = list(dict.fromkeys(last.said + unit.said))
            last._count += 1
            last.kind = "group"
            last.symbol = f"{last._first_symbol} +{last._count - 1}"
        else:
            if size < MIN_LINES:
                unit = Part(unit.kind, unit.symbol, unit.first, unit.last, defines=list(unit.defines),
                            refs=list(unit.refs), said=list(unit.said))
                unit._short, unit._count, unit._first_symbol = True, 1, unit.symbol
                unit._markup = unit.kind == "markup"
            out.append(unit)
    return out


def module_doc(path, lines):
    """The first sentence a file opens on (at most 200 characters): a Python module's docstring; the comment a YAML,
    TS, Svelte or Rust file opens with; else ''. What the map says of a file."""
    if language(path) != "python":
        said = []
        for line in lines[:30]:
            text = line.strip()
            if not text:
                if said:
                    break
                continue
            if text.startswith(("#!", "<script", "<style")):
                continue
            marker = next((m for m in ("<!--", "///", "//!", "//", "/**", "/*", "*", "#") if text.startswith(m)), None)
            if marker is None:
                break
            words = text[len(marker):].strip().rstrip("*/").rstrip("-->").strip(" =-")
            if words:
                said.append(words)
        doc = " ".join(said)
    else:
        try:
            doc = _written(ast.get_docstring(ast.parse("\n".join(lines))) or "")
        except (SyntaxError, ValueError, RecursionError):
            return ""
    first = re.split(r"(?<=[.!?])\s", " ".join(doc.split()), maxsplit=1)[0]
    return first[:200]
