"""FASTEXPR: a small parser, printer and toolkit for BRAIN's expression language.

Used to
* validate an expression before spending a simulation on it,
* produce a canonical form so the same idea is never simulated twice,
* list the data fields and operators an alpha uses (pyramids, Power Pool limits, diversity),
* rewrite expressions safely (swap a field, change a window, wrap in a smoother).

Grammar (precedence low → high):
    program  := stmt (';' stmt)* ';'?
    stmt     := NAME '=' expr | expr
    expr     := or ('?' expr ':' expr)?
    or       := and ('||' and)*
    and      := cmp ('&&' cmp)*
    cmp      := add (('<'|'<='|'>'|'>='|'=='|'!=') add)*
    add      := mul (('+'|'-') mul)*
    mul      := unary (('*'|'/'|'^') unary)*
    unary    := ('-'|'+'|'!') unary | atom
    atom     := NUMBER | STRING | NAME | NAME '(' args? ')' | '(' expr ')'
    args     := arg (',' arg)* ; arg := NAME '=' expr | expr
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, replace
from typing import Callable, Iterator, Union

# Grouping "fields" are categorical keys, not data: they don't count toward field totals.
GROUP_NAMES = frozenset({
    "market", "sector", "industry", "subindustry", "country", "exchange", "currency",
})
# Operators that BRAIN doesn't count toward operator limits.
UNCOUNTED_OPERATORS = frozenset({"ts_backfill", "group_backfill"})
CONSTANTS = frozenset({"true", "false", "nan", "NaN", "inf"})


class FxError(ValueError):
    """The expression can't be parsed."""


# ---------------------------------------------------------------- AST

@dataclass(frozen=True)
class Num:
    value: float
    text: str


@dataclass(frozen=True)
class Str:
    value: str


@dataclass(frozen=True)
class Name:
    id: str


@dataclass(frozen=True)
class Call:
    fn: str
    args: tuple["Node", ...] = ()
    kwargs: tuple[tuple[str, "Node"], ...] = ()


@dataclass(frozen=True)
class BinOp:
    op: str
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class Unary:
    op: str
    operand: "Node"


@dataclass(frozen=True)
class Ternary:
    cond: "Node"
    then: "Node"
    other: "Node"


@dataclass(frozen=True)
class Assign:
    name: str
    value: "Node"


@dataclass(frozen=True)
class Program:
    stmts: tuple[Union[Assign, "Node"], ...]

    @property
    def result(self) -> "Node":
        last = self.stmts[-1]
        return last.value if isinstance(last, Assign) else last


Node = Union[Num, Str, Name, Call, BinOp, Unary, Ternary]

# ---------------------------------------------------------------- lexer

_TOKEN = re.compile(r"""
    (?P<ws>\s+|//[^\n]*|/\*.*?\*/)
  | (?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
  | (?P<str>"[^"]*"|'[^']*')
  | (?P<name>[A-Za-z_][A-Za-z0-9_.]*)
  | (?P<op><=|>=|==|!=|&&|\|\||[-+*/^<>!?:(),;=])
""", re.VERBOSE | re.DOTALL)


@dataclass
class Tok:
    kind: str
    text: str
    pos: int


def tokenize(src: str) -> list[Tok]:
    out: list[Tok] = []
    pos = 0
    while pos < len(src):
        m = _TOKEN.match(src, pos)
        if not m:
            raise FxError(f"Unexpected character {src[pos]!r} at {pos}")
        kind = m.lastgroup or ""
        if kind != "ws":
            out.append(Tok(kind, m.group(), pos))
        pos = m.end()
    out.append(Tok("eof", "", pos))
    return out


# ---------------------------------------------------------------- parser

class _Parser:
    def __init__(self, src: str):
        self.toks = tokenize(src)
        self.i = 0

    def peek(self, ahead: int = 0) -> Tok:
        return self.toks[min(self.i + ahead, len(self.toks) - 1)]

    def take(self, text: str | None = None, kind: str | None = None) -> Tok:
        t = self.peek()
        if (text is not None and t.text != text) or (kind is not None and t.kind != kind):
            want = text or kind
            raise FxError(f"Expected {want!r} at {t.pos}, found {t.text or 'end of input'!r}")
        self.i += 1
        return t

    def accept(self, *texts: str) -> Tok | None:
        if self.peek().kind == "op" and self.peek().text in texts:
            return self.take()
        return None

    def program(self) -> Program:
        stmts: list = []
        while self.peek().kind != "eof":
            if self.accept(";"):
                continue
            if self.peek().kind == "name" and self.peek(1).text == "=" and self.peek(2).text != "=":
                name = self.take(kind="name").text
                self.take("=")
                stmts.append(Assign(name, self.expr()))
            else:
                stmts.append(self.expr())
            if self.peek().kind != "eof":
                self.take(";")
        if not stmts:
            raise FxError("Empty expression")
        if isinstance(stmts[-1], Assign):
            # A program ending in an assignment returns that value; make it explicit.
            stmts.append(Name(stmts[-1].name))
        return Program(tuple(stmts))

    def expr(self) -> Node:
        cond = self.or_()
        if self.accept("?"):
            then = self.expr()
            self.take(":")
            return Ternary(cond, then, self.expr())
        return cond

    def _left(self, sub: Callable[[], Node], ops: tuple[str, ...]) -> Node:
        node = sub()
        while (t := self.accept(*ops)):
            node = BinOp(t.text, node, sub())
        return node

    def or_(self) -> Node: return self._left(self.and_, ("||",))
    def and_(self) -> Node: return self._left(self.cmp, ("&&",))
    def cmp(self) -> Node: return self._left(self.add, ("<", "<=", ">", ">=", "==", "!="))
    def add(self) -> Node: return self._left(self.mul, ("+", "-"))
    def mul(self) -> Node: return self._left(self.unary, ("*", "/", "^"))

    def unary(self) -> Node:
        if (t := self.accept("-", "+", "!")):
            operand = self.unary()
            if t.text == "+":
                return operand
            if t.text == "-" and isinstance(operand, Num):
                return Num(-operand.value, "-" + operand.text)
            return Unary(t.text, operand)
        return self.atom()

    def atom(self) -> Node:
        t = self.peek()
        if t.kind == "num":
            self.take()
            return Num(float(t.text), t.text)
        if t.kind == "str":
            self.take()
            return Str(t.text[1:-1])
        if t.kind == "name":
            self.take()
            if self.accept("("):
                args: list[Node] = []
                kwargs: list[tuple[str, Node]] = []
                if not self.accept(")"):
                    while True:
                        if self.peek().kind == "name" and self.peek(1).text == "=" and self.peek(2).text != "=":
                            key = self.take().text
                            self.take("=")
                            kwargs.append((key, self.expr()))
                        else:
                            if kwargs:
                                raise FxError(f"Positional argument after keyword in {t.text}()")
                            args.append(self.expr())
                        if self.accept(")"):
                            break
                        self.take(",")
                return Call(t.text, tuple(args), tuple(kwargs))
            return Name(t.text)
        if self.accept("("):
            node = self.expr()
            self.take(")")
            return node
        raise FxError(f"Unexpected {t.text or 'end of input'!r} at {t.pos}")


def parse(src: str) -> Program:
    return _Parser(src).program()


# ---------------------------------------------------------------- printing

_PREC = {"?": 1, "||": 2, "&&": 3, "<": 4, "<=": 4, ">": 4, ">=": 4, "==": 4, "!=": 4,
         "+": 5, "-": 5, "*": 6, "/": 6, "^": 7}


def _fmt_num(n: Num) -> str:
    v = n.value
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return repr(v)


def to_str(node: Union[Node, Program, Assign], prec: int = 0) -> str:
    """Canonical text: no redundant spaces or parentheses, numbers normalised."""
    if isinstance(node, Program):
        return "; ".join(to_str(s) for s in node.stmts)
    if isinstance(node, Assign):
        return f"{node.name} = {to_str(node.value)}"
    if isinstance(node, Num):
        return _fmt_num(node)
    if isinstance(node, Str):
        return f'"{node.value}"'
    if isinstance(node, Name):
        return node.id
    if isinstance(node, Call):
        parts = [to_str(a) for a in node.args] + [f"{k}={to_str(v)}" for k, v in node.kwargs]
        return f"{node.fn}({', '.join(parts)})"
    if isinstance(node, Unary):
        return f"{node.op}{to_str(node.operand, 8)}"
    if isinstance(node, BinOp):
        p = _PREC[node.op]
        # Left-associative: the right side needs parens at equal precedence.
        s = f"{to_str(node.left, p)} {node.op} {to_str(node.right, p + 1)}"
        return f"({s})" if p < prec else s
    if isinstance(node, Ternary):
        s = f"{to_str(node.cond, 2)} ? {to_str(node.then)} : {to_str(node.other)}"
        return f"({s})" if prec > 1 else s
    raise TypeError(node)


def canonical(src: str) -> str:
    return to_str(parse(src))


def fingerprint(src: str, settings: dict | None = None) -> str:
    """Stable id for (expression, settings): identical ideas collide on purpose."""
    try:
        text = canonical(src)
    except FxError:
        text = " ".join(src.split())
    keys = ("region", "universe", "delay", "decay", "neutralization", "truncation",
            "pasteurization", "nanHandling", "unitHandling", "testPeriod", "maxTrade")
    s = "|".join(f"{k}={settings.get(k)}" for k in keys) if settings else ""
    return hashlib.sha1(f"{text}#{s}".encode()).hexdigest()[:16]


# ---------------------------------------------------------------- analysis

def walk(node) -> Iterator:
    yield node
    if isinstance(node, Program):
        for s in node.stmts:
            yield from walk(s)
    elif isinstance(node, Assign):
        yield from walk(node.value)
    elif isinstance(node, Call):
        for a in node.args:
            yield from walk(a)
        for _, v in node.kwargs:
            yield from walk(v)
    elif isinstance(node, BinOp):
        yield from walk(node.left)
        yield from walk(node.right)
    elif isinstance(node, Unary):
        yield from walk(node.operand)
    elif isinstance(node, Ternary):
        yield from walk(node.cond)
        yield from walk(node.then)
        yield from walk(node.other)


@dataclass
class Summary:
    fields: list[str] = field(default_factory=list)      # data fields, in first-use order
    operators: list[str] = field(default_factory=list)   # function calls, in first-use order
    operator_count: int = 0                             # as BRAIN counts it
    groups: list[str] = field(default_factory=list)
    windows: list[int] = field(default_factory=list)    # integer arguments (lookbacks)


def summarize(src: str | Program) -> Summary:
    prog = parse(src) if isinstance(src, str) else src
    local = {s.name for s in prog.stmts if isinstance(s, Assign)}
    out = Summary()
    for n in walk(prog):
        if isinstance(n, Name):
            if n.id in local or n.id in CONSTANTS:
                continue
            target = out.groups if n.id in GROUP_NAMES else out.fields
            if n.id not in target:
                target.append(n.id)
        elif isinstance(n, Call):
            if n.fn not in out.operators:
                out.operators.append(n.fn)
            if n.fn not in UNCOUNTED_OPERATORS:
                out.operator_count += 1
            for a in n.args[1:]:
                if isinstance(a, Num) and a.value == int(a.value) and 1 < a.value <= 1000:
                    out.windows.append(int(a.value))
        elif isinstance(n, (BinOp, Unary, Ternary)):
            out.operator_count += 1
    return out


# ---------------------------------------------------------------- rewriting

def transform(node, fn: Callable):
    """Bottom-up rewrite: ``fn(node)`` returns a replacement or None to keep it."""
    if isinstance(node, Program):
        new = Program(tuple(transform(s, fn) for s in node.stmts))
    elif isinstance(node, Assign):
        new = Assign(node.name, transform(node.value, fn))
    elif isinstance(node, Call):
        new = Call(node.fn, tuple(transform(a, fn) for a in node.args),
                   tuple((k, transform(v, fn)) for k, v in node.kwargs))
    elif isinstance(node, BinOp):
        new = BinOp(node.op, transform(node.left, fn), transform(node.right, fn))
    elif isinstance(node, Unary):
        new = Unary(node.op, transform(node.operand, fn))
    elif isinstance(node, Ternary):
        new = Ternary(transform(node.cond, fn), transform(node.then, fn), transform(node.other, fn))
    else:
        new = node
    out = fn(new)
    return new if out is None else out


def swap_field(src: str, old: str, new: str) -> str:
    return to_str(transform(parse(src), lambda n: Name(new) if isinstance(n, Name) and n.id == old else None))


def scale_windows(src: str, factor: float, allowed: tuple[int, ...] = (5, 10, 20, 21, 40, 63, 126, 252, 504)) -> str:
    """Move every integer lookback to the nearest round window after scaling (robust, not overfit)."""
    def fix(n):
        if isinstance(n, Call) and n.args and n.fn not in UNCOUNTED_OPERATORS:
            args = list(n.args)
            changed = False
            for i, a in enumerate(args[1:], start=1):
                if isinstance(a, Num) and a.value == int(a.value) and 2 <= a.value <= 1000:
                    target = min(allowed, key=lambda w: abs(w - a.value * factor))
                    args[i] = Num(float(target), str(target))
                    changed = True
            return replace(n, args=tuple(args)) if changed else None
        return None
    return to_str(transform(parse(src), fix))


def replace_call(src: str, old_fn: str, new_fn: str, extra: tuple = ()) -> str:
    """Rename an operator, e.g. scale(x) → rank(x); ``extra`` appends positional args."""
    def fix(n):
        if isinstance(n, Call) and n.fn == old_fn:
            return Call(new_fn, n.args[:1] + tuple(extra), ())
        return None
    return to_str(transform(parse(src), fix))


def wrap(src: str, template: str) -> str:
    """Wrap the program's result: template uses {x}, e.g. 'ts_decay_linear({x}, 10)'.

    Multi-statement programs keep their assignments and wrap only the final value.
    """
    prog = parse(src)
    inner = to_str(prog.result)
    wrapped = parse(template.format(x=inner)).result
    stmts = list(prog.stmts[:-1]) + [wrapped]
    return to_str(Program(tuple(stmts)))


def negate(src: str) -> str:
    prog = parse(src)
    res = prog.result
    neg = res.operand if isinstance(res, Unary) and res.op == "-" else Unary("-", res)
    return to_str(Program(tuple(list(prog.stmts[:-1]) + [neg])))


def is_valid(src: str) -> bool:
    try:
        parse(src)
        return True
    except FxError:
        return False
