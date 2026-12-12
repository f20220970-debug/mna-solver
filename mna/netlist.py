"""Parser for a SPICE subset: R, C, L, V, I and D elements, plus .tran and .op.

Supports engineering suffixes (k, meg, m, u, n, p, f), comment lines,
inline comments after ';', '+' continuation lines and PULSE/SIN sources.
"""
import re
from dataclasses import dataclass, field

SUFFIX = {"t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3, "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15}
NUM = re.compile(r"^([-+]?\d*\.?\d+(?:e[-+]?\d+)?)(meg|[tgkmunpf])?[a-z]*$", re.I)
GROUND = {"0", "gnd"}


class ParseError(ValueError):
    def __init__(self, line_no: int, msg: str):
        super().__init__(f"line {line_no}: {msg}")
        self.line_no = line_no


def value(token: str, line_no: int = 0) -> float:
    m = NUM.match(token.strip())
    if not m:
        raise ParseError(line_no, f"bad number '{token}'")
    return float(m.group(1)) * SUFFIX.get((m.group(2) or "").lower(), 1.0)


@dataclass
class Element:
    name: str
    kind: str                 # R C L V I D
    n1: str
    n2: str
    value: float = 0.0
    wave: tuple | None = None  # ("PULSE", args) or ("SIN", args)
    params: dict = field(default_factory=dict)
    line_no: int = 0


@dataclass
class Circuit:
    title: str
    elements: list[Element]
    tran: tuple[float, float] | None = None   # (step, stop)

    @property
    def nodes(self) -> list[str]:
        # dict keeps first-seen order with O(1) membership; a list made
        # this quadratic and it dominated run time on large netlists.
        seen: dict[str, None] = {}
        for e in self.elements:
            for n in (e.n1, e.n2):
                if n not in GROUND:
                    seen.setdefault(n)
        return list(seen)


def _logical_lines(text: str):
    lines = text.splitlines()
    out = []
    for i, raw in enumerate(lines, 1):
        line = raw.split(";")[0].rstrip()
        if line.startswith("+") and out:
            out[-1] = (out[-1][0], out[-1][1] + " " + line[1:].strip())
        else:
            out.append((i, line))
    return out


def parse(text: str) -> Circuit:
    lines = _logical_lines(text)
    title = lines[0][1].strip() if lines else ""
    elements, tran = [], None
    for line_no, line in lines[1:]:
        s = line.strip()
        if not s or s.startswith("*"):
            continue
        low = s.lower()
        if low.startswith(".end"):
            break
        if low.startswith(".tran"):
            parts = s.split()
            if len(parts) < 3:
                raise ParseError(line_no, ".tran needs step and stop time")
            tran = (value(parts[1], line_no), value(parts[2], line_no))
            continue
        if low.startswith("."):
            continue  # .op and unsupported dot-commands are ignored
        tokens = s.replace("(", " ( ").replace(")", " ) ").split()
        name, kind = tokens[0], tokens[0][0].upper()
        if kind not in "RCLVID":
            raise ParseError(line_no, f"unsupported element '{name}'")
        if len(tokens) < 3:
            raise ParseError(line_no, f"{name} needs two nodes")
        n1, n2 = tokens[1].lower(), tokens[2].lower()
        n1, n2 = ("0" if n1 in GROUND else n1), ("0" if n2 in GROUND else n2)
        rest = tokens[3:]
        el = Element(name, kind, n1, n2, line_no=line_no)
        if kind == "D":
            el.params = {"is": 1e-14, "n": 1.0}
            for kv in rest:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    el.params[k.lower()] = value(v, line_no)
        elif kind in "VI" and rest and rest[0].upper() in ("PULSE", "SIN"):
            args = [value(t, line_no) for t in rest if t not in ("(", ")") and t.upper() not in ("PULSE", "SIN")]
            el.wave = (rest[0].upper(), tuple(args))
            el.value = args[0] if args else 0.0
        else:
            if kind in "VI" and rest and rest[0].upper() == "DC":
                rest = rest[1:]
            if not rest:
                raise ParseError(line_no, f"{name} has no value")
            el.value = value(rest[0], line_no)
            if kind in "RCL" and el.value <= 0:
                raise ParseError(line_no, f"{name} must be positive")
        elements.append(el)
    return Circuit(title, elements, tran)
