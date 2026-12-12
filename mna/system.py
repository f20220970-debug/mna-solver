"""Assembles and solves the MNA system A x = b.

x holds node voltages first, then one branch current per voltage source
and per inductor. Elements are stamped into COO triplets and converted to
a sparse CSC matrix once per solve, so assembly stays O(elements).
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve

from . import sources

GMIN = 1e-12   # tiny conductance to ground keeps floating nodes solvable
VT = 0.025852  # thermal voltage at 300 K


@dataclass
class Layout:
    node_index: dict[str, int]
    branch_index: dict[str, int]
    size: int


def layout(circuit) -> Layout:
    nodes = {n: i for i, n in enumerate(circuit.nodes)}
    branches = {}
    for e in circuit.elements:
        if e.kind in "VL":
            branches[e.name] = len(nodes) + len(branches)
    return Layout(nodes, branches, len(nodes) + len(branches))


class Stamper:
    def __init__(self, lay: Layout):
        self.lay = lay
        self.rows, self.cols, self.vals = [], [], []
        self.b = np.zeros(lay.size)

    def idx(self, node):
        return None if node == "0" else self.lay.node_index[node]

    def add(self, r, c, v):
        if r is not None and c is not None:
            self.rows.append(r); self.cols.append(c); self.vals.append(v)

    def conductance(self, n1, n2, g):
        a, k = self.idx(n1), self.idx(n2)
        self.add(a, a, g); self.add(k, k, g); self.add(a, k, -g); self.add(k, a, -g)

    def current(self, n1, n2, i):
        """Current i flowing from n1 through the element to n2."""
        a, k = self.idx(n1), self.idx(n2)
        if a is not None:
            self.b[a] -= i
        if k is not None:
            self.b[k] += i

    def branch(self, name, n1, n2, v, r_series=0.0):
        """Voltage-defined branch: v(n1) - v(n2) - r_series * i = v."""
        j, a, k = self.lay.branch_index[name], self.idx(n1), self.idx(n2)
        self.add(a, j, 1); self.add(k, j, -1); self.add(j, a, 1); self.add(j, k, -1)
        if r_series:
            self.add(j, j, -r_series)
        self.b[j] += v

    def matrix(self, dense=False):
        n = self.lay.size
        for i in range(len(self.lay.node_index)):
            self.add(i, i, GMIN)
        a = csc_matrix((self.vals, (self.rows, self.cols)), shape=(n, n))
        return a.toarray() if dense else a


def diode_companion(v, params):
    """Linearised diode at voltage v: conductance and equivalent current."""
    nvt = params.get("n", 1.0) * VT
    v = min(v, 40 * nvt)  # keep exp() finite during early iterations
    e = np.exp(v / nvt)
    i = params["is"] * (e - 1)
    g = params["is"] * e / nvt
    return g, i - g * v


def assemble(circuit, lay, x_guess, t=0.0, h=None, x_prev=None, dense=False):
    """Stamp every element. h=None means a DC solve (C open, L shorted)."""
    s = Stamper(lay)

    def v(node, x):
        return 0.0 if node == "0" else x[lay.node_index[node]]

    for e in circuit.elements:
        if e.kind == "R":
            s.conductance(e.n1, e.n2, 1.0 / e.value)
        elif e.kind == "I":
            s.current(e.n1, e.n2, sources.at(e, t))
        elif e.kind == "V":
            s.branch(e.name, e.n1, e.n2, sources.at(e, t))
        elif e.kind == "C" and h is not None:
            # Backward Euler companion: i = C/h * (v - v_prev)
            g = e.value / h
            s.conductance(e.n1, e.n2, g)
            s.current(e.n1, e.n2, -g * (v(e.n1, x_prev) - v(e.n2, x_prev)))
        elif e.kind == "L":
            if h is None:
                s.branch(e.name, e.n1, e.n2, 0.0)
            else:
                # v = L/h * (i - i_prev)  ->  v - (L/h) i = -(L/h) i_prev
                i_prev = x_prev[lay.branch_index[e.name]]
                s.branch(e.name, e.n1, e.n2, -e.value / h * i_prev, r_series=e.value / h)
        elif e.kind == "D":
            g, ieq = diode_companion(v(e.n1, x_guess) - v(e.n2, x_guess), e.params)
            s.conductance(e.n1, e.n2, g)
            s.current(e.n1, e.n2, ieq)
    return s.matrix(dense), s.b


def solve_linear(a, b):
    return np.linalg.solve(a, b) if isinstance(a, np.ndarray) else spsolve(a, b)
