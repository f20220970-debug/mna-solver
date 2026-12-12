"""DC operating point (Newton-Raphson) and fixed-step transient analysis."""
from dataclasses import dataclass

import numpy as np

from .system import assemble, layout, solve_linear


class ConvergenceError(RuntimeError):
    pass


@dataclass
class Result:
    nodes: dict[str, np.ndarray]      # node -> voltage (scalar array for DC)
    currents: dict[str, np.ndarray]   # V/L element -> branch current
    time: np.ndarray | None = None
    iterations: int = 0


def _newton(circuit, lay, x0, t=0.0, h=None, x_prev=None, dense=False, max_iter=100, vtol=1e-9):
    nonlinear = any(e.kind == "D" for e in circuit.elements)
    x = x0.copy()
    for it in range(1, max_iter + 1):
        a, b = assemble(circuit, lay, x, t, h, x_prev, dense)
        x_new = solve_linear(a, b)
        if not nonlinear:
            return x_new, it
        dx = x_new - x
        # Damping: no node moves more than 0.2 V per iteration, which stops
        # the diode exponential from overshooting into overflow.
        step = np.clip(dx, -0.2, 0.2)
        x = x + step
        if np.max(np.abs(dx)) < vtol:
            return x, it
    raise ConvergenceError(f"Newton-Raphson did not converge in {max_iter} iterations")


def _split(lay, x):
    nodes = {n: np.asarray(x[..., i]) for n, i in lay.node_index.items()}
    currents = {n: np.asarray(x[..., j]) for n, j in lay.branch_index.items()}
    return nodes, currents


def operating_point(circuit, dense=False) -> Result:
    lay = layout(circuit)
    x, it = _newton(circuit, lay, np.zeros(lay.size), dense=dense)
    nodes, currents = _split(lay, x)
    return Result(nodes, currents, iterations=it)


def transient(circuit, step=None, stop=None, dense=False) -> Result:
    if step is None or stop is None:
        if circuit.tran is None:
            raise ValueError("no .tran card and no step/stop given")
        step, stop = circuit.tran
    lay = layout(circuit)
    x, _ = _newton(circuit, lay, np.zeros(lay.size), dense=dense)
    n_steps = int(round(stop / step))
    out = np.empty((n_steps + 1, lay.size))
    out[0] = x
    total_it = 0
    for k in range(1, n_steps + 1):
        x, it = _newton(circuit, lay, x, t=k * step, h=step, x_prev=x, dense=dense)
        out[k] = x
        total_it += it
    nodes, currents = _split(lay, out)
    return Result(nodes, currents, np.linspace(0, n_steps * step, n_steps + 1), total_it)
