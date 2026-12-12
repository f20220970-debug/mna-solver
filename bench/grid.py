"""Dense vs sparse solve time on an N x N resistor grid driven at one corner.

An N x N grid has N^2 nodes but only about 4 neighbours per node, so the
MNA matrix is more than 99% zeros once N passes 20. That is the case
sparse LU is built for.

    python bench/grid.py 10 20 40 60
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mna.netlist import parse  # noqa: E402
from mna.analysis import operating_point  # noqa: E402


def grid_netlist(n: int) -> str:
    lines = [f"{n}x{n} resistor grid", "V1 n0_0 0 1"]
    k = 0
    for r in range(n):
        for c in range(n):
            if c + 1 < n:
                lines.append(f"R{k} n{r}_{c} n{r}_{c + 1} 1k"); k += 1
            if r + 1 < n:
                lines.append(f"R{k} n{r}_{c} n{r + 1}_{c} 1k"); k += 1
    lines.append(f"Rload n{n - 1}_{n - 1} 0 1k")
    return "\n".join(lines + [".end"])


def timed(fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t)
    return 1000 * best


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [10, 20, 40, 60]
    print(f"{'grid':>8} {'unknowns':>9} {'dense ms':>10} {'sparse ms':>10} {'speed-up':>9}")
    for n in sizes:
        c = parse(grid_netlist(n))
        d = timed(lambda: operating_point(c, dense=True))
        s = timed(lambda: operating_point(c))
        print(f"{n:>4}x{n:<3} {n * n + 1:>9} {d:>10.1f} {s:>10.1f} {d / s:>8.1f}x")
