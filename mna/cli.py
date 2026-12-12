"""mna run circuit.cir [--csv out.csv] [--dense]"""
import argparse
import csv
import sys
import time
from pathlib import Path

from .analysis import ConvergenceError, operating_point, transient
from .netlist import ParseError, parse


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mna")
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="solve a netlist")
    run.add_argument("netlist")
    run.add_argument("--csv", help="write transient waveforms to this file")
    run.add_argument("--dense", action="store_true", help="use a dense solver (for comparison)")
    args = ap.parse_args(argv)

    try:
        circuit = parse(Path(args.netlist).read_text(encoding="utf-8"))
    except ParseError as e:
        print(f"{args.netlist}: {e}", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    try:
        res = transient(circuit, dense=args.dense) if circuit.tran else operating_point(circuit, dense=args.dense)
    except ConvergenceError as e:
        print(f"{args.netlist}: {e}", file=sys.stderr)
        return 3
    ms = 1000 * (time.perf_counter() - t0)

    if res.time is None:
        print(f"Operating point: {circuit.title}  ({res.iterations} iterations, {ms:.1f} ms)")
        for n, v in res.nodes.items():
            print(f"  V({n}) = {float(v):.6g} V")
        for n, i in res.currents.items():
            print(f"  I({n}) = {float(i):.6g} A")
        return 0

    print(f"Transient: {circuit.title}  ({len(res.time)} points, {res.iterations} Newton iterations, {ms:.1f} ms)")
    for n, v in res.nodes.items():
        print(f"  V({n}) final = {v[-1]:.6g} V, max = {v.max():.6g} V")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time"] + [f"V({n})" for n in res.nodes] + [f"I({n})" for n in res.currents])
            for k, t in enumerate(res.time):
                w.writerow([t] + [v[k] for v in res.nodes.values()] + [i[k] for i in res.currents.values()])
        print(f"  wrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
