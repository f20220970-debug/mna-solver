# mna-solver

A circuit simulator written from scratch in Python. It parses a SPICE netlist, builds the Modified Nodal Analysis system as a sparse matrix and solves for DC operating points and transients. Diodes are handled with Newton-Raphson.

```
$ mna run examples/divider_diode.cir
Operating point: Resistor divider into a forward-biased diode  (26 iterations, 15.6 ms)
  V(in) = 5 V
  V(a) = 3.64458 V
  V(b) = 0.662653 V
  I(V1) = -0.00135542 A
```

## What it supports

| Element | Syntax | Model |
|---|---|---|
| Resistor | `R1 a b 10k` | conductance stamp |
| Capacitor | `C1 a b 1u` | open in DC, backward-Euler companion in transient |
| Inductor | `L1 a b 10m` | short in DC, branch current with companion in transient |
| Voltage source | `V1 a 0 DC 5`, `PULSE(...)`, `SIN(...)` | branch current unknown |
| Current source | `I1 a b 2m` | right-hand side stamp |
| Diode | `D1 a k IS=1e-14 N=1` | Shockley equation, linearised each Newton step |

The parser handles engineering suffixes (`k`, `meg`, `u`, `n`, `p`), `+` continuation lines, `;` comments and `GND` as ground. Errors report the line number.

## How it works

- **Layout** (`mna/system.py`). The unknowns are node voltages followed by one branch current per voltage source and inductor.
- **Stamping.** Each element adds its entries as COO triplets, which become one CSC matrix per solve. A 1e-12 S conductance to ground on every node keeps floating nodes solvable.
- **Newton-Raphson** (`mna/analysis.py`). Diodes are replaced by a conductance and a current source linearised at the current guess. No node moves more than 0.2 V per iteration, which keeps the exponential from overflowing.
- **Transient.** The DC operating point gives the initial state. Each time step is then a Newton solve with backward-Euler companions for capacitors and inductors.

## Accuracy

The tests compare against closed-form answers:

- RC step response stays within 2 mV of `1 - exp(-t/RC)` across 5 time constants.
- RL current stays within 50 uA of `V/R (1 - exp(-tR/L))`.
- At the diode's operating point, the resistor current equals the Shockley current to 1e-4 relative.
- Sparse and dense solves agree to 1e-9.

## Performance

`bench/grid.py` solves an N x N resistor grid with a dense and a sparse solver:

| Grid | Unknowns | Dense | Sparse | Speed-up |
|---|---|---|---|---|
| 20x20 | 401 | 10.6 ms | 8.4 ms | 1.3x |
| 40x40 | 1,601 | 118.4 ms | 38.0 ms | 3.1x |
| 60x60 | 3,601 | 659.9 ms | 93.4 ms | 7.1x |
| 80x80 | 6,401 | 3,252 ms | 173.1 ms | 18.8x |

Profiling the first version showed the sparse solve itself took 21 ms on the 60x60 grid, but the whole run took 1,005 ms. Node indexing used list membership, which made layout quadratic. Switching to a dict brought the run down to 93 ms.

## Usage

```bash
pip install -e ".[dev]"
mna run examples/rc_step.cir --csv rc.csv
mna run examples/half_wave_rectifier.cir
python bench/grid.py 20 40 60 80
pytest -q
```

## Limits

There are no MOSFET or BJT models yet, and transients use a fixed time step. Local truncation error control is the next step.
