import numpy as np
import pytest

from mna import parse
from mna.analysis import operating_point, transient

STEP = "PULSE(0 1 0 1n 1n 1 2)"


def test_divider():
    r = operating_point(parse("d\nV1 in 0 9\nR1 in out 2k\nR2 out 0 1k\n.end"))
    assert float(r.nodes["out"]) == pytest.approx(3.0, rel=1e-9)
    assert float(r.currents["V1"]) == pytest.approx(-3e-3, rel=1e-6)  # GMIN adds ~1e-11 A


def test_current_source_into_resistor():
    r = operating_point(parse("i\nI1 0 a 2m\nR1 a 0 1k\n.end"))
    assert float(r.nodes["a"]) == pytest.approx(2.0, rel=1e-9)


def test_inductor_is_short_in_dc():
    r = operating_point(parse("l\nV1 in 0 1\nR1 in a 100\nL1 a 0 1m\n.end"))
    assert abs(float(r.nodes["a"])) < 1e-9 and float(r.currents["L1"]) == pytest.approx(0.01)


def test_diode_forward_drop_and_kcl():
    r = operating_point(parse("d\nV1 in 0 5\nR1 in a 1k\nD1 a 0 IS=1e-14\n.end"))
    vd = float(r.nodes["a"])
    assert 0.6 < vd < 0.75
    i_r = (5 - vd) / 1e3
    i_d = 1e-14 * (np.exp(vd / 0.025852) - 1)
    assert i_r == pytest.approx(i_d, rel=1e-4)


def test_rc_matches_closed_form():
    r = transient(parse(f"rc\nV1 in 0 {STEP}\nR1 in out 1k\nC1 out 0 1u\n.tran 1u 5m\n.end"))
    expected = 1 - np.exp(-r.time / 1e-3)
    assert np.max(np.abs(r.nodes["out"] - expected)) < 2e-3


def test_rl_current_matches_closed_form():
    r = transient(parse(f"rl\nV1 in 0 {STEP}\nR1 in a 100\nL1 a 0 10m\n.tran 1u 1m\n.end"))
    expected = 0.01 * (1 - np.exp(-r.time / 1e-4))
    assert np.max(np.abs(r.currents["L1"] - expected)) < 5e-5


def test_sparse_and_dense_agree():
    net = parse("d\nV1 in 0 5\nR1 in a 1k\nR2 a b 2.2k\nD1 b 0\nR3 a 0 4.7k\n.end")
    s, d = operating_point(net), operating_point(net, dense=True)
    for n in s.nodes:
        assert float(s.nodes[n]) == pytest.approx(float(d.nodes[n]), rel=1e-9)


def test_floating_node_does_not_crash():
    r = operating_point(parse("f\nV1 in 0 1\nR1 in a 1k\nC1 b 0 1u\n.end"))
    assert np.isfinite(float(r.nodes["b"]))
