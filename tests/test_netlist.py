import pytest

from mna.netlist import ParseError, parse, value


@pytest.mark.parametrize("tok,expected", [("10k", 1e4), ("4.7meg", 4.7e6), ("1u", 1e-6), ("2.2nF", 2.2e-9), ("1e-3", 1e-3), ("5", 5.0)])
def test_suffixes(tok, expected):
    assert value(tok) == pytest.approx(expected)


def test_continuation_and_inline_comment():
    c = parse("t\nV1 a 0 PULSE(0 1 0\n+ 1n 1n 5u 10u) ; clock\nR1 a 0 1k\n.end")
    assert c.elements[0].wave[0] == "PULSE" and len(c.elements[0].wave[1]) == 7


def test_ground_aliases():
    c = parse("t\nR1 a GND 1k\nR2 a 0 1k\n.end")
    assert c.nodes == ["a"]


def test_errors_carry_line_numbers():
    with pytest.raises(ParseError, match="line 3"):
        parse("t\nR1 a 0 1k\nQ1 a b c\n.end")
    with pytest.raises(ParseError, match="must be positive"):
        parse("t\nR1 a 0 -5\n.end")
