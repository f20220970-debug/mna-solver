"""Time-dependent source waveforms, using SPICE argument order."""
import math


def pulse(t, v1, v2, td=0.0, tr=0.0, tf=0.0, pw=float("inf"), per=float("inf")):
    if t < td:
        return v1
    t = (t - td) % per if per != float("inf") else t - td
    if tr and t < tr:
        return v1 + (v2 - v1) * t / tr
    t -= tr
    if t < pw:
        return v2
    t -= pw
    if tf and t < tf:
        return v2 + (v1 - v2) * t / tf
    return v1


def sine(t, vo, va, freq, td=0.0):
    return vo if t < td else vo + va * math.sin(2 * math.pi * freq * (t - td))


def at(element, t: float) -> float:
    if element.wave is None:
        return element.value
    kind, args = element.wave
    return pulse(t, *args) if kind == "PULSE" else sine(t, *args)
