"""Verify AH in physical units without the solver's factors, layout or statistics."""

from . import transfer_check as equations


WIDTHS = dict(AH=336, AHrev=336, AHjump=336, AHsame=336, AHq=192, AHr=144, AHoff=0)


def verify(t, f, z, ac, h, y, blocks, heads):
    """Use the equal-width physical normal equations, pairing each head with its own rows."""
    if (set(blocks) != set(WIDTHS) or set(heads) != set(WIDTHS)
            or tuple(WIDTHS.values()) != tuple(equations.WIDTHS.values())):
        raise ValueError("Incomplete AH replay or invalid observation layout")
    slots = dict(zip(equations.WIDTHS, WIDTHS, strict=True))
    inputs = {k: blocks[v] for k, v in slots.items()}
    paths = {k: heads[v] for k, v in slots.items()}
    return equations.verify(t, f, z, ac, h, y, inputs, paths)
