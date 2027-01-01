"""Verify AI in physical units without the solver's factors, layout or statistics."""

from . import transfer_check as equations


WIDTHS = dict(AI=336, AIshift=336, AIsym=336, AIsame=336, AIq=192, AIr=144, AIoff=0)


def verify(t, f, z, ac, h, y, blocks, heads):
    """Use the equal-width physical normal equations, pairing each head with its own rows."""
    if (set(blocks) != set(WIDTHS) or set(heads) != set(WIDTHS)
            or tuple(WIDTHS.values()) != tuple(equations.WIDTHS.values())):
        raise ValueError("Incomplete AI replay or invalid observation layout")
    slots = dict(zip(equations.WIDTHS, WIDTHS, strict=True))
    inputs = {k: blocks[v] for k, v in slots.items()}
    paths = {k: heads[v] for k, v in slots.items()}
    return equations.verify(t, f, z, ac, h, y, inputs, paths)
