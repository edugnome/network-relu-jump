"""Mixed loss Hessians at a single ReLU switch.

For a specified boundary use hessian.reference.boundary_blocks. For a switch
on a training segment, events.detection.scan_segment locates the root and
prepare reconstructs its two branches. The package-level measure evaluates
this Point for cross-entropy in reduced coordinates.
"""

# Hidden-layer widths used both in training and in Table 1.
WIDTHS = {"A": (12, 8), "B": (24, 16), "C": (24, 16)}


# Keep the tabulation path independent of PyTorch.
__all__ = ["Point", "prepare", "measure"]


def __getattr__(name: str):
    """Load the numerical API on demand so table generation needs no PyTorch."""
    if name in {"Point", "prepare"}:
        from relu_jump.hessian import compact

        return getattr(compact, name)
    if name == "measure":
        from relu_jump.hessian.meter import measure

        return measure
    raise AttributeError(name)
