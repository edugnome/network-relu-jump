"""Independent checks of the physical response and control quantiles."""

import pytest
import torch
from block_cases import fp

from relu_jump.diagnostics import check_responses as responses


def _crossing():
    """Build an exact midpoint switch with two active first-layer units."""
    row = dict(k=2, neuron=0, root_f64_hex=(0.5).hex())
    row.update(root_center="1/2", root_side=0, root_radical="0")
    u = fp([[0, 1], [0, 1]])
    head = fp([[1, 0], [0, 0]])

    left = (u, fp([[-3, 0, 2.5]]), head, None)
    right = (u, fp([[-1, 0, 1.5]]), head, None)
    return row, left, right


def test_response_coefficients_are_fp64_even_with_float32_default():
    """Physical response coefficients stay in FP64 despite the default dtype."""
    row, left, right = _crossing()
    x = fp([0])
    norms = responses.ad_response(x, 1, left, right, row)
    assert norms == pytest.approx({"a": 0.5, "b": 0.5, "e": 1})

    h, j, active, alpha, w, a, b = responses.physical(x, 1, left, right, row)
    assert all(value.dtype == torch.float64 for value in (h, w, a, b))
    assert j == 0 and active == [0, 1] and alpha == 0.5
    torch.testing.assert_close(a, fp([-0.5, 0]))
    torch.testing.assert_close(b, fp([0]))


def test_quantile_mismatch_fails_the_control():
    """Control quantile validation rejects a perturbed median."""
    sample = fp([1, 2, 3])
    record = dict(n=3, q05=1.1, q50=2.0, q95=2.9, below=1, below_eta=0)
    ref = {"control": {"other": record}, "R": 2.0}
    groups = {"other": [sample]}

    error, counts = responses.check_samples(ref, groups, 1.0)
    assert error < 1e-14 and counts["other"] == 0
    record["q50"] += 1e-7
    with pytest.raises(AssertionError, match="q50"):
        responses.check_samples(ref, groups, 1.0)
