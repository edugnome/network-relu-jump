"""Exact per-entry admission and the diagnostics derived from that decision."""

import sys
from fractions import Fraction

import pytest
import torch
from block_cases import fp

from relu_jump.diagnostics.error_budget import snapshot
from relu_jump.experiments.paired import _guard
from relu_jump.hessian.numeric import BackwardBranch, NumericalUnresolved


def _branch(active=True):
    """Construct a branch whose only possible live path is its second neuron."""
    mask = torch.tensor([False, active])
    weights = fp([[100, 1], [3, -3]])
    readout = fp([[100, 2, 0], [100, 1, 0]])
    return BackwardBranch(fp([2]), fp([1]), weights, readout, mask)


def _derivatives(scale):
    """Supply logits, class gradient, and identity curvature at a chosen scale."""
    return fp([scale, 0]), fp([1, -2]), fp([[1, 0], [0, 1]])


def test_exact_budget_for_a_single_path():
    """A single live path yields exact sensitivities, mass, and admission ratio."""
    budget = _branch().check(*_derivatives(2))
    assert budget is not None

    assert budget.live == (1,)
    assert budget.u == 12 and budget.v == 2
    assert budget.remainder == 8 and budget.curvature == 30

    assert budget.mass == 48
    assert budget.ratio == Fraction(84 * 48 * 10**11, 2**53 - 84)


def test_gradient_only_omits_curvature_sensitivity():
    """Omitting loss curvature removes its sensitivity term from the budget."""
    z, p, _ = _derivatives(64)
    budget = _branch().check(z, p, None)
    assert budget is not None

    assert budget.mass == 64 * 2 * 2
    assert budget.curvature is None


def test_refusal_exposes_the_failing_branch_even_through_a_cause():
    """A wrapped arithmetic refusal retains its exact failing-branch diagnostics."""
    with pytest.raises(NumericalUnresolved) as failure:
        _branch().check(*_derivatives(64))

    exc = failure.value
    assert type(exc) is NumericalUnresolved
    assert exc.budget is not None
    assert exc.budget.mass == 64 * 12 * 2

    wrapped = NumericalUnresolved("prediction")
    wrapped.__cause__ = exc.with_traceback(None)
    guard = _guard(wrapped, 1)
    ratio = Fraction(84 * 64 * 12 * 2 * 10**11, 2**53 - 84)

    assert guard["dominant_terms"] == guard["above_budget_terms"] == ["ZUV"]
    assert guard["budget_ratio_exact"] == str(ratio)
    assert guard["switch_active"] is True
    assert _guard(NumericalUnresolved(str(exc)), 1) is None


@pytest.mark.parametrize("scale", [2, 64])
def test_diagnostic_preserves_the_profiler_and_decision(monkeypatch, scale):
    """Snapshots preserve the caller's profiler and exact admission decision."""

    def forbid(_):
        """Fail if a diagnostic attempts to replace the caller's profiling hook."""
        pytest.fail("replaced the caller's profiler")

    monkeypatch.setattr(sys, "setprofile", forbid)
    row, ratio = snapshot(_branch(), *_derivatives(scale))
    assert ratio == Fraction(84 * scale * 24 * 10**11, 2**53 - 84)
    assert row["live"] == 1 and row["d"] == 84
    assert bool(row["reason"]) == (ratio > 1)


def test_empty_branch_and_unrelated_numerical_refusal():
    """Empty branches pass without hiding unrelated derivative-domain failures."""
    empty = _branch(active=False)
    row, ratio = snapshot(empty, *_derivatives(64))
    assert ratio == 0 and row["dominant"] == "empty"
    assert row["live"] == 0 and row["reason"] is None

    logits, p, curvature = _derivatives(2)
    with pytest.raises(NumericalUnresolved, match="exponent domain"):
        snapshot(empty, logits, p * 2**128.0, curvature)


def test_zero_curvature_still_has_absolute_sensitivity():
    """The budget includes Jacobian-product sensitivity at zero curvature."""
    z, p, k = _derivatives(64)
    row, ratio = snapshot(_branch(), z, p, torch.zeros_like(k))

    assert row["C"] == 0 and row["S_source"] == "UV"
    assert ratio == Fraction(84 * 64 * 24 * 10**11, 2**53 - 84)
    assert ratio > 1 and 1 not in row["pass"]


def test_tied_ranks_and_interpolated_quantiles():
    """Ties share average ranks and quantiles interpolate ordered observations."""
    from relu_jump.diagnostics.summarize_budget import quant, ranks

    assert ranks([2, 1, 2, 5]) == [2.5, 1, 2.5, 4]
    assert quant([4, 1, 2], 0.75) == 3
    assert quant([], 0.5) is None


def test_summary_counts_empty_branches_as_passing():
    """Cause summaries count empty branches as passing sensitivity controls."""
    from relu_jump.diagnostics.summarize_budget import causes

    empty, _ = snapshot(_branch(False), *_derivatives(2))
    failed, _ = snapshot(_branch(), *_derivatives(64))
    rows = [dict(seed=1, active=empty, first_failure=None)]
    rows.append(dict(seed=2, active=failed, first_failure="active"))

    report = causes(rows, "digits", "all", "active")
    assert report["pass_side"] == 1
    assert report["pass_without_ZS"] == report["pass_if_Z1"] == 2
    assert report["fail_with_S_only"] == report["fail_with_PC_only"] == 0
