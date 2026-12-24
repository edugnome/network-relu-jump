"""Independent checks of physical projections, response bounds and controls."""

import unittest
from decimal import Decimal as D
from unittest import mock

import torch

from relu_jump.directions import comparisons, response
from relu_jump.directions import projection as p


def mat(vals):
    """Represent the direction fixture in double precision."""
    return torch.tensor(vals, dtype=torch.float64)


def crossing():
    """Build endpoint weights with one second-layer switch at the midpoint."""
    left = {"U": mat([[0.0, 1.0]]), "V": mat([[0.5, -2.0]])}
    left["A"] = mat([[0.0, 0.0], [1.0, 0.0]])
    right = {**left, "U": mat([[0.0, 3.0]]), "V": mat([[1.5, -2.0]])}
    return left, right


def compact_blocks(label=0):
    """Provide analytic signed jumps and duplicate them as exact CE bounds."""
    probability = 0.5
    contrast = probability - label
    rho = mat([0.75, 1.0]).norm().item()
    residual = mat([[contrast * rho, 0]])

    curvature = probability * (1 - probability)
    gauss = mat([[curvature * 2 * rho, curvature * rho]])
    blocks = {"residual": residual, "delta_g": gauss}
    blocks["delta_h"] = residual + gauss

    return {
        prefix + key: value
        for key, value in blocks.items()
        for prefix in ("", "ce_lo.", "ce_hi.")
    }


class DirectionTest(unittest.TestCase):
    """Physical directions retain scale, orientation and certified response bounds."""

    def test_projection_not_row_normalized(self):
        """Projection scales linearly with each first-layer update row."""
        x = mat([0.75])
        du = mat([[3.0, 4.0], [-2.0, 1.5]])

        self.assertTrue(torch.equal(p.project(du, x), mat([5.0, 0.0])))
        self.assertLess(p.project(du, x).norm(), du.norm())

        self.assertTrue(torch.equal(p.project(4 * du, x), 4 * p.project(du, x)))

    def test_aligned_vs_coordinate_and_reversing_one_vector(self):
        """Aligned norms exceed coordinate probes and reversed vectors flip signs."""
        x = mat([0.75])
        E = mat([[1.0, 1.0], [1.0, 1.0]])
        op, q, ratio_ = p.aligned(E, x)
        self.assertAlmostEqual(op, 2.0)

        self.assertAlmostEqual(q, 2.0)
        self.assertAlmostEqual(ratio_, 1.0)
        self.assertLess(E.abs().max().item() * 0.8, op)
        probe, v = mat([1.0, -2.0]), mat([3.0, -1.0])

        self.assertEqual(float((-probe) @ E @ v), -float(probe @ E @ v))
        self.assertEqual(p.aligned(torch.zeros_like(E), x)[2], None)

    def test_cancellation_and_status(self):
        """Interval arithmetic preserves tiny signs and distinguishes ratio failures."""
        ar = p._Arithmetic()
        tiny = p.fixed(1e-30)
        self.assertEqual(float(1 + 1e-30) - 1, 0.0)

        actual = p.enclosure(
            ar, [p.fixed(-2.0)], [p.fixed(3.0)], mat([[1e-30]]), mat([[1e-30]])
        )
        self.assertEqual(p.sign(actual), "negative")

        self.assertEqual(p.sign((D("-1e-30"), D("1e-30"))), "indeterminate")
        self.assertEqual(p.sign(p.fixed(0.0)), "exact_zero")
        self.assertEqual(
            p.ratio(ar, tiny, p.fixed(0.0))[1], "undefined_zero_denominator"
        )

        self.assertEqual(
            p.ratio(ar, tiny, (D(0), D("1e-100")))[1], "unresolved_denominator"
        )
        self.assertEqual(p.ratio(ar, tiny, tiny), ((1.0, 1.0), "resolved"))

        self.assertTrue(p.source("checked_fp64"))
        self.assertFalse(p.source("ce_interval_fallback"))
        with self.assertRaises(ValueError):
            p.source("raw_ad")

    def test_actual_native_and_trajectory_reversal(self):
        """Native bounds retain jump orientation when endpoint order is reversed."""
        a, b = crossing()
        x, tm = mat([0.75]), {"rational": "1/2"}
        arc = compact_blocks()

        for left, right, gate in [(a, b, False), (b, a, True)]:
            out = p.analyze(
                x, left, right, tm, dict(u_mask=[True], left_v=[gate]), 0, 0, arc
            )

            for tag, val in [("e", 1.0), ("h", 2.0), ("g", 1.0)]:
                self.assertAlmostEqual(out[tag], val)
                self.assertLessEqual(out[tag + "_ce_lo"], val)
                self.assertGreaterEqual(out[tag + "_ce_hi"], val)

                self.assertLessEqual(out[tag + "_native_lo"], val)
                self.assertGreaterEqual(out[tag + "_native_hi"], val)
            self.assertAlmostEqual(out["fraction"], 0.8)

        out = p.analyze(
            x, a, b, tm, dict(u_mask=[True], left_v=[False]), 0, 1, compact_blocks(1)
        )
        self.assertEqual(out["e_sign"], "negative")

        self.assertEqual(out["h_sign"], "exact_zero")
        self.assertAlmostEqual(out["fraction"], 0.8)

    def test_covariance_keeps_probability_product_before_differences(self):
        """Covariance multiplies class probabilities before accumulating differences."""
        ar = mock.Mock(wraps=p._Arithmetic())
        probabilities = [p.fixed(0.25), p.fixed(0.75)]
        a, b = [p.fixed(1.0), p.fixed(2.0)], [p.fixed(3.0), p.fixed(4.0)]
        p._covariance(ar, probabilities, a, b)

        arithmetic = [c for c in ar.method_calls if c[0] in ("add", "mul")]
        self.assertEqual(arithmetic[0], mock.call.mul(*probabilities))

    def test_two_active_units_and_fixed_skip_preserve_native_response(self):
        """Extra active units and a fixed skip preserve native response enclosures."""
        a, b = crossing()
        a["U"], b["U"] = mat([[0, 1], [0, 2]]), mat([[0, 3], [0, 2]])
        a["V"], b["V"] = mat([[0.5, 0, -2]]), mat([[1.5, 0, -2]])
        a["R"] = b["R"] = mat([[0.25], [0.25]])

        ar = p._Arithmetic()
        x, tm = mat([0.75]), {"rational": "1/2"}
        masks = dict(u_mask=[True, True], left_v=[False])
        result = p.native(ar, x, a, b, tm, masks, 0, 0)

        for tag, expected in (("e", 1), ("g", 1), ("h", 2)):
            lo, hi = result[tag]
            self.assertLessEqual(lo, D(expected))
            self.assertGreaterEqual(hi, D(expected))

    def test_matched_controls_preserve_geometry_and_gauss_response(self):
        """Matched controls preserve norms, normal components and row Gauss response."""
        d = mat([2, 1, -3, 4, 2, -1])
        axis, sl = mat([0.6, 0.8, 0]), slice(0, 3)
        z = mat([[1, 2, 3, 4, 5, 6], [-2, 3, 1, 1, -4, 2]])
        normal, row, radius, row_radius = comparisons.matched(z, d, axis, sl)

        for directions in (normal, row):
            torch.testing.assert_close(directions.norm(dim=1), d.norm().expand(2))
            torch.testing.assert_close(
                directions[:, sl] @ axis, (d[sl] @ axis).expand(2)
            )

        torch.testing.assert_close(row[:, 3:], d[3:].expand(2, -1))
        torch.testing.assert_close(row[:, sl].norm(dim=1), d[sl].norm().expand(2))

        normal_squared = float((d[sl] @ axis).square())
        self.assertAlmostEqual(radius**2, float(d.square().sum()) - normal_squared)
        self.assertAlmostEqual(
            row_radius**2, float(d[sl].square().sum()) - normal_squared
        )

        G = mat([[0.6, 0.8, 0, 2, 3, 4]])
        torch.testing.assert_close(row @ G.T, (d @ G.T).expand(2, -1))
        self.assertFalse(torch.allclose(normal[:, 3:], d[3:].expand(2, -1)))

    def test_response_is_vector_norm_not_scalar_projection(self):
        """Response uses the image vector norm and rejects uncertain denominators."""
        left, right = mat([[0, 0]]), mat([[1, 0]])
        block = mat([[3, 0], [4, 0]])

        intervals = {
            name: (block, block) for name in ("delta_h", "delta_g", "residual")
        }
        norms = response.compute(left, right, intervals)

        self.assertEqual(norms, {name: (5.0, 5.0) for name in "abe"})
        self.assertEqual(response.quotient(norms["e"], norms["a"]), (1.0, 1.0, 1.0))

        failures = [((0, 0), "zero denominator"), ((0, 1), "may be zero")]
        for denominator, message in failures:
            with self.assertRaisesRegex(ValueError, message):
                response.quotient((1, 1), denominator)

    def test_other_steps_keep_order_and_observed_length(self):
        """Only the crossing step is omitted; both bias and weight increments count."""
        states = [(None, mat([[i, i * i]])) for i in range(65)]
        steps = comparisons.window_steps(states)
        blocks = {"M": (torch.eye(2, dtype=steps.dtype), 0.0)}
        blocks["E"] = (mat([[0, 1]]), 0.0)

        for index in (0, 29, 63):
            values, _, _, norms, _, _ = comparisons.other_steps(blocks, steps, index)
            torch.testing.assert_close(norms, steps[index].norm().expand(63))

            slopes = mat([2 * i + 1 for i in range(64) if i != index])
            torch.testing.assert_close(values, slopes / (1 + slopes.square()).sqrt())

        states[-1] = states[-2]
        with self.assertRaisesRegex(ValueError, "nonzero"):
            comparisons.window_steps(states)

    def test_control_images_enclose_direct_response_and_reject_zero(self):
        """Control image bounds enclose direct norms and reject zero directions."""
        B = {"M": (mat([[3, 0], [0, 4]]), 0.1)}
        B["E"] = (mat([[1, 0], [0, 2]]), 0.05)
        directions = mat([[1, 2], [-3, 1]])
        ratio, lo, hi, h, e, _ = comparisons.images(B, directions)

        torch.testing.assert_close(h, (directions @ B["M"][0].T).norm(dim=1))
        torch.testing.assert_close(e, (directions @ B["E"][0].T).norm(dim=1))
        self.assertTrue(bool(((lo <= ratio) & (ratio <= hi)).all()))
        with self.assertRaisesRegex(AssertionError, "unresolved control denominator"):
            comparisons.images(B, torch.zeros_like(directions))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    unittest.main(verbosity=2)
