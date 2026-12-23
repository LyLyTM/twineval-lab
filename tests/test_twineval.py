import unittest
from fractions import Fraction as F

from twineval.core import (
    filter_precision,
    kendall_tau,
    mean_task_r,
    pairwise_inversion,
    pearson_r2_signed,
    permutation_census,
    pooled_offset_example,
    pooled_offset_lost,
    range_restriction_r2,
    selection_census,
    simpson_census,
    spearman_rho2_signed,
    swap_top_two,
)

NOISE = {F(-10): F(1, 4), F(0): F(1, 2), F(10): F(1, 4)}


class TestPrimitives(unittest.TestCase):
    def test_perfect_and_reversed(self):
        x = [F(v) for v in (10, 20, 30, 40, 50)]
        self.assertEqual(pearson_r2_signed(x, x), F(1))
        self.assertEqual(pearson_r2_signed(x, list(reversed(x))), F(-1))
        self.assertEqual(kendall_tau(x, list(reversed(x))), F(-1))

    def test_affine_invariance(self):
        # The root of the Simpson problem: per-task r cannot see scale/offset.
        x = [F(v) for v in (20, 24, 30, 38, 40)]
        for a in (F(1, 2), F(1), F(2), F(3)):
            for b in (F(-20), F(0), F(20)):
                self.assertEqual(
                    pearson_r2_signed(x, [a * v + b for v in x]), F(1))

    def test_spearman_swap_top_two(self):
        x = [F(v) for v in (10, 20, 30, 40, 50)]
        y = [F(v) for v in (10, 20, 30, 50, 40)]
        self.assertEqual(spearman_rho2_signed(x, y), F(81, 100))  # rho = 0.9


class TestPermutationCensus(unittest.TestCase):
    def test_equal_spacing(self):
        c = permutation_census((10, 20, 30, 40, 50))
        self.assertEqual(c["total"], 120)
        self.assertEqual(c["top1"], F(1, 5))
        self.assertEqual(c["exact"], F(1, 120))
        self.assertEqual(c["mean_tau"], F(0))
        self.assertEqual(c["cond"][F(1, 2)]["n"], 27)
        self.assertEqual(c["cond"][F(1, 2)]["top1"], F(13, 27))
        self.assertEqual(c["cond"][F(2, 3)]["n"], 14)
        self.assertEqual(c["cond"][F(2, 3)]["top1"], F(9, 14))
        self.assertEqual(c["cond"][F(4, 5)]["n"], 8)
        self.assertEqual(c["cond"][F(4, 5)]["top1"], F(5, 8))
        self.assertEqual(c["cond"][F(4, 5)]["exact"], F(1, 8))

    def test_scale_invariance_of_census(self):
        # Equally spaced scores: census depends only on spacing pattern.
        a = permutation_census((10, 20, 30, 40, 50))
        b = permutation_census((40, 42, 44, 46, 48))
        self.assertEqual(a["cond"], b["cond"])

    def test_runaway_policy(self):
        # One outlier: r >= 0.8 in 24/120 permutations and top-1 always
        # right -- r certifies the outlier, the other four can be in any
        # order (exact order still only 1/24 of those).
        c = permutation_census((10, 12, 14, 16, 60))
        s = c["cond"][F(4, 5)]
        self.assertEqual(s["n"], 24)
        self.assertEqual(s["top1"], F(1))
        self.assertEqual(s["exact"], F(1, 24))

    def test_swap_top_two_prices(self):
        self.assertEqual(swap_top_two(5), (F(81, 100), F(4, 5)))   # r = 0.9
        self.assertEqual(swap_top_two(3), (F(1, 4), F(1, 3)))
        self.assertEqual(swap_top_two(4), (F(16, 25), F(2, 3)))    # r = 0.8
        r2_20, tau_20 = swap_top_two(20)
        self.assertGreater(r2_20, F(99, 100))  # r > 0.995, top still wrong
        self.assertEqual(tau_20, F(94, 95))


class TestSimpson(unittest.TestCase):
    def test_census(self):
        c = simpson_census(
            (50, 40, 30, 20, 10), (20, 24, 30, 38, 40),
            scales=(F(1, 2), F(1), F(2), F(3)),
            offsets=(F(-20), F(-10), F(0), F(10), F(20)),
            weights=range(1, 10),
        )
        self.assertEqual(c["total"], 180)
        # Per-task r = 1 at every point, yet pooled argmax wrong 4/9.
        self.assertEqual(c["top_wrong"], F(4, 9))
        # But pooled r catches it: wrong implies signed r^2 <= -729/12604,
        # and no point with pooled r >= 0.8 is wrong.
        self.assertEqual(c["max_signed_r2_when_wrong"], F(-729, 12604))
        self.assertEqual(c["pooled_r_ge_4_5"], 100)
        self.assertEqual(c["pooled_r_ge_4_5_wrong"], 0)


class TestPooledVsPerTask(unittest.TestCase):
    def test_offset_dominates(self):
        self.assertEqual(pooled_offset_example(F(0)), F(-1))
        self.assertEqual(pooled_offset_example(F(20)), F(-1, 9))
        self.assertEqual(pooled_offset_example(F(100)), F(529, 729))
        self.assertEqual(pooled_offset_example(F(200)), F(2401, 2601))

    def test_offset_erased(self):
        self.assertEqual(pooled_offset_lost(), F(2, 27))

    def test_mean_masking(self):
        self.assertEqual(mean_task_r([F(1)] * 8 + [F(-1)]), F(7, 9))


class TestRangeRestriction(unittest.TestCase):
    def test_values(self):
        self.assertEqual(range_restriction_r2(25, 25), F(1, 2))
        self.assertEqual(range_restriction_r2(100, 25), F(4, 5))
        self.assertEqual(range_restriction_r2(400, 25), F(16, 17))
        self.assertEqual(range_restriction_r2(400, 100), F(4, 5))


class TestBinomial(unittest.TestCase):
    def test_pmf_sums_to_one(self):
        from twineval.core import binomial_pmf
        self.assertEqual(sum(binomial_pmf(35, F(3, 10))), F(1))

    def test_inversion_decreases_in_n(self):
        invs = [pairwise_inversion(F(2, 5), F(3, 10), n)[0]
                for n in (10, 20, 35, 70, 200)]
        self.assertEqual(invs, sorted(invs, reverse=True))
        # 10-point gap, n=35: still >15% strict inversion.
        self.assertGreater(invs[2], F(15, 100))
        self.assertLess(invs[2], F(16, 100))

    def test_small_gap_hard(self):
        inv, tie = pairwise_inversion(F(3, 10), F(1, 4), 70)
        self.assertGreater(inv, F(22, 100))  # 5-point gap, n=70: >22%
        self.assertGreater(tie, F(6, 100))


class TestSelection(unittest.TestCase):
    def test_all_equal_winners_curse(self):
        s = selection_census((30, 30, 30, 30, 30), NOISE)
        self.assertEqual(s["p_best"], F(1, 5))
        self.assertEqual(s["expected_regret"], F(0))
        self.assertEqual(s["expected_bias_of_pick"], F(975, 128))
        self.assertEqual(s["expected_max_estimate"], F(4815, 128))

    def test_spread_scores(self):
        s = selection_census((20, 25, 30, 35, 40), NOISE)
        self.assertEqual(s["p_best"], F(1227, 2048))
        self.assertEqual(s["expected_regret"], F(45, 16))
        self.assertEqual(s["expected_bias_of_pick"], F(1375, 256))

    def test_close_scores(self):
        s = selection_census((28, 29, 30, 31, 32), NOISE)
        self.assertEqual(s["p_best"], F(419, 1024))
        self.assertEqual(s["expected_regret"], F(311, 256))
        # Bias of the pick is as large as when all true scores are equal:
        # selection bias is set by noise and count, not by true spread.
        self.assertEqual(s["expected_bias_of_pick"], F(975, 128))


class TestFiltering(unittest.TestCase):
    def test_precision(self):
        s = filter_precision(F(13, 100), F(7, 100))
        self.assertEqual(s["precision"], F(13, 20))
        self.assertEqual(s["rollouts_per_kept"], F(5))
        self.assertEqual(s["breakeven_cost_ratio"], F(20, 13))

    def test_false_successes_dominate(self):
        s = filter_precision(F(13, 100), F(27, 100))
        self.assertEqual(s["precision"], F(13, 40))  # 32.5% of kept data real
        self.assertEqual(s["rollouts_per_kept"], F(5, 2))


if __name__ == "__main__":
    unittest.main()
