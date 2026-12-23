"""Print the eight exact tables behind the README findings.

Run: python3 -m benchmarks.bench
"""

from fractions import Fraction as F

from twineval.core import (
    filter_precision,
    mean_task_r,
    pairwise_inversion,
    permutation_census,
    pooled_offset_example,
    pooled_offset_lost,
    range_restriction_r2,
    selection_census,
    simpson_census,
    swap_top_two,
)


def pct(fr):
    return f"{float(fr) * 100:.2f}%"


def table1():
    print("== 1. Permutation census, 5 policies, real scores 10..50 ==")
    c = permutation_census((10, 20, 30, 40, 50))
    print(f"  unconditional: top1 {pct(c['top1'])}, exact order {pct(c['exact'])}, "
          f"mean tau {float(c['mean_tau']):.3f}")
    for t, s in c["cond"].items():
        print(f"  r >= {float(t):.3f}: {s['n']}/120 permutations, "
              f"top1 {pct(s['top1'])}, exact {pct(s['exact'])}")
    c2 = permutation_census((10, 12, 14, 16, 60))
    s = c2["cond"][F(4, 5)]
    print(f"  one runaway policy (10,12,14,16,60): r>=0.8 in {s['n']}/120, "
          f"top1 {pct(s['top1'])} -- r certifies the outlier, not the order")


def table2():
    print("== 2. Swapping exactly the top two, equally spaced scores ==")
    for n in (3, 4, 5, 6, 8, 10, 20):
        r2, tau = swap_top_two(n)
        print(f"  n={n:2d}: r^2={float(r2):.4f} (r={float(r2) ** 0.5:.4f}), tau={float(tau):.4f}")


def table3():
    print("== 3. Per-task affine distortion: per-task r = 1 everywhere ==")
    c = simpson_census(
        (50, 40, 30, 20, 10), (20, 24, 30, 38, 40),
        scales=(F(1, 2), F(1), F(2), F(3)),
        offsets=(F(-20), F(-10), F(0), F(10), F(20)),
        weights=range(1, 10),
    )
    print(f"  census {c['total']} points: pooled argmax wrong {pct(c['top_wrong'])}")
    print(f"  max pooled signed r^2 among wrong: {c['max_signed_r2_when_wrong']} "
          f"({float(c['max_signed_r2_when_wrong']):.4f})")
    print(f"  pooled r>=0.8 points: {c['pooled_r_ge_4_5']}, wrong among them: "
          f"{c['pooled_r_ge_4_5_wrong']}")
    print("  (offset b2 never changes any ranking; scale and weights do)")


def table4():
    print("== 4. Pooled r vs mean per-task r ==")
    for d in (0, 20, 50, 100, 200):
        r2 = pooled_offset_example(F(d))
        print(f"  reversed within task, offset D={d:3d}: per-task r=-1, "
              f"pooled r^2={float(r2):.4f}")
    print(f"  perfect within task, offset erased: per-task r=1, "
          f"pooled r^2={float(pooled_offset_lost()):.4f}")
    print(f"  mean r of 8 perfect + 1 reversed task: {mean_task_r([F(1)] * 8 + [F(-1)])} "
          f"= {float(mean_task_r([F(1)] * 8 + [F(-1)])):.3f}")


def table5():
    print("== 5. Range restriction: r^2 = V/(V+sigma^2), same twin ==")
    for v in (25, 100, 400):
        row = "  ".join(
            f"sigma^2={s}: r^2={float(range_restriction_r2(v, s)):.3f}"
            for s in (25, 100)
        )
        print(f"  true-score variance V={v:3d}: {row}")


def table6():
    print("== 6. Pairwise inversion from binomial rollout noise ==")
    for p1, p2 in ((F(3, 10), F(1, 4)), (F(2, 5), F(3, 10)), (F(3, 10), F(1, 5))):
        cells = []
        for n in (10, 20, 35, 70, 200):
            inv, tie = pairwise_inversion(p1, p2, n)
            cells.append(f"n={n}: inv {pct(inv)} tie {pct(tie)}")
        print(f"  {float(p1):.2f} vs {float(p2):.2f}: " + "; ".join(cells))


def table7():
    print("== 7. Selection census, noise -10/0/+10 w.p. 1/4,1/2,1/4 ==")
    noise = {F(-10): F(1, 4), F(0): F(1, 2), F(10): F(1, 4)}
    for true in ((30, 30, 30, 30, 30), (20, 25, 30, 35, 40), (28, 29, 30, 31, 32)):
        s = selection_census(true, noise)
        print(f"  true {true}: P(best) {pct(s['p_best'])}, "
              f"E[regret] {float(s['expected_regret']):.3f}, "
              f"E[bias of pick] {float(s['expected_bias_of_pick']):.3f}, "
              f"E[max est] {float(s['expected_max_estimate']):.3f}, "
              f"P(tie) {pct(s['p_tie_at_top'])}")


def table8():
    print("== 8. Filtering simulated successes ==")
    for good, sim_only in ((F(13, 100), F(7, 100)), (F(13, 100), F(13, 100)),
                           (F(13, 100), F(27, 100)), (F(30, 100), F(10, 100))):
        s = filter_precision(good, sim_only)
        print(f"  good {pct(good)}, sim-only {pct(sim_only)}: precision "
              f"{pct(s['precision'])}, rollouts/kept "
              f"{float(s['rollouts_per_kept']):.2f}, breakeven cs/cr "
              f"{float(s['breakeven_cost_ratio']):.3f}")


if __name__ == "__main__":
    for t in (table1, table2, table3, table4, table5, table6, table7, table8):
        t()
