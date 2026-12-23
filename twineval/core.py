"""Exact toy models of digital-twin policy evaluation.

Every quantity is a Fraction.  The lab is inspired by the abstract of
Raiden (arXiv:2612.36361): a digital twin evaluates five policies on nine
tasks, mean per-task Pearson r is reported (0.82 in-distribution, 0.86 out
of distribution, authors' claims), the pooled ranking matches the real
ranking, and finetuning on successful simulated rollouts is reported to
raise real success 13% -> 30% at 9x speed.  Nothing here reproduces the
authors' system, tasks, or numbers; the models below are defined from
scratch so that every census can be enumerated exactly.

Questions the models isolate:

1. What does a given Pearson r actually guarantee about the *ranking*,
   in particular about picking the best policy?  (Permutation census.)
2. How do per-task affine distortions (scale/offset per task) interact
   with pooling?  Per-task r is blind to them by construction.
3. How does pooled Pearson differ from mean per-task Pearson when task
   difficulty offsets dominate?
4. Why can out-of-distribution r exceed in-distribution r with the same
   twin noise?  (Range restriction.)
5. How many rollouts does a pairwise ranking need before binomial noise
   stops inverting it?
6. What does selecting the argmax of noisy twin scores cost
   (winner's curse / selection regret)?
7. What does filtering simulated successes buy, as a function of the
   twin's false-success rate?
"""

from fractions import Fraction
from itertools import permutations, product
from math import comb

F = Fraction


# --------------------------------------------------------------------------
# Correlation / ranking primitives (exact)
# --------------------------------------------------------------------------

def pearson_r2_signed(x, y):
    """Signed r^2: sign(r) * r^2, as an exact Fraction.

    Pearson r itself is generally irrational; its square and sign are
    rational, which is all a census needs to compare against thresholds
    such as r >= 4/5  <=>  signed_r2 >= 16/25.
    """
    n = len(x)
    assert n == len(y) and n >= 2
    mx = sum(x) / n
    my = sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        raise ValueError("Pearson undefined for constant input")
    r2 = sxy * sxy / (sxx * syy)
    return r2 if sxy >= 0 else -r2


def kendall_tau(x, y):
    """Kendall tau over pairs with no ties in either input."""
    c = d = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            s = (x[i] - x[j]) * (y[i] - y[j])
            if s > 0:
                c += 1
            elif s < 0:
                d += 1
    if c + d == 0:
        raise ValueError("tau undefined: all pairs tied")
    return F(c - d, c + d)


def _ranks(v):
    """Average ranks (1-based) as Fractions."""
    order = sorted(range(len(v)), key=lambda i: v[i])
    ranks = [None] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = F(i + j, 2) + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman_rho2_signed(x, y):
    """Signed rho^2 (Pearson on ranks), exact."""
    return pearson_r2_signed(_ranks(x), _ranks(y))


def argmax_first(v):
    return max(range(len(v)), key=lambda i: v[i])


# --------------------------------------------------------------------------
# 1. Permutation census: what r guarantees about ranking
# --------------------------------------------------------------------------

def permutation_census(real, r_thresholds=(F(1, 2), F(2, 3), F(4, 5))):
    """Enumerate every twin score vector that is a permutation of `real`.

    Returns overall top-1 / exact-order rates and, for each r threshold,
    the conditional rates among permutations with r >= threshold.
    Conditioning on r is the honest reading of "our twin has r = 0.82":
    among all rankings that consistent with that r, how often is the
    best policy still picked?
    """
    real = [F(v) for v in real]
    best = argmax_first(real)
    total = top1 = exact = 0
    cond = {t: [0, 0, 0] for t in r_thresholds}  # n, top1, exact
    tau_sum = F(0)
    for p in permutations(real):
        total += 1
        is_top = argmax_first(p) == best
        is_exact = list(p) == real
        top1 += is_top
        exact += is_exact
        tau_sum += kendall_tau(real, p)
        sr2 = pearson_r2_signed(real, list(p))
        for t in r_thresholds:
            if sr2 >= t * t:
                cond[t][0] += 1
                cond[t][1] += is_top
                cond[t][2] += is_exact
    return {
        "total": total,
        "top1": F(top1, total),
        "exact": F(exact, total),
        "mean_tau": tau_sum / total,
        "cond": {
            t: {
                "n": n,
                "top1": F(a, n) if n else None,
                "exact": F(b, n) if n else None,
            }
            for t, (n, a, b) in cond.items()
        },
    }


def swap_top_two(n, spacing=10):
    """r^2 and tau when the twin swaps exactly the top two of n policies
    whose real scores are equally spaced.  The single most consequential
    ranking error, priced in correlation units."""
    real = [F(spacing * i) for i in range(n)]
    twin = real[:-2] + [real[-1], real[-2]]
    return pearson_r2_signed(real, twin), kendall_tau(real, twin)


# --------------------------------------------------------------------------
# 2. Per-task affine distortion + pooling (Simpson-style)
# --------------------------------------------------------------------------

def simpson_census(real1, real2, scales, offsets, weights):
    """Two tasks, five policies.  Twin score on task t is a_t*real + b_t
    with a_1 = 1, b_1 = 0; task 2 ranges over the census grid.  Pooled
    twin score weights task 1 by w/10 (rollout counts).  Pooled real
    score is the equal-weight mean (the deployment mix).

    Per-task Pearson r is exactly 1 for every census point with a_2 > 0,
    whatever the scale/offset -- that is the point.  The census counts
    how often the pooled twin argmax nevertheless differs from the
    pooled real argmax, and whether pooled r catches it.
    """
    real1 = [F(v) for v in real1]
    real2 = [F(v) for v in real2]
    pooled_real = [(a + b) / 2 for a, b in zip(real1, real2)]
    best = argmax_first(pooled_real)
    total = wrong = 0
    max_sr2_wrong = None
    hi_total = hi_wrong = 0  # pooled r >= 4/5
    for a2 in scales:
        for b2 in offsets:
            for w in weights:
                twin = [
                    (w * real1[i] + (10 - w) * (a2 * real2[i] + b2)) / 10
                    for i in range(len(real1))
                ]
                total += 1
                is_wrong = argmax_first(twin) != best
                sr2 = pearson_r2_signed(pooled_real, twin)
                if is_wrong:
                    wrong += 1
                    if max_sr2_wrong is None or sr2 > max_sr2_wrong:
                        max_sr2_wrong = sr2
                if sr2 >= F(16, 25):
                    hi_total += 1
                    hi_wrong += is_wrong
    return {
        "total": total,
        "top_wrong": F(wrong, total),
        "max_signed_r2_when_wrong": max_sr2_wrong,
        "pooled_r_ge_4_5": hi_total,
        "pooled_r_ge_4_5_wrong": hi_wrong,
    }


# --------------------------------------------------------------------------
# 3. Pooled r vs mean per-task r under difficulty offsets
# --------------------------------------------------------------------------

def pooled_offset_example(offset, reverse_within=True):
    """Two tasks, scores 10..50 and (10+D)..(50+D).  The twin reverses
    the policy order inside each task (per-task r = -1) but preserves
    the task offset D.  Pooled r over all 10 points is returned: as D
    grows it tends to +1 while every per-task ranking is backwards."""
    base = [F(v) for v in (10, 20, 30, 40, 50)]
    real = base + [v + offset for v in base]
    within = list(reversed(base)) if reverse_within else base
    twin = within + [v + offset for v in within]
    return pearson_r2_signed(real, twin)


def pooled_offset_lost():
    """Twin perfect within each task (per-task r = 1) but reports both
    tasks on the same scale, erasing a +100 difficulty offset."""
    base = [F(v) for v in (10, 20, 30, 40, 50)]
    real = base + [v + 100 for v in base]
    twin = base + base
    return pearson_r2_signed(real, twin)


def mean_task_r(rs):
    """Mean per-task r, for the masking arithmetic: eight perfect tasks
    and one perfectly reversed task average to 7/9."""
    return sum(rs) / len(rs)


# --------------------------------------------------------------------------
# 4. Range restriction: same noise, wider spread, higher r
# --------------------------------------------------------------------------

def range_restriction_r2(var_true, var_noise):
    """If twin = true + independent noise, r^2 = V / (V + sigma^2).
    r is a property of the *spread of policies evaluated* as much as of
    the twin: widen the spread (out-of-distribution initial conditions
    that separate policies more) and r rises with zero twin improvement.
    """
    return F(var_true) / (F(var_true) + F(var_noise))


# --------------------------------------------------------------------------
# 5. Binomial rollout noise: pairwise inversion
# --------------------------------------------------------------------------

def binomial_pmf(n, p):
    p = F(p)
    return [F(comb(n, k)) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]


def pairwise_inversion(p_better, p_worse, n):
    """Exact (P(strict inversion), P(tie)) for two policies each run n
    rollouts, success rates p_better > p_worse, judged by raw counts."""
    a = binomial_pmf(n, p_better)
    b = binomial_pmf(n, p_worse)
    inv = sum(a[i] * b[j] for i in range(n + 1) for j in range(n + 1) if i < j)
    tie = sum(a[i] * b[i] for i in range(n + 1))
    return inv, tie


# --------------------------------------------------------------------------
# 6. Selection census: winner's curse
# --------------------------------------------------------------------------

def selection_census(true_scores, noise_dist):
    """Twin estimate = true + noise, noise iid from `noise_dist`
    (dict value -> probability).  Pick argmax estimate, ties broken
    uniformly.  Returns P(pick true best), expected regret (true best
    minus true score of pick), expected overestimate of the pick, and
    E[max estimate].  All exact by enumeration."""
    true_scores = [F(v) for v in true_scores]
    values = sorted(noise_dist)
    best = argmax_first(true_scores)
    p_best = regret = bias = e_max = p_tie = F(0)
    for noises in product(values, repeat=len(true_scores)):
        pr = F(1)
        for nz in noises:
            pr *= noise_dist[nz]
        est = [t + nz for t, nz in zip(true_scores, noises)]
        m = max(est)
        e_max += pr * m
        winners = [i for i, e in enumerate(est) if e == m]
        if len(winners) > 1:
            p_tie += pr
        for i in winners:
            wgt = pr / len(winners)
            if i == best:
                p_best += wgt
            regret += wgt * (true_scores[best] - true_scores[i])
            bias += wgt * (est[i] - true_scores[i])
    return {
        "p_best": p_best,
        "expected_regret": regret,
        "expected_bias_of_pick": bias,
        "expected_max_estimate": e_max,
        "p_tie_at_top": p_tie,
    }


# --------------------------------------------------------------------------
# 7. Filtering simulated successes
# --------------------------------------------------------------------------

def filter_precision(good, sim_only):
    """Rollouts split into: good (succeeds in sim and real, rate `good`),
    sim-only (succeeds in sim, fails in real, rate `sim_only`), rest.
    Keeping sim successes yields training data whose real-success
    precision is good / (good + sim_only), at 1/(good+sim_only)
    sim rollouts per kept example."""
    good, sim_only = F(good), F(sim_only)
    return {
        "precision": good / (good + sim_only),
        "rollouts_per_kept": 1 / (good + sim_only),
        # Sim route beats collecting real successes (cost cr each, success
        # rate `good`) iff cost per sim rollout cs satisfies
        # cs/(good+sim_only) < cr/good, i.e. cs/cr < (good+sim_only)/good.
        "breakeven_cost_ratio": (good + sim_only) / good,
    }
