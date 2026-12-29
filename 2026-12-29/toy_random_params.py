#!/usr/bin/env python3
"""Post-hoc check (added after seeing toy_kl_grad.py): the paper gives no parameter values, so how
much do the bias comparisons depend on them? 500 draws of (a, b, a~, b~), exact gradients."""
import json
import numpy as np
import toy_kl_grad as m

T = 14
Y = m.enumerate_seqs(T)


def one(theta, ref):
    m.REF = ref
    lpA, score, k, dk = m.per_sequence(Y, theta)
    p = np.exp(lpA.sum(1))
    true = p @ (k["k1"].sum(1)[:, None] * score.sum(1))
    ests = m.estimators(score, k, dk, np.ones_like(lpA))
    return true, {n: p @ g for n, g in ests.items()}


out = {}
for label, sa, sb in [("b_small", 1.0, 0.1), ("b_medium", 1.0, 0.3), ("b_large", 1.0, 1.0)]:
    rng = np.random.default_rng(0)
    ratio_rl, ratio_l1, cos = [], [], []
    for _ in range(500):
        theta = rng.normal(0, [sa, sb])
        ref = rng.normal(0, [sa, sb])
        true, e = one(theta, ref)
        sb_ = {n: np.sum((v - true) ** 2) for n, v in e.items()}
        ratio_rl.append(sb_["k3-reward"] / sb_["k3-loss"])
        ratio_l1.append(sb_["k3-loss"] / sb_["k1-loss"])
        cos.append(e["k3-reward"] @ true / np.linalg.norm(e["k3-reward"]) / np.linalg.norm(true))
    out[label] = {"std_a": sa, "std_b": sb, "draws": 500,
                  "median_sqbias_k3reward_over_k3loss": float(np.median(ratio_rl)),
                  "frac_k3reward_more_biased_than_k3loss": float(np.mean(np.array(ratio_rl) > 1)),
                  "frac_k3loss_more_biased_than_k1loss": float(np.mean(np.array(ratio_l1) > 1)),
                  "frac_k3reward_cosine_negative": float(np.mean(np.array(cos) < 0))}
    print(label, out[label])
json.dump(out, open("toy_random_params.json", "w"), indent=1)
