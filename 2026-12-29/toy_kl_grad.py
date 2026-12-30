#!/usr/bin/env python3
"""Gradient bias of sampled KL estimators, on the Bernoulli autoregressive model of
arXiv:2512.21852 section 3.3 / appendix C.

Expectations are exact (all 2^T sequences are enumerated); variances are Monte Carlo
(200 trials x 1000 sequences, as in the paper). The parameter values are not given in
the paper, so the ones below are our own choice.

Gradients are those of the KL *penalty* (to be minimised), w.r.t. (a, b) of the policy A.
  reward:  K(Y) * sum_t grad log A_t          (K = sum_t k_t, no gradient through K)
  loss:    sum_t grad k_t
"""
import json
import numpy as np

REF = np.array([0.0, 0.10])      # (a~, b~) of the reference B
DIR = np.array([0.8, -0.06])     # theta = REF + delta * DIR
T_LIST = [2, 5, 8, 11, 14, 17, 20]
EST = ["k1", "k2", "k3"]


def enumerate_seqs(T):
    return ((np.arange(2 ** T)[:, None] >> np.arange(T)) & 1).astype(np.float64)


def quantities(Y, theta):
    """Per-token log-prob, probability p_t and features (1, c_{t-1})."""
    c = np.cumsum(Y, axis=1) - Y
    z = theta[0] + theta[1] * c
    lp = -np.logaddexp(0.0, np.where(Y == 1, -z, z))
    p = 1.0 / (1.0 + np.exp(-z))
    return lp, p, c


def per_sequence(Y, theta):
    """For every sequence: per-token score, and per-token k and dk/dlogA."""
    lpA, pA, c = quantities(Y, theta)
    lpB, _, _ = quantities(Y, REF)
    score = np.stack([Y - pA, (Y - pA) * c], axis=-1)          # (N, T, 2)
    d = lpA - lpB                                              # log A/B = -log r
    r = np.exp(-d)
    k = {"k1": d, "k2": 0.5 * d ** 2, "k3": r - 1.0 + d}
    dk = {"k1": np.ones_like(d), "k2": d, "k3": 1.0 - r}       # d k / d log A
    return lpA, score, k, dk


def estimators(score, k, dk, w):
    """Per-sequence gradient estimate for each (estimator, place). w: (N, T) token weights."""
    out = {}
    wscore = np.einsum("nt,ntj->nj", w, score)
    for e in EST:
        out[e + "-reward"] = k[e].sum(1)[:, None] * wscore
        out[e + "-loss"] = np.einsum("nt,nt,ntj->nj", w, dk[e], score)
    return out


def weights(lpA, lpMu, mode):
    logw = lpA - lpMu
    if mode == "none":
        return np.ones_like(logw)
    if mode == "token":
        return np.exp(logw)
    return np.repeat(np.exp(logw.sum(1, keepdims=True)), logw.shape[1], axis=1)   # sequence


def exact(T, delta, mu_shift=0.0, mode="none"):
    """Exact true gradient and exact expected estimate. Samples come from mu = theta + mu_shift*DIR."""
    theta = REF + delta * DIR
    Y = enumerate_seqs(T)
    lpA, score, k, dk = per_sequence(Y, theta)
    lpMu = quantities(Y, theta + mu_shift * DIR)[0]
    pA_seq, pMu_seq = np.exp(lpA.sum(1)), np.exp(lpMu.sum(1))
    true = pA_seq @ (k["k1"].sum(1)[:, None] * score.sum(1))   # appendix C, eqs. 15-16
    ests = estimators(score, k, dk, weights(lpA, lpMu, mode))
    return true, {n: pMu_seq @ g for n, g in ests.items()}


def true_kl(T, theta):
    Y = enumerate_seqs(T)
    lpA = quantities(Y, theta)[0].sum(1)
    return np.exp(lpA) @ (lpA - quantities(Y, REF)[0].sum(1))


def monte_carlo(T, delta, trials=200, N=1000, seed=0):
    rng = np.random.default_rng(seed)
    theta = REF + delta * DIR
    Y = np.zeros((trials * N, T))
    c = np.zeros(trials * N)
    for t in range(T):
        Y[:, t] = rng.random(trials * N) < 1.0 / (1.0 + np.exp(-(theta[0] + theta[1] * c)))
        c += Y[:, t]
    _, score, k, dk = per_sequence(Y, theta)
    ests = estimators(score, k, dk, np.ones_like(Y))
    return {n: g.reshape(trials, N, 2).mean(1) for n, g in ests.items()}


def sq(x):
    return float(np.sum(np.asarray(x) ** 2))


def main():
    # check 1: enumerated true gradient equals a finite difference of the exact KL
    for T, delta in [(5, 1.0), (11, 0.3)]:
        theta = REF + delta * DIR
        h = 1e-5
        fd = [(true_kl(T, theta + h * e) - true_kl(T, theta - h * e)) / (2 * h) for e in np.eye(2)]
        g = exact(T, delta)[0]
        assert np.allclose(fd, g, rtol=1e-6), (fd, g)

    # check 3: the identities stated in the note
    for T, delta in [(5, 1.0), (11, 0.3), (14, 0.05)]:
        theta = REF + delta * DIR
        true, mean = exact(T, delta)
        Y = enumerate_seqs(T)
        lpA, pA, c = quantities(Y, theta)
        pB = quantities(Y, REF)[1]
        feat = np.stack([np.ones_like(c), c], axis=-1)             # d logit / d(a, b)
        prob = np.exp(lpA.sum(1))
        fwd = np.einsum("n,nt,ntj->j", prob, pA - pB, feat)        # grad KL(ref_t || pi_t), prefix held
        logit_gap = (theta[0] - REF[0]) + (theta[1] - REF[1]) * c
        rev = np.einsum("n,nt,ntj->j", prob, pA * (1 - pA) * logit_gap, feat)   # grad KL(pi_t || ref_t)
        assert np.allclose(mean["k3-reward"] + mean["k3-loss"], true)
        assert np.allclose(mean["k3-loss"], fwd)
        assert np.allclose(mean["k2-loss"], rev)
        assert np.allclose(mean["k1-reward"], true) and np.allclose(mean["k1-loss"], 0)

    res = {"ref": REF.tolist(), "dir": DIR.tolist(), "length": [], "delta": [], "offpolicy": []}

    # experiment A: sequence length (paper figure 1), delta = 1
    for T in T_LIST:
        true, mean = exact(T, 1.0)
        mc = monte_carlo(T, 1.0)
        row = {"T": T, "true_grad": true.tolist(), "true_sq": sq(true), "est": {}}
        for n, m in mean.items():
            se = mc[n].std(0, ddof=1) / np.sqrt(len(mc[n]))
            z = np.abs(mc[n].mean(0) - m) / np.maximum(se, 1e-12)
            assert z.max() < 5, (T, n, z)        # check 2: Monte Carlo agrees with enumeration
            row["est"][n] = {"sq_bias": sq(m - true),
                             "mc_var": float(mc[n].var(0, ddof=1).sum()),
                             "mc_sq_bias": sq(mc[n].mean(0) - true)}
        res["length"].append(row)

    # experiment B: distance from the reference, T = 14
    for delta in [1.0, 0.5, 0.2, 0.1, 0.05, 0.02]:
        true, mean = exact(14, delta)
        res["delta"].append({"delta": delta, "true_sq": sq(true),
                             "rel_bias": {n: float(np.sqrt(sq(m - true) / sq(true))) for n, m in mean.items()},
                             "cosine": {n: float(m @ true / np.sqrt(sq(m) * sq(true))) if sq(m) > 1e-20 * sq(true) else None
                                        for n, m in mean.items()}})

    # experiment C: off-policy (behaviour policy differs from the trained one), T = 14, delta = 1
    for shift in [-0.3, -0.1, 0.1, 0.3]:
        for mode in ["none", "token", "sequence"]:
            true, mean = exact(14, 1.0, mu_shift=shift, mode=mode)
            res["offpolicy"].append({"mu_shift": shift, "weight": mode,
                                     "rel_bias": {n: float(np.sqrt(sq(m - true) / sq(true))) for n, m in mean.items()}})

    with open("toy_results.json", "w") as f:
        json.dump(res, f, indent=1)

    names = [f"{e}-{p}" for e in EST for p in ["reward", "loss"]]
    print("A: exact squared bias (delta=1)")
    print("T   ||g||^2  " + " ".join(f"{n:>10}" for n in names))
    for r in res["length"]:
        print(f"{r['T']:<3} {r['true_sq']:8.3g} " + " ".join(f"{r['est'][n]['sq_bias']:10.3g}" for n in names))
    print("A: Monte Carlo variance (N=1000)")
    for r in res["length"]:
        print(f"{r['T']:<12} " + " ".join(f"{r['est'][n]['mc_var']:10.3g}" for n in names))
    print("B: ||bias||/||true grad|| (T=14)")
    for r in res["delta"]:
        print(f"{r['delta']:<12} " + " ".join(f"{r['rel_bias'][n]:10.3g}" for n in names))
    print("B: cosine(expected estimate, true grad)")
    for r in res["delta"]:
        print(f"{r['delta']:<12} " + " ".join(f"{r['cosine'][n]:10.3f}" if r['cosine'][n] is not None else f"{'-':>10}" for n in names))
    print("C: off-policy ||bias||/||true grad|| (T=14, delta=1)")
    for r in res["offpolicy"]:
        print(f"{r['mu_shift']:+.1f} {r['weight']:<8} " + " ".join(f"{r['rel_bias'][n]:10.3g}" for n in names))


if __name__ == "__main__":
    main()
