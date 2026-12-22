"""CartPole-v1: REINFORCE vs +GAE vs +PPO-clip. One run = one (config, seed). See PREREG.md."""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, gymnasium as gym

CONFIGS = {  # name: (use_gae, use_ppo_clip, lambda)
    "A_reinforce": (False, False, 0.95),
    "B_gae": (True, False, 0.95),
    "C_ppo": (True, True, 0.95),
    "Bp_td": (True, False, 0.0),  # addendum: critic + 1-step TD (GAE with lambda=0)
}
GAMMA, EPS = 0.99, 0.2
STEPS, ITERS, EPOCHS, MB, LR = 2048, 100, 8, 256, 3e-4


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, o))


def run(name, seed):
    use_gae, use_clip, LAM = CONFIGS[name]
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(1)
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    pi, vf = mlp(4, 2), mlp(4, 1)
    params = list(pi.parameters()) + (list(vf.parameters()) if use_gae else [])
    opt = torch.optim.Adam(params, lr=LR)
    ep_ret, cur = [], 0.0
    log = dict(config=name, seed=seed, returns=[], outside=[], maxdev=[], n_ep=[])
    for it in range(ITERS):
        O = np.zeros((STEPS, 4), np.float32); NO = np.zeros_like(O)
        A = np.zeros(STEPS, np.int64); R = np.zeros(STEPS, np.float32)
        TERM = np.zeros(STEPS, bool); DONE = np.zeros(STEPS, bool)
        done_ret = []
        for t in range(STEPS):
            with torch.no_grad():
                a = torch.distributions.Categorical(logits=pi(torch.as_tensor(obs))).sample().item()
            nobs, r, term, trunc, _ = env.step(a)
            O[t], A[t], R[t], NO[t], TERM[t], DONE[t] = obs, a, r, nobs, term, term or trunc
            cur += r
            if term or trunc:
                done_ret.append(cur); cur = 0.0; nobs, _ = env.reset()
            obs = nobs
        DONE[-1] = True  # batch end is a segment boundary
        Ot, At = torch.as_tensor(O), torch.as_tensor(A)
        with torch.no_grad():
            logp_old = torch.distributions.Categorical(logits=pi(Ot)).log_prob(At)
            if use_gae:
                v = vf(Ot).squeeze(-1).numpy()
                nv = vf(torch.as_tensor(NO)).squeeze(-1).numpy() * (~TERM)  # bootstrap on truncation / batch end
                delta = R + GAMMA * nv - v
                adv = np.zeros(STEPS, np.float32); g = 0.0
                for t in reversed(range(STEPS)):
                    g = delta[t] + GAMMA * LAM * (0.0 if DONE[t] else g)
                    adv[t] = g
                vtarget = torch.as_tensor(adv + v)
            else:
                adv = np.zeros(STEPS, np.float32); g = 0.0  # Monte Carlo return-to-go, no bootstrap
                for t in reversed(range(STEPS)):
                    g = R[t] + GAMMA * (0.0 if DONE[t] else g)
                    adv[t] = g
        advt = torch.as_tensor(adv)
        advt = (advt - advt.mean()) / (advt.std() + 1e-8)
        out_n = out_tot = 0; maxdev = 0.0
        for ep in range(EPOCHS):
            perm = torch.randperm(STEPS)
            for s in range(0, STEPS, MB):
                idx = perm[s:s + MB]
                logp = torch.distributions.Categorical(logits=pi(Ot[idx])).log_prob(At[idx])
                ratio = torch.exp(logp - logp_old[idx])
                if use_clip:
                    loss = -torch.min(ratio * advt[idx], torch.clamp(ratio, 1 - EPS, 1 + EPS) * advt[idx]).mean()
                else:
                    loss = -(ratio * advt[idx]).mean()
                if use_gae:
                    loss = loss + 0.5 * ((vf(Ot[idx]).squeeze(-1) - vtarget[idx]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                if ep == EPOCHS - 1:
                    d = (ratio.detach() - 1).abs()
                    out_n += (d > EPS).sum().item(); out_tot += d.numel(); maxdev = max(maxdev, d.max().item())
        log["returns"].append(float(np.mean(done_ret)) if done_ret else float("nan"))
        log["n_ep"].append(len(done_ret)); log["outside"].append(out_n / out_tot); log["maxdev"].append(maxdev)
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS)); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time(); log = run(a.config, a.seed); log["seconds"] = time.time() - t0
    json.dump(log, open(f"{a.out}/{a.config}_s{a.seed}.json", "w"))
    print(a.config, a.seed, "last10 mean return %.1f" % np.nanmean(log["returns"][-10:]), "%.0fs" % log["seconds"])
