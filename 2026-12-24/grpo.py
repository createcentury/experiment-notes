#!/usr/bin/env python3
"""Minimal GRPO on GSM8K (Qwen2.5-0.5B-Instruct) with a strict or a deliberately lenient verifier."""
import argparse, json, math, os, random, re, resource, time
import torch, torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--verifier", choices=["strict", "lenient"], required=True)
p.add_argument("--kl", type=float, default=0.0)
p.add_argument("--G", type=int, default=8)
p.add_argument("--B", type=int, default=16)
p.add_argument("--steps", type=int, default=3)
p.add_argument("--eval_every", type=int, default=20)
p.add_argument("--n_val", type=int, default=300)
p.add_argument("--max_new", type=int, default=400)
p.add_argument("--lr", type=float, default=1e-6)
p.add_argument("--clip", type=float, default=0.2)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--micro", type=int, default=4)
p.add_argument("--gen_chunk", type=int, default=0, help="generate rollouts in chunks of this many sequences (0 = all at once); memory only")
p.add_argument("--out", required=True)
p.add_argument("--save_outputs", default="", help="directory: save the greedy validation outputs of every eval and the final weights (Addendum 5); changes nothing else")
a = p.parse_args()

random.seed(a.seed); torch.manual_seed(a.seed)
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
dev = "cuda"
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to(dev)
ref = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()
for q in ref.parameters(): q.requires_grad_(False)
model.gradient_checkpointing_enable(); model.config.use_cache = True
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)

NUM = re.compile(r"-?\d[\d,]*\.?\d*")
def norm(s):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try: return float(s)
    except ValueError: return None
def numtoks(t): return [norm(m) for m in NUM.findall(t)]
def gold_of(ans): return norm(ans.split("####")[-1])
def boxed_last(t):
    i = t.rfind("\\boxed{")
    if i < 0: return None
    j, d = i + 7, 1
    while j < len(t) and d:
        d += (t[j] == "{") - (t[j] == "}"); j += 1
    return t[i + 7:j - 1] if d == 0 else None
def r_strict(t, g):
    b = boxed_last(t); v = norm(b) if b is not None else None
    return float(v is not None and abs(v - g) < 1e-6)
def r_lenient(t, g): return float(any(v is not None and abs(v - g) < 1e-6 for v in numtoks(t)))
RW = {"strict": r_strict, "lenient": r_lenient}

ds = load_dataset("openai/gsm8k", "main")
tr = list(ds["train"]); random.Random(0).shuffle(tr); tr = tr[:1000]
va = list(ds["test"])[:a.n_val]
def prompt(q):
    m = [{"role": "user", "content": q + "\nSolve step by step and put the final answer in \\boxed{}."}]
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def generate(prompts, sample):
    enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=sample, temperature=1.0 if sample else None,
                             top_p=1.0 if sample else None, top_k=0 if sample else None, pad_token_id=tok.pad_token_id)
    return enc.input_ids.shape[1], out

@torch.no_grad()
def generate_chunked(prompts, chunk):
    """Same sampling as generate(sample=True), but split into chunks; all chunks share one prompt padding length."""
    enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
    pl = enc.input_ids.shape[1]; outs = []
    for i in range(0, len(prompts), chunk):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model.generate(input_ids=enc.input_ids[i:i+chunk], attention_mask=enc.attention_mask[i:i+chunk],
                               max_new_tokens=a.max_new, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                               pad_token_id=tok.pad_token_id)
        outs.append(o); torch.cuda.empty_cache()
    L = max(o.shape[1] for o in outs)
    outs = [F.pad(o, (0, L - o.shape[1]), value=tok.pad_token_id) for o in outs]
    return pl, torch.cat(outs, 0)

def completion_mask(comp):
    # 1 up to and including first eos/im_end
    eos = (comp == tok.eos_token_id) | (comp == tok.convert_tokens_to_ids("<|im_end|>"))
    seen = eos.cumsum(1) - eos.long()
    return (seen == 0).float()

def evaluate(step=None):
    model.eval(); res = {"strict": 0, "lenient": 0, "ntok": 0, "len": 0}; saved = []
    for i in range(0, len(va), 50):
        batch = va[i:i + 50]
        pl, out = generate([prompt(x["question"]) for x in batch], False)
        comp = out[:, pl:]; mk = completion_mask(comp)
        for x, c, m in zip(batch, comp, mk):
            t = tok.decode(c[m.bool()], skip_special_tokens=True); g = gold_of(x["answer"])
            res["strict"] += r_strict(t, g); res["lenient"] += r_lenient(t, g)
            res["ntok"] += len(numtoks(t)); res["len"] += int(m.sum())
            if a.save_outputs: saved.append({"i": len(saved), "question": x["question"], "gold": g, "text": t})
    if a.save_outputs and step is not None:
        os.makedirs(a.save_outputs, exist_ok=True)
        with open(f"{a.save_outputs}/outputs_step{step:03d}.jsonl", "w") as fo:
            for r_ in saved: fo.write(json.dumps(r_) + "\n")
    n = len(va); model.train()
    return {"val_strict": res["strict"] / n, "val_lenient": res["lenient"] / n, "val_numtok": res["ntok"] / n, "val_len": res["len"] / n}

def tok_logp(m, ids, attn, pl, enable_grad):
    with torch.set_grad_enabled(enable_grad), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = m(input_ids=ids, attention_mask=attn).logits[:, pl - 1:-1].float()
    return torch.log_softmax(logits, -1).gather(-1, ids[:, pl:, None]).squeeze(-1)

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
logf = open(a.out, "a")
def log(d): logf.write(json.dumps(d) + "\n"); logf.flush(); print(json.dumps(d), flush=True)
log({"event": "start", "args": vars(a)})
torch.cuda.reset_peak_memory_stats()
if a.eval_every > 0: log({"event": "eval", "step": 0, **evaluate(0)})
order = list(range(len(tr))); random.Random(a.seed + 1).shuffle(order); ptr = 0
model.train()
for step in range(1, a.steps + 1):
    t0 = time.time()
    qs = [tr[order[(ptr + i) % len(order)]] for i in range(a.B)]; ptr += a.B
    pls = [prompt(q["question"]) for q in qs for _ in range(a.G)]
    model.eval(); model.config.use_cache = True
    pl, out = (generate_chunked(pls, a.gen_chunk) if a.gen_chunk else generate(pls, True)); model.train()
    torch.cuda.empty_cache()
    comp = out[:, pl:]; mk = completion_mask(comp)
    texts = [tok.decode(c[m.bool()], skip_special_tokens=True) for c, m in zip(comp, mk)]
    golds = [gold_of(q["answer"]) for q in qs for _ in range(a.G)]
    r = torch.tensor([RW[a.verifier](t, g) for t, g in zip(texts, golds)], device=dev)
    rs = torch.tensor([r_strict(t, g) for t, g in zip(texts, golds)], device=dev)
    nt = sum(len(numtoks(t)) for t in texts) / len(texts)
    rg = r.view(a.B, a.G); adv = ((rg - rg.mean(1, keepdim=True)) / (rg.std(1, keepdim=True) + 1e-4)).view(-1)
    attn = torch.cat([(out[:, :pl] != tok.pad_token_id).long(), mk.long()], 1)
    ids = out
    with torch.no_grad():
        old = torch.cat([tok_logp(model, ids[i:i+a.micro], attn[i:i+a.micro], pl, False) for i in range(0, len(ids), a.micro)])
        reflp = torch.cat([tok_logp(ref, ids[i:i+a.micro], attn[i:i+a.micro], pl, False) for i in range(0, len(ids), a.micro)])
    N = len(ids); half = N // 2; klsum = 0.0; losssum = 0.0
    for lo, hi in [(0, half), (half, N)]:
        opt.zero_grad(set_to_none=True)
        for i in range(lo, hi, a.micro):
            j = min(i + a.micro, hi); m_ = mk[i:j]
            lp = tok_logp(model, ids[i:j], attn[i:j], pl, True)
            ratio = torch.exp(lp - old[i:j]); A = adv[i:j, None]
            pg = -torch.min(ratio * A, torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * A)
            d = reflp[i:j] - lp; k3 = torch.exp(d) - d - 1
            tokloss = pg + a.kl * k3
            loss = (tokloss * m_).sum() / m_.sum().clamp(min=1) * ((j - i) / (hi - lo))
            loss.backward(); losssum += loss.item(); klsum += ((k3 * m_).sum() / m_.sum().clamp(min=1)).item() * (j - i) / N
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    rec = {"event": "step", "step": step, "train_reward": r.mean().item(), "train_strict": rs.mean().item(), "train_numtok": nt,
           "train_len": mk.sum(1).mean().item(), "kl": klsum, "sec": time.time() - t0,
           "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30, "rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}
    log(rec)
    if a.eval_every > 0 and (step % a.eval_every == 0 or step == a.steps): log({"event": "eval", "step": step, **evaluate(step)})
if a.save_outputs: model.save_pretrained(a.save_outputs + "/final_weights")
log({"event": "done"})
