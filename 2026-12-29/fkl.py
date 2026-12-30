#!/usr/bin/env python3
"""Offline metrics from the saved checkpoints (paper appendix D.5). Added after the 13 runs: descriptive only.

For the first N GSM8K test prompts:
  forward KL  = E_{y~ref}   [log ref(y) - log pi(y)]   (same reference samples for every checkpoint)
  reverse KL  = E_{y~pi}    [log pi(y)  - log ref(y)]
  entropy     = E_{y~pi}    [-log pi(y)]
reported per sequence and per token (sum over sequences / total tokens).
Also the fraction of pi samples containing '####' and the strict accuracy, plus 3 example outputs.
"""
import glob, json, os, re, sys
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

N, BATCH, MAX_NEW = 200, 50, 512
REF = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(REF)
tok.padding_side = "left"
rows = pd.read_parquet("/data/gsm8k/test.parquet").head(N)
prompts = [tok.apply_chat_template(list(r), tokenize=False, add_generation_prompt=True) for r in rows["prompt"]]
gold = [r["ground_truth"].replace(",", "") for r in rows["reward_model"]]
eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}


def load(path):
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).cuda().eval()


@torch.no_grad()
def sample(model, seed):
    torch.manual_seed(seed)
    out = []
    for i in range(0, N, BATCH):
        enc = tok(prompts[i:i + BATCH], return_tensors="pt", padding=True).to("cuda")
        # float32, the same precision as the scoring in logp()
        gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                 pad_token_id=tok.pad_token_id, eos_token_id=list(eos),
                                 repetition_penalty=1.0)   # the model's generation_config has 1.1
        for row in gen[:, enc.input_ids.shape[1]:].tolist():
            end = next((j + 1 for j, t in enumerate(row) if t in eos), len(row))
            out.append(row[:end])
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def logp(model, comps):
    """Total log-probability of each completion given its prompt (float32)."""
    res = []
    for i in range(0, N, 4):
        ids = [tok(p).input_ids for p in prompts[i:i + 4]]
        full = [p + c for p, c in zip(ids, comps[i:i + 4])]
        L = max(map(len, full))
        x = torch.tensor([s + [tok.pad_token_id] * (L - len(s)) for s in full], device="cuda")
        att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in full], device="cuda")
        logits = model(input_ids=x, attention_mask=att).logits
        for j, (p, s) in enumerate(zip(ids, full)):   # one sequence at a time: the vocabulary is large
            z = logits[j, len(p) - 1:len(s) - 1].float()
            lp = z.gather(-1, x[j, len(p):len(s), None]).squeeze(-1) - torch.logsumexp(z, -1)
            res.append(lp.sum().item())
        del logits
    return res


def stats(diff, comps):
    return sum(diff) / N, sum(diff) / sum(map(len, comps))


ref = load(REF)
ref_samples = sample(ref, 0)
ref_on_ref = logp(ref, ref_samples)


def lastnum(t):
    a = re.findall(r"-?[0-9][0-9,]*(?:\.[0-9]+)?", t)
    return a[-1].replace(",", "") if a else None


def measure(model, tag, step):
    own = sample(model, 1)
    lp_own, ref_own = logp(model, own), logp(ref, own)
    fk = stats([a - b for a, b in zip(ref_on_ref, logp(model, ref_samples))], ref_samples)
    rk = stats([a - b for a, b in zip(lp_own, ref_own)], own)
    ent = stats([-a for a in lp_own], own)
    texts = [tok.decode(c, skip_special_tokens=True) for c in own]
    ans = [re.findall(r"#### (-?[0-9.,]+)", t) for t in texts]
    rec = {"tag": tag, "step": step, "fkl_seq": fk[0], "fkl_tok": fk[1], "rkl_seq": rk[0], "rkl_tok": rk[1],
           "ent_seq": ent[0], "ent_tok": ent[1],
           "rkl_seq_se": float(torch.tensor([a - b for a, b in zip(lp_own, ref_own)]).std()) / N ** 0.5, "len": sum(map(len, own)) / N,
           "frac_hash": sum("####" in t for t in texts) / N,
           "acc": sum(bool(a) and a[-1].replace(",", "").rstrip(".") == g for a, g in zip(ans, gold)) / N,
           "acc_lastnum": sum(lastnum(t) == g for t, g in zip(texts, gold)) / N,
           "examples": [[t[:300], t[-300:]] for t in texts[:3]]}
    print(json.dumps(rec), flush=True)


measure(ref, "reference", 0)
for path in sorted(glob.glob("/out/ckpt/*_s150/global_step_*/actor/huggingface")):
    tag = path.split("/")[3]
    step = int(re.search(r"global_step_(\d+)", path).group(1))
    m = load(path)
    measure(m, tag, step)
    del m
    torch.cuda.empty_cache()
print("DONE", flush=True)
