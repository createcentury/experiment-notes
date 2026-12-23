"""Evaluate a model on the prefix-cut quiz validation set with plain vLLM (no verl, no FSDP).

Used to (a) measure the vanilla accuracy of candidate models before training and
(b) evaluate saved checkpoints (HF format) per ratio.

usage (inside the verl docker image, which ships vllm):
  python eval_vllm.py --model Qwen/Qwen3-8B --data data/val.parquet --out out/qwen3_8b \
      [--alpha 0 --beta 0.5] [--no_think] [--max_tokens 384] [--gpu_util 0.85]

Writes <out>.json (per-ratio and overall metrics) and <out>.jsonl (every generation).
Metrics are over ALL questions (abstain = not correct), plus accuracy among answered.
Greedy decoding (temperature 0), like verl's default validation.
"""
import argparse
import json
import os
from collections import defaultdict

import pandas as pd

from reward_fn import compute_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/val.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--max_tokens", type=int, default=384)
    ap.add_argument("--gpu_util", type=float, default=0.85)
    ap.add_argument("--max_model_len", type=int, default=1024)
    ap.add_argument("--no_think", action="store_true", help="pass enable_thinking=False to the chat template")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lora_path", default=None, help="PEFT adapter dir (vLLM enable_lora)")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    df = pd.read_parquet(args.data)
    if args.limit:
        df = df.iloc[: args.limit]
    msgs = [list(map(dict, p)) for p in df["prompt"]]

    llm = LLM(args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_util,
              max_model_len=args.max_model_len, enable_prefix_caching=True,
              enable_lora=bool(args.lora_path), max_lora_rank=64)
    kw = {"enable_thinking": False} if args.no_think else {}
    lora = None
    if args.lora_path:
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("trained", 1, args.lora_path)
    outs = llm.chat(msgs, SamplingParams(temperature=0.0, max_tokens=args.max_tokens),
                    chat_template_kwargs=kw or None, lora_request=lora)

    rows = []
    for i, o in enumerate(outs):
        r = df.iloc[i]
        text = o.outputs[0].text
        ei = r["extra_info"]
        sc = compute_score(r["data_source"], text, r["reward_model"]["ground_truth"], ei,
                           alpha=args.alpha, beta=args.beta)
        rows.append({"qid": ei["qid"], "ratio": float(ei["ratio"]), "text": text,
                     "n_tokens": len(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason, **sc})

    keys = ["format_ok", "answered", "abstain", "correct", "score"]
    by = defaultdict(list)
    for x in rows:
        by[x["ratio"]].append(x)
        by["all"].append(x)

    def summarize(xs):
        n = len(xs)
        d = {"n": n}
        for k in keys:
            d[k] = sum(float(x[k]) for x in xs) / n
        ans = [x for x in xs if x["answered"]]
        d["acc_among_answered"] = (sum(float(x["correct"]) for x in ans) / len(ans)) if ans else None
        d["truncated"] = sum(x["finish"] == "length" for x in xs) / n
        d["mean_tokens"] = sum(x["n_tokens"] for x in xs) / n
        return d

    res = {"model": args.model, "alpha": args.alpha, "beta": args.beta, "no_think": args.no_think,
           "metrics": {str(k): summarize(v) for k, v in sorted(by.items(), key=lambda kv: str(kv[0]))}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(args.out + ".jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
