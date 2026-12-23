"""Turn the LoRA weights in a verl FSDP checkpoint (world size 1) into a PEFT adapter directory.

usage: python make_adapter.py --base google/gemma-3-12b-it --ckpt <.../global_step_N/actor> --out <dir>
Merging into bf16 base weights would round away most of a small LoRA delta (max |delta| ~3e-4),
so evaluation keeps the adapter separate (vLLM enable_lora), like verl's own rollout does.
Only language-model modules are kept (the vision tower is never trained on text-only data).
"""
import argparse
import json
import os

import torch
from safetensors.torch import save_file

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.ckpt, "lora_train_meta.json")))
    sd = torch.load(os.path.join(args.ckpt, "model_world_size_1_rank_0.pt"), map_location="cpu",
                    mmap=True, weights_only=False)
    out = {}
    for k, v in sd.items():
        if "lora_" in k and "language_model" in k:
            out[k.replace(".default.weight", ".weight")] = v.contiguous().clone()
    os.makedirs(args.out, exist_ok=True)
    save_file(out, os.path.join(args.out, "adapter_model.safetensors"))
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": meta["r"], "lora_alpha": meta["lora_alpha"],
           "target_modules": TARGETS, "lora_dropout": 0.0, "bias": "none", "base_model_name_or_path": args.base,
           "inference_mode": True}
    json.dump(cfg, open(os.path.join(args.out, "adapter_config.json"), "w"), indent=1)
    print("adapter tensors:", len(out), "r", meta["r"], "alpha", meta["lora_alpha"])


if __name__ == "__main__":
    main()
