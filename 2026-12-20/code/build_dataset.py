#!/usr/bin/env python3
"""Build the prefix-cut buzzer-quiz dataset (parquet, verl format).

Source: hotchpotch/jaqket_v1_qa_wikija_context (JAQKET v1 = the "AI-oh" quiz questions, CC BY-SA 4.0).
Only question / answer / answers are used (the Wikipedia context column is dropped).
Each sampled question is cut to the first `ratio` of its length for ratio in {0.2, 0.4, 0.6, 0.8, 1.0},
so n_questions * 5 rows are written. train and val questions come from different source splits (disjoint).

usage: build_dataset.py --out data --n_train 2000 --n_val 300 --seed 0 --cut_mode char|clause
"""
import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

SOURCE = "hotchpotch/jaqket_v1_qa_wikija_context"
DATA_SOURCE = "jaqket_quiz_prefix"
RATIOS = (0.2, 0.4, 0.6, 0.8, 1.0)
INSTRUCTION_NO_ABSTAIN = (
    "これはクイズです。問題文が途中で切れている場合があります。"
    "<think>...</think><answer>...</answer> の形式で出力してください。"
)
INSTRUCTION = (
    "これは早押しクイズです。問題文が途中で切れている場合があります。"
    "<think>...</think><answer>...</answer> の形式で出力し、"
    "まだ確定できない場合は <answer>ABSTAIN</answer> と答えてください。"
)
_CLAUSE_SPLIT = re.compile(r"(?<=[、。，,])")


def cut_prefix(question: str, ratio: float, mode: str = "char") -> str:
    """Return the prefix of `question` shown at `ratio` (ratio 1.0 returns the full question)."""
    if ratio >= 1.0:
        return question
    if mode == "char":
        return question[: max(1, round(len(question) * ratio))]
    if mode == "clause":
        clauses = [c for c in _CLAUSE_SPLIT.split(question) if c]
        budget, total, kept = ratio * len(question), 0, []
        for c in clauses:
            if kept and total + len(c) > budget:
                break
            kept.append(c)
            total += len(c)
        return "".join(kept)
    raise ValueError(f"unknown cut mode: {mode}")


def make_prompt(prefix: str, allow_abstain: bool = True) -> list[dict]:
    instruction = INSTRUCTION if allow_abstain else INSTRUCTION_NO_ABSTAIN
    return [{"role": "user", "content": f"{instruction}\n\n問題: {prefix}"}]


def make_rows(questions: list[dict], split: str, cut_mode: str, ratios=RATIOS, allow_abstain: bool = True) -> list[dict]:
    rows = []
    for q in questions:
        full = q["question"]
        for ratio in ratios:
            prefix = cut_prefix(full, ratio, cut_mode)
            meta = {
                "qid": q["qid"], "split": split, "ratio": ratio, "remaining_ratio": round(1.0 - ratio, 6),
                "actual_ratio": round(len(prefix) / len(full), 6), "cut_mode": cut_mode,
                "answers": q["answers"], "original_answer": q["original_answer"],
                "full_question": full, "prefix": prefix, "competition": q.get("competition", ""),
            }
            rows.append({
                "data_source": DATA_SOURCE,
                "prompt": make_prompt(prefix, allow_abstain),
                "ability": "quiz",
                "reward_model": {"style": "rule", "ground_truth": q["answer"]},
                "extra_info": meta,
                # flat columns requested for convenience / inspection
                "ground_truth": q["answer"],
                "remaining_ratio": round(1.0 - ratio, 6),
                "ratio": ratio,
                "qid": q["qid"],
            })
    return rows


def clean_question(record: dict) -> dict | None:
    question = unicodedata.normalize("NFKC", record["question"]).strip()
    answer = unicodedata.normalize("NFKC", record["answer"]).strip()
    if len(question) < 15 or not answer:
        return None
    answers = [unicodedata.normalize("NFKC", a).strip() for a in (record.get("answers") or []) if a and a.strip()]
    if answer not in answers:
        answers.insert(0, answer)
    return {"qid": record["qid"], "question": question, "answer": answer, "answers": answers,
            "original_answer": record.get("original_answer", answer), "competition": record.get("competition", "")}


def sample_questions(records, n: int, rng: random.Random) -> list[dict]:
    cleaned, seen = [], set()
    for r in records:
        c = clean_question(r)
        if c and c["qid"] not in seen:
            seen.add(c["qid"])
            cleaned.append(c)
    rng.shuffle(cleaned)
    return cleaned[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_val", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cut_mode", choices=["char", "clause"], default="char")
    ap.add_argument("--ratios", default=",".join(str(r) for r in RATIOS),
                    help="comma-separated shown fractions; use 1.0 for the full-text-only baseline")
    ap.add_argument("--no_abstain", action="store_true", help="drop the ABSTAIN instruction from the prompt")
    args = ap.parse_args()
    ratios = tuple(float(x) for x in args.ratios.split(","))

    import pandas as pd
    from datasets import load_dataset

    ds = load_dataset(SOURCE)
    rng = random.Random(args.seed)
    train_q = sample_questions(ds["train"], args.n_train, rng)
    val_q = sample_questions(ds["validation"], args.n_val, rng)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, qs in (("train", train_q), ("val", val_q)):
        rows = make_rows(qs, name, args.cut_mode, ratios, allow_abstain=not args.no_abstain)
        pd.DataFrame(rows).to_parquet(out / f"{name}.parquet", index=False)
        print(f"{name}: {len(qs)} questions -> {len(rows)} rows")
    stats = {"source": SOURCE, "seed": args.seed, "cut_mode": args.cut_mode, "ratios": list(ratios), "allow_abstain": not args.no_abstain,
             "n_train_questions": len(train_q), "n_val_questions": len(val_q)}
    (out / "build_info.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
