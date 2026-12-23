import random
import pandas as pd
import pytest
from build_dataset import (RATIOS, INSTRUCTION_NO_ABSTAIN, cut_prefix, make_rows, sample_questions, clean_question, INSTRUCTION)

Q = "日本語では「感染爆発」と訳される、感染症や伝染病が世界的に流行することを指す言葉は何でしょう?"


def rec(i, q=Q, a="パンデミック"):
    return {"qid": f"Q{i}", "question": q, "answer": a, "answers": [a, "パンデミック（世界的流行）"],
            "original_answer": a, "competition": "t"}


def test_char_cut_lengths():
    for r in RATIOS:
        p = cut_prefix(Q, r, "char")
        assert Q.startswith(p) and len(p) == max(1, round(len(Q) * r))
    assert cut_prefix(Q, 1.0, "char") == Q


def test_clause_cut_is_prefix_on_boundaries():
    for r in RATIOS:
        p = cut_prefix(Q, r, "clause")
        assert Q.startswith(p) and (p == Q or p.endswith("、") or p.endswith("。"))
    assert cut_prefix(Q, 0.2, "clause") == "日本語では「感染爆発」と訳される、"
    assert cut_prefix(Q, 1.0, "clause") == Q
    assert len(cut_prefix("読点のない問題文です。", 0.2, "clause")) > 0


def test_bad_mode():
    with pytest.raises(ValueError):
        cut_prefix(Q, 0.5, "word")


def test_rows_columns_and_values():
    rows = make_rows([clean_question(rec(1))], "train", "char")
    assert len(rows) == 5
    df = pd.DataFrame(rows)
    assert {"prompt", "ground_truth", "remaining_ratio", "ratio", "data_source", "reward_model", "extra_info"} <= set(df.columns)
    assert list(df["ratio"]) == list(RATIOS)
    assert [round(x, 6) for x in df["remaining_ratio"]] == [0.8, 0.6, 0.4, 0.2, 0.0]
    r = rows[0]
    assert r["prompt"][0]["role"] == "user" and INSTRUCTION in r["prompt"][0]["content"]
    assert r["prompt"][0]["content"].endswith(r["extra_info"]["prefix"])
    assert r["reward_model"]["ground_truth"] == "パンデミック" and "パンデミック(世界的流行)" in r["extra_info"]["answers"]  # NFKC: full-width parens become ASCII
    assert rows[-1]["extra_info"]["prefix"] == rows[-1]["extra_info"]["full_question"]


def test_prompt_does_not_leak_ratio_or_answer():
    r = make_rows([clean_question(rec(1))], "train", "char")[1]
    text = r["prompt"][0]["content"]
    assert "0.4" not in text and "パンデミック" not in text


def test_sampling_is_deterministic_and_unique():
    recs = [rec(i, q=Q + str(i)) for i in range(50)] + [rec(3, q=Q + "3")]
    a = sample_questions(recs, 20, random.Random(0)); b = sample_questions(recs, 20, random.Random(0))
    assert [x["qid"] for x in a] == [x["qid"] for x in b]
    assert len({x["qid"] for x in a}) == 20


def test_short_or_empty_filtered():
    assert clean_question(rec(1, q="短い")) is None
    assert clean_question(rec(1, a="  ")) is None


def test_parquet_roundtrip(tmp_path):
    rows = make_rows([clean_question(rec(1))], "val", "clause")
    p = tmp_path / "x.parquet"; pd.DataFrame(rows).to_parquet(p, index=False)
    back = pd.read_parquet(p)
    assert len(back) == 5 and back.iloc[0]["extra_info"]["cut_mode"] == "clause"


def test_full_only_and_no_abstain_variants():
    rows = make_rows([clean_question(rec(1))], "train", "char", ratios=(1.0,), allow_abstain=False)
    assert len(rows) == 1 and rows[0]["ratio"] == 1.0
    text = rows[0]["prompt"][0]["content"]
    assert "ABSTAIN" not in text and INSTRUCTION_NO_ABSTAIN in text
    assert rows[0]["extra_info"]["prefix"] == rows[0]["extra_info"]["full_question"]
