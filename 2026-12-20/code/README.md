# quiz-optstop: buzzer quiz x optimal stopping x RLVR

Minimal single-turn GRPO experiment (verl + vLLM, Qwen2.5-3B-Instruct): given a prefix-cut quiz question
(20/40/60/80/100 % of the text), the model answers or writes `<answer>ABSTAIN</answer>`.
No ABSTAIN label is ever given; the asymmetric reward alone should make the model abstain when unsure and buzz early when sure.

Reward (ratio = shown fraction): correct `1 + alpha (1 - ratio)`, wrong `-beta`, ABSTAIN `0`, format violation `-0.5`.
Answering beats abstaining iff `p > beta / (1 + alpha (1 - ratio) + beta)`.
Settings: Baseline `alpha=0, beta=0.5`; Aggressive `alpha=1, beta=0.5`; Conservative `alpha=0, beta=1.5`.

Full-text-only controls (same 2000 train / 300 val questions, same steps x batch x n, so the same compute; only the input differs):
- `fullonly_acc`: `build_dataset.py --out data_full_noabs --ratios 1.0 --no_abstain`, reward `alpha=0, beta=0` (plain accuracy RLVR; no abstain option).
- `fullonly_abstain`: `--ratios 1.0` with the ABSTAIN prompt, same reward as the treatment (`alpha, beta`): isolates the effect of the prefix inputs.

How the result is read (decide before looking at numbers):
- A (strongest): at ratio 1.0 the prefix-trained model beats `fullonly_acc` on accuracy over ALL questions (abstain counted as wrong).
- B: same ratio-1.0 accuracy, but fewer wrong answers at equal coverage and higher expected reward at ratios 0.4-0.8.
- Accuracy among answered questions alone is not evidence (abstaining on hard questions raises it trivially): report accuracy over all questions and the risk-coverage curve.
- Single seed and 300 val questions give about +-3 points of binomial noise: use all 980 source-validation questions and several seeds before claiming a difference.

## Status
- [x] `build_dataset.py`: JAQKET v1 (`hotchpotch/jaqket_v1_qa_wikija_context`, CC BY-SA 4.0), 2000 train + 300 val questions x 5 ratios, `--cut_mode char|clause`
- [x] `reward_fn.py`: verl custom reward (`QUIZ_ALPHA`, `QUIZ_BETA`), unit tests in `tests/`
- [x] `run_grpo.sh` (verl GRPO, 1 GPU); smoke test and the three settings: in progress
- [ ] `eval_plot.py` (per-ratio accuracy / abstain rate / coverage / expected reward)

## Usage
```
uv sync
uv run pytest -q
uv run python build_dataset.py --out data --n_train 2000 --n_val 300 --seed 0 --cut_mode char
```
verl: `custom_reward_function.path=$PWD/reward_fn.py custom_reward_function.name=compute_score`
(extra_info carries `ratio` and the answer aliases).

## Notes
- train and val questions come from different source splits (no overlap).
- Prompts contain neither the ratio nor the answer. `prompt` is a chat message list (verl format).
- Answer matching: NFKC, lowercase, katakana -> hiragana, punctuation/space removal, gold aliases, `(...)` notes.
  A `(...)` note inside a prediction is not accepted as a second answer, and two `<answer>` blocks count as a format violation (no hedging).
- Matching is not perfect: 5 of 10,000 random other-question gold answers were accepted by coincidence.

## Limitations and future work
- Reward design vs. vanilla accuracy: the break-even for answering is p > beta / (1 + alpha(1 - ratio) + beta), so the
  right (alpha, beta) depends on the base model's accuracy p. With Qwen2.5-3B-Instruct the vanilla all-question
  accuracy is about 2%, and abstention rises quickly (3-step smoke: abstain 0.53 -> 0.89). A systematic study of how
  the reward parameters should be set as a function of the base accuracy (and of the model choice) is out of scope
  here and left as future work.
- Transfer to real services (user-typed prompts, latency, wasted speculative compute) is not tested.

## Reproduction status (2026-12-23)
- `uv run pytest -q`: **41 passed** (checked on a Mac, CPU, from this directory).
- `build_dataset.py --out data --n_train 2000 --n_val 300 --seed 0 --cut_mode char` rebuilt from the Hugging Face dataset:
  all 10,000 train and 1,500 val rows are **identical** to the ones used for training (compared row by row). The files are not byte-identical:
  parquet metadata differs, and `build_info.json` has one extra key (`allow_abstain`) because the script gained the `--no_abstain` option after the data was built.
- **Not re-run** (GPU busy): `run_grpo.sh` (verl GRPO, needs a 96 GB GPU and the verl docker image of the page), `eval_vllm.py`, `make_adapter.py`. The reported tables came from those runs; the per-model results are in `../../data/*.json`.
- The dataset itself (JAQKET, CC BY-SA 4.0) is downloaded by `build_dataset.py`; it is not copied here.
