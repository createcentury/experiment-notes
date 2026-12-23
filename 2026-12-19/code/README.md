# verl quickstart: PPO vs GRPO on GSM8K (2026-12-19): code

The exact launch scripts used for the two runs on the page.

| file | purpose |
|---|---|
| `inner_ppo.sh` | runs inside the container: GSM8K preprocessing, then `verl.trainer.main_ppo` with the quickstart PPO settings (GAE, learned critic) |
| `inner_grpo.sh` | same, with `algorithm.adv_estimator=grpo`, `rollout.n=5`, `use_kl_loss=True` (coef 0.001, low_var_kl), no critic |
| `run_docker.sh` | `bash run_docker.sh ppo` or `grpo`: starts `verlai/verl:vllm024.dev2` with verl mounted |
| `../data/verl/*.csv` | the per-step metrics the page tables are built from |

Pinned: verl commit `ce195c9` (2026-07-28), image `verlai/verl:vllm024.dev2`, Qwen2.5-0.5B-Instruct, batch 256, 2 epochs = 58 steps.

## Reproduction status
**Not re-run for this write-up** (the GPU was busy). The scripts are copies of the ones that produced the reported runs (only the log file names inside
the scripts were shortened); `run_docker.sh` is a generic version of the original launcher, which also started a GPU logger.
Expect the numbers to differ somewhat on a rerun: one run per method, no seeds fixed or repeated (see the page's caveats).
