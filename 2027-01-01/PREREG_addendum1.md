# Addendum 1 (2026-12-28, before the first run of the design)
`run_all.sh` now passes `--reward_bounds_cache_dir=$HOME/vf/cache`, so the reward range of the task is scanned over the shards once instead of at the start of every run (the cache file holds only min/max reward of the task, the same for every method and seed). No change to the design, metrics, hypotheses or predictions.
