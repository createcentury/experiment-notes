# Addendum 2 (2026-12-28, before the first run of the design)
`judge_vf.py` read the method directory of VF as `value_forcing`; the runner writes it as `vf` (the key in `reproduce.py`), and the judge root is `exp/ladder/ogbench`. The judge now uses `vf` and its usage line names the root. Tested on synthetic data only. No change to design, metrics, hypotheses or predictions.
