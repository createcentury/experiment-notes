#!/usr/bin/env python3
"""fkl.jsonl -> table (steps 50, 100, 150)."""
import json
R = [json.loads(l) for l in open("fkl.jsonl") if l.startswith("{")]
print(f"{'tag':22s}{'step':>5}{'fkl_tok':>9}{'rkl_tok':>9}{'fkl_seq':>9}{'rkl_seq':>9}{'rkl_se':>8}{'ent_tok':>8}{'len':>6}{'####':>6}{'acc':>6}{'last':>6}")
for r in sorted(R, key=lambda r: (r["tag"], r["step"])):
    print(f"{r['tag']:22s}{r['step']:5d}{r['fkl_tok']:9.4f}{r['rkl_tok']:9.4f}{r['fkl_seq']:9.1f}{r['rkl_seq']:9.1f}"
          f"{r['rkl_seq_se']:8.2f}{r['ent_tok']:8.3f}{r['len']:6.0f}{100*r['frac_hash']:6.0f}{100*r['acc']:6.1f}{100*r['acc_lastnum']:6.1f}")
