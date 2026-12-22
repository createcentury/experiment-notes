# Addendum (written after the main results were seen): B' = critic + 1-step TD advantage

Status: post hoc, exploratory. The main experiment (PREREG.md) is unchanged and is not re-run.

## Design

One extra configuration, everything else identical to B (same code path, same seeds 0-9, 8 epochs, no clip):

| name | advantage | clip |
|---|---|---|
| Bp_td | 1-step TD residual r + gamma V(s') - V(s) with a learned critic (GAE with lambda = 0), then normalised | none |

Bootstrapping at truncation and batch end is as in B. Purpose: separate "has a critic" from "uses multi-step GAE".

## Predictions (stated before running B')

- F1: median `final` of B' < median `final` of B.
- F2: median `final` of B' < median `final` of A. (low confidence, about 50%)
- F3: |outside(B') - outside(B)| < 0.1, i.e. ratio drift is set by the missing clip, not by the advantage type.
- F4: events(B') > events(C).

Scored by `judge_addendum.py`, run once, against the quantities defined in PREREG.md and the A/B/C results already on disk.
