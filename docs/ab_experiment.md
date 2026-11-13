# Label a/b experiment (November 12, 2026)

Branch: `helinda/train-ab`. Base: `14fdd61`.

## Purpose and status

Both labels completed 40,000 updates and 120 validation / 170 test episodes each.
Tracked results are in `results/dp/`; the English analysis is in README.
Weights are local; no HF upload or master push has been performed.

Complete the missing measured-position (a) and commanded-target (b) policies for the
November 13 proposal milestone. This file records the protocol; the README records completed results.
Training/evaluation is complete only when `results/ab/COMPLETE` exists. Until then,
do not report either model as fully trained or invent success counts.

## Fixed comparison protocol

- Dataset: `Lo-Fi-gahara/wipe-labels`, K500; 384 training episodes, 48 validation episodes.
- Labels: a = next measured ball-center position; b = expert commanded equilibrium target.
- Seed 0, world frame, 16 observation dimensions, observation history 2.
- Temporal U-Net dimensions 256/512/1024 (65.7M parameters).
- 40,000 steps, batch 256, AdamW, learning rate 1e-4, weight decay 1e-6.
- 100 diffusion training steps, 16 DDIM inference steps, EMA weights.
- Predict 16 targets, execute 8; policy timestep 0.05 s, episode horizon 50 s.
- Evaluate checkpoint 40000, matching the previously reported c/c-prime final checkpoints.
- Validation: 12 training-table conditions x 10 scenes = 120 episodes.
- Test: 17 conditions x 10 scenes = 170 episodes (120 ID + 50 OOD).
- Coverage: current work-based default, threshold 0.06 J; uncovered <= 0.1 and peak <= 20 N.
- Execution device: local Apple MPS, float32. Previous c/c-prime runs used CUDA AMP;
  compute precision differs, so this is not bitwise replication of their training environment.
- Single seed only; these runs do not establish multi-seed robustness.

Dataset hashes and a compact copy of actual run configurations are exported to
`results/ab/` by the completion script. Verify older c/c-prime evaluation configurations
before treating their metrics as a fully controlled comparison with current work coverage.

## Running and resuming

From the repository root with training and Drake dependencies installed:

```sh
.venv/bin/python -u scripts/complete_ab_experiment.py --device mps
```

The completion script trains a then b sequentially to avoid competing for GPU memory,
then evaluates both on validation and test scenes. Training resumes from
`runs/K500_<label>_s0/ckpt_last.pt`; evaluation resumes from raw per-episode logs.
Do not run a second trainer on an output folder already used by a live trainer.

For this initial launch, label a was started separately. One completion process was
started with `--wait-for-a`; it waits for a, trains b, then runs both evaluations.
If interrupted, ensure the original processes have stopped before rerunning the command
above. A failed command stops the pipeline; inspect its log before resuming.

## Where to inspect progress

- `logs/K500_a_s0_train.log`, `logs/K500_b_s0_train.log`: training output (every 2,000 steps).
- `runs/K500_<label>_s0/log.csv`: loss and offline validation error.
- `logs/ab_pipeline.log`: pipeline stages or failures.
- `logs/K500_<label>_s0_<val,test>_eval.log`: closed-loop evaluation output.
- `results/ab/`: exported training curves, actual configuration, per-episode CSVs and summary.
- `results/ab/COMPLETE`: created only after both full training/evaluation runs finish.

A 10-step, two-episode full-model preflight passed on MPS. Its outputs are in
`runs/ab_preflight/`; this is only an execution check, not an experimental result.

## Review and merge

Keep model weights and raw logs outside Git (`runs/`, `logs/`, and `results/raw/` are
ignored). Commit compact configurations, evaluation CSVs, plots, and a result discussion
once complete. Upload trained weights separately if needed. No master merge or push has
been performed by this workflow. Before merging, check scene counts, identical coverage
settings, and failures, then update the report with measured results.
