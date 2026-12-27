# Thor proving ground — training-throttle

Measured 2026-12-26 on the fleet's Jetson AGX Thor, exercising the
crate's real API at scale. Every number below is copied from the
harness output on that run; nothing is estimated. Checksums are
deterministic (fixed-seed LCG); wall-clock rates vary run to run on
this shared box (two runs are noted where they differed materially).

## Hardware / toolchain

- Jetson AGX Thor (`thor`), aarch64, Linux 6.8.12-1029-tegra
- 14 CPU cores, 122 GiB RAM (shared with other fleet work during the run)
- cargo 1.100.1, rustc 1.100.1, release profile
- Harness: `examples/thor_proving_ground.rs`, no external crates

Reproduce:

```sh
cargo run --release --example thor_proving_ground
```

## 1. `Throttle::step` throughput vs. signal count

200,000 steps per row. The harness allocates a fresh observation
`Vec` per step and generates values with an LCG inside the timed
loop, so these are conservative (allocation + RNG included).

| signals | elapsed | steps/sec | observations/sec |
|--------:|--------:|----------:|-----------------:|
| 1   | 0.012 s | 17,222,481 | 17,222,481 |
| 4   | 0.026 s | 7,696,627  | 30,786,508 |
| 16  | 0.079 s | 2,545,519  | 40,728,302 |
| 64  | 0.272 s | 734,223    | 46,990,275 |
| 256 | 1.052 s | 190,191    | 48,688,930 |

What it proves: per-step cost is linear in registered signals (each
step updates every signal's EMA and recomputes the weighted
composite), while per-observation throughput *rises* with signal
count and saturates near ~49M observations/sec — the fixed per-step
overhead amortizes. Even at 256 signals the controller sustains
~190k steps/sec, orders of magnitude above any real training loop's
step rate; the controller will never be the bottleneck.

## 2. Rate-bound invariant, 1,000,000 adversarial steps

Four weighted signals (loss 1.5, grad_norm 2.0, temp 0.5, vram 1.0),
threshold 0.7, EMA alpha 0.3, min rate 0.1, cooldown 5. Mostly calm
signals with correlated spikes (+3.0 on loss/grad_norm/temp for 40 of
every 997 steps) — the interaction failure mode the crate exists for.

```
steps=1000000 elapsed=0.090s steps/sec=11083717 rate_min=0.1000
rate_max=1.0000 mean_rate=0.9590 throttled_steps=49305
at_min_rate_steps=40127
```

What it proves: the returned rate never left `[min_rate, max_rate]`
(asserted every step), throttling engaged on 4.93% of steps under
periodic correlated spikes, and mean rate stayed at 0.959 — the
controller intervenes during spikes without materially slowing the
calm majority.

## 3. Closed-loop simulation: throttled vs. fixed rate

A synthetic instability model (explicitly a model, not real
training): instability `x` evolves as `x += 0.05*rate - 0.04 + noise`;
`x > 2.0` counts as diverged and that step's progress is wasted. The
throttle observes `x` as its single signal (threshold 0.7, cooldown
5); the baseline runs at fixed rate 1.0. 100,000 steps each, same
noise seed.

```
fixed-rate  steps=100000 useful_progress=172.0   diverged_steps=99828
            max_instability=999.672 final_instability=999.683
throttled   steps=100000 useful_progress=80021.5 diverged_steps=0
            max_instability=0.817   final_instability=0.761
```

What it proves: in a process where instability grows with rate and
decays at a fixed rate, fixed-rate control diverges by construction
(`dx = +0.01`/step at rate 1.0) while the EMA + threshold + cooldown
controller bounds instability below 0.82 for all 100,000 steps and
converts 80% of the nominal step budget into useful progress. This
validates the control loop's shape (bounded state, no oscillation
blow-up), not any claim about a specific real training workload.

## 4. TokenBucket accounting

```
calls=10000000 elapsed=0.036s calls/sec=280943559 allowed=2500099
allowed_fraction=0.250010 tokens_left=0.75
```

Capacity 100, refill 0.25/call: over 10M calls the allowed fraction
converges to the refill rate (0.250010 vs. 0.25, the excess being
the initial full bucket), at ~281M calls/sec.

## Cross-device stub (ProArt / RTX 4050)

For the ProArt lane to fill in on the RTX 4050 host (CPU side; this
crate is CPU-only):

```sh
cargo run --release --example thor_proving_ground
```

| metric | Thor (measured above) | ProArt (TODO) |
|---|---|---|
| step throughput, 4 signals | 7,696,627 steps/sec | 11,673,848 steps/sec |
| invariant sweep | 11,083,717 steps/sec | 10,504,944 steps/sec |
| TokenBucket | 280,943,559 calls/sec | 457,457,358 calls/sec |
| checksums / invariants | as printed | matched exactly |

The deterministic checksums and invariant counts must match the Thor
run bit-for-bit; only the rates should move.

Measured 2026-12-26 on the ProArt (x86-64, RTX 4050 host, CPU side) under fleet load; deterministic counts/checksums matched the Thor run exactly, only rates moved.
