# training-throttle

ML training backpressure controller — signal-weighted multi-signal
throttling with EMA smoothing, plus a token bucket counted in calls.

## Why multi-signal?

Training instability rarely comes from one signal. It comes from the
*interaction* of signals — loss spiking while gradient norm explodes
while temperature rises. A single-signal controller misses the pattern.

## Usage

```rust
use training_throttle::{Throttle, ThrottleConfig, Signal};

let config = ThrottleConfig {
    threshold: 0.7,
    ema_alpha: 0.3,
    min_rate: 0.1,
    max_rate: 1.0,
    cooldown_steps: 5,
};
let mut throttle = Throttle::new(config)?;
throttle.add_signal(Signal::new("loss", 1.5))?;
throttle.add_signal(Signal::new("grad_norm", 2.0))?;

let rate = throttle.step(&[("loss", 0.5), ("grad_norm", 0.3)])?;
assert!(rate > 0.0);
# Ok::<(), training_throttle::ThrottleError>(())
```

## Components

- **Signal**: Named metric with weight and EMA state
- **Throttle**: Multi-signal composite scoring with cooldown
- **TokenBucket**: Standalone token bucket. It refills per call, not per second.

A NaN or infinite value, or an unknown signal name, is an error and drops the
rate to `min_rate`.

## Proving ground

Measured at scale on a Jetson AGX Thor (throughput, invariants,
closed-loop simulation): see
[`docs/THOR-PROVING-GROUND.md`](docs/THOR-PROVING-GROUND.md).
Reproduce with `cargo run --release --example thor_proving_ground`.

## License

MIT

## Install

```toml
[dependencies]
training-throttle = "0.2"
```

Smallest runnable use: `cargo run --example basic`.

## Limitations

The controller reacts to the signals you feed it; it does not read loss,
gradients, or hardware state itself, and the token bucket refills per
call, not per second — call cadence is part of the tuning. Bad input
(NaN/infinite values, unknown signal names) is an error and drops the
rate to `min_rate` rather than being smoothed over.

## Related crates

[qprobe](https://crates.io/crates/qprobe) ·
[palaver-math](https://crates.io/crates/palaver-math).
