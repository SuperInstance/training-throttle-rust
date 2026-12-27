# training-throttle

ML training backpressure controller — signal-weighted multi-signal
throttling with EMA smoothing and token-bucket rate limiting.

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
let mut throttle = Throttle::new(config);
throttle.add_signal(Signal::new("loss", 1.5));
throttle.add_signal(Signal::new("grad_norm", 2.0));

let rate = throttle.step(&[("loss", 0.5), ("grad_norm", 0.3)]);
assert!(rate > 0.0);
```

## Components

- **Signal**: Named metric with weight and EMA state
- **Throttle**: Multi-signal composite scoring with cooldown
- **TokenBucket**: Standalone token-bucket rate limiter

## Proving ground

Measured at scale on a Jetson AGX Thor (throughput, invariants,
closed-loop simulation): see
[`docs/THOR-PROVING-GROUND.md`](docs/THOR-PROVING-GROUND.md).
Reproduce with `cargo run --release --example thor_proving_ground`.

## License

MIT
