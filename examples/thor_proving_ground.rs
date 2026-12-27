//! Thor proving-ground harness for training-throttle.
//!
//! Run: `cargo run --release --example thor_proving_ground`
//!
//! Deterministic (fixed-seed LCG, no external crates). Measures:
//! 1. `Throttle::step` throughput vs. registered-signal count.
//! 2. Rate-bound invariant over 1,000,000 adversarial steps.
//! 3. Closed-loop simulation: throttled vs. fixed-rate control of a
//!    synthetic instability process (a model, not real training).
//! 4. `TokenBucket::allow` throughput and refill accounting.

use std::hint::black_box;
use std::time::Instant;
use training_throttle::{Signal, Throttle, ThrottleConfig, TokenBucket};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn unit(&mut self) -> f64 {
        (self.next() % 1_000_000) as f64 / 1_000_000.0
    }
}

fn throughput() {
    println!("== step throughput vs signal count ==");
    for &n in &[1usize, 4, 16, 64, 256] {
        let names: Vec<String> = (0..n).map(|i| format!("sig{i}")).collect();
        let mut t = Throttle::new(ThrottleConfig::default()).unwrap();
        for name in &names {
            t.add_signal(Signal::new(name, 1.0)).unwrap();
        }
        let steps = 200_000usize;
        let mut rng = Lcg(0x5eed);
        let start = Instant::now();
        let mut acc = 0.0f64;
        for _ in 0..steps {
            let obs: Vec<(&str, f64)> = names.iter().map(|s| (s.as_str(), rng.unit())).collect();
            acc += black_box(t.step(&obs).unwrap());
        }
        let secs = start.elapsed().as_secs_f64();
        println!(
            "signals={n:4} steps={steps} elapsed={secs:.3}s steps/sec={:.0} obs/sec={:.0} checksum={acc:.3}",
            steps as f64 / secs,
            (steps * n) as f64 / secs
        );
    }
}

fn invariant_sweep() {
    println!("\n== invariant sweep: 1,000,000 adversarial steps ==");
    let cfg = ThrottleConfig {
        threshold: 0.7,
        ema_alpha: 0.3,
        min_rate: 0.1,
        max_rate: 1.0,
        cooldown_steps: 5,
    };
    let mut t = Throttle::new(cfg.clone()).unwrap();
    for (name, w) in [
        ("loss", 1.5),
        ("grad_norm", 2.0),
        ("temp", 0.5),
        ("vram", 1.0),
    ] {
        t.add_signal(Signal::new(name, w)).unwrap();
    }
    let mut rng = Lcg(0xbad5eed);
    let (mut throttled, mut at_min, mut sum) = (0u64, 0u64, 0.0f64);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let start = Instant::now();
    for i in 0..1_000_000u64 {
        // Mostly calm signals, periodic correlated spikes (the failure
        // mode the crate exists for: everything goes wrong at once).
        let spike = if i % 997 < 40 { 3.0 } else { 0.0 };
        let rate = t
            .step(&[
                ("loss", 0.4 + rng.unit() * 0.4 + spike),
                ("grad_norm", 0.3 + rng.unit() * 0.5 + spike),
                ("temp", 0.5 + rng.unit() * 0.2 + spike * 0.3),
                ("vram", 0.6 + rng.unit() * 0.3),
            ])
            .unwrap();
        assert!(
            (cfg.min_rate..=cfg.max_rate).contains(&rate),
            "rate {rate} out of bounds at step {i}"
        );
        lo = lo.min(rate);
        hi = hi.max(rate);
        sum += rate;
        if rate < cfg.max_rate {
            throttled += 1;
        }
        if (rate - cfg.min_rate).abs() < 1e-12 {
            at_min += 1;
        }
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "steps=1000000 elapsed={secs:.3}s steps/sec={:.0} rate_min={lo:.4} rate_max={hi:.4} mean_rate={:.4} throttled_steps={throttled} at_min_rate_steps={at_min}",
        1_000_000.0 / secs,
        sum / 1_000_000.0
    );
}

fn closed_loop() {
    println!("\n== closed-loop simulation (synthetic instability model) ==");
    // Model: instability x grows with training rate and decays at a
    // fixed rate; x > 2.0 counts as diverged (progress that step is
    // wasted). dx = 0.05*rate - 0.04 + noise. Fixed rate 1.0 grows x
    // without bound; the throttle observes x and cuts rate.
    let steps = 100_000usize;
    for label in ["fixed-rate", "throttled"] {
        let mut rng = Lcg(0xc0ffee);
        let mut x = 0.3f64;
        let (mut progress, mut diverged, mut max_x) = (0.0f64, 0u64, 0.0f64);
        let mut t = Throttle::new(ThrottleConfig {
            threshold: 0.7,
            ema_alpha: 0.3,
            min_rate: 0.1,
            max_rate: 1.0,
            cooldown_steps: 5,
        })
        .unwrap();
        t.add_signal(Signal::new("instability", 1.0)).unwrap();
        for _ in 0..steps {
            let rate = if label == "throttled" {
                t.step(&[("instability", x)]).unwrap()
            } else {
                1.0
            };
            if x > 2.0 {
                diverged += 1;
            } else {
                progress += rate;
            }
            max_x = max_x.max(x);
            x = (x + 0.05 * rate - 0.04 + (rng.unit() - 0.5) * 0.004).max(0.0);
        }
        println!(
            "{label:11} steps={steps} useful_progress={progress:.1} diverged_steps={diverged} max_instability={max_x:.3} final_instability={x:.3}"
        );
    }
}

fn token_bucket() {
    println!("\n== TokenBucket ==");
    let mut bucket = TokenBucket::new(100.0, 0.25).unwrap();
    let calls = 10_000_000u64;
    let start = Instant::now();
    let mut allowed = 0u64;
    for _ in 0..calls {
        if black_box(bucket.allow()) {
            allowed += 1;
        }
    }
    let secs = start.elapsed().as_secs_f64();
    // Accounting: starts full (100), refills 0.25/call capped at 100.
    // Long-run allowed fraction must approach the refill rate 0.25.
    println!(
        "calls={calls} elapsed={secs:.3}s calls/sec={:.0} allowed={allowed} allowed_fraction={:.6} tokens_left={:.2}",
        calls as f64 / secs,
        allowed as f64 / calls as f64,
        bucket.available()
    );
    assert!((allowed as f64 / calls as f64 - 0.25).abs() < 0.001);
}

fn main() {
    throughput();
    invariant_sweep();
    closed_loop();
    token_bucket();
    println!("\nALL INVARIANTS HELD");
}
