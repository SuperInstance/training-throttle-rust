//! # training-throttle
//!
//! ML training backpressure controller.
//!
//! Monitors multiple signals (loss, gradient norm, temperature, VRAM,
//! custom metrics), smooths them with EMA, applies weighted scoring,
//! and throttles training rate when the composite score exceeds a threshold.
//!
//! ## Why?
//!
//! Training instability rarely comes from one signal. It comes from
//! the *interaction* of signals — loss spiking while gradient norm
//! explodes while temperature rises. A single-signal controller misses
//! the pattern. A multi-signal weighted controller sees it.
//!
//! ## Example
//!
//! ```
//! use training_throttle::{Throttle, ThrottleConfig, Signal};
//!
//! let config = ThrottleConfig {
//!     threshold: 0.7,
//!     ema_alpha: 0.3,
//!     min_rate: 0.1,
//!     max_rate: 1.0,
//!     cooldown_steps: 5,
//! };
//! let mut throttle = Throttle::new(config);
//! throttle.add_signal(Signal::new("loss", 1.5));
//! throttle.add_signal(Signal::new("grad_norm", 2.0));
//!
//! let rate = throttle.step(&[("loss", 0.5), ("grad_norm", 0.3)]);
//! assert!(rate > 0.0);
//! ```

use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Signal
// ---------------------------------------------------------------------------

/// A named signal with a weight.
///
/// The weight determines how much this signal contributes to the
/// composite score. Higher weight = more influence on throttling.
#[derive(Debug, Clone)]
pub struct Signal {
    /// Signal name (must match the key in `Throttle::step`).
    pub name: String,
    /// Weight in the composite score.
    pub weight: f64,
    /// EMA-smoothed value.
    pub ema: f64,
    /// Whether this signal has been observed at least once.
    pub initialized: bool,
}

impl Signal {
    /// Create a new signal with the given name and weight.
    pub fn new(name: &str, weight: f64) -> Self {
        Self {
            name: name.to_string(),
            weight,
            ema: 0.0,
            initialized: false,
        }
    }

    /// Update the EMA with a new observation.
    pub fn update(&mut self, value: f64, alpha: f64) {
        if !self.initialized {
            self.ema = value;
            self.initialized = true;
        } else {
            self.ema = alpha * value + (1.0 - alpha) * self.ema;
        }
    }
}

// ---------------------------------------------------------------------------
// ThrottleConfig
// ---------------------------------------------------------------------------

/// Configuration for the throttling controller.
#[derive(Debug, Clone)]
pub struct ThrottleConfig {
    /// Composite score above which throttling activates (0.0–1.0+).
    pub threshold: f64,
    /// EMA smoothing factor (0.0–1.0). Higher = more responsive.
    pub ema_alpha: f64,
    /// Minimum rate multiplier (never throttle below this).
    pub min_rate: f64,
    /// Maximum rate multiplier (no throttling above this).
    pub max_rate: f64,
    /// Steps to wait after throttling before resuming full rate.
    pub cooldown_steps: usize,
}

impl Default for ThrottleConfig {
    fn default() -> Self {
        Self {
            threshold: 0.7,
            ema_alpha: 0.3,
            min_rate: 0.1,
            max_rate: 1.0,
            cooldown_steps: 5,
        }
    }
}

// ---------------------------------------------------------------------------
// Throttle
// ---------------------------------------------------------------------------

/// The multi-signal training throttle.
#[derive(Debug)]
pub struct Throttle {
    config: ThrottleConfig,
    signals: HashMap<String, Signal>,
    cooldown: usize,
    current_rate: f64,
}

impl Throttle {
    /// Create a new throttle with the given config.
    pub fn new(config: ThrottleConfig) -> Self {
        Self {
            config,
            signals: HashMap::new(),
            cooldown: 0,
            current_rate: 1.0,
        }
    }

    /// Register a signal. Must be done before stepping.
    pub fn add_signal(&mut self, signal: Signal) {
        self.signals.insert(signal.name.clone(), signal);
    }

    /// Number of registered signals.
    pub fn signal_count(&self) -> usize {
        self.signals.len()
    }

    /// Current throttle rate (1.0 = full speed).
    pub fn rate(&self) -> f64 {
        self.current_rate
    }

    /// Advance one step. `observations` is a slice of (signal_name, value)
    /// pairs. Returns the current throttle rate after this step.
    pub fn step(&mut self, observations: &[(&str, f64)]) -> f64 {
        // Update signal EMAs.
        for (name, value) in observations {
            if let Some(sig) = self.signals.get_mut(*name) {
                sig.update(*value, self.config.ema_alpha);
            }
        }

        // Compute composite score.
        let mut total_weight = 0.0;
        let mut weighted_sum = 0.0;
        for sig in self.signals.values() {
            if sig.initialized {
                weighted_sum += sig.weight * sig.ema;
                total_weight += sig.weight;
            }
        }

        let composite = if total_weight > 0.0 {
            weighted_sum / total_weight
        } else {
            0.0
        };

        // Apply throttling logic.
        if self.cooldown > 0 {
            self.cooldown -= 1;
            self.current_rate = self.config.min_rate;
        } else if composite > self.config.threshold {
            // Scale rate inversely with how far above threshold we are.
            let excess = (composite - self.config.threshold) / self.config.threshold.max(1e-10);
            let scale = 1.0 / (1.0 + excess);
            self.current_rate = (self.config.min_rate
                + (self.config.max_rate - self.config.min_rate) * scale)
                .clamp(self.config.min_rate, self.config.max_rate);
            if self.current_rate < self.config.max_rate * 0.9 {
                self.cooldown = self.config.cooldown_steps;
            }
        } else {
            self.current_rate = self.config.max_rate;
        }

        self.current_rate
    }

    /// Current EMA for a named signal (None if not registered or not yet observed).
    pub fn signal_ema(&self, name: &str) -> Option<f64> {
        self.signals.get(name).and_then(|s| {
            if s.initialized {
                Some(s.ema)
            } else {
                None
            }
        })
    }

    /// Reset all signals and cooldown.
    pub fn reset(&mut self) {
        for sig in self.signals.values_mut() {
            sig.ema = 0.0;
            sig.initialized = false;
        }
        self.cooldown = 0;
        self.current_rate = 1.0;
    }
}

// ---------------------------------------------------------------------------
// Rate limiter (token bucket)
// ---------------------------------------------------------------------------

/// A simple token-bucket rate limiter for training steps.
#[derive(Debug)]
pub struct TokenBucket {
    capacity: f64,
    tokens: f64,
    refill_rate: f64,
}

impl TokenBucket {
    /// Create a new token bucket.
    ///
    /// - `capacity`: maximum tokens the bucket can hold.
    /// - `refill_rate`: tokens added per `allow()` call.
    pub fn new(capacity: f64, refill_rate: f64) -> Self {
        Self {
            capacity,
            tokens: capacity,
            refill_rate,
        }
    }

    /// Try to consume one token. Returns true if allowed.
    pub fn allow(&mut self) -> bool {
        self.tokens = (self.tokens + self.refill_rate).min(self.capacity);
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
            true
        } else {
            false
        }
    }

    /// Current token count.
    pub fn available(&self) -> f64 {
        self.tokens
    }

    /// Whether the bucket is full.
    pub fn is_full(&self) -> bool {
        self.tokens >= self.capacity
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signal_ema_initializes() {
        let mut sig = Signal::new("loss", 1.0);
        assert!(!sig.initialized);
        sig.update(0.5, 0.3);
        assert!(sig.initialized);
        assert!((sig.ema - 0.5).abs() < 1e-10);
    }

    #[test]
    fn signal_ema_smooths() {
        let mut sig = Signal::new("grad", 1.0);
        sig.update(1.0, 0.5); // ema = 1.0
        sig.update(0.0, 0.5); // ema = 0.5*0.0 + 0.5*1.0 = 0.5
        assert!((sig.ema - 0.5).abs() < 1e-10);
        sig.update(0.0, 0.5); // ema = 0.25
        assert!((sig.ema - 0.25).abs() < 1e-10);
    }

    #[test]
    fn throttle_no_throttle_below_threshold() {
        let config = ThrottleConfig {
            threshold: 0.7,
            ..Default::default()
        };
        let mut t = Throttle::new(config);
        t.add_signal(Signal::new("loss", 1.0));
        let rate = t.step(&[("loss", 0.3)]);
        assert!((rate - 1.0).abs() < 1e-10); // no throttle
    }

    #[test]
    fn throttle_throttles_above_threshold() {
        let config = ThrottleConfig {
            threshold: 0.5,
            min_rate: 0.1,
            max_rate: 1.0,
            ema_alpha: 0.5,
            cooldown_steps: 3,
        };
        let mut t = Throttle::new(config);
        t.add_signal(Signal::new("loss", 1.0));
        t.add_signal(Signal::new("grad", 2.0));

        // Push both signals high.
        let rate = t.step(&[("loss", 10.0), ("grad", 10.0)]);
        assert!(rate < 1.0); // should throttle
        assert!(rate >= 0.1); // but not below min
    }

    #[test]
    fn throttle_respects_min_rate() {
        let config = ThrottleConfig {
            threshold: 0.01, // very low threshold
            min_rate: 0.2,
            max_rate: 1.0,
            ema_alpha: 0.9,
            cooldown_steps: 0,
        };
        let mut t = Throttle::new(config);
        t.add_signal(Signal::new("x", 1.0));
        let rate = t.step(&[("x", 1000.0)]);
        assert!(rate >= 0.2); // never below min_rate
    }

    #[test]
    fn throttle_cooldown() {
        let config = ThrottleConfig {
            threshold: 0.5,
            min_rate: 0.1,
            max_rate: 1.0,
            ema_alpha: 0.5,
            cooldown_steps: 2,
        };
        let mut t = Throttle::new(config);
        t.add_signal(Signal::new("x", 1.0));

        t.step(&[("x", 1.5)]); // spike: ema=1.5 > 0.5 → throttle + cooldown
        assert!(t.rate() < 1.0);
        assert_eq!(t.cooldown, 2);

        t.step(&[("x", 0.0)]); // cooldown: still throttled (ema=0.75)
        assert!(t.rate() < 1.0);
        assert_eq!(t.cooldown, 1);

        t.step(&[("x", 0.0)]); // cooldown: still throttled (ema=0.375)
        assert_eq!(t.cooldown, 0);

        t.step(&[("x", 0.0)]); // cooldown over, ema=0.1875 < 0.5 → full rate
        assert!((t.rate() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn throttle_reset() {
        let config = ThrottleConfig {
            threshold: 0.5,
            cooldown_steps: 3,
            ..Default::default()
        };
        let mut t = Throttle::new(config);
        t.add_signal(Signal::new("x", 1.0));
        t.step(&[("x", 10.0)]);
        assert!(t.rate() < 1.0);
        t.reset();
        assert!((t.rate() - 1.0).abs() < 1e-10);
        assert!(t.signal_ema("x").is_none()); // not initialized after reset
    }

    #[test]
    fn throttle_unknown_signal_ignored() {
        let config = ThrottleConfig::default();
        let mut t = Throttle::new(config);
        t.add_signal(Signal::new("loss", 1.0));
        // "unknown" is not registered; should not panic.
        let rate = t.step(&[("loss", 0.3), ("unknown", 99.0)]);
        assert!((rate - 1.0).abs() < 1e-10);
    }

    #[test]
    fn throttle_no_signals_no_panic() {
        let config = ThrottleConfig::default();
        let mut t = Throttle::new(config);
        let rate = t.step(&[]);
        assert!((rate - 1.0).abs() < 1e-10);
    }

    #[test]
    fn token_bucket_allows_when_full() {
        let mut bucket = TokenBucket::new(5.0, 0.0);
        for _ in 0..5 {
            assert!(bucket.allow());
        }
        assert!(!bucket.allow()); // empty now
    }

    #[test]
    fn token_bucket_refills() {
        let mut bucket = TokenBucket::new(5.0, 2.0);
        // Steady state: refill +2 (capped at 5), consume 1 → stays at 4.
        for _ in 0..10 {
            assert!(bucket.allow());
            assert_eq!(bucket.available(), 4.0);
        }
    }

    #[test]
    fn token_bucket_caps_at_capacity() {
        let mut bucket = TokenBucket::new(3.0, 10.0);
        assert!(bucket.is_full());
        bucket.allow(); // consume 1
        bucket.allow(); // refill caps at capacity
        assert!(bucket.available() <= 3.0);
    }
}
