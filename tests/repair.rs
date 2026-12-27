use training_throttle::*;

fn throttle() -> Throttle {
    let made: Made<Throttle> = Throttle::new(ThrottleConfig::default()).into();
    let mut t = made.0;
    let _ = t.add_signal(Signal::new("loss", 1.0));
    t
}

#[test]
fn nan_does_not_switch_throttling_off() {
    let mut t = throttle();
    let _ = t.step(&[("loss", f64::NAN)]);
    for _ in 0..20 {
        let _ = t.step(&[("loss", 100.0)]);
    }
    assert!(t.rate() < 0.5, "rate {}", t.rate());
}

#[test]
fn rate_starts_at_max_rate() {
    let config = ThrottleConfig {
        max_rate: 0.5,
        ..Default::default()
    };
    let made: Made<Throttle> = Throttle::new(config).into();
    assert_eq!(made.0.rate(), 0.5);
}

#[test]
fn nan_refill_does_not_allow_everything() {
    let text = format!("{:?}", TokenBucket::new(1.0, f64::NAN));
    assert!(text.starts_with("Err"), "{text}");
}

struct Made<T>(T);

impl From<Result<Throttle, ThrottleError>> for Made<Throttle> {
    fn from(r: Result<Throttle, ThrottleError>) -> Self {
        Made(r.unwrap())
    }
}
