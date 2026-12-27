use training_throttle::{Signal, Throttle, ThrottleConfig, ThrottleError};

fn main() -> Result<(), ThrottleError> {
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
    println!("rate={rate:.3}");
    assert!(rate > 0.0);
    Ok(())
}
