# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## 0.2.0

- A NaN or infinite observation switched throttling off for good. It is now an
  error and the rate drops to `min_rate`; so is an unknown signal name.
- Bad configuration, weights and bucket arguments are errors (`min_rate` above
  `max_rate` used to panic).
- A new or reset throttle starts at `max_rate`, not 1.0.
- Breaking: constructors, `add_signal` and `step` return `Result`.

## [0.1.1] - 2026-12-26

### Added

- Thor proving-ground experiment (`examples/thor_proving_ground.rs`)
  and measured results in `docs/THOR-PROVING-GROUND.md`: step
  throughput vs. signal count, a 1,000,000-step rate-bound invariant
  sweep, a closed-loop throttled-vs-fixed-rate simulation, and
  token-bucket accounting.

## [0.1.0] - 2026-12-24

### Added

- Initial crates.io release.
- Signal type: named metric with weight and EMA smoothing.
- Throttle type: multi-signal composite scoring with configurable
  threshold, min/max rate, and cooldown steps.
- TokenBucket: standalone token-bucket rate limiter.
- 12 unit tests + 1 doctest.

[0.1.0]: https://github.com/SuperInstance/training-throttle-rust/releases/tag/v0.1.0
