# plato-tile-scorer

Multi-signal tile scoring with controversy signal and counterpoint survival.

Ranks stored answers, called tiles, by eight signals: how well the words match, how fresh
the answer is, how much it is used, whether it has survived being challenged, and so on.
You work out the signals; this crate weighs them, adds them up and sorts.

## Quick start

```toml
[dependencies]
plato-tile-scorer = "2.1"
```

```rust
use plato_tile_scorer::{ScoringInput, TileScorer};

// minimal() fills in middling values; set the signals you know, each from 0 to 1.
let mut fresh = ScoringInput::minimal("channel depth", "It is 4 m deep.");
fresh.keyword_match = 0.9;

let mut stale = fresh.clone();
stale.temporal_score = 0.1;

let mut off_topic = ScoringInput::minimal("channel depth", "Paint the hull.");
off_topic.keyword_match = 0.0; // no match at all: always scores 0

let ranked = TileScorer::new().rank(&[off_topic, stale, fresh]);

// Each result is (place in the list you passed in, score).
let order: Vec<usize> = ranked.iter().map(|(i, _)| *i).collect();
assert_eq!(order, [2, 1, 0]);
assert!(ranked[2].1.gated);
assert_eq!(ranked[2].1.gate_reason.as_deref(), Some("keyword_match_below_gate"));
```

The texts in a `ScoringInput` are not read. In particular `keyword_match` is yours to work
out; [plato-room-search](https://github.com/SuperInstance/plato-room-search) is one way.

| Signal | Field | Weight |
|---|---|---|
| the words match | `keyword_match` | 0.25 |
| sources agree | `belief_score` | 0.20 |
| right topic | `domain_relevance` | 0.15 |
| fresh | `temporal_score` | 0.10 |
| worth bringing back | `ghost_score` | 0.10 |
| used often | `access_frequency` | 0.10 |
| survived challenges | `controversy_score` with `has_counterpoints: true`, otherwise 0.3 × `confidence` | 0.05 |
| worked when used | `success_rate`, `usage_count` | 0.05 |

To change some weights and keep the rest:

```rust
use plato_tile_scorer::{ScoringWeights, TileScorer};

let scorer = TileScorer::with_weights(ScoringWeights {
    temporal: 0.5,
    ..ScoringWeights::default()
});
```

 `cargo run --example own_weights` ranks
the same answers in two ways.

## Why it exists

This crate scores tiles based on multiple signals, with a novel **controversy signal** that rewards tiles that survive counterpoints. It is designed for use in systems where reliability and challenge-resistance are important, such as knowledge bases or content ranking systems.

It is **not** a general-purpose ranking library. It does not implement full machine learning or neural models. Prior-art check (2026-12-27, crates.io API): no crate by that name was found on crates.io in the 2026-12-27 check, and no direct equivalent is claimed for this exact signal set; general ranking code is usually hand-rolled or part of a larger search stack.

## Theory

### Definitions

- **Signal**: A numeric input (0.0–1.0) representing a quality or relevance metric.
- **Controversy signal**: A score indicating how many counterpoints a tile has survived.
- **Usage quality**: A composite signal combining usage count and success rate.
- **Keyword gate**: A threshold below which a tile is considered irrelevant.

### Theorems and Invariants

1. **Controversy floor**: For unchallenged tiles, `controversy = self.controversy_floor * input.confidence`.
2. **Usage quality normalization**: `usage_factor = (input.usage_count + 1).ln() / 10.0`, capped at 1.0.
3. **Usage quality signal**: `usage_quality = input.success_rate * usage_factor`.
4. **Signal breakdown**: All signals are stored as raw input values, not weighted.
5. **Keyword gate**: If `input.keyword_match < keyword_gate`, total score is 0.0.
6. **Zero inputs**: All zero inputs produce zero or near-zero scores.
7. **Weighted sum**: `total = Σ(weighted_signal)`.

### Proof Sketches

- **Controversy signal**: Proved by code logic. If `has_counterpoints`, use `controversy_score`, but never less than the floor; otherwise, apply the floor.
- **Usage quality**: Proved by formula. `ln` normalization ensures diminishing returns.
- **Keyword gate**: Proved by early return logic.

### Heuristics

- **Controversy floor**: A heuristic to penalize untested reliability.
- **Usage factor normalization**: A heuristic to prevent over-weighting high-usage tiles.

## Worked examples

### Example 1: Basic scoring

```rust
use plato_tile_scorer::{TileScorer, ScoringInput};

let scorer = TileScorer::new();
let input = ScoringInput::minimal("rust", "content");
let result = scorer.score(&input);
// 0.1*1.0 (fresh) + 0.2*0.5 + 0.15*0.5 + 0.25*0.5 + 0.05*0.3*0.5 (unchallenged)
assert!((result.total - 0.4075).abs() < 1e-9);
```

### Example 2: Controversy signal

```rust
use plato_tile_scorer::{TileScorer, ScoringInput};

let scorer = TileScorer::new();
let mut input = ScoringInput::minimal("rust", "content");
input.has_counterpoints = true;
input.controversy_score = 1.0;
let result = scorer.score(&input);
assert!(result.signals.controversy > 0.0);
```

### Example 3: Usage quality

```rust
use plato_tile_scorer::{TileScorer, ScoringInput};

let scorer = TileScorer::new();
let mut input = ScoringInput::minimal("rust", "content");
input.usage_count = 100;
input.success_rate = 0.95;
let result = scorer.score(&input);
assert!(result.signals.usage_quality > 0.0);
```

## API guide

### Public signatures

```text
pub struct ScoringWeights {
    pub temporal: f64,
    pub ghost: f64,
    pub belief: f64,
    pub domain: f64,
    pub frequency: f64,
    pub keyword: f64,
    pub controversy: f64,
    pub usage_quality: f64,
}

pub struct ScoringInput {
    pub query: String,
    pub tile_content: String,
    pub tile_question: String,
    pub temporal_score: f64,
    pub ghost_score: f64,
    pub belief_score: f64,
    pub domain_relevance: f64,
    pub access_frequency: f64,
    pub keyword_match: f64,
    pub controversy_score: f64,
    pub usage_count: u64,
    pub success_rate: f64,
    pub confidence: f64,
    pub has_counterpoints: bool,
    pub is_challenged: bool,
    pub tile_age_seconds: u64,
}

pub struct ScoreResult {
    pub total: f64,
    pub signals: SignalBreakdown,
    pub gated: bool,
    pub gate_reason: Option<String>,
}

pub struct SignalBreakdown {
    pub temporal: f64,
    pub ghost: f64,
    pub belief: f64,
    pub domain: f64,
    pub frequency: f64,
    pub keyword: f64,
    pub controversy: f64,
    pub usage_quality: f64,
}

pub struct TileScorer {
    weights: ScoringWeights,
    keyword_gate: f64,
    controversy_floor: f64,
}

impl TileScorer {
    pub fn new() -> Self;
    pub fn with_weights(weights: ScoringWeights) -> Self;
    pub fn score(&self, input: &ScoringInput) -> ScoreResult;
    pub fn rank(&self, inputs: &[ScoringInput]) -> Vec<(usize, ScoreResult)>;
    pub fn score_with_deadband(&self, input: &ScoringInput, priority: &str) -> ScoreResult;
    pub fn top_n(&self, inputs: &[ScoringInput], n: usize) -> Vec<(usize, ScoreResult)>;
}
```

### Cost

- `score`: O(1)
- `rank`: O(n log n)
- `top_n`: O(n log n)

### Failure modes

- No panics.
- A `keyword_match` below the gate, 0.01, gives a result with `total` 0.0 and `gated` true.
- `score_with_deadband` does not panic, but `priority` is case-sensitive.

### Install

See the quick start at the top.

## Honest limitations

- A signal that is NaN or infinite scores the whole tile 0, with `gate_reason` `non_finite_input`.
- Assumes all inputs are in [0.0, 1.0] range for signals.
- No support for dynamic weights during scoring.
- Does not support multi-threaded scoring.
- No support for custom normalization functions.

## References

- DeepSeek, "Evolution needs predators", 2026
- JC1, "Reliability through challenge", 2026

## Goes with

- [plato-room-search](https://github.com/SuperInstance/plato-room-search) finds candidates by keyword.
- [plato-temporal-validity](https://github.com/SuperInstance/plato-temporal-validity) works out freshness: its `decay_factor()` is a `temporal_score`.
- [plato-afterlife](https://github.com/SuperInstance/plato-afterlife) keeps notes that fade: a note's `weight` can be the `ghost_score`.
- [plato-trust-beacon](https://github.com/SuperInstance/plato-trust-beacon) turns reports into a score you can use as `belief_score`.
- [plato-tile-ranker](https://github.com/SuperInstance/plato-tile-ranker) is a separate ranker with fewer signals.

## Help improve / expand

- File an issue for `TileScorer::score_with_deadband` to support more priority levels.
- Add invariant test for `usage_quality` signal with edge cases.
- Done: Run `cargo test` to confirm all tests pass.
