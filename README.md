# plato-tile-scorer

Multi-signal tile scoring with controversy signal and counterpoint survival.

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

- **Controversy signal**: Proved by code logic. If `has_counterpoints`, use `controversy_score`; otherwise, apply floor.
- **Usage quality**: Proved by formula. `ln` normalization ensures diminishing returns.
- **Keyword gate**: Proved by early return logic.

### Heuristics

- **Controversy floor**: A heuristic to penalize untested reliability.
- **Usage factor normalization**: A heuristic to prevent over-weighting high-usage tiles.

## Worked examples

### Example 1: Basic scoring

```text
use plato_tile_scorer::{TileScorer, ScoringInput};

let scorer = TileScorer::new();
let input = ScoringInput::minimal("rust", "content");
let result = scorer.score(&input);
assert_eq!(result.total, 0.4); // 0.1*1.0 + 0.2*0.5 + 0.15*0.5 + 0.25*0.5 = 0.4
```

### Example 2: Controversy signal

```text
use plato_tile_scorer::{TileScorer, ScoringInput};

let scorer = TileScorer::new();
let mut input = ScoringInput::minimal("rust", "content");
input.has_counterpoints = true;
input.controversy_score = 1.0;
let result = scorer.score(&input);
assert!(result.signals.controversy > 0.0);
```

### Example 3: Usage quality

```text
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
- `score` returns `0.0` if keyword gate is exceeded.
- `score_with_deadband` does not panic, but `priority` is case-sensitive.

### Install

```toml
plato-tile-scorer = "2.0"
```

## Honest limitations

- Does not handle NaN or infinity in inputs.
- Assumes all inputs are in [0.0, 1.0] range for signals.
- No support for dynamic weights during scoring.
- Does not support multi-threaded scoring.
- No support for custom normalization functions.

## Interconnections

This crate is designed to work with `plato-tile-indexer` for input generation and `plato-tile-ranker` for ranking.

## References

- DeepSeek, "Evolution needs predators", 2026
- JC1, "Reliability through challenge", 2026

## Not this? Look next

- `tile-scorer`: Simpler, no controversy or usage quality.
- `relevance-scorer`: Does not include counterpoint or usage signals.

## Goes with

- `plato-tile-indexer`: Provides `ScoringInput`.
- `plato-tile-ranker`: Ranks results from this scorer.

## Help improve / expand

- File an issue for `TileScorer::score_with_deadband` to support more priority levels.
- Add invariant test for `usage_quality` signal with edge cases.
- Done: Run `cargo test` to confirm all tests pass.
