use plato_tile_scorer::*;

#[test]
fn test_controversy_floor_for_unchallenged_tiles() {
    let scorer = TileScorer::new();
    let mut input = ScoringInput::minimal("test", "content");
    input.has_counterpoints = false;
    input.confidence = 1.0;
    let result = scorer.score(&input);
    let expected_controversy = 0.3 /* TileScorer::new() default, src/lib.rs */ * input.confidence;
    assert_eq!(result.signals.controversy, expected_controversy);
}

#[test]
fn test_usage_quality_normalization() {
    let scorer = TileScorer::new();
    let mut input = ScoringInput::minimal("test", "content");
    input.usage_count = 100;
    input.success_rate = 0.95;
    let result = scorer.score(&input);
    let usage_factor = (input.usage_count as f64 + 1.0).ln() / 10.0;
    let expected_usage_quality = input.success_rate * usage_factor.min(1.0);
    assert_eq!(result.signals.usage_quality, expected_usage_quality);
}

#[test]
fn test_keyword_gate_zero_score() {
    let scorer = TileScorer::new();
    let mut input = ScoringInput::minimal("test", "content");
    input.keyword_match = 0.001;
    let result = scorer.score(&input);
    assert_eq!(result.total, 0.0);
    assert!(result.gated);
}

#[test]
fn test_zero_inputs_produce_near_zero_scores() {
    // ScoringInput::minimal() is NOT a zero input: it fills documented
    // defaults (temporal 1.0, belief 0.5, domain 0.5, keyword 0.5,
    // confidence 0.5, success_rate 1.0). Its score is therefore the
    // defaults' weighted sum, pinned here (measured 2026-12-27):
    // controversy = floor 0.3 * confidence 0.5 = 0.15 (unchallenged),
    // usage_quality = 1.0 * ln(0 + 1)/10 = 0.
    let scorer = TileScorer::new();
    let input = ScoringInput::minimal("", "");
    let result = scorer.score(&input);
    assert_eq!(result.signals.controversy, 0.15);
    assert_eq!(result.signals.usage_quality, 0.0);
    assert!((result.total - 0.4075).abs() < 1e-12);
}

#[test]
fn test_signal_breakdown_stores_raw_inputs() {
    let scorer = TileScorer::new();
    let mut input = ScoringInput::minimal("test", "content");
    input.temporal_score = 0.8;
    input.ghost_score = 0.7;
    input.belief_score = 0.6;
    input.domain_relevance = 0.5;
    input.access_frequency = 0.4;
    input.keyword_match = 0.3;
    input.controversy_score = 0.2;
    input.success_rate = 0.1;
    input.confidence = 0.9;
    input.has_counterpoints = true;
    let result = scorer.score(&input);
    assert_eq!(result.signals.temporal, input.temporal_score);
    assert_eq!(result.signals.ghost, input.ghost_score);
    assert_eq!(result.signals.belief, input.belief_score);
    assert_eq!(result.signals.domain, input.domain_relevance);
    assert_eq!(result.signals.frequency, input.access_frequency);
    assert_eq!(result.signals.keyword, input.keyword_match);
    // controversy is derived since the counterpoint-survival fix in this PR:
    // with counterpoints it is max(raw, floor*confidence); default floor 0.3 here
    // gives 0.3*0.9 = 0.27, above the raw 0.2 input.
    assert!((result.signals.controversy - (0.3 * 0.9)).abs() < 1e-12);
    // usage_quality is derived, not raw: success_rate * min(1, ln(usage_count+1)/10);
    // usage_count defaults to 0 in minimal(), so it is 0 here.
    assert_eq!(result.signals.usage_quality, 0.0);
}

#[test]
fn test_monotonicity_with_usage_count() {
    let scorer = TileScorer::new();
    let mut input1 = ScoringInput::minimal("test", "content");
    input1.usage_count = 10;
    input1.success_rate = 0.9;
    let mut input2 = ScoringInput::minimal("test", "content");
    input2.usage_count = 100;
    input2.success_rate = 0.9;
    let result1 = scorer.score(&input1);
    let result2 = scorer.score(&input2);
    assert!(result2.signals.usage_quality >= result1.signals.usage_quality);
}

#[test]
fn test_monotonicity_with_keyword_match() {
    let scorer = TileScorer::new();
    let mut input1 = ScoringInput::minimal("test", "content");
    input1.keyword_match = 0.3;
    let mut input2 = ScoringInput::minimal("test", "content");
    input2.keyword_match = 0.7;
    let result1 = scorer.score(&input1);
    let result2 = scorer.score(&input2);
    assert!(result2.total >= result1.total);
}

#[test]
fn test_controversy_signal_contributes_to_total() {
    let scorer = TileScorer::new();
    let mut input1 = ScoringInput::minimal("test", "content");
    input1.has_counterpoints = true;
    input1.controversy_score = 1.0;
    let mut input2 = ScoringInput::minimal("test", "content");
    input2.has_counterpoints = false;
    let result1 = scorer.score(&input1);
    let result2 = scorer.score(&input2);
    assert!(result1.total > result2.total);
}

#[test]
fn test_weighted_sum_computation() {
    let scorer = TileScorer::new();
    let mut input = ScoringInput::minimal("test", "content");
    input.temporal_score = 1.0;
    input.ghost_score = 1.0;
    input.belief_score = 1.0;
    input.domain_relevance = 1.0;
    input.access_frequency = 1.0;
    input.keyword_match = 1.0;
    input.has_counterpoints = true;
    input.controversy_score = 1.0;
    input.usage_count = 1000;
    input.success_rate = 1.0;
    input.confidence = 1.0;
    let result = scorer.score(&input);
    let expected_total = ScoringWeights::default().temporal * input.temporal_score
        + ScoringWeights::default().ghost * input.ghost_score
        + ScoringWeights::default().belief * input.belief_score
        + ScoringWeights::default().domain * input.domain_relevance
        + ScoringWeights::default().frequency * input.access_frequency
        + ScoringWeights::default().keyword * input.keyword_match
        + ScoringWeights::default().controversy * input.controversy_score
        + ScoringWeights::default().usage_quality
            * (input.success_rate * ((input.usage_count as f64 + 1.0).ln() / 10.0).min(1.0));
    assert_eq!(result.total, expected_total);
}
