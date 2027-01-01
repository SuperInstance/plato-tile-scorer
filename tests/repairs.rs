use plato_tile_scorer::*;

fn input() -> ScoringInput {
    ScoringInput::minimal("q", "c")
}

#[test]
fn nan_is_refused_not_ranked() {
    let s = TileScorer::new();
    for bad in [f64::NAN, f64::INFINITY] {
        for i in 0..4 {
            let mut x = input();
            match i {
                0 => x.keyword_match = bad,
                1 => x.belief_score = bad,
                2 => x.confidence = bad,
                _ => x.success_rate = bad,
            }
            let r = s.score(&x);
            assert!(r.gated && r.total == 0.0, "case {i} {bad}");
            assert_eq!(s.rank(&[x, input()])[0].0, 1);
        }
    }
}

#[test]
fn surviving_a_challenge_never_lowers_the_score() {
    let s = TileScorer::new();
    let mut state = 3u64;
    let mut rand = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 40) as f64 / (1u64 << 24) as f64
    };
    for _ in 0..500 {
        let mut plain = input();
        plain.confidence = rand();
        let mut survivor = plain.clone();
        survivor.has_counterpoints = true;
        survivor.controversy_score = rand();
        assert!(s.score(&survivor).total >= s.score(&plain).total);
    }
}
