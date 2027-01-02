//! The same three answers, ranked by the usual weights and then by freshness first.
use plato_tile_scorer::{ScoringInput, ScoringWeights, TileScorer};

fn main() {
    let names = [
        "good match, old",
        "fair match, new",
        "challenged and held up",
    ];
    let mut old = ScoringInput::minimal("depth", "");
    old.keyword_match = 0.9;
    old.temporal_score = 0.1;
    let mut new = ScoringInput::minimal("depth", "");
    new.keyword_match = 0.5;
    let mut tested = ScoringInput::minimal("depth", "");
    tested.keyword_match = 0.7;
    tested.temporal_score = 0.5;
    tested.has_counterpoints = true;
    tested.controversy_score = 1.0;
    let inputs = [old, new, tested];

    let fresh_first = ScoringWeights {
        temporal: 0.5,
        ..ScoringWeights::default()
    };
    for (title, scorer) in [
        ("usual weights", TileScorer::new()),
        ("fresh first", TileScorer::with_weights(fresh_first)),
    ] {
        println!("{title}");
        for (i, result) in scorer.rank(&inputs) {
            println!("  {:.3}  {}", result.total, names[i]);
        }
    }
}
