# Report - plato-tile-scorer

Textbook slice lpf8 (2026-12-27, ProArt WSL x86_64). README rewritten to the
textbook standard (thesis / why + negative space / theory / worked examples /
API + failure modes / limitations / interconnections / references, plus
Not this? Look next / Goes with / Help improve / expand). Prior-art claims
were checked against the crates.io API on 2026-12-27: several generator-named
'alternative' crates do not exist (404) and those sentences were replaced
with the checked result. Version bumped (patch), metadata completed
(repository/documentation/readme, keywords <=20 chars), README included as
crate doctests via #![doc = include_str!], signature/pseudocode blocks
marked text, invariant tests added in tests/textbook_invariants.rs.
Drafting assistance: Thor-local Qwen3-Coder-30B (fleet seat) first pass;
all claims below were verified by the gates and tests, not by the draft.

Pinned measured behaviour: ScoringInput::minimal() is not a zero input (defaults temporal 1.0, belief/domain 0.5, keyword 0.5, confidence 0.5); its total is 0.4075 with controversy floor 0.3*0.5 = 0.15 and usage_quality 0. usage_quality is derived (success_rate * min(1, ln(usage_count+1)/10)), not the raw success_rate; test corrected. This crate previously shipped with NO README at all.
