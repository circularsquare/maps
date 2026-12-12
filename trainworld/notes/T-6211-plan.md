# T-6211 plan: every move between drawn-apart track ends gets its lead

Cause and evidence: notes/T-6211-diagnosis.md (her Asahikawa day-324 save, node 2183).

## Simplest model and invariant
- **Invariant:** every move between track ends that are drawn apart gets exactly one lead.
- Today two places answer "which wider piece does a single's end meet": `end_target` (sim/src/track/ends.rs:168) picks
  among the pieces the end's moves reach; `leads_at` (ends.rs:381-384) picks one `straightest` piece among all 2+ track
  pieces at the node and leads only onto it, so a move onto another wider piece gets none (a 2 m jog, I5 banner).
- **Fix:** in `leads_at`'s single-end branch, lead onto every wider piece the single's moves reach
  (`reached` filtered to 2+ tracks), the same set `end_target` reads; drop the `straightest` pick there. Fix its doc comment.

## What the player will see
Where a single track meets a quad and a double side by side across a node, the line drawn from the quad's middle track
into the single joins smoothly instead of jumping 2 m. Nothing else changes.

## Readers and owners
`leads_at` callers (grep `leads_at(` in sim/src/track) read the lead list unchanged in shape; only more leads appear at such
nodes. `end_target` is untouched.

## Production files (--files)
- trainworld/sim/src/track/ends.rs#leads_at

## Tests and done command
- `agent_cargo.py test --full`; `agent_cargo.py test t6179_day324_loads_in_time -- --ignored --nocapture` must print no
  I5 break at node 2183; `t5531_real_saves_hold_invariants`.
- `t5531_real_saves_hold_invariants` is ignored: run it with `-- --ignored --nocapture` (plan check fix).
- A new small test in `sim/src/track/wasm/polylines_tests.rs` (where `leads_at` is tested; there is no ends_tests.rs):
  a single facing a quad and a double across a node, its move onto the quad gets a lead.

## Estimate
30-45 min, Gemini Neon (track-rework, localized: one function).

VERDICT: simplest
