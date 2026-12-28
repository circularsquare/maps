# T-8141 plan: a real network's end track keeps its bends

**Call made mid-build, 12-28 08:42 (orchestrator, answering t8141's question 1):** Drop item 4, the unit test: the count over the built cities is the proof, and the rule stays one small function in realsave.rs, trace.rs untouched. Instead let realsave print, per city, the longest shortening of a traced stretch against the real one (metres and percent), so a cut-off bend shows in every build's report from now on; keep it to one number on the line it already prints about traces. Question: "Plan item 1 says one small function in realsave.rs and trace.rs stays as it is, while item 4 asks for a unit test of the Milan stretch keeping its length within 5 percent. However, agent_cargo.py check refuses any #[test] or #[cfg(test)] under sim/src/bin/ and agent_cargo.py test runs --lib only, so code only in bin/realsave.rs cannot be unit-tested. Options: (A) Add a small pub fn trace_within (and fallback helper for inner points) in trace.rs without touching trace::trace or Tracer (player tracing in wasm/draw.rs stays untouched), call it from both sites in realsave.rs, and put the unit test"

Cause and probe: notes/T-8138.md. `realsave.rs` traces the track between two stops with `trace::trace`. Its `ease` drops a point it can't round
to the smallest radius and never asks how far the track then strays, so the end of San Francisco's L (line 20) is 22 m short and Milan's 3
(line 18) shrinks from 164 to 33 m. No crossover fits there, and the line can't turn.

**Rule:** a traced shape is used only when it stays within twice the tolerance of the real track (`worst <= 2 * TRACE_TOL_M`, the bound `ease`
itself uses when it widens a curve). Otherwise the way that exists for "no trace" is taken, which keeps the points.

1. One small function in `realsave.rs` that traces and applies the rule; both callers use it, the track between two stops and the other call of
   `trace::trace` further down. `trace.rs` stays as it is: a player's own tracing uses it too.
2. If the shape kept that way still can't be laid (a curve under the smallest radius), say which edge and by how much, and stop: no second rule.
3. Count over the built networks, no game: with the old and the new binary on the same input files of the 40 trial cities (read only,
   artifacts/trainworld/scratch/t8073/realnet and its neighbours), how many traces are refused by the rule, and per city the lines that run and
   the track length, before and after. No city may lose a running line. The orchestrator runs whatever the allowlist refuses.
4. A unit test beside the tool's own: a stretch like Milan's (two bends of 94 and 109 degrees within 164 m) keeps its length within 5%.

What a player sees: nothing until a city is built again; then lines like these run, and end tracks follow the real bends.

VERDICT: simplest

## Production files

- `trainworld/sim/src/bin/realsave.rs`
