### Rule that should hold

From [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md):
- **R27** ([track-rules.md:137](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L137)): *"A train turns back only at a stop, a track end, a turn point an end stop lends, or a train length plus 40 m past a branch."*
- **R73** ([track-rules.md:143](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L143)): *"A train running against its track's way goes at most 40 km/h once more than 450 m from where it turns back."*
- **R80 / D1** ([track-rules.md:136](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L136), [track-rules.md:142](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L142)): *"A line's turnback crossover goes on its tracks within 450 m of its platform where the round trip is quickest, else at the nearest fitting spot"*; new crossovers are laid when there is no round trip on existing track or one saves more than 20 s.
- **R100** ([track-rules.md:100](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L100)): *"In route choice, every run stands for the line's turnaround at its end, reversing or looping."*

In short: when the track at a line's end stop allows a turn (either on existing track via a stub turn/crossover, or via an auto-laid turnback crossover when >20 s faster), the line turns back at its end stop rather than running 3 km past it to a branch end.

---

### Suspected landing

- **Commit:** `75807370b86c8407ed89cd0227d4a61f095337e4` (`merge tw/t7112: Fast-forward`, 2026-12-19, after 0.5.0.4 merge `5281302fa`)
- **Task:** **T-7112** (*lines turn back on a crossover between split singles — Berlin, Friesenstrasse*; [T-7112-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7112-plan.md))
- **How sure:** **100% certain for the landing and immediate trigger.** Build elimination in [T-7218-plan.md:15-25](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7218-plan.md#L15-L25) already isolated `trainsworld-sao-paulo-day-925.save` L17 ("Line 2") to T-7112 (present in every build with T-7112, absent in builds without it), and the T-7218 probe in [T-7218.md:5-14](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7218.md#L5-L14) already recorded the exact broken entry.

---

### Cause in the code

1. **What T-7112 changed ([ways.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L355-L477)):**
   T-7112 added `crossover_across` ([ways.rs:355-394](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L355-L394)), `crossover_through` ([ways.rs:397-418](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L397-L418)), `past_crossover` ([ways.rs:422-431](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L422-L431)), and `way_step` ([ways.rs:435-441](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L435-L441)), and changed `run_through` ([ways.rs:446-477](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L446-L477)) so a single-track run continues past any 3-end node where one piece passes `crossover_across`.

2. **What happens on Sao Paulo day-925 L17 ("Line 2") on load ([T-7218.md:5-14](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7218.md#L5-L14)):**
   - L17's stored forward run (`len = 53`) is unchanged.
   - Its stored return run (`stored_back`, `len = 50`) fails at **one** entry: `stored_back[24]`, piece `1744` (`tracks=1`, `45.4 m`, `dir=1`, `xo=false`), in the step sequence `1719 -> 1744 -> 1745`.
   - At node `1748`, `1744` meets `1740` (`tracks=1`, `way=1`, `xo=false`) and `1745` (`tracks=1`, `way=2`, `crossover_across=true`).
   - In 0.5.0.4, `run_through(1744)` stopped at the 3-end node `1748` (`end_vote` returned `Vote::Both`), so `1744` derived two-way (`way=0`) and `1719 -> 1744 (dir=1) -> 1745` was an ordinary move.
   - Since T-7112, `crossover_across(1745)` is `true`, so `run_through(1744)` continues past node `1748` along `[1744, 1740, 1736, 1764, 1747]` (`254.9 m`), which derives automatic **one-way (`way=1`, `dir=0` only)** in `derive_ways_ignoring` / `run_way` ([ways.rs:490-600](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L490-L600)).
   - On load, `reroute_against_ways` ([wasm/saves.rs:64-77](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L64-L77), called at [:287](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L287)) sees `!net.dir_ok(stored_back[24])` and reroutes L17 on existing track via `CycleInput::on_track`. That produces the 3 km east detour (`loaded_back`, `len = 103`, `+6811 m`: runs east to a branch end ~3 km past the junction, returns, turns again at the station near `(-4802827, -2617350)`, then follows its old route).
   - `relay_load_lines` ([wasm/saves.rs:317](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L317) → [wasm/mend.rs:189-216](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L189-L216)) then runs `mend_one(17, &ok, MidRun::UntilClosed)` and lays **no** crossover (`load_changes = []`, `load_mended = [17]`).

3. **What the code + T-7218 notes alone cannot settle (why the end stop turn failed):**
   T-7218's probe stopped once it saw `1744` flip to `way=1` and did not inspect the surrounding topology or `stubturn.rs` output. Three distinct sub-causes fit the facts, and each implies a different fix:
   - **(A) `stubturn.rs` missed a valid stub turn on `1719 -> 1744 (dir=1) -> 1745`:** `1745` has `crossover_across=true` (so `stub_crossover(1745, 0) == true`), meaning `stub_at(1745, ...)` ([stubturn.rs:224-259](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L224-L259)) *did* start a walk from node `1748` onto `1744 (dir=0)` toward `1719`. If `1745` is a real crossover near the end stop, the walk failed to produce `(1719 -> 1744 dir=1 -> 1745)` — e.g. because `1719` is a two-way single rejected by `stub_track` ([stubturn.rs:204-206](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L204-L206), [:337](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L337)), or `1719` is past a fork/station/`turn_step_clear` stop, or `runs(out)`/`runs(p)` failed in `stub_for_walk` ([stubturn.rs:281-282](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L281-L282)).
   - **(B) `crossover_across` misclassified a branch/wye chord as a crossover:** `stub_crossover` ([stubturn.rs:83-90](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L83-L90)) + `crossover_across` ([ways.rs:355-394](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L355-L394)) returns `true` for *any* single with switches at both ends that isn't a simple passing-loop leg (including a wye/branch connector). If `1745` is a branch/wye chord rather than a crossover, `1744` was wrongly swept into a one-way run. (Note: `stored_back[24]` is entry 24 of 50, which suggests `1744 -> 1745` may be at a junction rather than immediately at index 0.)
   - **(C) `1744` is legitimately one-way and `1745` cannot form a stub turn, while `relay_load_lines` couldn't lay a turnback crossover:** either `turnbacks_enabled()` is off in the save, `turn_room` found no room near the end stop, or the broken move is mid-run where `MidRun::UntilClosed` ([wasm/mend.rs:205](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L205)) will not lay a crossover once `reroute_against_ways` closed the cycle via the 3 km detour.

---

### Simplest fix (conditional on the run)

Without undoing T-7112's core fix (R12: crossovers do not flip automatic singles two-way):
- **If (A) (`stubturn.rs` walk stops short of the end stop):** fix the specific `stub_walk` / `stub_track` stop that blocked `1745 -> 1744 -> 1719 -> R` (e.g. if `1719` is a two-way single between `1744` and a one-way platform track, the exact same R73 shape T-7112 targeted for Friesenstrasse, where `stub_for_walk` already trims leading two-way pieces).
- **If (B) (`1745` is a wye/branch chord, not a crossover):** narrow `crossover_across` ([ways.rs:355](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L355-L394)) so a branch/wye chord is not treated as a crossover (checking compatibility with T-7219's stored branch marks, which will replace `crossover_through`).
- **If (C) (`1744` is legitimately one-way and no existing-track turn exists at the end stop):** either it's a `propose_cycle` / `turn_room` gap (if room exists and auto crossovers are on) or the save genuinely has a one-way single blocking the old turnback (same class as NYC day-1 L1, requiring the player to set `1744` two-way or lay a crossover).

---

### Single run that settles it

- **Save:** `artifacts/trainworld/feedback/discord/bug-reports/1581360765879713963-1-trainsworld-sao-paulo-day-925.save`
- **Build:** current `master` (a temporary `#[ignore]` Rust probe in `wasm/mend_tests.rs` using `load_real`, or Node against `trainworld/app/src/wasm/track`)
- **What to read for L17 ("Line 2"):**
  1. The stops of L17 (which stop is near `(-4802827, -2617350)`, and where `stored_back[24]` sits relative to the end stop vs mid-run stops).
  2. The pieces/nodes around `1719 -> 1744 -> 1745` (track counts, `edge_way`, `oneway_of`, `is_crossover_single(1745)`, stations/anchors, and what `1745`'s *other* end connects to).
  3. Whether `stub_part(1745)` emits any walk through `1744 -> 1719`, and if not, which line in `stub_at` / `stub_walk` / `stub_for_walk` stops it.
  4. Whether `turnbacks_enabled()` is true and what `propose_cycle` returns for L17.

VERDICT: needs a run - inspect L17's topology around `1719 -> 1744 -> 1745`, `stub_part(1745)`, and `propose_cycle` on `1581360765879713963-1-trainsworld-sao-paulo-day-925.save` on master to distinguish a `stubturn.rs` walk gap from a `crossover_across` false positive or an intentional one-way single.
