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

---

## Probe

Ran a temporary `#[ignore]` probe (`t7253_probe` in `wasm/mend_tests.rs`, restored after the run) on `1581360765879713963-1-trainsworld-sao-paulo-day-925.save` against `master`.

### Verdict: **(B) `crossover_across` misclassified a Y-fork / station-throat branch chord as a crossover**

- **(A) ruled out:** `1719 -> 1744 -> 1745` is **not** a turnback at an end stop. L17 ("Line 2", Rio VLT) runs between **Praça XV** (`N1756`, end stop) and **Terminal Gentileza** (`N1769`, end stop); both end stops already turn back cleanly at their platforms (`back[0]` `E1680 dir=1 stub_leg=true` at `N1769`, `back[102]` `E1712 dir=0 stub_leg=true` at `N1756`). `1719 -> 1744 -> 1745 -> 1720 -> N1764` is a **mid-run through move** on run 1 into stop `[1]` of 8, **Teleférico da Providência** (`N1764`). `stub_moves()` has zero moves on `1719`, `1744`, or `1745` (the only 6 stub moves in the neighbourhood are on `E1739`/`E1748`/`E1355`/`E1357` on the east side of `N1764`, which the detour uses to reverse at `N1764`).
- **(C) ruled out:** `turnbacks_enabled() == true`; `route_cycle` and `propose_cycle` both return `Some((1563.687 s, [53, 103], laid = []))`. No turnback crossover at an end stop can fix a mid-run one-way single (`E1744`) blocking access to `E1745`, and `E1744` is not legitimately one-way (making it one-way westbound strands `E1745` as unreachable dead track).
- **(B) confirmed:** `E1745` (`N1743 -> N1748`, `48.2 m`, `way=2` = `N1748 -> N1743`, `recs=[(0, 2, false)]`, `is_crossover_single=false`) and `E1743` (`N1743 -> N1747`, `51.5 m`, `way=1` = `N1743 -> N1747`, `recs=[(0, 1, false)]`, `is_crossover_single=false`) both return `stub_crossover == true` and `crossover_across == true`, even though they are the two arms of a **Y-fork / 2-to-3 station throat** feeding the middle platform `N1764` (`Teleférico da Providência`).

### Observed topology around `1719 -> 1744 -> 1745`

Double track `E1719` (`N1725 -> N1724`, `187.5 m`, `tr=2`, `slots=[2, 1]`) splits at `N1724` into a 3-track station throat for **Teleférico da Providência** (3 parallel single-track stations: north `N1765` westbound, middle `N1764` two-way west / double east, south `N1728` eastbound):

- **North leg:** `N1724` ← `E1744` (`N1748->N1724`, `45.4 m`, `recs=[(0, 0, false)]`, derived `way=1` westbound) ← `N1748` ← `E1740` (`N1741->N1748`, `45.2 m`, `recs=[(0, 1, false)]`, `way=1` westbound) ← `N1741` ← `E1736` (`way=2`) ← `N1765`.
- **South leg:** `N1724` → `E1741` (`N1724->N1747`, `40.9 m`, `recs=[(0, 0, false)]`, derived `way=1` eastbound) → `N1747` → `E1742` (`N1747->N1745`, `46.6 m`, `recs=[(0, 1, false)]`, `way=1` eastbound) → `N1745` → `E1737` (`way=1`) → `N1728`.
- **Middle-platform Y-throat (`N1743`):**
  - `N1743`: `side=1` has `E1720.w0` (`N1743->N1764`, `62.3 m`, `way=0` two-way); `side=0` has **both** `E1745.w0` (`N1743->N1748`, `way=2` eastbound) and `E1743.w0` (`N1743->N1747`, `way=1` westbound).
  - `N1748`: `side=0` has `E1744.w0`; `side=1` has `E1740.w1` (westbound) and `E1745.w1` (eastbound).
  - `N1747`: `side=0` has `E1741.w1`; `side=1` has `E1742.w0` (eastbound) and `E1743.w1` (westbound).

Because `E1745` and `E1743` both pass `crossover_across`:
1. At `N1743`, `crossover_through(1743)` returns `None` (two `crossover_across` singles meet there).
2. Yet at `N1748`, `E1745` is the sole `crossover_across` single, so `crossover_through(1748)` returns `Some((E1744.w0, E1740.w1))`, sweeping `E1744` into the westbound run `[1744, 1740, 1736, 1764, 1747]` (`way=1`, `N1748->N1724`). That makes `E1745` (`N1748->N1743`) unreachable from any train.
3. Symmetrically, at `N1747`, `crossover_through(1747)` sweeps `E1741` into the eastbound run (`way=1`, `N1724->N1747`), making `E1743` (`N1743->N1747`) unreachable as well.
4. With both west approaches to `N1764` blocked, L17's return run (`len = 103`, `12,922.7 m` vs `fwd len = 53`, `5,535.6 m`) bypasses `N1764` via the south track (`E1741->E1742->E1737->N1728`), runs ~3 km east to **Santos Dumont** (`N1049`, `back[51..52]`), turns back there, returns westbound to `N1764` from the east (`E1739`, `back[79]`), reverses at `N1764` (`back[79..80]`), and then runs eastbound again to `Praça XV`.

### General rule that should hold

- **Turnbacks (`docs/track-rules.md` R27, R73, R80, D1, R100):** a line turns back at its end stop when the track there allows a turn (which L17 already does at `N1769` and `N1756`).
- **Automatic single-track ways (`docs/track-rules.md` R12, R55):** a crossover does not flip its continuing host tracks two-way (R12), and automatic singles follow their ends (R55) — so only a genuine crossover joining two continuing tracks is skipped by `run_through`, never a Y-fork / throat chord whose other end is itself a Y-fork of chords (`crossover_through(other_n) == None`).

### Simplest fix (without undoing T-7112)

- **File & functions:** `trainworld/sim/src/track/ways.rs` — split the current `crossover_across` body into a private `crossover_shape(&self, s: u32) -> bool`, and narrow `crossover_across(&self, s: u32) -> bool` so it returns `true` only when `self.crossover_shape(s)` holds **and** at both ends `w in 0..2`, if `self.port_count(n) == 3`, no other end at `n` also satisfies `crossover_shape` (i.e. both ends of a crossover sit on continuing tracks, never on a Y-fork of two chords).
- **Effect:**
  - Rejects `E1745` and `E1743` (both meet at `N1743`, a 3-end Y-fork of two `crossover_shape` chords), so `run_through(1744)` stops at `N1748` (`E1744` derives two-way `way=0`) and `run_through(1741)` stops at `N1747` (`E1741` derives two-way `way=0`), restoring L17's stored return run (`len = 50`) and making both `E1745` and `E1743` usable again.
  - Also prevents `mark_old_branches` (`trainworld/sim/src/track/ends.rs:305`) from treating Y-fork chords as crossovers.
  - Preserves every T-7112 case (single or scissors crossovers between continuing automatic singles, or between double and single; Friesenstrasse day-55/56; passing loops and bypasses), since a real crossover's ends always meet continuing tracks rather than a Y-fork of chords.
- **Follow-up notes:**
  - When this fix lands, unpin `trainsworld-sao-paulo-day-925.save:17` from `trainworld/checks/held-saves.mjs` (pinned during T-7218 as an assumed T-7112 outcome).
  - For **T-7219** (when single-track ways read stored branch marks instead of `crossover_through`): verify `N1748` (`E1744`/`E1740`/`E1745`) and `N1747` (`E1741`/`E1742`/`E1743`), because `mark_old_branches` may still mark `E1745`/`E1743` as geometric branches; T-7219 must not let a through-run skip past an opposing one-way branch and strand `E1745`/`E1743` again.
