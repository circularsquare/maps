# T-7253 plan: Sao Paulo Line 2 turns back 3 km late

**Call before launch (orch 12, 12-20), replacing the probe's fix below:** build the simpler model from the Opus check (notes/T-7253-check.md, VERDICT line). In `crossover_through` (ways.rs), a crossover or branch is skipped by a run only when its stored way is automatic or set both ways; one the player set one way ends the run and counts toward the single's direction. No `crossover_shape`, no neighbour test, `mark_old_branches` untouched. Her yes (a-2026-12-20-38): "ok. yes." R55's wording stays. Held save: line 17 of trainsworld-sao-paulo-day-925.save gets a new pin at landing (pins are append-only), not a removed one. The new test folds into an existing R55 test (R55 is at its 5-test cap). Also show, in that test, that working out the ways a second time changes nothing (no back-and-forth).

From the Neon probe of 12-20 (report r-08f01720), copied below unchanged. Cause (B): crossover_across in sim/src/track/ways.rs takes Y-fork chords at a station throat for crossovers, so T-7112's automatic single-track ways strand both western approaches to the stop.

## Production files

- trainworld/sim/src/track/ways.rs#crossover_across#crossover_shape
- trainworld/sim/src/track/wasm/mend_tests.rs (a test on the Sao Paulo day-925 save: Line 2 turns at its end stops; the existing T-7112 crossover tests still pass)
- trainworld/checks/held-saves.mjs pin for trainsworld-sao-paulo-day-925.save line 17 removed

## What the player will see

On that save and any network with a Y-shaped station throat of short branch chords, the line reaches its stop from both sides again and turns back where 0.5.0.4 did. Real crossovers keep the one-way ways T-7112 gives them.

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
