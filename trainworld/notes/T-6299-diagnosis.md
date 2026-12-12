# T-6299 diagnosis: a baseline where today's loader leaves a line stopped for want of turnback room (read-only, 2026-12-12)

Sources: the worker's notes and fixture (.tw-trees/t6299), notes/T-6313-survey.md, T-6276-diagnosis.md and -diagnosis2.md, T-6253-diag-nine.md, T-6253.md's nine-line probe and its raw log (artifacts/trainworld/scratch/t6253q/nine.log), and t6276/compare.txt and korea-after-full.log. Code on master. Nothing run. Rows: R27, D1, D6.

**Premise both runs assumed, false:** "a shape from the survey's causes leaves the line stopped". The survey's causes are refusals by the placer at one spot (`lay_turn` false, `wasm/turns.rs:230`). But the old-save mend (`wasm/mend.rs:119-162` -> `lay_line` -> `lay_input`) searches the line's whole cycle, so a line stays stopped only when every other way to turn fails too: another spot, a far turn, a stub turn, a stand-in stop at a neighbouring station. The nine Korea lines had all of those closed. Both sides of each end station were a 4-track passing piece ending in turnouts 20 m past the platform. Those turnouts stop the placer's walk (`pair_on` -> `net/conns.rs:1017-1021`), `far_cand` (`net/propose.rs:184-185`) and stub turns (`stubturn.rs:5-8`).

## 1. Lines 66 and 129 on master: not settled. A Korea probe is needed first
- **Before T-6276** (nine.log, 66e236817), both were refused only at `turns.rs:230`. Line 66: node station 1741, 150 m platform (reach 75), approach piece 3805. Its four offers sat at 75.4-95.0 m from the node, between the platform end and the 20 m cut. Its searches were not capped. Line 129: node station 4184, 168 m platform (reach 84), piece 4164, offers at 84.4-104.0 m. After that, its sketches on 4137 were undone when 1514 (piece 324, 120 m platform) refused. It was capped.
- **After T-6276** (korea-after-full.log): 1741, 4184 and 1514 all took passing tracks. The log prints only the broken list, so neither the refusal nor the geometry is recorded. Line 112, which was refused at the same 1514, now mends, so 1514 is no longer what blocks 129.
- **What the code leaves possible, none established:**
  - (a) The passing tracks' run of about 42 m (`throat.rs:21`) gets cut short where the old piece ends sooner (`loops.rs:214-222`, the snap at :248). But the old 20 m cut proves each piece is at least reach + 27 m. That leaves 20.5 m after clearances, which fits the 1-pitch pair (19.6 m), so (a) can explain at most the 2- and 3-pitch pairs.
  - (b) The turn now lays, and `mend_one` rolls it back (`mend.rs:129-132`: a spread opened, the strict check, or a protected line on a split piece).
  - (c) The search is capped before any cycle closes (129 was capped before).
  - Under (b) or (c), 66 and 129 are no longer "no room" cases at all.
- **Probe (test code only, `load_timing_tests.rs` `load_timed`, after the digest loop, with `a` made mut).** Cover every line in `broken` (30 on Korea), so it also tells whether any no-room case is left.
  - For each line: `let mut laid = Laid::default(); let r = a.lay_line(l, true, MidRun::Never, true, &mut laid);` (`refuse = true` returns the refused stations).
  - Print `r`, `laid.sketched.len()`, `check_line(l)` after, `opened_spreads(&LaidEnds::of(&laid.edges)).1.len()`, and every other line on `laid.edges` whose `check_line` now fails.
  - Then roll back as `mend_one`'s else branch does (`unsketch_laid`, `release`, `w.unsketch(Op::Line { id: l, data })` with the data saved before).
  - For each station `s` in an `Err((s, s))`: `anchor_of(s)`, `platform_len`, `platform_reach`, `station_faced`. For each piece at `s` (its anchor piece, or the node's ports): `edge_len`, track count, the far node's `node_ports[..].n` and `platform_len`, the track count and length of each piece at that far node, and `track_on_past_crossover` Some or None per slot there.
  - Reading it: `Err((s, s))` means still no room at `s`, and the prints give the metres to the turnout and what that turnout is. `Ok` with sketches and a failing check is (b). `Ok` with nothing sketched is (c). About 8 minutes; the orchestrator runs it, since Astra's sandbox may refuse the Korea load (T-6272).

## 2. Why the worker's two shapes got mended
- **Shape 1** (T-5393's joints at 1100 and 1320): these are plain joints, which `pair_on` steps across. So the walk back from B's platform end (1160) finds 60 m and more of plain double track, and the turn fits where it is. T-5393's "zero room" comment is wrong; its test only checks that the stop removal is not refused.
- **Shape 2** (survey cause 4): B has 12 m free on each side (W and E 15 m off, both with platforms on both tracks), so B's own turn fails. The kept cycle turned somewhere else; this was not traced. The likeliest way: W, B and E, 135 m apart, form one complex, so the stop is stood in at W or E (`cycle.rs:673-686`, `serves`), which have 700 m or more of room on their outer side. The other candidate is a far turn toward the track end at 5000. Korea's ends have neither. If it matters, print the kept runs (any `serves != node`) and the singles laid.

## 3. Fixture: build it after the probe, copying a station it reports
- **Shape**, built as an old save as the survey's real stations are:
  - An old line (`old_line`, loaded at `OLD_CYCLES`) ends at a node station B with the passing bit set (`set_station_upgrade(&[b], PASSING, true)` as in `addtrack_tests.rs:725`), so the load's `lay_old_passing` lays B's passing tracks.
  - The double continues past B to a through station C, with no buffer stop, so there is no far turn (`propose.rs:181`).
  - No other station is within complex distance of B, so there is no stand-in.
  - On the approach side, at the distance the probe prints, the node it prints, drawn as a player draws it (for a junction: a branch `add_route` from that point).
- Premise assert, as the plan has it: `load_stopped() == [0]`, plus `laid.sketched` empty and `Err((b, b))` from `lay_line`, so the test shows the line stopped for no room and for nothing else.
- **If the probe finds no `Err((s, s))` among the 30**, no Korea line is stopped for want of room on master. Run the same probe on the day-212 save, and if that has none either, T-6299's baseline has no real case to copy. That goes to the orchestrator and to her (D6 assumes such ends exist), not to a third invented shape.
