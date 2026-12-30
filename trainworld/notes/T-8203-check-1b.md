I checked this by reading only; I ran no test, build or count.

VERDICT: simplest

rule: a line keeps its mode while one of its stops can take it, and a tram stop turns a train line into a tram line; exceptions:
- **Train line given a tram stop: keep.** Anita's answer. Without it, clicking a tram stop on a Metro line is refused.
- **No stops left, or none that can take the mode: keep.** Without it, an emptied tram line couldn't become a train line.
- **A stop with no track: keep.** Without it, a line could change mode in the middle of an edit that replaces its track.
- **Converted track (step 4): keep the second half.** Without it, a tram line on track rebuilt as rail stays a tram line. The first half is on the edge: rule 2 already gives Tram when the line is stored, so it only keeps the car count as it is.

**Q2.** edit time ok. Each store walks that line's stops once, and old saves are converted once, on load.

**Q3.** derived state: none. The mode is stored in `pick`, and undo and redo put it back (`world/ops.rs:776-845`).

**Q4.** visible: a tram platform used only on the way back also makes the line a tram line. Add this to the question to Anita, since her wording covers only adding a tram stop.

**Q5.** limits: ok. R26 (`docs/track-rules.md:121`) still keeps train lines off tram track. The planned `edit_table_tests.rs` row covers the neighboring case.

**Q6.** gaps: 1 to 3 must be fixed in the plan before building; 4 to 8 are small. Paths are under `trainworld/sim/src/track/`; "tree" means `.tw-trees/t8203`.

1. **Old saves: a line that runs today can stop.**
   - Step 7 stores Tram for a line on tram track only "where that is a train type".
   - At a joined station, the listed stop can be a monorail platform while the trains stand at the tram platform. That line's type is Monorail, but it passes today because `check_route_with` also asks the platforms on the route (`net/validate.rs:808`).
   - It would be stored as Monorail. Step 3 then asks only `line_tram(l)`, so it is refused with `TramTrack`.
   - **Fix:** store Tram for any track line whose path or way back runs on tram track, whatever its type. The count before any code must cover every type except Tram, not only trains. I don't know whether a held save has such a line.
2. **The 120 s expected result has no step behind it.**
   - In row 4 of the results table, the tram stop is on the way back only. `CycleInput::of` takes motion and turn time from the listed stops alone (tree `net/cycle.rs:227, 229`), and so does `net/cut_off.rs:265`.
   - A trial would be priced differently from the line once stored, which counts all its platforms.
   - **Fix:** name these readers in step 3 and give them the same two lists as the store.
3. **Review FIX 1 has no real test.**
   - The tree's test (`wasm/tram_tests.rs:82-97`) uses a Metro line on rail, and checks only a test-only recorded value (`SPLIT_PICK`) and the stop list.
   - **Add:** a tram line with no tram stop left, on a one lap loop partly on tram track, with a one-way platform at a middle stop. Delete its first station, then check that it is Tram, has a route and has the right stops. Then remove `SPLIT_PICK`.
   - `From<View>` still silently gives Train (tree `net/cycle.rs:114-118`). That is harmless in 1a but wrong for a stored tram line. Remove it, or list each remaining caller and why Train is right there.
4. **"Every caller passes a stored line" is untrue** for `check_route_with`. `wasm/onetrack.rs:291`, `wasm/mend.rs:104` and `world/load.rs:356, 512, 542, 571` pass trial data for a stored line. The stored mode looks right for each, but the builder should confirm them one by one.
5. **Cars of an emptied line.** An emptied tram line becomes Train but keeps its tram car count, because cars change only when over the new type's most. Anita asked for "as if we just created a new line". I'd reset the cars when emptying changes the mode, and test it.
6. **New tests need their rule named.** The autofill and added-hop tests belong to R26. The mode, save and copy tests should cite "Trains and lines" in `docs/track-and-service.md`.
7. **Out of date in the plan.** The doc lines are now 549-556 and 1818-1822, and 2821-2822 on converted track is missing. T-8388 and T-8250 are already on master. Line numbers in `tram_tests.rs` moved by 31 in the tree.
8. **`write_lty1` ends in `_ => None`** (`save/blocks/early.rs:83`). List every type instead, so a type added later can't be left out of a save silently.

**No problem found:**
- **Copying:** copy line, and pasted networks old and new. A clip opens at its own save level, and a stored Tram stays by rule 3.
- **Real networks:** they are stored through `set_line`, and old files are converted on load.
- **Tram and train stops on one line:** it is Tram, and stays Tram.
- **Save level:** older games refuse the new codes as newer.
- **App:** I found no reader of the mode with a default case that would answer differently, since Tram is already a value of `line_type`.

**Goals**
- T-8203 has no goal in its head tag.
- goal Saves 1 further away: as written, the lines in gap 1 stop running after an old save is opened. With that fix, goals: none further away.

VERDICT: PASS, once gaps 1 to 3 are written into the plan

CHECK: PASS WITH FIXES
