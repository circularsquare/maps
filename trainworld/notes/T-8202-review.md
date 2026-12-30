**T-8202 review.** I read the code and the three new pictures and ran nothing. There are three faults to fix. The model itself (one list, with the calls placed into it) is the simplest one that works.

**Faults**

1. **An unlisted call's dot offers a control that can only be refused.** `LineInspector.tsx:770-786`
   - Outside Edit stops, `canSplit` is true for a row made from `extra`. `stopRuns` has no entry for a station outside `l.stops` (`lines.rs:1464-1476`), so `runs` falls back to 3.
   - The player hovers the half dot at Rua Paulo Afonso (R2, call 24) and gets two "boarding only" halves, one of them for the direction that never stops there.
   - Clicking either sends `stopOnly`, which `lines.rs:935` refuses because the station isn't in `d.stops`.
   - Fix: `canSplit = !extra && !editingStops && runs !== 0`. `DotHit` then shows the one-way hover.

2. **On an end loop, whatever stands on the bend's closing hop is drawn at the wrong end of the bend.** `exactRows.ts:159-166`
   - `closing` only recognises a hop between the first and last rows. Take rows A B C D E with the bend C-D-E. The hop E to C gets `gap = min(4, 2)`, so its waypoints and unlisted calls appear between C and D.
   - The normal list puts that hop under E (`turnedLine.ts:68`, asserted at `turnedLine.test.ts:64`). Turning on Use exact stops therefore makes a waypoint jump from the bottom of the bend to its top.
   - With the loop on top, the hop from the stem into the first loop station goes after row 0. The normal list puts it just before the bend closes.
   - Fix: share one "which row owns hop a to b" helper with `finalizeTurned`. The end loop test (`exactRows.test.ts:66-75`) has no waypoint or unlisted call, so it misses this. Add one on the closing hop, for both orientations.

3. **A station listed twice can leave a row with no number and no buttons.** `exactRows.ts:144-148`, from `lines.rs:175-179`
   - `place` falls back to the first match when `stops[k]` isn't the call's station. That happens after two platforms in a row at one station, which `listed` merges.
   - Example: way out A, B, B (other platform), C, B. `l.stops` is A B C B, and the last call (k=4) gets place 1.
   - The player sees all of B's way-out numbers on the first B row. The second B row is bare, with no remove, stop or waypoint button. Every call can still be edited, but from the wrong row.
   - It is rare: the plan found one line in 140 with a station twice in one way, and this also needs a shifted index. The fault in `place` is older, but this change makes it visible.
   - Fix: in `line_visits`, look for run 0's match from the previous call's place onward. That is Rust, outside the plan's "app only", so the orchestrator should decide whether it goes here or in its own task.

**The eight checks**

1. Rows: PASS except fault 3. Each call is placed once, by `row.occ`. Same stops both ways, one way only, circles, one call, none and flipped all hold.
2. Edits: PASS. Remove, stop after and waypoint after use the marked call's `Visit.n` or `next.n`, on the way back too. After an undo the old mark is found again. Dot removal, Open loop, the closing row, stations passed and platform chips are all off while editing. If an edit moves an Auto call to another platform, the mark falls back to the lowest number, and the player can see that.
3. Related lines: PASS apart from faults 1 and 2. Row indices match the layout, the last gap is drawn, and the half dot sits on `--spine`.
4. Other lines: PASS. Non-exact rows, gaps and waypoints come out in the same order as before. BusInspector's four imports still exist, and ferry ports never used the removed `.visit-n` rule.
5. Redraw cost: PASS. `exactPlaces` is linear in the calls. `placeNow` runs only for stations the player has marked, a few thousand comparisons each at 65 calls.
6. Shorter (optional): `LineInspector.tsx:811` rebuilds the gap that `rows[k].gaps` already holds, for turned and plain rows alike.
7. CSS: PASS. The number buttons are at least 19 px wide and about 18 px tall by the rules. Numbers never wrap; three two-digit ones fit and the name is cut short. From about five, the last ones could be clipped. Colours are theme variables, so dark theme follows.
8. Wording: "Change stop {n}" is fine. The changelog item has an object as its subject, which `changelog-style.md:34` says to avoid. Suggested: "added times, transfers and loops to the stop list of lines on exact stops. Click a number to choose which stop to edit." This doesn't block.

VERDICT: FIX 3
