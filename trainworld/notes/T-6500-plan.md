# T-6500 plan: the track warning banner groups by cause

**Build it with the five fixes in item 5 of notes/T-6500-check.md (Neon, PASS WITH FIXES, 12-14); where they differ from this plan, the check wins.**

From section 4b of notes/track-warning-patterns-2026-12-14.md, checked against master cf29c2456. Nothing was run. App paths are under `trainworld/app/src/`.
**Split into two tasks; they don't have to land together.**
- **T-6500, this task:** the page. Astra, about 75 minutes, can start now. No sim change.
- **New task, after T-6501:** the moved-rail check made exact. Neon, about 40 minutes ("The sim task" below).

## Model and invariant
**A break is a place and a cause. The banner keeps every place once, and shows one row per cause with how many places and the worst one.**
- **Cause:** the sim's checks each have one (I0, I1, I2, I3, I4, I6), so their id is the cause. I5 has several, and each I5 break names its own: routed rows apart, a branch off its
  spine, a stand off its line, kept rows out of date, a stroke missing, a drawn gap.
- **Place:** the line and the spot on the map to the nearest metre, else the node, else the text. Not piece ids, which change when a piece is split and would make an old break look new.
- **When:** "since opening" or "after an edit", set the first time a place is seen. It splits a cause into two rows.

**Why nothing simpler works.** Raising the cap still shows one cause 196 times. Grouping by the text with its numbers removed needs no new field, but counts a place again every time its distance or piece number changes.

## The study's claims, checked
| Claim | Found |
|---|---|
| One row per join, nothing new after 200 | Right (`keyOf` and `KEEP`, game/runtimeInvariants.ts). The sim also drops breaks past 32 between reads (`NOTED_MAX`) and reports that as an I0 |
| 0.5 m is too small to see | Right, and simpler than written. The sideways shift is only drawn in full out to where 4 m is 4 px (`LANE_GROW_PX`), 1 m a pixel, and is gone by 7 px. So 0.5 m is never more than half a pixel |
| The moved-rail check samples only the pieces an edit names | Not quite: also the pieces at their ends (`op_pieces`). It was silent at Nisu because it forgives any change in station push |
| It allows no movement at all after T-6501 | Nearly. Track count changes, reshaping, and a single following the track it joins (E16) still move rails on purpose |
| Game runs exit 1 on the banner | `play.mjs` did until T-6496. `edit_bench.mjs` never fails on it: it ignores errors at close (line 1162) |
| Also missed | On 8800 (the built page) the checks read the pill's own text, so they see only its first break |

## Changes, T-6500
1. **workers/protocolState.ts `InvariantBreak`**: optional `cause`, `size` (metres or pixels, with its unit) and `at` (a spot on the map), and `opening`.
2. **workers/railPolylines.ts `i5Breaks`, map/drawnJoins.ts `drawnJoinBreaks`**: fill the first three. Text stays as it is, for the copy.
3. **map/drawnJoins.ts `drawnJoinBreaks`**: judge what is drawn. At each zoom the bands are already fitted at (`thinPitches`, ribbonSlots.ts, exported), place both ends as the stroke is
   drawn there (`bandAt` with that pitch and the line's bends, `ribbonPull`, as `pick.ts#topSeg` does) and take the gap in pixels. A break is a gap over 1 px at any of them, its size the largest.
   - This replaces the half-metre shift test and the slot comparison. Two ends are compared as points on the ground, so a sign can't give a false alarm.
   - The rail ends themselves (`parted`) keep 0.5 m, since those are drawn at every zoom.
   - The list has no pitch where the shift is last drawn in full (1 m a pixel). Add it, from `LANE_M` and `LANE_GROW_PX`. It also serves T-6495, which adds two of its own.
4. **workers/clockInvariants.ts**: `opening` is true for what the first pass after opening finds (`checkDrawn` and the opening lap), until the first edit. Breaks from `check_invariants_edit` never have it.
5. **game/runtimeInvariants.ts**: the model above. All places kept as short keys. Each row keeps its count, its worst break and the 20 largest for the copy. A new game starts empty. Dismiss clears the
   rows but keeps the places, so only a new place brings a row back.
6. **ui/InvariantPill.tsx**: one line per cause, edit rows first: the id, the cause, the count, the worst with its line. **Clicking a row moves the map to its worst place** (orchestrator 12-14; 8800 only), the way `ui/locate.ts` jumps; a row with no spot isn't clickable. Copy and Dismiss as now. At most six lines high, then it scrolls, so a new cause is never left out.
7. **main.ts, the `window.tw` object**: the rows, so checks read the same thing on 8800 and in dev.
8. **checks/lib/reads.mjs `SEE.invariants`, `formatInvariant`**: read those rows; the reading of the pill's text goes. The formatted text is **the id, the cause and when, with no count or distance**, so a
   growing count is not a new banner. Count and worst are separate fields.
9. **checks/lib/play.mjs `pollInvariants`**: the printed line adds count and worst after the text it compares.

## Who reads the banner, and what must keep working
```
invariantBreaks       game/runtimeInvariants.ts:21 (owner)  ui/InvariantPill.tsx:16  checks/lib/reads.mjs:246
noteInvariants        game/runtimeInvariants.ts:23 (owner)  workers/clockClient.ts:1074
InvariantBreak        workers/protocolState.ts:727 (owner) 733  workers/clockInvariants.ts:32  game/runtimeInvariants.ts:13
drawnJoinBreaks       map/drawnJoins.ts:26 (owner)  workers/clockInvariants.ts:43
i5Breaks              workers/railPolylines.ts:205 (owner)  workers/clockInvariants.ts:39
SEE.invariants        checks/lib/reads.mjs:244 (owner)  checks/lib/play.mjs:193  checks/lib/actions.mjs:616  checks/play-invariants.test.mjs:41 48
checkInvariants       checks/lib/play.mjs:207 (owner) 240  checks/play.mjs:286 357
```
- **checks/play.mjs** (T-6496): the list at opening is its baseline, and it takes whatever comes after as new, by position. That holds while the library only ever adds to its list, so keep that. Since edit rows have their own text,
  **an edit that adds a place to a cause known at opening still fails the probe once.** A second edit doing the same doesn't: say so in the tool's note at its top.
- **Every check using lib/play.mjs** (walk, look, load-invariants, t3093, t3556, t3567, t3578, t3599, t3734, t3768, t4055, t4075, t4170, t4214, t4509, t5419) fails at close on any banner, as now. Fewer fail: gaps under a pixel are gone.
- **tools/edit_bench.mjs** and **mcp/session.mjs** ignore it at close. No change.
- **Workers** read it through `play.mjs` and `see.invariants()`: same calls, one entry per cause.
- **Rust tests** read the sim's noted breaks, not the banner. Untouched here.

## Deletes
- `KEEP` and the count of how many times the worker repeated a break.
- The slot comparison and the half-metre shift test in `drawnJoinBreaks`.
- The pill-text reading in `SEE.invariants` and its test.

## What Anita will see (8800 only, never players)
A short list instead of one line and "+199": for example "I5 drawn gap, since opening: 12 places, worst 2.4 px, line 6". Anything an edit causes is its own row at the top. A new kind always shows, and clicking a row goes to its worst place. Many of boblovespi's
196 should go, since most are gaps too small to see; how many is not known until it runs.
No player text, no changelog item.

## Edit time and derived state
- **Edit time:** none. The full check runs when the game is quiet, as now; it does up to seven zooms per join instead of one, over the same joins. If opening boblovespi's save is slower to settle than master in the same run, report it.
- **Derived state:** the rows come only from breaks received, and live in runtimeInvariants.ts alone.

## Tests and done
- New `game/runtimeInvariants.test.ts` (a Node test beside the others): 300 places of one cause make one row with 300 and the worst; a second cause after that shows; the same place again changes nothing; a place from opening seen again after an edit stays in its row;
  a new one after an edit makes an edit row; dismissed rows stay away until a new place.
- `checks/play-invariants.test.mjs` rewritten for the rows: the text has no count, and the same text comes back when the count grows.
- `npm run check --prefix trainworld/app`, `node trainworld/checks/play-invariants.test.mjs`, `node trainworld/checks/gates.mjs --change tooling`.
- One game run on boblovespi's day-511 save (`trainsworld-new-york-boblovespi-day-511.save`, notes/T-6405.md): the rows with their counts against master's 200, one click on a row, and one screenshot. Report any gap at 1 to 3 px, so the limit can be judged.

## Production files, T-6500
Plus game/runtimeInvariants.test.ts and checks/play-invariants.test.mjs.
```
trainworld/app/src/game/runtimeInvariants.ts#*
trainworld/app/src/ui/InvariantPill.tsx#InvariantPill
trainworld/app/src/main.ts
trainworld/app/src/map/drawnJoins.ts#drawnEnd#drawnJoinBreaks
trainworld/app/src/map/ribbonSlots.ts#thinPitches
trainworld/app/src/workers/clockInvariants.ts#checkDrawn#sweepSome#post
trainworld/app/src/workers/railPolylines.ts#i5Breaks#I5Break
trainworld/app/src/workers/protocolState.ts#InvariantBreak
trainworld/checks/lib/reads.mjs
trainworld/checks/lib/play.mjs
trainworld/checks/play.mjs
```
**Overlap:** T-6495 rewrites where a stroke is placed. Reading the place through the same functions as the pick is what keeps this check right after it. T-6495's landing 1 must update `drawnEnd` if it changes what `metres` means; tell its builder. T-6481 plans a new check: it should wait for this and send a `cause`.

## The sim task, to file {after:T-6501}: a row whenever an edit moves placed track (Neon, about 40 min)
Goal: any track edit that moves a placed rail shows on the banner, and fails the test that made it.
- **Invariant:** after an edit that isn't a station edit or a move, every placed rail near it is where it was, whatever moved it.
- **invariants.rs `EditProbe::before`**: also samples every piece that stations with a push on the edit's pieces hold pushes on (`Network::spread_all`). That is all a station could move, and it's bounded.
- **`rails_kept`**: the change in station push is no longer forgiven. Following a joined track (E16) still is. Pieces whose track count or shape the edit changed, and the stations on them, are left out, as R8 allows.
- **`moves_rails`**: today one join record in a batch turns the whole check off. Leave out only what that record names.
- **`note`**: the limit of 32 is per cause, so no kind is crowded out; "more not kept" names its cause instead of being an I0. I3 sends its `size` and `at`.
- **Why it waits:** the Rust suite asserts this check after every test edit (invariants_tests.rs `test_noted_clean`). Before T-6501 each extension from a station would fail it, and 8800 would show a row for each.
- **Stop rule:** run the full suite. Each failure is a track edit that still moves placed track: list them with their rule row, and don't add an exception without one.
- **Test:** the Nisu shape from T-6478 with the station's push put back by hand gives one I3 row. A platform edit gives none.
- **Files:** `trainworld/sim/src/track/invariants.rs#EditProbe#op_pieces#moves_rails#note#take_noted`, `trainworld/sim/src/track/wasm/invariants.rs#check_invariants_lines`, invariants_tests.rs, docs/track-rules.md R3.

## Estimate
T-6500 about 75 minutes, Astra: rows and pill 35, the pixel measure 20, checks 10, the game run 10. About 180 lines in, 80 out. Near in size: T-6096, which built the checks' half (+93/-8), and T-6473 (+37/-6). The sim task about 40, Neon: 60 lines, most of the time spent on what the suite finds.
**Least sure of:** the 1 px limit. It is a guess at what can be seen, and the run above is there to judge it.

VERDICT: simplest
