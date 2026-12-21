# When a line joins a bundle and when it stays on its track (design round, 12-21)

For T-7302 landing 1b (the full redraw; Anita's yes to it came by way of the orchestrator, 12-21). No game code changed.

## The rule
**A line leaves its track only to run beside lines it would otherwise overlap. They run as one bundle, in one steady order, until it can't cover all their tracks.** (30 words)

- **A lone line beside a busy corridor** stays on its track at full width. It joins only at zooms where its stroke would overlap the corridor's.
- **A bundle that would leave a track bare** opens, and each line goes to its own track, pushed aside only as far as its neighbours need.
- **Off its own track inside a bundle is fine.** What must not happen is a track with a line on it that no line covers.
- **Warsaw:** the green line she likes stays on its own track, and small bundles open at zoom 15.5 to 16.3. **Woodside:** 17 lines stay one bundle to about 16.7.
- Suggested to replace goal Lines 3, which she wants dropped. The wording of a goal is hers.

## What she has said
| Date | Her words | The case |
|---|---|---|
| 12-11, a-2026-12-11-39 | "lines sitting 20 m off their tracks is fine and desired as long as there are other lines that are drawn in the way" | Times Square, a real bundle |
| 12-11 | purple drawn off its track "would be fine if there was a bundle right there but the bundle actually like starts a bit later" | a line leaving its track before the bundle starts |
| 12-18, a-2026-12-18-31 | goal reworded: "lines get as close to covering their own track as they can" | lines beside a double at a split, not bundles |
| 12-19 | "still getting shifted wayyy off their tracks to get bundled. i think by like ~40m" | Warsaw, few lines on tracks far apart |
| 12-19, a-2026-12-19-70 | "warsaw: yep" to every line on its own track, in the tracks' order, at every zoom | asked about Warsaw only; the question didn't say what it did to New York |
| 12-20 | "lines should only be thin when they are bundled and bundling should only happen when they would overlap" | the lone green line, Warsaw |
| 12-20 | purple "gets bent upward to bundle early ... drawn completely off its track"; "only bundle it once we're zoomed out too far for it ot matter at all" | one line pulled to a bundle it doesn't touch |
| 12-20, a-2026-12-20-58 | "very up close yes ... we should just be drawing everything on the actual track it runs on" | yellow round red at Warsaw East, zoom 16, where all fit |
| 12-20 | Woodside "looks incredibly bad"; zoomed out the lines "should be perfectly parallel" | Woodside in 8800's drawing |
| 12-21, a-2026-12-21-1 | "we should not aim to have them sit on their own track. it's just that we shoudl avoid them being way off of their track if they have nothing else blocking them" | Woodside at 17. Of round F's one bundle: "woodside looks great!" |
| 12-21 | "i dont want lines merging into bundles and leaving their track completely exposed ... in this case they really should be bundled when zoomed in. this is how we had it before" | Woodside |

**The apparent clash** is a-58 against today. a-58 is about being very close in, where every line fits on its track. Today's is about a corridor where they don't fit. DECISIONS.md
recorded a-58 as "zoomed in, every line is drawn on the actual track it runs on", which lost "very up close". One rule covers both: bundled while the bundle covers its tracks, apart after that.
**Where we went wrong:** each time she complained about a line pulled off a free track, we wrote it down as "lines should sit on their tracks". Goal Lines 3 says that too, and it was then used against real bundles.

## Which version had it
Picture: `artifacts/trainworld/review/woodside-bundle/woodside-versions-z14-17.png` (the same save and view, from stored builds).

| Zoom | 0.4.7.4 | 0.5.0.5 (players now) | 8800 on 12-19 (0.5.0.4 with packing on) | 8800 today |
|---|---|---|---|---|
| 14, 15 | one bundle | one bundle | one bundle | tangle |
| 16 | mostly one bundle, some overlap | one bundle | one bundle | loose, crossing |
| 17 | on their tracks, overlapping | same | same | same |

- The bundle dates from T-1848 (10-30), whose notes name Woodside's 17 lines as the case to keep whole.
- **The change is T-7174, `fa17e6057`, 12-20 00:26**, on 8800 only. It put lines in the order their tracks lie at each 25 m, and drew a line once per track. Woodside's tracks weave through each other, so
  the lines do too. Not T-7104 (island widths) or T-7347 (its Woodside before and after look the same). Basis: the pictures either side plus the code; T-7188 and T-7258 landed in the same gap
  and I didn't photograph each commit on its own.
- The old bundle had faults of its own: white and yellow spikes and a knot at the station, a hard Z at the Queens Boulevard split, and the Warsaw pulls she complained about. Going back isn't the answer.
- **Players still have the neat bundle.** T-7362 as written (turn 8800's drawing on for players) would give them the tangle.

## The setting for landing 1b
Round G already draws the right bundle. Only its opening test is off: it opens once a fifth of neighbouring tracks have room beside each other, which is a "sit on your own track" test.

| | Woodside opens at | Track left bare at 16.5, near Woodside (136 km of line) | Warsaw |
|---|---|---|---|
| Round G as planned: a fifth of tracks have room | 16.3 | 0.1 km | 15.5 to 15.9 mostly |
| **Pick: over a tenth of the bundle's length has a track outside the bundle** | **16.7** | **1.9 km** | **15.5 to 16.3, clean** |
| The pick, and the bundle slides sideways to stay over its tracks | 17.1 | 1.0 km | a sharp jog at Reduta, zoom 16. Rejected |
| A busy corridor never opens | never | not measured; grows with zoom | goes against her "very up close yes" |

- **Test, per piece of a bundle:** every 4 steps (6 px at zoom 15) take the outermost tracks in use and the bundle's two edges as drawn zoomed out. The place's zoom is the first at which a track's middle is outside an edge.
  The piece opens at the zoom a tenth of its places have reached. A tenth, because one stray hook of track would otherwise open 8 km of bundle at 15.7; a fifth gives Woodside 17.4.
- **Unchanged:** the 0.2 swap, the 15.5 and 17 limits, the 32 degree joining test, orders, the seven keys. A bundle whose lines all share one track opens at 17 with nothing to move.
- **Traffic,** same test: Woodside 16.7, the subway beside it 15.8 to 16.8. Pictures not looked at.
- **Cost:** it replaces one test in 1b with another of the same size. About 15 extra minutes in 1b for the test and pictures (guess); no new landing. 1a and S don't change.
- **Tests for 1b:** Woodside is one bundle at 16 and open at 17; the lone green line at Zachodnia never leaves its track at 15; bare track within the figures above.

## Other tasks
- **T-7347:** set aside, by the orchestrator's note. Its gradual thinning is already in the redraw's width rule. Keep its Warsaw picture as the check for 1b.
- **T-7362:** wait for T-7302's landing 6. Until then leave players on the drawing they have.
- **T-7302:** the build plan's "Keys" line and its "Lines 3" paragraph need this rule. DECISIONS.md's a-58 entry needs "very up close" back.

## Still wrong with the pick
- From about 16.4 to 16.7 some of Woodside's eastern tracks show beside the bundle, just south of the station. That is the price of keeping it whole over round G.
- About 0.9 km near Woodside is bare at zoom 15, and 0.9 km in Warsaw at 14, in round G too. So it comes from how bundles join and ease, not from opening. Not traced; 1b should print where.
- The swap itself is untidy for its 0.2 of a zoom, as in round G. Woodside at 17 still has purple crossing its neighbours, where its track crosses.
- The mock-up leaves out stations and trains. Times Square was not run with this test.

## Files
- For Anita: `artifacts/trainworld/review/woodside-bundle/woodside-warsaw-new-rule.png`.
- Mock-up: `artifacts/trainworld/scratch/line-mockup-h/` (round G's scripts; `G='{"open":"bare","fit":0.1}'`; `bare.mjs` counts bare track; `sheet_h.py` makes the sheet).
- Pictures of stored builds: `artifacts/trainworld/scratch/woodside-bundle/shots.mjs`. It turns packing on by serving a patched copy of the build's script.
