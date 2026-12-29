# T-8170 plan: the map draws one track where there is one, and trains don't pass there

**Call made mid-build, 12-29 00:38 (orchestrator, to t8170):** A copy of the save is in your scratch folder, which the runner allows: --save C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8170/trainsworld-polska-day-15922.save. Any other save you need: copy it there yourself with Copy-Item from artifacts/trainworld/held-saves/saves (read only there). Measure line 19, then go on as planned to Code written.

**Call made mid-build, 12-29 01:05 (orchestrator, to t8170):** Both reviews are in (artifacts/trainworld/review/t8170-opus.md and the close check's Neon file). Two things. (1) Opus 1, a stuck train: a train that shunts past its last stop on ordinary double track and comes back waits for its own pass until it is dropped, now that splitAt is gone. Take the general fix, not splitAt back: a train never waits for its own pass (holdOnSingles compares the train), which also covers the same shape on true single track; if one train's two passes can't be told apart there, end a pass where the train reverses. One app test for that shape, and in the game run watch one line that turns past its last stop on a plain double, two full turns. (2) a_saved_drawn_loop_is_laid_on_load_with_its_figures: the changed expectation is approved, it follows from the rule: the drawn loop no longer cuts its single-track stretch (one section), the laid loop does (two); keep every other assertion, and list old and new in the report. Also count line 19's single-track sections before and after for the note, so that its equal figures are explained. Then the full Rust suite, WASM, typecheck, app tests, the game pictures before and after at Rio Grande da Serra and Rydultowy, gates. Fate: done.

**Call made mid-build, 12-29 01:10 (orchestrator, to t8170):** Your fix probably cures a second reported fault, T-7125 (trains freeze and vanish at a switchback stop, as at Hakone): trainworld/notes/T-7125.md on master. Smallest form: skip grants[g] === c in the opposing-pass check, as the junction guard already does (trainGuard.ts 1365). Please make its scene a row of the same app test (line A, B, C with B a dead-end stop on a 1 km single stub off junction J, one train) and, if it fits in the same game run, watch that train through B once. Changelog: one more line, trains at a stop where they turn back in the middle of the line no longer freeze and vanish, only if the test shows it.

**Call made mid-build, 12-29 01:52 (orchestrator, to t8170):** Good work; one thing doesn't hold. rydultowy-before.png and rydultowy-after.png show the same map: a gray track and an orange one side by side in a box of the same width, though the plan says the box becomes one track wide and the report says it now shows one track. Find out which it is: the picture is of another station or place than Rydultowy on line 19 (then take before and after at the right one, same place and zoom, the loading card closed), or the change doesn't reach the drawing there (then say why, from the code, and fix it at its cause). Tell what the gray track is. For 'before' use 8800, which has the old drawing. No other work, no suite again unless code changes. Report in at most 10 lines.

**Call made mid-build, 12-29 02:08 (orchestrator, to t8170):** Right station now, and the single track is right. One thing in rydultowy-851-after.png: along the middle of the station (about a third to two thirds of its length) the box is wider on the platform's side, a white strip outside the gray platform with a step at each end; the old drawing's box was even. From the code: what draws that strip (the second platform's leftover, a building, a longer piece), and can a station laid today get it, single track with one or two platforms? If it is the leftover of this change and small to mend at its cause, mend it; if it is only this old station and was there before in another form, say so in the note and leave it. No suite; one picture if something changes. At most 8 lines.

**Call made mid-build, 12-29 02:10 (orchestrator, to t8170):** Opus's second look (artifacts/trainworld/review/t8170-opus2.md in the main folder), one real point, after the box question: two trains at a switchback stop still freeze each other. T stands at B on its stub; U asks earlier than T's pass out, goes the same way as T's pass in, is let in, and then each waits for the other's unfinished pass. Fix as it says: once a train is on a stretch, its return pass over the same stretch counts as held too, so U waits at the junction until T is out; keep the skip of a train's own pass. Rows: a second train due at the junction during the 180 s stand, one coming from either side, on the stub and on the ordinary double track shunt; both get through, nobody is dropped. Then the app tests, typecheck, gates; no Rust suite unless sim changes. In the game once: the switchback with two trains. Report Fate: done.

By the track lead, 12-29, on master 338535498. Replaces the plan of 12-28, which wasn't built. The decision and its counts: `T-8170-call.md`. [R] = read, [M] = counted on saves, [I] = inferred. One landing. Astra can build it, with an Opus review. Checked (`T-8170-check.md`, pass with fixes, worked in).

## Cause [R]
At a station on two-way single track the map draws two tracks along the platform, easing back to one over 60 m (`singleSplitEnds`, T-3212). The sim has one track there. It is from before passing loops were real track: since T-3971 a new station with a platform each way gets a real loop, and old ones got it on load where it fitted.
Where the pretend pair meets double track that really narrows to one, the two don't fit together: Sao Paulo's notch, and the banners "I5 parted rails" and "I5 drawn gap".

The sim has the other half: it lets opposite trains pass at such a station, because `no_passing` asks for one track **and** one platform.

## The rule
**Trains pass where there are two tracks, and the map draws the tracks there are.** Track rules: 0 rows added, removed or reworded. R37 gets truer. Nothing simpler: the drawing alone would let two trains run through each other on one track.

## Change
**Sim**
1. `net/stations.rs` `no_passing`: a station on one track (`node_tracks == 1`), however many platforms. Its one caller, `capacity/sections.rs` (the `join` line), needs no edit: it only joins two-way track, and the train guard reads the capacity's sections, so the map's trains wait by themselves.

**App**
2. `map/terminalBays.ts`: out go `SINGLE_SPLIT_LEAD_M`, `splitsAt`, `SplitEnd`, `splitValue`, `singleSplitEnds`, `SplitEnds`, `StationSplit`, `SplitState`, `stationSplit`, `splitsWhole`, `putSplit`, `patchSplits`, and what only they use. The rest of the file (where trains stand at a line's end) stays.
3. `map/network.ts`: the kept split state and its patching, `splits`, `splitEdge`. The timing label "pre.counts+splits" becomes "pre.counts". `endsAtRows` and `nodeAt` go if nothing else reads them.
4. `map/networkEdges.ts`: `splitPoints`, the split key and its cache field, `F_SPLIT` in `baseFlags`, `splitEdge`, the `splits` parameters of `buildEdges` and `edgePieceDirty`. A piece's points are then `railPoints`' own (`lp = tp`).
5. `map/networkStations.ts`: the `splits` parameter, its two dirty marks, `split` in `isOne` and in flag 16. Flag 16 is then a double-track station.
   Rydultowy (slots [0], no faces [M]) so gets the box of a one-platform station, on one side of its track. That is right as it is: it now works like one. The station panel still lists its two platforms.
6. `map/networkLines.ts`: `F_SPLIT` in `strokeFlags`, and the block "Only the map splits single track at a station" with its copy of `sampleSide`, and in 960-965 the branch for one rail whose lane isn't a number, which only `splitPoints` made (keep the `else` body). `LANE_HALF_M`'s import goes if unused.
7. `map/lineAhead.ts` and `map/networkTypes.ts`: `F_SPLIT`. Leave its bit unused; renumber nothing.
8. `map/stationTool.ts` `outsideSide`: it borrowed `splitsAt` to say "new stations on two-way single track have no outer side", which stays true (side platforms there lay a loop). Write that condition there: one track, not one-way, not joined to one track of a double at that end. The ghost doesn't change.
9. `map/trainGuard.ts` `singleSpan`: `splitAt` asks whether the track splits where a train stands inside a single-track stretch, and `laneAt` there serves only that. With no split the answer is always no, so both go and the two conditions keep `s <= a + 1` and `s >= b - 1`.
   First check by reading that a line working one track of a double both ways has no lane over 0.5 there. If it can, leave `splitAt`, correct its comment and say so in the report.
10. `checks/t4153-net.mjs`: the `splits` fault (`FAULTS`, `SCENES.splits`, its header line), with `fault !== "splits"` in `network.ts` and the `fault` import if nothing else there uses it.
11. Comments and labels that name the split: `trainGuard.ts` (top), `rendererShaders.ts` (450), `networkTypes.ts` (295), `trackStrokes.ts` (402 and `oneTrack`), `strokeWidth.test.ts` (518), and the label "network: counts and splits" in `workers/clockMain.ts` (951).

**Not this:** `splitEdge` in `demandOverlay.ts` and `intercityView.ts` is about bubbles.

## Readers (grep on master)
```
no_passing:        capacity/sections.rs:132. (load_no_passing and mend.no_passing are another thing: stations that lost passing tracks on load)
splitsAt:          terminalBays.ts; stationTool.ts:778
splits.ends/.full: networkEdges.ts edgePieceDirty, buildEdges
splits.stations:   networkEdges.ts edgePieceDirty; networkStations.ts:416, :417, :449
SplitState:        network.ts:225-236, cache.loop
splitEdge:         networkEdges.ts:694-763; network.ts:281; networkLines.ts:816, :891, :1127
fault "splits":    network.ts:232; checks/t4153-net.mjs:62, :636
lane of a split:   trainGuard.ts:1569-1587, :1648
F_SPLIT:           networkEdges.ts:557, :726, :753; networkLines.ts:891; lineAhead.ts:97; networkTypes.ts:58; strokeWidth.test.ts:269
flag 16:           still set for double-track stations, readers unchanged
```

## Deletes
Everything in steps 2 to 7, 9 and 10: the second model of a passing station, and its own patch path. Nothing is kept beside it.

## What the player will see
Only old stations change that have no real loop: 3 in all the saves we have (Rydultowy in Poland, Rio Grande da Serra and Teleferico da Providencia in Sao Paulo). Counted 12-28 by the sim's rule in 41 saves and 12-29 by the map's in 58, buses and cable cars included [M].
- Such a station is drawn on the one track that is there. Rydultowy's box becomes one track wide; the two in Sao Paulo have double track on one side, so theirs stay as wide as now. There the line's two tracks come together at the station and go on as one, without the notch.
- Where the station has one track on both sides, trains no longer pass there: one waits, as at a station with one platform. That is Rydultowy, on line 19. The line may run fewer trains.
- Every station with a real passing loop, and every new station, stays as it is.
- At Teleferico da Providencia two trams that stand there at once may overlap on the half with one track. Known and left: one station in one save.

## Not asked for
Nothing. Anita is told, not asked (settled 12-28: no rule changes and one station loses passing).

## Edit time and derived state
Less work: no walks from stations, no split patching. Derived state: one kept state fewer.

## First step, before the app side
Change `no_passing` in the tree and load the Polska save (`artifacts/trainworld/held-saves/saves/`, day 15922). Write down line 19's trains an hour and round trip, before and after. **Stop and report if the line stops running or loses over a quarter of its trains.**

## Tests
- `wasm/onetrack_tests.rs` `on_single_track_it_is_a_stop_with_no_passing`, one more case: a station with two platforms on its one two-way track and no loop has the same sections as one with one platform. It must fail on master. Say how it was laid without a loop; the player's way is a loop that doesn't fit.
  If the test's own "passing" station turns out to have no loop, its count drops by one. That is the change, and it is an approved change of expected result: give it a real loop, so that the test still compares the two.
- `strokeWidth.test.ts`: the "split" shape goes. It is drawn exactly as the "double" beside it.
- Any other expected result that changes: stop and report it.
- One game run, on the Sao Paulo save at Rio Grande da Serra (line 6, zoom 18, [-46.39183, -23.74340]) and at Teleferico da Providencia: one picture of each, no notch. The "I5 drawn gap" banner is gone for line 6. "I5 parted rails" should be too, since both came from the split [I]; if any is left, say which pieces.
  In the same run: a new side-platform station hovered over two-way single track, whose ghost is as on master.
- Rust tests with `--full` (it moves capacity), typecheck, app unit tests. The landing runs the trip figures: only the Polska save should change.

## Docs and changelog
- `docs/track-and-service.md`: near 1032 "(no T-3212 split)" goes. Near 1402, "every station but a one-track one" becomes every station with two tracks. The sentence near 901, "Where a loop cannot be laid ..., the station keeps the drawn loop: one platform track both ways, the single-track section cut there", becomes: the station stays on its one track, and trains don't pass there. Near 290, check that "a one-track station is a stop where trains cannot pass" also covers two platforms on one track.
- `docs/ui-map.md`: the paragraph "Single track at stations" becomes one sentence: single track stays one track through a station; where trains pass there, it is a loop of real double track. Keep that paragraph's last sentences (quad track, clicks and the hover), which aren't about it. In "A platform each side, close in", "One-platform stations" (627) and "Taking single track in turn", the split goes.
- `wiki/tracks.md` "Stations on single track", last sentence, now "A station with its platform on one track has no loop, so trains can't pass there.": it says that already. Leave it.
- Changelog, area `track`, fix: "single track is drawn as one track at old stations without a passing loop, and trains wait for each other there".
- No text in the game changes.

## Production files
trainworld/sim/src/track/net/stations.rs#no_passing, trainworld/app/src/map/terminalBays.ts#splitsAt#splitValue#singleSplitEnds#stationSplit#splitsWhole#putSplit#patchSplits, trainworld/app/src/map/network.ts#networkStepsFrom, trainworld/app/src/map/networkEdges.ts#splitPoints#edgePieceDirty#buildEdges, trainworld/app/src/map/networkStations.ts#buildStations, trainworld/app/src/map/networkLines.ts#buildLines, trainworld/app/src/map/lineAhead.ts#F_SPLIT, trainworld/app/src/map/networkTypes.ts#F_SPLIT, trainworld/app/src/map/stationTool.ts#outsideSide, trainworld/app/src/map/trainGuard.ts#singleSpan#laneAt, trainworld/app/src/map/rendererShaders.ts#comments, trainworld/app/src/map/trackStrokes.ts#oneTrack, trainworld/app/src/workers/clockMain.ts#label
Tests: trainworld/sim/src/track/wasm/onetrack_tests.rs#on_single_track_it_is_a_stop_with_no_passing, trainworld/app/src/map/strokeWidth.test.ts#shapes, trainworld/checks/t4153-net.mjs
Docs: trainworld/docs/track-and-service.md, trainworld/docs/ui-map.md, trainworld/changelog/next.json

About 80 minutes.

VERDICT: simplest
derived state: one kept state fewer
visible: a few old stations are drawn on their one track, and at one of them trains wait for each other
goals: none less true; Lines 2 ("no gaps at joins, on any save") gets truer
