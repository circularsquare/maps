# T-7175 plan: the platform picture's + lays a track only along the station box

**Call made mid-build, 12-19 15:29 (orchestrator, to t7175):** Review findings: trainworld/notes/T-7175-review.md (on master, VERDICT FAIL); fix them all. Mid-build call on its PLAN CHANGE (finding 3): take it. A box end that split_plan refuses (on a ramp) uses the delete path's nudged cut through one shared cut chooser (adjust_cut) for both, falling back to the piece end only when no nudge splits; this follows her R107 approval (the end comes from the delete path's value). Finding 2: the preview must not scan the whole world or leave lines marked changed; price it the way the existing add-track preview does. Finding 5: the box length gets one copy. Finding 6: shift-click must stay reachable when the box preview refuses. Add the tests finding 7 lists. Also change trackPicture.addShift to exactly 'Shift-click to add along the whole segment' (Neon text pass, artifacts/trainworld/gemini/t7175-text.md). Then run everything your report listed as pending (full agent_cargo.py test, wasm, npm run check, the screenshot of the + button with its hover, gates.mjs --change feature) and report. Ask before changing any other test's expected result, loosening a check or changing a rule.

**Orchestrator 12 call, 12-19 (her yes on R107, ask a-2026-12-19-46):** "1m should be like whatever happens if u remove the
track past the station. if that's 1m, okay. if it's something else, use that value." So the new track ends exactly where
deleting the track past a platform end leaves the stub (find that delete path and read its value; use the same constant,
one source, not a second 1 m). R107's wording then says that distance, or "where deleting the track beyond would leave it".

Read-only planner, 12-19, against master bceb24064. Nothing was run. Paths are under `trainworld/` unless they say
otherwise. Rewritten for her scope change the same day, which replaces the first ask (whole pieces under the platform):

> "actually lets not even lay track along the segments. lets juts have it lay track only the length of the station box.
> liek as if we added along the whole length and deleted all tehe segments except the ones that are next to the station
> box. we can maybe hold shift to keep the old behaviro or something."

She also OK'd a player's mock (`artifacts/trainworld/scratch/orchestrator/t7175-player-mock.png`): a two-track line
through a station box; the added outer track runs the box's length, ends just past each box edge with an end marker,
and does not merge into the line.

## Her earlier call (what this reverses)
- Not found word for word. "add all of them and then people can remove" appears nowhere in notes/rule-history.md,
  DECISIONS.md, docs/track-rules.md, ARCHIVE.md, asks-log.jsonl or board-inbox.jsonl.
- What is written down: her 11-21 call (T-4023/T-4024) made Add a track run each picked piece "out to the next
  junction or track end", with the hover line "Each segment goes to the next junction or track end". The platform
  picture's + (T-5229, 12-02) has sent that same edit for its one piece ever since. Her 12-15 (a-2026-12-15-33) on
  station tracks: "we kinda wanna keep it close to a thin wrapper over just adding tracks more generally".
- No track rule row says "to the junction". The extent is written in docs/track-and-service.md "Add a track" and
  wiki/read/tracks.md "More tracks". Both stay true for the selection bar's +.

## Simplest model and invariant
- **Invariant:** the platform picture's + adds one track on its side along the station's platform, from 1 m before
  its first end to 1 m past its last end, with nothing else changed. Shift+click sends today's edit.
- **How:** reuse the cut-and-lay path Passing tracks already uses (`TrackWorld::station_add_ops`). It takes windows
  (piece, from, to), cuts pieces at window ends (`loop_splits`, `Op::Split`), lays the new tracks on the inside parts
  (`add_tracks_on`, `Laying::Station`, clear of platforms), and pairs the original tracks across each fresh cut by key,
  so the line stays joined. The only differences from Passing tracks: the windows are the box, one side only, no
  platform, and the new track's ends are left to R90.
- **Ends: where they sit.** The box = the platform's own extent, `platform_reach(n)` from the anchor's middle or the
  node, plus 1 m (`Network::platform_clear`, the margin the platform walk already uses). An anchor's windows come from
  `anchor_stretch(n, platform_reach(n) + 1.0, &|_| true)` (it already walks across plain joints). A node station's
  are the same distance out along each of its pieces from the node (an end station: one piece). Each window goes
  through `snap_window` (a cut within `CUT_ROOM_M`, 7 m, of a piece end goes to that end), and a cut `split_plan`
  refuses goes to the piece end too. So no new refusal and no new number.
- **Ends: free or joined.** Free, as in the mock. The new track's ends go through `LaidEnds.added`, as Add a track's
  do (`segment_ops`), so `store_joins` decides them (R90): join a free end lined up within 0.5 m, else loose. At a fresh
  cut the piece beyond has no rail at the new track's offset, so the end stays loose. That gives the mock's marker. A
  rail lines up only where the box end landed on an existing node with matching track, where joining is what R90
  already does. T-7118's heal pairs only rails that meet within 0.5 m, so it leaves these ends alone, and it skips
  ends laid by the same edit. Where the box runs across a plain joint or a node station's node, the new track's two
  halves line up and join each other.
- **Why not simpler:**
  - Whole pieces (the first plan) is no shorter where the station sits on one long piece. She asked for the box.
  - Drawing the new track as a "trimmed" segment_ops run would need new partial-piece geometry. `station_add_ops`
    already cuts pieces and lays tracks in windows.
  - Merging the new track back into the line at both ends (a one-sided passing loop) is the Passing tracks button.
    The mock shows free ends.
- **Track rules: 1 row added, 0 removed.** Reach, cuts and loose ends are new behaviour a player reasons about ("what
  track can be laid"), and no row covers the platform picture's +. New row (25 words, counted):
  - new R107: "Adding a track from a station's platform picture lays it to 1 m past each platform end, with loose ends;
    Shift-click lays the whole segment."
  - No row changes wording. R90 (T-7118's fold) covers the ends, R89 the spacing beside the platform, R97 and R98
    stay Passing tracks'.

## Goals
- Track 4: no new refusal. A cut that can't be made falls back to the piece end. Laying refusals (tight curve, more
  than 16, no fit) are the ones today's + already has. Track 2: the pieces are cut at the box ends, but the existing
  tracks keep their joins across (`meet_across` pairs by key), as Passing tracks does today. Goals 1, 5 and 6 are
  unchanged. Nothing here makes a goal less true.

## Changes
- **sim/src/track/addtrack.rs:**
  - `Network::platform_windows(n)` (new): the box windows above, snapped, with refused cuts moved to the piece end.
    It reads `anchor_of`, `anchor_stretch`, `platform_reach`, `node_ports`, `split_plan`.
  - `meet_across`: a `loose_new` flag. When it is set, the new slots get no pair across a cut (the passing-merge step
    and the `match_key` step skip new slots), and the new tracks' ends go into the `LaidEnds.added` the op list
    already carries, for `store_joins`. Original tracks are paired across the cut exactly as now.
  - `station_add_ops`: passes the flag through. Passing tracks passes false and is unchanged.
  - `Sides`: two small side functions, left and right: one new track on that side, its way as `segment_ops` picks it.
    `Sides` is a plain `fn` pointer, so it can't capture the side. Better still: lift `segment_ops`' way choice into
    one helper that both read, so there aren't two copies.
- **sim/src/track/wasm/crossings.rs:** `TrackApi::add_platform_track(node, side)` and
  `preview_add_platform_track(node, side)` (new, wasm). Both go through one `platform_track_plan`, shaped like
  `passing_plan` in upgrades.rs: `station_add_ops(n, side fn, platform_windows(n), false, no-op finish)`. The edit runs
  the ops (releasing fresh ids on a refusal, as `add_passing_tracks` does). The preview does `w.trial`, releases the
  fresh ids, and answers in `preview_add_track`'s shape `[price, 1, 1]` or `[-1, 0, 1]` plus `issue_kinds`, so the
  app's parsing is shared. `side` is the left or right of the station's first piece looking a to b, as the picture's
  `upSide` already works it out.
- **app/src/workers/protocolEdits.ts:** the `addTrack` op and query gain an optional `station`.
  **app/src/workers/clockEdits.ts:** the `addTrack` case and `addTrackAnswer` call the platform pair when `station` is
  set. `paidFor` keeps `edges: [piece]`.
  **app/src/workers/clockQueries.ts:** passes `station` through.
- **app/src/ui/TrackPicture.tsx `useAddTrack`:** an optional `station`, sent in the query. With it, the tip is
  "Add a track for {price} (blueprint)" plus the Shift line. The other two callers are unchanged.
- **app/src/ui/inspector/PlatformPicture.tsx `AddTrackButton`:** gets `station={g.station}`. A click sends
  `{ op: "addTrack", edges: [piece], side, station }`. Shift+click sends today's op, with no `station`.
- **Docs:** docs/track-rules.md new R107. docs/track-and-service.md "Add a track": one sentence for the platform
  picture's +. docs/ui-inspectors.md, the `+` sentence. wiki/read/tracks.md "More tracks": one sentence.
- **Changelog** (area building): "The + in a station's platform picture adds a track only along the platform.
  Shift-click adds it out to the next junctions as before."

## Player text (for review)
- New `trackPicture.addShift`: "Shift-click to run it to the next junctions" (the tag's last line. Shift has no
  visible control, so the tag names it).
- Reused: "Add a track for {price} (blueprint)", "Some cannot: {why}", "Additional track cannot fit here."

## Readers, from a search (each has one owner)
- `station_add_ops` (owner addtrack.rs:453): passing.rs:83.
- `meet_across` (owner addtrack.rs:506): addtrack.rs:485 only.
- `LaidEnds { added }` writer today: crossings.rs:389 (`segment_ops`). Reader: `store_joins` (net/conns.rs).
- `node_platform_span` (net/stations.rs:1078, `pub(super)`): stations.rs:1152, validate.rs:189. Don't widen it; the
  node case in `platform_windows` is two lines.
- `useAddTrack` (owner TrackPicture.tsx:27): TrackPicture.tsx:73, :74; PlatformPicture.tsx:112.
- op `addTrack` (owner protocolEdits.ts:136): clockEdits.ts:258, :698; buildSound.ts:35; blueprintPick.ts:309;
  PlatformPicture.tsx:116.
- query `addTrack` (owner protocolEdits.ts:614): clockQueries.ts:58; clockClient.ts:95; TrackPicture.tsx:32.
- `add_track_plan` and `segments_of`: not touched (crossings.rs:118, :103).

## With T-7157
- No shared function. T-7157 changes `add_track_plan`'s sides and the selection bar's `TrackPicture`/`pickPlace`.
  This plan leaves `add_track_plan` alone and adds its own sim path. Shift+click runs `add_track` and gets T-7157's
  sides for free.
- Shared files: crossings.rs (new functions, a different region), TrackPicture.tsx (`useAddTrack` here, the
  `TrackPicture` component there), docs/track-and-service.md "Add a track" (one sentence each).
- **Land T-7157 first** (it is in a tree and about to land). This tree then rebases, with at most a one-sentence doc
  conflict.

## Deletes
- Nothing goes. PlatformPicture's plain click stops calling `add_track`; only Shift+click still does.

## What the player will see
In a station's panel, the + above or below the platform picture adds one track on that side, only along the
platform, ending 1 m past each end with loose ends (the end markers show). The line's own tracks don't move and stay
joined. The hover gives the price, and a last line says Shift-click runs it to the next junctions. Shift-click does
exactly what the + does today. The selection bar's + is unchanged.

## Not asked for
- Should the platform picture's + join the new track back into the line at both ends, so trains can use it without
  laying crossovers? That is a one-sided Passing tracks. The mock shows free ends, so this plan leaves them free.
- Should the hover show the Shift line at all, or should Shift stay a hidden shortcut? I'd show it.

## Edit time
No whole-world scan. `platform_windows` walks the platform's own hops. The preview is one temporary split, one lay
and one trial: the same work as Passing tracks' plan, for one side. No extra save work.

## Derived state
None. The windows come from the station's platform on each call. The new track is an ordinary stored track.

## Production files
- sim/src/track/addtrack.rs#platform_windows#meet_across#station_add_ops#Sides
- sim/src/track/wasm/crossings.rs#add_platform_track#preview_add_platform_track#platform_track_plan
- sim/src/track/passing.rs#passing_ops (passes the new flag)
- sim/src/track/wasm/addtrack_tests.rs (new tests below)
- app/src/workers/protocolEdits.ts, app/src/workers/clockEdits.ts#addTrackAnswer, app/src/workers/clockQueries.ts
- app/src/ui/TrackPicture.tsx#useAddTrack, app/src/ui/inspector/PlatformPicture.tsx#AddTrackButton
- app/src/i18n (one key, `trackPicture.addShift`)
- docs/track-rules.md, docs/track-and-service.md, docs/ui-inspectors.md, wiki/read/tracks.md

## Done command, tests and fixture
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `agent_cargo.py wasm`;
  `npm run check --prefix trainworld/app`; `node trainworld/checks/held-saves.mjs` is not needed (no load change);
  `node trainworld/checks/gates.mjs --change feature`.
- Fixture: `platpic_tests.rs` `t5229_add_platform_on_third_track` (an anchor station on a double, laid by the game's
  calls), and a node station from `scenes.rs` `joint_station`.
- `t7175_platform_plus_lays_the_box`: anchor station on a long double. The new track covers exactly
  [mid - reach - 1, mid + reach + 1] (pieces cut there). Both its ends are `Join::Loose`. Every original track is
  joined across both cuts as before (same lines' paths). The preview price equals the edit's cost (R36).
- `t7175_node_station_box_joins_its_halves`: node station. The new track's two halves join at the node, and its outer
  ends are loose.
- `t7175_cut_too_near_an_end_goes_to_it`: a box end within 7 m of a joint ends at the joint, with no refusal.
- Passing tracks tests (`t6579_*`, `t6752_*`, `t6570_*`) stay green unchanged. Stop rule: if any of them changes,
  stop and report.
- One game run on her Warsaw save (`C:\Users\anita\Downloads\trainsworld-warsaw-day-356.save`): + on a station; the
  new track spans the box only. Shift+click spans the segment as master does.

## Estimate and builder
- **Builder: Gemini Neon** (track work, sim and app).
- **About 80-90 min.** Nearest: T-6752 (station Add a track's walk, +116/-94) took 44 min, launch to land; T-6969
  (Add a track preview, app and sim) 38 min; T-6491 (Add a track's end joins, +161/-55) 110 min. This has a new
  wasm pair, the `meet_across` flag and a small app part. Expect about +220/-20 lines.

VERDICT: simplest
