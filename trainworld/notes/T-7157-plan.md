# T-7157 plan: a single segment can be made double from its panel

Written 12-19 against master d187f5667. Paths are under `trainworld/` unless they say otherwise. Nothing was run: the
facts below come from reading the code and git history.

## Read first: what she asked for already exists for a plain click (9c)
- **The + exists for single track.** Her "panel" is the selection bar: her crop shows its length ("6 km"), then the
  track picture with a + above and below. T-7067 (e45406ac9, 12-18 23:40) changed the picture's
  `whole` test in `ui/TrackPicture.tsx#TrackPicture` from "2 or more tracks" to "1 or more". So one single piece
  picked whole already gets both + buttons. T-7067's own screenshot shows them on a blueprint single
  (`artifacts/trainworld/scratch/t7067/select-bar.png`).
- **Her builds had it.** Both builds she played on 12-19 contain e45406ac9: the live build 9085 (diagnostics 40) and
  8800's 9198 (diagnostics 41). Nothing has touched TrackPicture, oneTrack.ts, trackPick.ts or `pickPlace` since.
- **The edit already handles single.** A double's + and a single's + call the same code: `addTrackPicked([piece], side)`,
  then the `addTrack` op, then `TrackApi::add_track`, with `useAddTrack`, then `preview_add_track`, for the hover.
  `crossings.rs#segment_ops` has its own branch for one-track pieces (`n == 1`, `default_way(2, ..)`). Tests on singles
  already pass: `addtrack_tests.rs` `t6612_add_track_beside_a_single_keeps_its_joins`,
  `t4520_built_single_keeps_running_until_construct`, and the T-4628 anchor test on `anchor_on_built_single`.
- **So this plan adds no new edit and no new button.** It finds on her save why the single she picked had no + she
  could use, and fixes that one case. From the code there are only two ways a single and a double can differ:
  - **(a) No picture at all on a plain click.** `oneTrack.ts#placeTracks` returns nothing when the drawn line it
    measures across is missing or too short. That is the only path where a one-piece pick shows no picture.
  - **(b) The + is there but greyed.** `preview_add_track` refuses that single. A greyed button is drawn in the faint
    disabled colour (`style.css` `.btn:disabled`, 22% of the text colour), so she could read it as missing.
  - **Not single vs double:** a pick of several pieces (Shift-click, a box, a double-click trace) gets no + on either
    kind. A double's trace narrows the pick to one track, so it shows the picture without +. A single's trace picks
    every piece whole, so `pickPlace` is null and there is no picture at all. That goes under "Not asked for".

## Simplest model and invariant
- **Invariant:** if the selection bar shows the track picture for whole rail track, it has a + on each side, single or
  double alike. The + is greyed only when `preview_add_track` refuses, and its hover then says why.
- **This is already stored once.** There is one edit (`add_track`) and one dry run of it (`preview_add_track`, R36), and
  one button component draws both kinds. Nothing is derived and repaired, so there is nothing simpler to move to. The fix
  only removes whatever breaks this invariant on her save.
- **Track rules: 0 rows added, 0 removed.** R90 (how an added track lays) and R97 (how far it reaches) already cover
  Add a track, and nothing here changes them. If step 1 finds case (b), a reason that is wrong for a single is a bug
  against R90 and R97, so it needs no new row.

## Goals (9b)
- This plan adds no refusal, rollback or undo.
- **A goal gap that already exists.** Add a track can already refuse for "Crossover", "OneWay" and "Planned"
  (`rebuild.rs` `unfit`). Track 4 does not list any of them: "A track you draw is refused only in these cases".
  If step 1 shows her single greyed for one of those reasons, the worker stops and reports. It does not write the reason
  into the rules.

## Steps (one landing)
1. **Reproduce on her save, one game run** (her 12-10 rule: reproduce on her save when the cause is still unclear).
   - Use `C:\Users\anita\Downloads\trainsworld-warsaw-day-356.save`, saved at 11:52, 7 minutes after her 11:45 crop.
     If it has no single track, use `trainsworld-tashkent-day-1 (1).save` (11:26).
   - With `play.mjs start <save>` on the worker's own Vite, take three single pieces from `state` (a built one, a
     blueprint one if the save has one, and one with a line on it), and one double piece.
   - For each, plain-click it with `act.pickTrack` and read `see('blueprintBar')`: is the picture there (`tracks`), and
     what does `addSide` say (disabled, tip)?
   - **Stop rule:** if every single shows two enabled + buttons, as the double does, stop. Report the bar reads and one
     screenshot, with `Ask Anita:` "which track did you pick when the + was missing: one click, a double-click or
     Shift-click, or a box?".
2. **Case (a), no picture on a plain click (app):**
   - Fix `oneTrack.ts#placeTracks` so that a one-piece pick always gives at least its own tracks. Where the drawn line
     can't be measured, fall back to the piece's tracks in slot order, the way the multi-track tie-break already orders
     them.
   - Its readers (`TrackPicture`, `TrackInspector#OneTrackPanel`, `trackHover.ts`) then get the same rows.
3. **Case (b), the + is greyed on a single (sim):** stop and report the hover's reason and the piece.
   - That fix is in `crossings.rs#add_track_plan` and `segment_ops`, or in `addtrack.rs#add_tracks_on`. It becomes its
     own task by landing (Neon), with its fixture copied from `addtrack_tests.rs` `anchor_on_built_single` or
     `test_util::scenes::single_off_double`.
   - Per CLAUDE.md, a worker never changes an expected refusal without asking.

## Readers, from a search (each has one owner)
- **`placeTracks`** (owner `game/oneTrack.ts`): app/src/ui/TrackPicture.tsx:66; app/src/ui/inspector/TrackInspector.tsx:117;
  app/src/map/trackHover.ts:399.
- **`pickPlace`** (owner `game/blueprintPick.ts`, read only here): app/src/ui/TrackPicture.tsx:65; app/src/ui/inspector/TrackInspector.tsx:117.
- **`useAddTrack`** (owner `ui/TrackPicture.tsx`, unchanged): app/src/ui/TrackPicture.tsx:73-74; app/src/ui/inspector/PlatformPicture.tsx:112.
- **`addTrackPicked`** (owner `game/blueprintPick.ts:308`, unchanged): app/src/ui/TrackPicture.tsx:95.
- **`add_track` / `preview_add_track`** (owner `sim/src/track/wasm/crossings.rs:53`, `:65`): app/src/workers/clockEdits.ts:254, :784;
  sim/src/bin/edit_fuzz.rs:341; sim/src/track/wasm/tests/scenes.rs:350.
- **The bar reads the run uses:** checks/lib/reads.mjs:110 (`addSide`); checks/lib/actions.mjs:399 (`act.addTrack`).

## Deletes
- Nothing in production. The step 1 probe stays in the worker's scratchpad.

## What the player will see
Picking a single track shows a + above and below its track picture in the selection bar, the same as on double track.
Clicking one adds a second track beside it on that side, as blueprint (on built track too, paid on Construct). The price
is in the + button's hover, and a refusal says why, just like a double's. There is no new text: the + reuses "Add a
track on this side" and "Add a track for {price} (blueprint)". If step 1 stops the run, nothing changes until she
answers.

## Not asked for
- When you pick several pieces of track at once (Shift-click, a box, or a double-click along it), should the track
  picture still show its +, adding a track to every picked segment? Today neither single nor double track gets one
  there. The old Add a track button did this until 12-18. Out of the build until she says yes.

## Edit time
- **No change.** A single's pick already runs the same two `preview_add_track` dry runs as a double's: one per +, kept
  per version (T-6792), at most one working per button (T-6880).
- Case (a)'s fallback reads only the picked piece. No whole-world scan, no skipped cache, and no whole-save work per edit
  or preview.

## Derived state
- None. The picture is worked out from `world.edges` and the drawn lines on each render, as it is now.

## Production files (case (a); case (b) is another task)
- app/src/game/oneTrack.ts#placeTracks
- changelog item (`tools/changelog.py add --fix`, area building): only if step 2 lands; "A single track's
  selection bar shows the + to add a track beside it", note `fixes T-7067 for picks with no drawn line`.
- Read only: app/src/ui/TrackPicture.tsx, app/src/game/blueprintPick.ts, sim/src/track/wasm/crossings.rs.

## Done command and tests
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/gates.mjs --change fix`
- **One game run on her save** (budget row "App logic"): pick the single from step 1 and read `addSide`. Both + must be
  enabled. Then `act.addTrack({ side: 'top' })` must raise `edgesAfter` or the piece's track count, and the bar must now
  show two track rows. Compare with the double from the same run, which must read the same as on master.
- No unit test: the sim tests named above already cover adding a track to a single.

## Estimate and builder
- **Builder: Astra.** It is app-only. If step 1 lands in case (b), the sim follow-up is Neon's, as its own task.
- **About 35-45 min:** step 1 about 15, the `placeTracks` fallback and the run about 20-30. Compare T-6969 (TrackPicture
  hover, +86/-41, about 38 min from launch to landing, launches.jsonl:1621, landings.jsonl:1151) and T-7153 (+51/-22,
  about 19 min). If the stop rule fires, about 15 min.

VERDICT: simplest. The edit and the button already exist for single track. What is left is to find on her save which
case broke the invariant. If nothing broke it, the simpler move is to ask her which pick she used before building
anything.
