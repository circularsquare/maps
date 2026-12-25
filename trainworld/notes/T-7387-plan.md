# T-7387: a minus beside the plus, and the track arrows stay when a station is selected

**Call made mid-build, 12-25 14:56 (orchestrator, to t7387):** Reviewed: artifacts/trainworld/review/t7387-T-7387-final-20261225145130548756-neon.md, two findings. (2) When a remembered selection is set, trace the next arrow within that one (without its stations and crossovers), not within the narrowed pick, so going straight from one arrow to another works. (1) Take the simplest form: forget the remembered selection when the track changes (an edit or an undo), no filtering by kind. Then one game run: on a stretch where the first arrow's track ends early, click arrow 1, then arrow 2, then arrow 2 again; and an undo after an arrow click. Typecheck, gates, report with Fate: left: landing 2. Rebase onto master if it moved; T-7681 lands about now and also adds lines to en.json.

**Call made mid-build, 12-25 15:44 (orchestrator, to t7387):** On the failed R3 test: read first which piece the third key list belongs to. If the tail came out with 4 tracks because a route drawn on from a quad takes its width, that is the scene: build 4, 4, 2 the game's way (draw all of it at 2, then add the outer tracks to the first two pieces with the plus), and leave the assertion as it is. If the tail really was 2 tracks, or was 4 and wasn't among the pieces picked, the removal reaches past the selection: that is a fault in links.rs, fix it there. One rerun; if it fails again, stop and report the keys of each piece before and after. When it passes, go on with your own list: count the sim call against delete_pick on the big save (15 pieces, 4 stations), and only if it isn't more work, the buttons, screenshots, changelog, then rebase, agent_cargo.py test --full, edit-work and gates. Report 'Code written' before the full run, so the diff is read once first.

**Call made mid-build, 12-25 15:59 (orchestrator, to t7387):** 0.12% more is fine: the plan's limit of 1.2 times delete_pick is the one that counts; my note was worded too strictly. Go on with the plan's landing 2: the minus buttons beside each plus, the confirmation preview where the plan has one, docs, the changelog item, and light and dark screenshots with a station selected as well as track. A minus that can't remove its track says why, with a sentence the game already has where one fits; list any new string. Then typecheck, gates and i18n.mjs, and report 'Code written' before the full Rust run, so the whole diff is read once.

**Call made mid-build, 12-25 16:22 (orchestrator, to t7387):** Reviewed: artifacts/trainworld/review/t7387-T-7387-code-written-20261225161650276180-neon.md, one finding, and the rest checks out. A blueprint platform that has to move inward isn't laid, because lay_blueprint_platforms runs in narrow_platforms while the outer track is still there. Lay it against the track as it is after the removal, in the same batch and the same undo: move that one call after apply_removal rather than adding a special case, and keep the preview and the real edit on the same path. Extend the R3 or R90 test by one row: a four-track blueprint with a blueprint platform outside, minus on that side, platform laid outside the new outer track, one undo restores both. Then WASM, that test, check, typecheck, gates, i18n.mjs, and report. Skip the full Rust run: the landing agent does it with the other sim changes.

**Her words, 12-25** (Bangkok, a quad track with a station on it, "5 selected, 4.5 km"):

- "its actually quite annoying not being able to bulk set the number of tracks in a bundle. here i accidentally made a quad track and have no way of reducing it to a double track. maybe we can add some way to click the arrows to delete
  them. theres a way of adding track but not of deleting."
- "if i make the slightest modification, for instance, putting a station somewhere along this quad track, the red/bluea rrows disappear and i can't even add a track at all. or delete, of course. adding that station doesnt change the
  number of tracks, really."
- "if the selection contains multiple levels, we just show that weird "multiple levels" icon. its unclear what it means, we should add a tooltip that says liek "multiple track levels selected"."

Earlier, 12-21, on a box that catches a station still showing the plus: "i think so? tho feel like it should add track by the station too but not confident on that / doesnt matter much".

## Cause

- `blueprintPick.ts` `onePlace` and `pickStretch` give nothing when the pick holds a station, and a box select picks the stations in it. So the picture and the plus go. The station changes nothing about the track.
- Clicking an arrow picks that one track, but on several pieces only at the first piece (`pickPictureTrack` takes one piece and one slot), so "click the arrow, then Remove" takes a track off one piece only.
- Nothing takes one track off a whole stretch. The sim can: `delete_pick` takes pieces and slots in one undo step.

## What the player will see

1. The arrows and the plus stay when the selection has stations in it. Plus adds the track past the station, as it does today for a stretch picked with a double click.
2. Clicking an arrow picks that track along everything selected, so Remove takes it off the whole stretch. This works for a track in the middle too.
3. A minus beside each plus takes the outer track on that side off everything selected. Quad to double: one click on each minus. While the pointer is on a minus, the arrow that would go is faded.
4. Where the track had a platform, the platform moves to the outer side of the next track and the station stays. If that track has a platform there already, the outer one goes.
5. Pointing at the mixed levels icon says "Multiple track levels selected".

## Landing 1, app only (about 35 min)

1. `TrackPicture`: take the stations out of the pick next to `withoutCrossovers`, before `onePlace`, `pickStretch` and `pickPlace` are asked. Those functions stay as they are, since `selectPicked` uses them for the panel.
2. `pickPictureTrack`: on a stretch, ask `traceTrack` for the clicked piece and slot and keep the picked pieces. A second click gives back what was picked before, stations included, not the first piece: `TrackPicture`
   keeps that pick, and drops it when the pick changes any other way. The `picked.length === 1` test for the second click has to change, and `PlatformPicture.tsx`, which also calls this, keeps working. A trace stops where the number of tracks
   changes, so on 4, 4, 2 an arrow picks its track on the two pieces with 4.
3. `LevelStepper`: a tooltip where `value` is null; the narrow screen's button (`blueprint.levelMixed`) takes the same string.

## Landing 2, the minus (about 80 min, after landing 1)

1. **Sim**: `remove_outer_track(pieces, side)` beside `add_track`, with the side carried along the stretch by the code `add_track_plan` (`wasm/crossings.rs`) uses, but
   never past the picked pieces (`track_segment` isn't asked). It takes the outermost track on that side from **the picked pieces that have the most tracks**, so a
   stretch of 4, 4 and 2 becomes 3, 3 and 2, then 2, 2 and 2. Only picked pieces. Never a piece's last track: with one track everywhere the minus isn't shown.
2. **Platforms**: through `taken_by` and `apply_removal`, in one batch. A platform on a track that goes moves to the next track inward on the same piece, **always facing outward**, also when it faced inward: then no track that stays is
   pushed, for free or into a refusal. Where the next track has a platform on that side, or an island between the two serves it already, the outer one goes.
   - A platform's own piece (`anchor_of`) decides which track is next, since two pieces at a joint can run opposite ways. A platform whose own piece isn't picked isn't touched, and that piece's neighbour keeps the track under it (4 m stub, as the
     delete tool does).
   - A planned platform stays planned: `face_plan` and `FACE_BLUEPRINT` go along, with `lay_blueprint_platforms`.
   - An old save's station with no platform records (`old.at` empty) goes as with Remove, and the question names it.
   - The move costs nothing: the player gets nothing back for the track either.
3. Remove on a picked track keeps taking its platforms (T-6441). The two differ on purpose: minus makes the track narrower, Remove takes what was picked.
4. **App**: the minus next to each plus in `TrackPicture`, with the question Remove asks (`remove.ts`) in the cases where Remove asks it. Its report is `pick_removal_report` with a flag for moved platforms,
   so the question doesn't name stations that stay. Lines on the track take another way or show broken, as with Remove.
5. The picture draws the widest piece of the stretch, not the first. That piece goes first in the list handed to plus and minus, since the side is read on the first piece; else a stretch whose pieces run opposite ways changes on the wrong side.
6. Docs: `docs/ui-building.md` on the selection bar, `docs/track-and-service.md` beside Add a track. A changelog item for each landing.

**Rule rows**: none changes. R3 holds (tracks that stay don't move, unless their own station is changed by the same edit).

## Strings (new)

- Mixed levels icon: "Multiple track levels selected"
- Minus: "Remove a track", and over several pieces "Remove a track on # segments"

## Edit time

A minus is one `delete_pick` of one slot a piece, which Remove does today; at most one platform move for each station on the stretch. **Step 1 of landing 2**: the sim call alone, on 15 pieces with 4 stations of the big save, counted against
`delete_pick` of the same slots on the same tree. If it is over 1.2 times that, the
spread is not solved for a station whose platforms only moved outward, since nothing is pushed there, and it is counted again. Nothing runs on hover.

## Done

- Landing 1, one game run on track laid the game's way: a quad of 4 pieces with a station placed on it, picked with a box: arrows and both plus buttons show, plus adds a track the whole way, an arrow picks its track on all 4 pieces.
- Landing 2, the same quad with side platforms: one click on each minus leaves a double with the station and both side platforms; one undo each. A test for 4, 4, 2 and a test for the platform move, inside tests that rows R3 or R90 name already.
- Pieces that run opposite ways, one test case: plus and minus act on the side clicked.
- Use the scene in `docs/test-scenes.md` nearest to a multi-piece quad with a station; if it doesn't show the fault in 2 runs, stop and report the shape needed.
- A screenshot of the bar with the minus, for her to judge.

Left alone: an old save's quad made of two pieces shows its arrows at one place, not along a stretch. New quads are one piece.
Stops and waypoints: not touched.
Checked 12-25, `notes/T-7387-check.md`: pass with fixes, all in above.
Her answer, 12-25: "ok i guess minus buttons would work. text fine. plan seems fine." The strings are settled. She is lukewarm on the buttons, so she judges them from the screenshot.
