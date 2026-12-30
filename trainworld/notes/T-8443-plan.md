# T-8443: the Direction view shows where trains also run back along a track

**Call made mid-build, 12-30 09:45 (orchestrator, to t8443):** Reviewed: PASS (C:/Users/anita/projects/maps/trainworld/notes/T-8443-review.md). One line to add: collect_against skips a window with a >= b, so a zero-length one never draws an arrow. The splayed zoom band where the map marks and the hover doesn't: make the hover's test the same as the map's if that is a line, else leave it. Then the closing checks: Rust tests of the track module's changed files, typecheck, gates, tree WASM. No pictures: the look agent takes Sunnyside Gardens 2 from your tree, so leave the WASM built and close your game. Report Fate: done.

**Call made mid-build, 12-30 09:48 (orchestrator, to t8443):** No full suite from you: the landing runs it. What is yours: 'agent_cargo.py test' without --full (it picks the tests of the modules you changed), then 'agent_cargo.py wasm', typecheck, gates. The computer is full, so the claims may queue for some minutes: wait for them. Then report Fate: done.

Hers, 2026-12-30, after R121: "i'm also just wondering if it might be neater to just actually make these portions of track where trains leave on the track they came in on two-way? or at least mark them differently in direction map mode so its clear whats going on. dunno whta side effects making them two-way would have."

**The pick: mark them.** Hers, 2026-12-30, to the pick, the arrows, the hover line and the reasons below: "ok, that sounds fine for direction view". Checked (`T-8443-check.md`, pass with fixes); the fixes are worked in: no track is cut into parts, and sections 2, 3 and 9 name what the first version missed. One landing, after T-8370 (same rule, `stubturn.rs`) and not at the same time as T-8427 (`oneWayMarks.ts`).

## Why the track isn't made two way

Counted on held saves in T-8370's build (`scratch/track-lead/e357.mjs`; each line's stored way only, a Terminal's further platforms come on top): 727 of 1,081 lines in 19 saves run against a track somewhere, on 1,491 stretches, nearly all under 450 m. About a fifth of the stretches cover less than half of their piece of track, so a whole piece can't be marked

- A track's direction would follow from the lines on it: two way when a line starts turning there, back again when the line goes, moves or the Terminal is taken off. And a line picks its way by the tracks' directions, so each would decide the other. Direction is the player's or stays as laid (R55), and "no track's direction changes to let a train turn" (R12). Both rows would have to go.
- A platform on a two way track serves both directions (R17), and any line may then run the wrong way along that track and stop there. Today only a train that turned, or is about to, may.
- R121 wouldn't go. It would become a rule for which track turns two way, how far, and when it turns back, with old saves to convert. No row is saved.
- Setting those tracks two way with today's control in the same 19 saves: it spreads to the next branches, up to 2,964 km in one save, 34 lines took another way and 19 ran fewer trains. Keeping it to the short stretch would avoid the spread, and needs a second kind of direction.
- Price and spacing are the same either way: spacing already counts what trains really do (R61).

## 1. The model

Invariant: a stretch is marked when, and only when, some line's trains run on it against the track's direction, by the test R121 itself uses (`Network::track_of` gives none for that entry). Nothing is stored; the track's direction, colour and clicks stay as they are.

Nothing simpler works: the page could compare `RunRows` with the track's direction by itself, but the ways to a Terminal's further platforms are sent as bare points (`alt`), with no piece or track, and those are the very stretches she means. It would also be a second copy of the rule.

Track rules: 0 rows added, 0 removed.

## 2. What changes

1. `sim/src/track/wasm/runrows.rs` `line_run_rows`: one more block at the very end, after the drawing: a count, then `[piece, slot, w0, w1]` for each stretch the line runs against its track. It covers both runs (run 1 also where `MIRROR` leaves its rows out) and each further platform's `way_in` and `way_out`, all of which the function already has with their windows. Touching or overlapping windows on one track are one stretch. The track is found by its key, as `rows` does.
2. `app/src/map/runRows.ts` `RunRows`, `runRowsOf`: the block as `against?`, absent where the array ends before it. Today the drawing is read until the array ends, so it must first be bounded: one per sent run, as the Rust reader `sent` does. Here too goes the one helper that joins the lines' stretches by piece and track, for the map and the hover.
3. `app/src/map/networkMarks.ts` `buildOneWayTrack`: gives each `OneWayTrack` its stretches as `against?` (`[w0, w1, ...]`). The joined stretches are kept in `OneWayCache`, at every place that returns one. They are compared with the last build's **before** the early return for "nothing changed", which every plain line edit takes. Pieces in either set whose stretches differ are dirty, so a deleted or broken line's arrows go too; pieces that are gone are skipped.
4. `app/src/map/oneWayMarks.ts` `OneWayTrack`, `chevronLook`, `sampleOneWayTracks`, `chevronGroup` and the vertex shader. The track is sampled whole, as today. An arrow that falls inside a stretch gets bit 3 (8) in its look. A stretch no arrow falls in gets one of its own at its middle, also with bit 4 (16): drawn only in the Direction view, and in the two way arrows' group. So no other view changes by a single arrow. In the shader "drawn only in the Direction view" (two way, or bit 4) and "two heads" (two way, or bit 3 in the Direction view) become two separate things; today one flag does both. The low bits stay one way, so the colour is the track's own.
5. `app/src/map/trackHover.ts`, Direction view only: on a marked stretch the arrow in the tag has two heads in the track's colour, and one line is added under "Automatic direction" or "Direction set manually". `headingArrow` ties two heads to the two way grey today; they become two inputs. The stretches come from the joining helper over all lines (kept per world view), never from the piece's own list of lines, which misses the ways to a Terminal's further platforms. Zoomed out, where a double is one stroke, nothing is added, as for the direction line today.
6. Docs: `docs/ui-map.md`, the Direction entry (arrows and hover).

## 3. Readers

- `line_run_rows`: `workers/stateRowsParts.ts:706` and `workers/clockMain.ts:242` (through `runRowsOf`), `checks/lib/edit-steps.mjs:399` (through `runRowsOf`), and the Rust tests' own reader `sent` in `runrows_tests.rs`, which asserts it has read to the end and so learns the block.
- `RunRows` written by hand: `workers/clockPatchLines.ts:103`, `clockPatchLines.test.ts`, `curvedTerminus.test.ts`, `trackPick.test.ts`. The new field is optional, so they stay.
- `chevronLook`: `sampleOneWayTracks`, `edgeMarkAt` (the draw ghost and `lineAhead.ts`), `oneWayTrackChevrons`. The new input defaults to none, so the others keep today's result.
- The look's bits: the vertex shader, `chevronGroup`, and `directionRgb` in `directionColour.ts`, which reads bits 0 to 2 only.

## 4. Deletes

None: nothing is replaced.

## 5. What the player will see

In the Direction view, the short stretch between a platform and the crossover, where trains leave the way they came in, has arrows both ways (`< >`) in the track's own colour. A two way track stays grey with the same arrows, so the two can be told apart. It shows wherever a line turns back like that, with a Terminal or without, and for planned lines too. The arrows appear at the zoom where today's do. Clicking works as before: the track still has one direction, and a right click flips it.

New string, hers 12-30: hover "Trains turning back also run the other way here" (only its tram form goes on her list; `{vehicle, select}` for trams, as the strings beside it).

## Not asked for

Nothing left: the hover line was hers to refuse, and she said yes to it with the rest.

## 6. Edit time

The sim adds a look at entries it already walks, for lines whose rows are made again anyway. The page joins the stretches once per build (637 on the biggest save counted), and only pieces whose stretches changed are sampled again. No solve, no search.

## 7. Derived state

The joined stretches in `OneWayCache`, made again on every build and compared with the last.

## 8. Production files

- `trainworld/sim/src/track/wasm/runrows.rs#line_run_rows`
- `trainworld/sim/src/track/wasm/runrows_tests.rs#sent#t4814_by_track_return_sends_back_rows`
- `trainworld/app/src/map/runRows.ts#RunRows#runRowsOf`
- `trainworld/app/src/map/networkMarks.ts#buildOneWayTrack#OneWayCache`
- `trainworld/app/src/map/oneWayMarks.ts#OneWayTrack#chevronLook#chevronGroup#sampleOneWayTracks#VS`
- `trainworld/app/src/map/oneWayMarks.test.ts`
- `trainworld/app/src/map/trackHover.ts#trackFacts#wayAt#headingArrow`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/docs/ui-map.md`

## 9. Tests and done

- Rust, in `runrows_tests.rs`, inside R37's named test `t4814_by_track_return_sends_back_rows` as T-6477 did (a new test would need a rule row): on a scene there with a Terminal at a line's end, the block names the stretch from each platform to the crossover on the right track, the further platform's included; a line that turns past its station has none beside the platform.
- `oneWayMarks.test.ts`: the arrows of a track with a stretch are those of the same track without one, plus at most one with bit 4; those inside the stretch have bit 3.
- One game run on a copy of her Sunnyside Gardens 2 save, in the Direction view: a picture of the Terminal, then the line deleted, and a second picture where the arrows are single again.
- Done: `agent_cargo.py test`, the typecheck and the gates pass, and both pictures are in the report.

## 10. Estimate

About 60 minutes. Neon or Astra; no Opus needed, nothing here touches how a line is routed.

VERDICT: simplest
