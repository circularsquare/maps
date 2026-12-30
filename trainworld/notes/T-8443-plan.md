# T-8443: the Direction view shows where trains also run back along a track

Hers, 2026-12-30, after R121: "i'm also just wondering if it might be neater to just actually make these portions of track where trains leave on the track they came in on two-way? or at least mark them differently in direction map mode so its clear whats going on. dunno whta side effects making them two-way would have."

**The pick: mark them.** The track lead's call, 2026-12-30. One landing, after T-8370 (same rule, `stubturn.rs`) and not at the same time as T-8427 (`oneWayMarks.ts`).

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
2. `app/src/map/runRows.ts` `RunRows`, `runRowsOf`: the block as `against`, empty where the array ends before it (hand-made rows in tests).
3. `app/src/map/networkMarks.ts` `buildOneWayTrack`: before the tracks are sampled, the lines' `against` stretches are joined by piece and track, once per build. A track with such stretches is cut at their ends into parts, each its own `OneWayTrack`; the parts inside a stretch carry `back: true`. A part keeps its distance along the whole piece (`a_along`, the Profit view reads it). The joined stretches are kept in `OneWayCache`, and a piece whose stretches differ from the last build's is one more dirty piece. Without that a line edit leaves old arrows, since no track row changed.
4. `app/src/map/oneWayMarks.ts` `OneWayTrack`, `chevronLook`, `sampleOneWayTracks` and the vertex shader: bit 3 (8) of a chevron's look means trains also run back. In the Direction view it draws the two heads `< >`. Its low bits stay one way, so the colour is the track's own. In every other view it draws as one arrow, as today, so `chevronGroup` leaves it with the one way arrows.
5. `app/src/map/trackHover.ts`, Direction view only: on a marked stretch the arrow in the tag has two heads in the track's colour, and one line is added under "Automatic direction" or "Direction set manually". It reads the same joined stretches (one helper, exported from `networkMarks.ts` or `runRows.ts`), at the pointer's place along the piece.
6. Docs: `docs/ui-map.md`, the Direction entry (arrows and hover).

## 3. Readers

- `line_run_rows`: `workers/stateRowsParts.ts:706` and `workers/clockMain.ts:242` (through `runRowsOf`), `checks/lib/edit-steps.mjs:399` (through `runRowsOf`), and the Rust tests' own reader `sent` in `runrows_tests.rs`. The block comes last, so none of them moves.
- `chevronLook`: `sampleOneWayTracks`, `oneWayTrackChevrons` and the draw ghost, which keep today's result.
- The look's bits: `directionRgb` in `directionColour.ts` reads bits 0 to 2 only.

## 4. Deletes

None: nothing is replaced.

## 5. What the player will see

In the Direction view, the short stretch between a platform and the crossover, where trains leave the way they came in, has arrows both ways (`< >`) in the track's own colour. A two way track stays grey with the same arrows, so the two can be told apart. It shows wherever a line turns back like that, with a Terminal or without, and for planned lines too. The arrows appear at the zoom where today's do. Clicking works as before: the track still has one direction, and a right click flips it.

New string, for her list: hover "Trains turning back also run the other way here" (`{vehicle, select}` for trams, as the strings beside it).

## Not asked for

The hover line. She asked for it to be "clear whats going on", and coloured two-headed arrows alone don't say why. It goes on her string list; if she doesn't want it, only that line goes.

## 6. Edit time

The sim adds a look at entries it already walks, for lines whose rows are made again anyway. The page joins at most a few hundred stretches per build, and only pieces whose stretches changed are sampled again. No solve, no search.

## 7. Derived state

The joined stretches in `OneWayCache`, made again on every build and compared with the last.

## 8. Production files

- `trainworld/sim/src/track/wasm/runrows.rs#line_run_rows`
- `trainworld/sim/src/track/wasm/runrows_tests.rs#sent`
- `trainworld/app/src/map/runRows.ts#RunRows#runRowsOf`
- `trainworld/app/src/map/networkMarks.ts#buildOneWayTrack#OneWayCache`
- `trainworld/app/src/map/oneWayMarks.ts#OneWayTrack#chevronLook#sampleOneWayTracks`
- `trainworld/app/src/map/oneWayMarks.test.ts`
- `trainworld/app/src/map/trackHover.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/docs/ui-map.md`

## 9. Tests and done

- Rust, in `runrows_tests.rs`: on a scene there with a Terminal at a line's end, the block names the stretch from each platform to the crossover on the right track, the further platform's included; a line that turns past its station has none beside the platform.
- `oneWayMarks.test.ts`: a track with one stretch gives arrows inside it with bit 3 and outside it without, and `a_along` counts from the piece's end a.
- One game run on a copy of her Sunnyside Gardens 2 save, in the Direction view: a picture of the Terminal, then the line deleted, and a second picture where the arrows are single again.
- Done: `agent_cargo.py test`, the typecheck and the gates pass, and both pictures are in the report.

## 10. Estimate

About 60 minutes. Neon or Astra; no Opus needed, nothing here touches how a line is routed.

VERDICT: simplest
