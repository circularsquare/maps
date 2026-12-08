# T-5829 plan: placed track looks built for a second before blueprint

The plan file could not be written: the Write tool is disabled in this session. The full plan follows, for the orchestrator to save as `trainworld/notes/T-5829-plan.md`.

## 1. Diagnosis: a real fault, hit on every track click

**Where the stand-in comes from.** At a click, the track tool draws the segment ahead of the network (`game/pending.ts` `ahead`). It uses the ghost's own strokes as the stand-in:
- `app/src/map/trackDraw.ts:131-132` calls `clickAhead`, which at `trackDraw.ts:459` takes `tk.ghostStrokes(q)`, `laidStrokes(q, ...)` or `r.previewSrc`.
- `trackDraw.ts:136-137` takes `renderer.previewSrc` for a route along real track or streets.
- All of these carry the placement flag (F_PLACEMENT, 32):
  - `ghostStrokes` passes `placement = true` (`trackDraw.ts:656` into `trackStrokes.ts:237`).
  - `laidStrokes` does the same (`ghostLocal.ts:170`).
  - `strokesFromPreviewTracks` defaults to `placement = true` (`trackStrokes.ts:270`).

**Why that looks built.** The placement flag means "draw as the ghost" only in the ghost pass: `ghost = u_ghost == 1 && placement` (`rendererShaders.ts:258`), and u_ghost is 1 only there (`rendererDraw.ts:430`). Ahead strokes are drawn in the normal track pass with `u_ghost = 0` (`rendererDraw.ts:194`, `293-296`). In that pass a placement stroke is not blueprint (`bpTrack = blueprint && !placement`, `rendererShaders.ts:263`). It gets an ink casing (`:461`, u_sel = mapInk, `rendererDraw.ts:182`) and a white middle (`:476`, `vec3(1.0)`). That is the built-track look.

**Why about a second.** The look lasts until the edit's word arrives. Then `atWord: fromMap` (`trackDraw.ts:93-97`) swaps the stand-in for the patch's pieces. Those are drawn by `strokesFromRows` with the row's real flags (`aheadShow.ts:36-38`, `trackStrokes.ts:363`), which gives blueprint. On NYC the word takes about a second. If no patch comes (over PATCH_MAX records, `clockPatch.ts:20`, `:39`), the built look lasts until the network arrives.

**Only the track tool is affected.** Every other track source for `ahead` already passes `placement = false`:
- `stationFree.ts:160` uses `p.track(false)`.
- `dragAhead` (`pieceAhead.ts:152`) gets its strokes from `blueprintBox.ts:512` and `nodeDrag.ts:193` (`previewStrokes`, `trackStrokes.ts:296-297`) and from `edgeEdit.ts:65-66`.

This most likely came in with T-4210, which moved the stand-in from the ghost pass (`addPlaced`) to the ahead pass.

## 2. Simplest model and the invariant

**Invariant:** what is drawn ahead of the network is drawn as the network will lay it. The ghost or placement look exists only in the ghost pass.

The fix is one shader line, in the only pass that draws ahead (`rendererShaders.ts:253`):

`bool placement = (flags & 32) != 0 && u_ahead == 0;`

- `u_ahead` is already declared in this shader (`:125`). It is set to 1 only for the ahead passes (`rendererDraw.ts:294`, `303`, `324`).
- The stand-in already has the blueprint flag (`trackStrokes.ts:237`), so it then gets the normal blueprint rails, middle and width (`:263`, `:288`, `:477`).
- There is no copy, no new flag and nothing to keep in sync. Any future caller that hands ghost strokes to `ahead` is covered too.

The alternative is building the stand-in with `placement = false` at its two sources. That needs a flag threaded through `ghostStrokes`, `laidStrokes` and the preview strokes, or a copy of the flags array on every click. It also leaves the same trap for the next caller.

VERDICT: simplest

## 3. What the player will see

After you click to place track, the new segment shows as blueprint right away: dark blue rails, light blue middle. It keeps that look until it is constructed. The white, built-looking segment that showed for about a second after each click is gone. This holds for segments on open ground, segments routed along existing track, tram track following streets, and double or multi-track segments.

visible: as asked

## 4. Files and estimate

- **Production:** `app/src/map/rendererShaders.ts`, one line plus a short comment naming the invariant.
- **Tests:** none. No unit test reaches a shader branch; one game run shows the fix.
- **Changelog:** one raw fix item in the track area, for example "Placed track shows as blueprint from the click on", with `--note "fixes T-5829"`.
- **Estimate:** about 20 minutes of one worker. From `agent_tokens.py stats`, similar finished agents took a median of 18 minutes (App logic) and 10 minutes (UI, text, CSS). The NYC screenshot is most of the work.

## 5. Edit time, derived state, readers

- **Edit time:** ok. It is one per-vertex boolean, with no new work per edit, preview or frame.
- **Derived state:** none.
- **Readers of `placement` in the stroke shader** (`rendererShaders.ts`):

  | Line | What it decides |
  |---|---|
  | 255 | hidden-kind exemption |
  | 258 | ghost |
  | 263, 266, 268 | blueprint track and line, casing skip |
  | 288 | lane width |
  | 452-453 | blueprint flag, alpha |
  | 461 | casing colour |
  | 463, 468 | level and profit views |
  | 476 | middle colour |
  | 489, 491, 493 | high-speed centre line |

  When `u_ahead == 1`, each of these takes the blueprint branch, which is the network's own look for that edge.
- **Passes with `u_ahead = 1`** (`rendererDraw.ts`): `294` ahead track, `303` ahead lines, `324` movePlan. Lines and movePlan never carry F_PLACEMENT, so they are unchanged.
- **Track sources for `ahead`:** `trackDraw.ts:131` and `:137` are fixed by this change. `stationFree.ts:160`, `pieceAhead.ts:152` and `aheadShow.ts:38` already give blueprint and are unchanged.
- **One side effect:** if the player has hidden that kind of track (Modes), its stand-in is now hidden like the network's own track. Line `:255` used to exempt placement strokes. This matches what the network shows a moment later.
- **Not part of this task:** with Show blueprints off and no blueprint yet in the network, `hasBlueprint` (`renderer.ts:735`) is false. The single draw pass then shows the stand-in until the network hides it (`rendererDraw.ts:308`). That was already true before; it now just shows as blueprint instead of built.

## 6. Showing the fix

- **Fixture:** none in `docs/test-scenes.md`. Those are Rust sim scenes, and this fix only changes drawing.
- **One game run on `T-007-real-nyc.save`.** The word takes about a second there; on a small new game the stand-in lasts only a few ms.
  1. Track tool: place one segment on open ground.
  2. Screenshot 150-300 ms after the click, before the word arrives.
  3. Screenshot again after the network lands.
  4. Both should show the same blueprint look. Before the fix, the first shows white built track.
- **If the stand-in isn't caught in 2 runs,** stop and report the timing needed; don't try more shapes.
- **Done commands** (both allowed for Claude and Gemini workers): `npm run check --prefix trainworld/app`, then `node trainworld/checks/gates.mjs --change fix`. The `--prefix app` spelling is refused for Gemini.
- **Budget row:** App logic (typecheck and one game run, no benchmarks).

VERDICT: PASS (a real fault, fixed with one shader line in the ahead pass)
