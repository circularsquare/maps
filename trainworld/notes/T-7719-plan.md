# T-7719 plan: the blueprint pass draws only the blueprints in view

Read 12-27 on master; nothing run. Track rule rows: 0 added, 0 removed. No goal is made less true.

**Cause, by reading (not proven to be all of this player's lag).** While the camera moves, the picture of track and lines is drawn anew
every frame. With no blueprint in the save it is one round (`rendererDraw.ts#strokeDraws`, the `for (const part of ...)` loop). With a
single blueprint anywhere in the world (`renderer.ts` `hasBlueprint`) it is two: built, then blueprints over it (T-695). Both send **every**
stroke in view, and the shader throws the wrong half away (`u_bp_part`). So one blueprint doubles the strokes sent per frame, in the
passes that are heaviest on built-in graphics like the player's UHD 730. T-6946 had no blueprints, so it couldn't see this.

**Rule:** the blueprint round sends the blueprint strokes in view and nothing else.

1. **Count first, before any change.** Typical save, `play.mjs`, zooms 10, 13 and 16 at its busiest place: `window.tw.renderer.strokeInstances`
   with no blueprint, then with one short blueprint track in view, then with it out of view. **If the blueprint doesn't add at least 60% at 13 and
   16, stop and report**: the cause is something else.
2. `strokeGather.ts`: `StrokeGather` gets `planned: StrokeGather | null`, a second small buffer set holding the blueprint strokes (`F_BLUEPRINT` in
   `flags`) of the ranges just gathered, in the same order. `fill` looks through the flags it copied and fills it in the same call; the copying
   itself moves to a private `put` both use, so it doesn't go on forever. It is made the first time a blueprint stroke is met. `dispose` takes it along.
3. `rendererDraw.ts#strokeDraws` `stroke`: when `blueprint` is true and the set came from a gather, draw `planned`, or return when it is null or
   empty. The first round and every other source (a small network's own buffers, zoomed out past 7, a view with over 40,000 strokes) stay as they are.

**Edit time:** nothing per edit. The flags are looked at only when the gather is filled anyway, at most `GATHER_MAX` (40,000) strokes, beside
ten arrays copied for the same strokes. **Derived state:** `planned` is filled in the same call as its owner and never apart, so `covers` holds for both.
**Deletes:** none; `u_bp_part` stays, the first round needs it to leave blueprints out.

**Known limit:** T-7650's check asks once per set whether anything was painted. If only `planned` came out empty on a bad computer, blueprints
would be missing and not repaired there. The main gather has the same buffers and fails the same way, so it is left.

**Player sees:** the same picture. **Strings:** none. **Changelog:** one fix item: "panning is smoother with blueprints on the map".

**Checks** (budget row: App logic):
- `npm run check --prefix trainworld/app`.
- The same game run as step 1 on the tree. With the blueprint out of view the count equals the one without blueprints; in view it is that plus a few
  blueprint strokes per pass. Then two screenshots of one view at zoom 16, master and tree, with built track, a blueprint over it and a line
  planned on it: they must look the same. Also select the blueprint once (its own passes).
- No benchmark, no new standing check.

**Docs:** one sentence in `docs/architecture.md`, "Fewer stroke instances".

**Stop if** step 1 says so, or the pictures differ anywhere but in anti-aliasing.

**Order:** no running tree changes these files. T-7734 deletes in `strokeCache.ts` and `rendererDraw.ts#frameSetup`: either order.

## Production files

- `trainworld/app/src/map/strokeGather.ts#StrokeGather`
- `trainworld/app/src/map/rendererDraw.ts#strokeDraws`
- `trainworld/docs/architecture.md`
