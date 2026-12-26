# T-7881: new quad track runs A B A B, with a setting

Anita 12-25: "some people requested to be able to set the default track directions, especially for quad. i agree i think the AABB quad track is a bit confusing and the odd one out. i think we could juts add this as a toggle
in "game" settings like "quad track default direction ABAB" and then if you enable it it makes it ABAB. maybe default enabled tbh."

Then, 12-25: "lets have the toggle be like AABB if enabled and ABAB if disabled. and i think lets just have it say, as i said, "Quad track default direction AABB"".

This changes her 12-02 call (T-5186: "Bare 4-track defaults to W,W,E,E"). Quads are the odd one out today: every other even count alternates, and so does a double made into a quad with Add a track.

## The rule

**A new quad that copies no directions runs A B A B, or A A B B when the setting is on. The setting is off by default. The setting only changes track laid after it.** Directions copied from the track it carries on from (R68) and ones the player picks in the
track bar both win, as now.

`TrackRec::way` 0 on a 4-track piece keeps meaning A A B B, so no existing quad changes and no save is converted. The new quad stores its four ways, with `set` false, as a double widened to a quad already does. Changing
`default_way` instead would turn every existing quad round, or need a save conversion.

## Changes

1. `sim/src/track/wasm.rs`, `wasm/draw.rs`: `quad_by_direction` (false by default) on the track API with a setter, like `set_auto_crossovers`. `laid_tracks` gives the slots of a 4-track piece with no picked way the alternating ways when it is off. `carried_ways` still writes over them.
   The other two callers (`wasm/end_join.rs`, `wasm/stroke.rs`) take the same argument.
2. `wasm/oneway.rs`: putting a quad's track back to automatic gives the way the setting would lay, so the reset agrees with the drawing. One helper answers both.
3. App: `quadByDirection` in the display settings (`game/ui.ts`), off by default, sent as `autoCrossovers` is (`workers/clockClient.ts` both places, `clock.worker.ts`, `protocolEdits.ts`, `clockFollowUpOrder.ts`). A check under "Auto-build crossovers"
   in the Game section (`ui/SettingsTab.tsx`).
4. `ui/ToolBar.tsx` `WayPicker`: its arrows before the first click follow the setting. `game/blueprintPick.ts` 409 asks whether a track differs from the default: it asks with the setting too.
5. `wiki/read/tracks.md` through its source page: "Bare four-track pieces default to by direction (A A B B)" becomes the new rule. `docs/track-and-service.md` where T-5186's default is stated.

No track rule row changes. No edit does more work.

## What the player will see

New four-track pieces run left, right, left, right (mirrored where trains keep left). A check in Settings, Game, off by default, makes them A A B B. Quads already on the map stay as they are, and a quad drawn on from one copies its directions.
Real-world network track is not touched: the builder confirms that it doesn't go through `laid_tracks` with 4 tracks, and says so.

## Strings (new, her wording)

- Label: "Quad track default direction AABB". No hover.

## Tests

- `t5186_bare_quad_defaults_wwee_and_double_merges_preserve_directions` keeps passing with the setting on; with it off the bare quad is A B A B and merged doubles are unchanged.
- A quad drawn on from an A A B B quad stays A A B B with the setting off. Picked ways win.
- Flipping the running side mirrors a new quad, and a save opens with every track's way as saved.
- One game run: draw a quad with the check off, then on. One screenshot of the arrows and one of the setting.

## Production files

- trainworld/sim/src/track/wasm.rs
- trainworld/sim/src/track/wasm/draw.rs#laid_tracks#set_quad_by_direction
- trainworld/sim/src/track/wasm/end_join.rs
- trainworld/sim/src/track/wasm/stroke.rs
- trainworld/sim/src/track/wasm/oneway.rs
- trainworld/app/src/game/ui.ts
- trainworld/app/src/game/blueprintPick.ts
- trainworld/app/src/game/trackShare.ts#defaultWayFor
- trainworld/app/src/ui/SettingsTab.tsx#GameMode
- trainworld/app/src/ui/ToolBar.tsx#WayPicker
- trainworld/app/src/workers/clockClient.ts
- trainworld/app/src/workers/clock.worker.ts
- trainworld/app/src/workers/clockFollowUpOrder.ts
- trainworld/app/src/workers/protocolEdits.ts
- trainworld/app/src/i18n/messages/en.json
- trainworld/docs/track-and-service.md

## Estimate

About 60 minutes.

VERDICT: simplest
