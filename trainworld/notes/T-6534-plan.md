# T-6534 plan: ramps can start while a station's tracks are still spread

**Call made mid-build, 12-16 09:38 (orchestrator, to t6534):** Review: artifacts/trainworld/gemini/t6534-review.md. The production change, docs and i18n are clean. Your new test's 130 m lengthen step is wrong: lengthening a platform onto a ramp is rightly refused (platforms stay level), and room_out is not what blocks it. It's your own new test, so fix that step: assert the refusal there, or lengthen only as far as the level ground reaches, whichever shows the task's goal more clearly. Then run the later cases, the full Rust suite (agent_cargo.py test --full) and check, and report.

From Opus's read-only study, 2026-12-14 (artifacts/trainworld/claude-reviews/ramp-near-station.md, which has the file:line evidence). Nothing was run. One landing, about 40 minutes, Neon.
Anita, 12-14: "why do we need it to come together for a ramp? ... i think we should probably allow ramping on tracks that ahve not come together."

## Invariant
**A ramp is plain track to a station's spread: only platforms must be level.** Height and sideways shift are stored apart, and speed and clearance already handle both. The game already lays spread tracks over a ramp (`t6433_a_covered_ramp_keeps_the_hold_to_its_loose_end`).

Nothing simpler works: the refusal comes from one loop that counts a ramp as an obstacle, and this deletes it.

## Changes
- `net/spread.rs` `room_out`: the loop that stops at a ramp goes, with "a ramp" in its comment and in `Stop::Hard`'s.
- `docs/track-and-service.md` (the S paragraph), and the two translator notes in `app/src/i18n/context.json` that name a ramp.
- `docs/track-rules.md`: one new row with the next free number (T-6522's plan also names R89): "You can draw track up or down straight from a station's end, or put a station right beside a ramp. The station's tracks come back together on the ramp or after it. Only the platforms have to be level." (Anita's yes to this wording, 12-14.)

## Deletes
- `net/spread.rs` `room_out`: the ramp loop (five lines)

## What the player will see
Track drawn up or down a level straight from a station's end is built once it is long enough for the ramp (120 m a level, 80 m for trams), where today it is refused until about 310 m. A station can be placed right beside a ramp. The tracks come back together on the ramp or after it. A station near a ramp whose curve was cut short gets its full curve the next time its platforms are edited, so its own tracks on the ramp can move by up to 3 m then. No text changes.

**Not asked for:** nothing.

## Readers
`room_out` is private and has one caller, `spread_group`; everything that spreads a station goes through it (edits, extensions, the ghost, the move tool, passing tracks, pricing, old-save migration). The full list is in notes/T-6534-check.md, item 5. A neighbour station's edit can also refresh a curve a ramp had cut short, as it refreshes any other today. The check that platforms are level (`net/stations.rs` `check_anchor`) is separate and stays.

## Edit time and derived state
One walk gets shorter. No derived state.

## Files
trainworld/sim/src/track/net/spread.rs#room_out, trainworld/sim/src/track/wasm/spread_tests.rs, trainworld/app/src/i18n/context.json, trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md

## Tests and done command
One test in `wasm/spread_tests.rs`, which must fail on master first:
- An island on a double with its platform at the loose end. Draw 2 tracks of 130 m, then of 300 m, rising to +1, as ghost and placed: both laid, placed rails kept within 1 mm.
- Then lengthen that station, remove it, undo: never refused, still joined.
- An island placed 10 m from a ramp's foot: laid.
- A 110 m rise: refused for the ramp's length alone, with one message.

Then `agent_cargo.py test --full`, `node trainworld/checks/track-rules.mjs --enforce`, `node trainworld/checks/gates.mjs --change fix`.
Changelog (track, fix): "fixed ramps being refused near a station until its tracks come back together".

VERDICT: simplest
edit time ok
derived state: none
