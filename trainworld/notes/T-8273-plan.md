# An Exact line names a stop lost one way.

T-8273 is reachable. There is a second finding. The game does not currently show the simulator's edit report after an edit.

## Simplest model

Keep the two stored runs as the only record of calls. A station loses a stop in a direction when that run called there before the edit and no longer does. Count each station once per direction, however many visits it had. Use `RunStop.serves`.

No new saved field, route search or repair pass. The information already exists (`trainworld/sim/src/track/world/impact.rs:59-69,96-108`).

## What the player does

Start with a two-track A–B–C line stopping at B both ways. Turn on Exact.

1. In the line panel, remove B from the outward list. Leave the return list alone. The panel sends the numbered visit, and Rust removes that visit (`trainworld/app/src/ui/inspector/LineInspector.tsx:673-676,900-901`, `trainworld/sim/src/track/wasm/vias.rs:127-133`, `trainworld/sim/src/track/wasm/platforms.rs:481-490`).
2. Alternatively, click B's lit outward platform on the map. The selected visit or matching platform calls come off (`trainworld/app/src/map/stopMarkers.ts:587-589`, `trainworld/sim/src/track/wasm/platforms.rs:1304-1323`).
3. Alternatively, open B's station picture and remove the outward platform, keeping the return platform. Moving a platform or removing its serving edge can also invalidate a pinned call. The station edit drops invalid calls and replans the line (`trainworld/app/src/ui/inspector/PlatformPicture.tsx:189-208`, `trainworld/sim/src/track/wasm/onetrack.rs:166-177,208-225,251-269`).

The third case matters most because the player edited the station and may not know what happened to the line. I have not tried these in the game.

## What the note says today

The review describes the simulator correctly (`trainworld/notes/T-8252-review2.md:15-24`). Combining the runs hides B's loss. `stops_moved` looks for a changed platform among surviving visits (`trainworld/sim/src/track/world/impact.rs:615-630`, `trainworld/sim/src/track/runs.rs:321-339`).

**After the edit, even a complete loss has no general note.** Rust exposes `edit_impact()` (`trainworld/sim/src/track/wasm/snapshot.rs:154-155`). I found no app caller. The successful edit reply omits it (`trainworld/app/src/workers/clock.worker.ts:739-775`).

The existing wording is in the removal confirmation, **before** the edit (`trainworld/app/src/game/remove.ts:99-124,149-179`, `trainworld/app/src/i18n/messages/en.json:2043-2045`).

- Old, keep — `{line} will lose its {count, plural, one {stop} other {stops}} at {stations}.`
- Old, keep — `{line} will lose its {count, plural, one {stop} other {stops}} at {stations} and stop running until you fix its route.`
- Old fallback — `a station`
- New, after — `{line} lost its stop at {station} on the way out.`
- New, after — `{line} lost its stop at {station} on the way back.`

## Smallest change

Replace the existing sorted station union with sorted stations carrying two direction bits. Compare before and after in `diff_impact`. Keep `LostStop` once when service disappears entirely, including a formerly return-only stop. Give partial losses two distinct impact kinds. Leave `stops_moved` alone.

Keep partial losses out of the complete-loss confirmation (`trainworld/sim/src/track/wasm/links.rs:825-840`). Send the partial-loss rows with successful edit replies, resolve names and use `say` (`trainworld/app/src/game/world.ts:74`). No general redesign of notices.

## Production files
- `trainworld/sim/src/track/world/impact.rs`
- `trainworld/sim/src/track/wasm/links.rs`
- `trainworld/app/src/workers/clock.worker.ts`
- `trainworld/app/src/workers/protocolState.ts`
- `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`

## Checks and cost

Add `t8273_exact_loses_one_direction` and `t8273_platform_removal_names_the_lost_direction` in `trainworld/sim/src/track/world/impact_tests.rs`. Cover both directions, unchanged track, repeated calls and complete loss. Keep T-8252's existing assertion (`trainworld/sim/src/track/runs_tests.rs:301-317`).

Add both names to R34 (`trainworld/docs/track-rules.md:162`), staying under five named tests.

Commands from `trainworld/tools/worker_allowlist.py:136,588-591`, from the tree root.

```text
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t8273
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
```

Big save cost stays at the existing sort per live rail line before an edit and per affected line afterwards. For n calls per line, O(n log n) time and O(n) temporary space. Slightly larger entries and a worker reply proportional to reported losses. No timings measured.

Changelog — fixed edits silently taking a stop off one direction of a line.

Read-only review of `stack67`. Nothing changed or run beyond file searches and reads.

VERDICT: PASS — reachable, with the missing app notice included in scope.
