# T-5456 L2 plan: one platform or any at a line's end

Read only, 2026-12-14, against master 694901340; nothing run. Sim paths are under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/`. How it looks and behaves:
notes/T-5456-platforms.md section 3, which wins on behaviour. **Needs an `ack:`** (a new control).

Her words, 12-14: "ok yeah "one or any" is fine. i guess showing one extra bubble in addition to the like 2n bubbles (n = number of platforms) that looks a little different that means "any" is probably
fine. it can have an A on it i guess."

## Simplest model and invariant
> **A line's end is either pinned to one platform or open to any, stored once on the stop trains arrive at. A is one more platform in the list of bubbles, and a click on it goes through the
> same function as a click on a platform.**

- **Normal line:** open is what `Pin::Auto` already means at an end. A sets Auto. Nothing new is stored.
- **Exact line:** a new value, `Pin::Any`. It is Auto in every way but one: `settle_auto` doesn't turn it into Pinned. Its side is kept (trains still arrive that way); its platform is the one the
  route runs to, kept for timing and drawing.
- **Only an end holds it.** When the stop stops being an end (the line is extended past it, or closed into a circle), `settle_auto` pins it to the platform it has. One place does this, for every edit.
- Everything that gives an open end more room already asks "is this end pinned?" (`end_platform_set`), so capacity, waiting trains, the second platform's drawing and the trains' choice of platform
  follow with no change.

**What is simpler, and why not.** Letting Auto itself mean any on an exact line's ends needs no new value and no save change. But stops pass through Auto whenever the game fills them again
(a loop opened, a new return run, `opened`, `autofill_in`), so ends the player had picked would come out as any without a click. T-6486 is about that same wiping.

## What the player will see
Click a line, then **Edit stops**, and zoom in on its last station. If that station has a Terminal, there is one more bubble beside the platform bubbles, with an A. Click it: it lights up, the platform
bubbles go unlit, and trains take whichever platform is free. Click a platform bubble and the line is back on that one. Clicking the lit A takes the stop off, as with any lit bubble. On a normal line with
Pick platforms on, A is already lit at a Terminal unless a platform was picked, where today one platform has a dashed ring. Nothing shows where any would do no more than one platform does: plain
double track, middle stops, circles.

**Strings, draft for her review** (all new)
| Where | Text |
|---|---|
| On the bubble | A |
| Hover, second line | Any platform |
| Hover, unlit | Let trains use any platform here |
| Hover, lit | Remove the stop |
| The end's number in the exact stops list, hover | Trains use any platform here |

Changelog: "a line's last stop can use any platform at a terminal, with exact stops too". No string changes or goes.

## Changes, sim
1. **`runs.rs`**
   - `Pin::Any`. `is_pinned` stays "Pinned", so it reads as open everywhere.
   - `RunStop::stand`: an Any stop keeps its side and its own station (no stand-in).
   - `settle_auto`: fills an Any stop's platform from the route and leaves it Any at an end of an open line, or at an end loop's first station; elsewhere makes it Pinned.
   - `share_ends`: an Any on the arriving copy wins over a Pinned departing copy. Today Pinned always wins.
2. **`wasm/platforms.rs`**
   - A constant `ANY_PLACE` (254, beside the 255 that means no platform named).
   - `open_end`: the one function that says whether station `s`, arrived at by `side`, is an end of this line with an A, and whether it is lit. True where the arriving stop of a run ends there, the line isn't
     a circle, the side has 2 or more platform bubbles, and `capacity::turn_places` for an open end is over 1.
   - `station_platforms`: one extra row `[node, side, heading, on, ANY_PLACE, across, pin]` where `open_end` says so, and no platform of that side is lit by that stop while A is. `line_platforms` and
     `line_platform_visits` follow from it.
   - `plan_click`: for `ANY_PLACE`, lit: the removal it does for a lit platform. Unlit: the arriving stop gets Any on an exact line, Auto on a normal one; its twin copy follows. A platform click on
     an open end goes through `move_target`, which needs no new case: the stop isn't pinned, so it is moved and pinned.
   - `reach_row`: A can always be reached.
3. **`wasm/lines.rs` `set_line_exact`**: no change. Turning exact stops on pins the ends, as today (see the question).
4. **`save/blocks/late.rs` `write_lrs1`, `read_lrs1`**: flag 32 means open to several, followed by a count and that many (station, platform) pairs. Count 0 is any, the only one written. A longer list reads
   as any and counts as not understood, so this build refuses a newer game rather than losing its list. Flags over 63 are refused, as over 31 are now. Update the comment that lists the flags.
5. **`sim/save-levels/T-<id>.level`**: the new flag. Older builds then say the save is newer.

## Changes, app
1. **`map/stopCircleLayout.ts`**: `stationCircles` places A after the rest: one step past the outermost track, on its own, so the pairs and their spread stay to the pixel. `platsFit` and `trackNumber` don't count it.
2. **`map/stopMarkers.ts`**: `place` draws A (letter in place of the arrow and the number, class `any`); `words` gives its hover; `activate`, `guessPlat` and `settlePlatform` already work by side and place. A hides while a
   Waypoint or Add a stop button is armed, and Shift+click on it does nothing.
3. **`ui/style-main.css`**: `.plat-btn.any` for the letter. The lit dashed ring is `.plat-btn.on.auto`, reused.
4. **`game/exactRows.ts`, `ui/inspector/ExactStops.tsx`**: `pin` 2 is Any: the dashed number and its hover.
5. `i18n/messages/en.json`, `i18n/context.json`.
6. **No change:** the `platformStop` edit and everything keyed on it (`lineTool.ts`, `clockEdits.ts`, `editCap.ts`, `buildSound.ts`, `clockWord.ts`, `protocolEdits.ts`, `editTraits.ts`), undo, copy line.

## Readers of `Pin`, from a search (tests left out)
Owner: `runs.rs`. "Open" means the line already treats not Pinned as it should.
| Reader | With Any |
|---|---|
| runs.rs:99, 105, 107 `is_pinned`, `stand` | **edit** |
| runs.rs:792-829 `settle_auto`; :1077 `share_ends` | **edit** |
| runs.rs:197 `any_pinned`; :283, 308, 320 (repeat checks); :535, 562, 564, 654 `autofill_in` | open. :535 keeps an open end's copy only while it stays an end, which is wanted |
| runs.rs:264 `opened`, :458, :499 | Any at a closed loop's first stop: pinned by then, so the same as today |
| runs.rs:879, 889 (old saves) | never Any |
| net/cycle.rs:288, 351 | open: the route leans to the platform it has (0.05 s) |
| net/validate.rs:456; invariants.rs:251 | open |
| net/corridor.rs:469; world/reroute.rs:505 | open: a track's way isn't held by an Any end |
| net/edit.rs:371; perdir.rs:695, 702; passing.rs:404 | open; the first two never meet an exact line with stops |
| save/blocks/late.rs:380, 433 | **edit** |
| save/migrate_runs.rs:102, 113, 200 | never Any |
| wasm/lines.rs:134, 1414 | sets its own |
| wasm/mend.rs:57; wasm/onetrack.rs:210-274 | open. **Check** onetrack.rs:272-274, which may drop an open stop from a broken plan |
| wasm/order_table.rs:473, 527 | open; normal lines only |
| wasm/platforms.rs:147, 188, 190, 434, 442, 472, 1182 | **edit** where listed above |
| wasm/polylines.rs:699 `end_pin` | open |
| wasm/standin.rs:68; wasm/stopchip.rs:52, 66 | set their own |
| `line_visits` pin column, wasm/lines.rs | sends 2; read by game/exactRows.ts:33, ExactStops.tsx:85 |

Readers of the platform rows (7 numbers): `map/stopMarkers.ts` `platsFrom`, `wasm/platforms.rs` `reach_buttons`, `platform_reach_at`. All read the place as a key.

## Deletes
None. Nothing today says "any" in another way.

## Not asked for
- Ask Anita: when you turn on exact stops for a line that uses every platform at a terminal, should its ends start on A, so the same number of trains can still turn? Today they go to one platform, which
  halves it. I'd start them on A. (One line in `set_line_exact`; left out until she answers.)

**Decided here, to tell her:** A shows on normal lines with Pick platforms on too, because a picked end there can't go back to any today without removing the stop. Clicking the lit A removes the stop, as with
every lit bubble.

## Edit time and derived state
A click on A commits a line edit like a platform click, with one route search. `open_end` reads one station's platforms inside a loop that already visits them. Derived state: none; which bubble is lit is
read from the stop.

## Tests
From `wasm/crossover_tests.rs` `w_e_line` with a Terminal at East, and `scenes::double_line`. In `wasm/plats_tests.rs` unless named.
1. Exact line: a click on A, then rerouting, an undo, a redo, and a save and load all keep it open, and the end has two places. A platform click puts it back to one.
2. Normal line with a picked end: A clears the pick and the line counts as simple again.
3. No A row on plain double track, at a middle stop, on a circle, or at a station the line doesn't end at. An A row once a Terminal is bought.
4. Extending the line past an open end pins that stop and the new end is the one clicked.
5. Two lines at one Terminal, one open and one picked: the picked one keeps its platform's room, and both load the station's (L1's rooms).
6. Clicking the lit A removes the stop as clicking a lit platform does.
7. `save/tests.rs`: the flag makes the round trip, and a list with two platforms counts as not understood.
8. `map/stopCircleLayout.test.ts`: with and without A, every other bubble has the same place.

## Done command
`python trainworld/tools/agent_cargo.py test --full`, then `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, one screenshot of a Terminal end with A lit and one with a platform lit, and one save
check. No benchmarks.

## Production files
```
trainworld/sim/src/track/runs.rs#Pin#RunStop#stand#settle_auto#share_ends,trainworld/sim/src/track/wasm/platforms.rs#open_end#station_platforms#plan_click#reach_row,trainworld/sim/src/track/save/blocks/late.rs#write_lrs1#read_lrs1
trainworld/app/src/map/stopCircleLayout.ts#stationCircles#platsFit#trackNumber,trainworld/app/src/map/stopMarkers.ts#place#words#activate#hover,trainworld/app/src/game/exactRows.ts#Visit,trainworld/app/src/ui/inspector/ExactStops.tsx#*
```
Plus `sim/save-levels/T-<id>.level`, `app/src/ui/style-main.css`, `en.json`, `context.json`. Docs: `docs/track-rules.md` (a new row for A; R48 and E30 each gain "unless the end is open to any"; R22, R67 and R71 named),
`docs/ui-building.md` (the platform bubbles), `docs/track-and-service.md` "turning at a station", `wiki/` on picking platforms, `changelog/next.json` by its tool.

## In flight
| Task | Meets this in | Order |
|---|---|---|
| L1 | nothing in code; test 5 needs its rooms | **L1 first** |
| T-6515 | `map/stopMarkers.ts`, `en.json` (its app half, not written yet), `wasm/lines.rs` | **T-6515 first** |
| T-6533 | `en.json`, `context.json` | nearly done; first |
| T-6462 | `wasm/lines.rs`, only if she says yes to the question | first if so |
| T-6486 | `runs.rs`, `opened` and the refill | one at a time, either order |
| T-6201, T-6501 | no code file in common | **beside both** |
| T-6537 | docs rows only | **beside it** |
| T-6235 | the advice on a full picked platform | after L2, about 25 min |

## Estimate and builder
**About 100 minutes, Gemini Neon:** sim 45, app 30, tests, WASM and docs 25. Over the usual 90, under the 120 set for this one. If it must split: the sim half first (60, invisible), then the bubble (45). Near tasks:
T-6207 (160 added, 113 removed: numbers on the bubbles, sim and app), T-6029 (126 and 109: a new stored stop flag with a save level).

**Least sure of:** an open end's own platform moving to another track when nearby track changes. It changes no room and no train's choice, but the line's ribbon would move with it, as on a normal line.

VERDICT: simplest that keeps the player's picks
