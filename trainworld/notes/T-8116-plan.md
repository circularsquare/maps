# T-8116 plan: a Terminal says when its crossover doesn't fit

**Call made mid-build (orchestrator, to t8116; accepted in the night of 12-28 after the first review, written down here at 07:41):** The line's stamp has to cover everything the app's row shows, so `line_stamp` (wasm/touched.rs) also takes `line_run_rows` and `line_stop_picks`: without them a line whose end reason alone changed was not sent again. So that the run rows aren't built twice, `take_stamped_rows` hands over both the drawn rows and the run rows, and `readHeavy` reads those. The stamp also takes the exact schedule's entries (`line_daily_deps`) and a broken line's reason (`line_issue`). `line_row_trains` leaves the stamp: nothing in the app reads it. No new WASM export and no new kept state. Neon's second look passed it (artifacts/trainworld/review/t8116-T-8116-second-look-neon.md).

Read at master f0defde05 (T-8103 is in). Nothing was run for this plan. Paths start at `trainworld/`.

**New text (for Anita's review, not a gate), one new string:**

| Where | Today | After |
|---|---|---|
| A Terminal's end uses one platform because no crossover fits | "A crossover is missing, so trains turn back on one platform." | **"No room to fit a crossover, so trains turn back on one platform."** (new, `endWhy.noRoom`) |
| Same, where trains reverse past the station because nothing fits before it | "Trains turn past the station, so they use one platform." | the same new string |
| The notice after building a Terminal there | "Terminal built at {station} for {price}." | "Terminal built at {station} for {price}. No room to fit a crossover, so trains turn back on one platform." |
| The notice after adding it to the blueprint there | "Terminal added to the blueprint." | "Terminal added to the blueprint. No room to fit a crossover, so trains turn back on one platform." |

No refusal the player didn't have, no goal made less true, no track rule row added, removed or reworded (D2 and E30 stand).

**The task's text is partly out of date.** "Nothing says so" was true on 12-17. Since T-7026 (12-20) and T-7766 (12-25) the
game says a crossover is missing in the Terminal's hover, at the turning dot, at the **A** button and in the exact stops list. Still
missing, and what Anita asked for (notes/her-playtest-2026-12-17-evening.md: "no room to fit crossover ... if u try building a
terminal"): that the cause is *room*, and saying it when she builds it.

## Simplest model

**Invariant: `Network::end_turn` alone says why an end uses one platform, and it tells "no room for the crossover" from "a crossover is
missing".** The general rule behind it: a crossover a turn needs and doesn't get is explained once, by what it costs:

| What the missing crossover does | Who says it | State |
|---|---|---|
| The line can't run | the refusal, or the line panel's fault ("No room for crossovers between {from} and {to}.") | is so |
| The line runs, but a Terminal's end uses one platform | `end_turn`'s reason | **this plan** |
| The line runs a longer way round | the line panel's detour row and the ring on the map (T-7681) | is so |
| It would only have saved time | nothing | stays |

Why nothing simpler: changing the wording of "A crossover is missing" to say "no room" would be false after a player deletes a leg
(R63: it isn't laid again) or turns automatic crossovers off. There the player can draw it; with no room they can't.

**When it is "no room":** the station is a Terminal, the end isn't set to one platform, a leg of its crossover is neither built nor planned, and the
placer's own question finds no spot for that leg. If there is a spot: "a crossover is missing", as now.

**Trains that leave the platform forward:** "no room" comes before "Trains turn past the station" only where the way out reverses somewhere
before it next passes the station. That is a turn moved past the station for want of room. On a balloon loop nothing reverses, so it keeps "Trains turn past the station".

**Two lines at one Terminal, one with a crossover and one without room:** the Terminal's hover and the build notice speak for the station, so they give
a reason only where no line that ends there is without one. If one line there uses both platforms, they say nothing. The turning dot already works so; the
**A** button and the exact stops list are the line's own and still say it for the line without room. The hover takes the highest reason of all lines today, so this also
mends it for "A crossover is missing" and a line set to one platform. Naming the line would need a second string and a list. Limit: an end on single track has no reason either, so it silences the station's text too.

One limit, accepted: the shared question may count a spot beside a crossover the line's own tracks don't reach. Then the game says
"missing" where strictly nothing fits. It never says "no room" where the placer would lay one.

## Places that change

1. `sim/src/track/net/xo_room.rs`: a new question on `Network`, `leg_has_room`: does this Terminal leg have a spot, beside an existing
   crossover or by `spot_on_side` at the tight fit within the throat. The part about a spot beside an existing crossover is inside `turn_has_spot`
   today: move it out and let both call it. Two copies would drift.
2. `sim/src/track/net/turn_end.rs`: `EndWhy::NoRoom` = 5 (the rows give 3 bits, the app shows the highest, so it wins over the
   others). `end_turn` returns it as above.
3. `sim/src/track/wasm/upgrades.rs`: a read `terminal_no_room(nodes)`: whether lines end at these stations, all their ends have a reason, and "no room" is among them. It
   calls `end_turn` itself and holds no rule about room. `line_turns` gives turn needs, not `end_turn`'s inputs, so it gathers them as `sim/src/track/service/build.rs` does: the two
   paths from `stored_paths` (circles skipped), `set` from `end_platform_set` on the line's runs, `built_only` from `line_constructed`. It must answer right after the build, with the services not yet rebuilt.
4. `app/src/game/endWhy.ts`: the fifth reason. `endWhyAdvice` leaves it out, so the full-turning advice becomes "Turn some trains at
   another station.", which is what a player can do there.
5. `app/src/workers/protocolEdits.ts`, `app/src/workers/clockQueries.ts`: the query that carries the answer.
6. `app/src/ui/inspector/StationUpgrades.tsx` `UpgradeButton` `toggle`: after a Terminal goes on, ask, and put the reason after the notice's own sentence.
   Both texts come from the existing strings joined; no combined string. `terminalWhy` (the hover) takes the new reason, and is silent when a line ending there has none. For that it needs which lines
   end there: `endWhyAt` gives 0 both for "no reason" and for "ends elsewhere", so `endWhy.ts` gets the ends themselves from one helper that both use.
   `CrowdingUpgrades.tsx` ("Build at all ends") also adds Terminals, with its own notice: that stays as it is, it counts stations and has no one station to speak of. The hover carries the reason there.
7. `app/src/i18n/messages/en.json`, `app/src/i18n/context.json`: the string. Other languages by the usual tool.
8. `docs/track-and-service.md`, paragraph "Why an end uses one platform": add the fifth reason, that the notice says it, and that the station's own texts are silent where a line there uses both platforms.

**A stop click onto an existing Terminal** (the crossover isn't laid then either): no notice, since a line drawn over several Terminals would
raise several. The **A** button and the hover carry the reason from then on.

**Stops and waypoints:** nothing to match, a waypoint has no Terminal and no turning end.

**Small extra in the same code, T-6898's rest:** `run_line_turnbacks_core` (`sim/src/track/wasm/crossovers.rs`) tries the line with its crossovers, then
without. When both are refused, the player sees the second refusal (a path fault) and not the first (the real cause). Keep the first. No
case is known (390 stop clicks in T-7951, none refused), so no test. Drop it if it takes more than a few lines.

## Readers

- `EndWhy::MissingCrossover` / `missingCrossover`: `sim/src/track/net/turn_end.rs:100,466`; tests `sim/src/track/wasm/crossover_tests.rs:836,846`,
  `sim/src/track/wasm/tests/answer_tests.rs:772`; `app/src/game/endWhy.ts:10,17,24`; `app/src/ui/inspector/StationUpgrades.tsx:90`;
  `app/src/i18n/messages/en.json:3930`, `es.json:3762`, `context.json:3900`.
- The reason as sent: `sim/src/track/service/build.rs:585`, `runrows.rs` (`line_run_rows`), `capacity.rs` (`build_nodes`, `turn_at`), `service.rs`
  (marker rows); `app/src/map/runRows.ts:33`, `app/src/workers/infoRows.ts:108`, `app/src/workers/protocolState.ts:552`,
  `app/src/map/capacityMarkers.ts:74`, `app/src/ui/inspector/StationUpgrades.tsx:89`. All pass the number on; none needs a branch.
- `turn_has_spot`: `sim/src/track/net/propose.rs:370`, `sim/src/track/wasm/turns.rs:506` (a test's check). Its answer must not change.
- Owner after this: `end_turn` for the reason, `xo_room.rs` for room.

## Deletes

- The copy of the "spot beside an existing crossover" test that would otherwise be needed (moved, not copied). Nothing else goes.

## The three lines without a reason (C19 L19, C19 L42, S29 L29)

They don't get this message. None of them turns at a Terminal there. They run, but a long way round, because a crossover partway along the line has too little
room: 18.4 of 19.6 m near Inuyama, 17.6 and 19.1 of 19.6 m, 15.0 of 28.0 m by Debica Wschodnia. The line panel already says it (T-7681):
"Trains go {real} from {from} to {to}. It would be {short} if they could switch tracks near {station}.", with a ring on the
map. C19 L19 shows 66 km against 1.9 km. The other two have the row; their ring wasn't confirmed. "No reason at all" in
notes/T-7751-count-l3-result.md is about the search's own refusal. Nothing to build.

## What the player will see

Click Terminal at a station with no room for the X before its platforms: the notice says the Terminal is built and that there is no room to fit a crossover, so trains
turn back on one platform (unless another line there does use both). Point at the Terminal button later, or at the turning dot or the **A** button there: the same sentence. Make room (a shorter platform, track moved) and draw or
get the crossover: it goes. Everywhere a crossover does fit, nothing changes.

## Not asked for

- Filed for Anita by the orchestrator: should the Terminal button's hover say "No room to fit a crossover..." *before* the click too? A built Terminal is paid for at
  once and not refunded, so afterwards is late. I'd say yes; about 15 minutes more. Not built until she says.

## Edit time

`end_turn` asks for room only at a Terminal's end that lacks a leg: a walk of at most 450 m, no scan of the network. Builder runs the usual
`edit-work.mjs` count, typical save (track change): no more work than master's in the same run, apart from those ends.

## Derived state

None stored. The reason is rebuilt with the services, as the others are.

## Tests and done

- One assertion added to `t5208_mid_corridor_terminus_distant_turnback_and_aggressive_short_turn` (`crossover_tests.rs`): it has stations B, C and D with 10 m between platforms.
  Terminal at C, line 2 ending at C: the reason is `NoRoom`. In `t7000_a_terminal_missing_a_leg_turns_on_one_platform` the deleted leg has room, so
  its `MissingCrossover` lines must pass unchanged: that is the other half of the rule. The balloon loop at a Terminal in `balloon_tests.rs` (`(past, past)`) must pass unchanged too. No new test, no new fixture. If C's end doesn't come out as
  a turning end in 2 runs, stop and report the scene needed.
- Done: `agent_cargo.py test --full`, typecheck, and one `play.mjs` run on that scene with one screenshot of the notice and one of the hover.
- Changelog: one raw item: `building a Terminal now says when there's no room to fit its crossover`.

## Production files

- `trainworld/sim/src/track/net/turn_end.rs#EndWhy#end_turn`
- `trainworld/sim/src/track/net/xo_room.rs#leg_has_room (new)#turn_has_spot`
- `trainworld/sim/src/track/wasm/upgrades.rs#terminal_no_room (new)`
- `trainworld/sim/src/track/wasm/crossovers.rs#run_line_turnbacks_core`
- `trainworld/app/src/game/endWhy.ts#END_WHY#endWhyText#endWhyAdvice#endWhyAt`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/workers/clockQueries.ts`
- `trainworld/app/src/ui/inspector/StationUpgrades.tsx#UpgradeButton#terminalWhy`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/track-and-service.md`

## Estimate

50-65 min, one landing (T-7026, the same reason added for a missing leg: 44 min; T-7766, the reasons in one place: about 75). **Sonnet**: the
pattern is there to copy. Not a cloud builder, it needs the app and a screenshot. Waits for nothing now that T-8103 is in. T-7549's landing 1 touches other functions, so either order works.

VERDICT: simplest
