# T-7806 plan: a refused rebuild says why, and a straight piece can change level

Written 2026-12-25 from master's code. Nothing was run, so no figure here is a new measurement. Sim paths are under
`trainworld/sim/src/track/`, app paths under `trainworld/app/src/`.

## The rule
- **Landing 1, reasons.** A refused piece is one record: the piece and its reason (an `Issue`). Neither is stored without the other.
- **Landing 2, straight pieces.** A picked piece goes to the new level and ramps inside itself to each end that stays, as near that end
  as it fits. With no room it is refused with "Not enough room to change level...".
- **Landing 3, stations.** A station on the picked track goes with it (Anita, T-3241) also where it is stored on the piece beside a
  joint, as stations are now. Its ramp then goes on the track beyond, and the map shows that stretch.

**Differs from the brief's idea**, that a plain joint may move when the track beyond has room for a ramp. The ramp goes inside the picked piece:
- Nothing the player didn't pick changes, so no extra preview or price is needed. GOALS Track 1: "A placed track stays exactly where it is
  unless you edit that track or its own station." R3 says the same.
- Pieces with points on them do this today. A straight piece is refused only because it has no point to hang a ramp on (`prune`), and
  `ramp_in` already adds two such points on straight track.
- It works at plain joints, junctions and planned track alike. Ramping beyond works only at plain joints.

## Why it happens (checked)
- `wasm/rebuild.rs` `prune` drops a straight piece when either end can't move, and records no reason. T-5439's notes list this as left over.
- `Plan.issues` is the last failed trial's list, apart from `refused`, so it can also hold a problem of a piece that changed in the end.
- `Plan.root` always equals `refused`: every place that fills one fills the other. The app's `red` is that second copy.
- **`REFUSALS` in `game/rebuild.ts`** hides most reasons in the Rebuild hover; the notice after a click shows them all. T-3321 (11-12) sent
  reasons to the hover for single track refusals only: "Other refusal reasons are not added to the hover (unchanged behaviour for level
  and type)". Later tasks only added or removed names. Nothing depends on it but one detail: it drops the empty string an empty answer
  splits into, which `describeIssues` would word as "That cannot be placed here." Empty entries must still be dropped.
- Corrections to the first reading: `RampTooShort` is true at a junction or crossover once the piece ramps inside itself, and refusing at
  a junction is right only for a piece too short for its ramps. The 550 are not split by shape; landing 1's comparison does that.

## Landing 1: every refusal is one record with its reason
- **`wasm/rebuild.rs`**
  - New `Refusal { edge, why: Issue }`; `Plan.refused` is a list of them. `Plan::reasons(net)` gives the reasons, one per `issue_kind`.
  - `culprits` returns each blamed piece with the first issue that names it; `blamed_pieces` keeps returning ids.
  - `plan_edges` keeps one reason per piece, the last trial's, and drops it if the piece changes after all. The `stayed` and `no_room`
    swaps stay in this landing, applied per piece. A trial that names no piece gives its first issue to each piece of the group
    (`apply_checked` returns an error only with at least one issue).
  - `prune` returns `Refusal`s with `Geom:RampTooShort` and the piece's own shortest ramp.
  - `rebuild_quote` drops the "for their own sake" count: `[price, changed, stations, refused, ids...]`.
- **`wasm/links.rs`** `set_edges_level`, `set_edges_kind` leave constructed pieces out before planning, as `rebuild_pick` leaves out
  blueprint ones. The game never mixes the two (`onlyOneKind`). `run_plan` reads `reasons`.
- **`game/rebuild.ts`**: `REFUSALS` goes, empty entries are dropped, `red` goes (the map reads `refused`).
- **`game/issues.ts`**: "The curve is too tight" takes its radius from the open tool, so with the Select tool it always says regular track's
  25 m, also for a change to high speed (50 m). The click notice has this today; the hover would now show it too. The rebuild and the
  blueprint type button pass the track type asked for, which also picks "stop" or "platform".

**Between landings 1 and 2** a long straight piece says "Not enough room to change level", which isn't true of it. Both land before the
next publish. I don't propose a text that would live one day.

## Landing 2: a straight piece ramps inside itself
- **`wasm/rebuild.rs`**
  - `ramp_in` takes the piece's points as an argument, so it can lay a ramp to an end that stays on a piece already put on the new level,
    once per such end. The ramp has the piece's own length per level or, where that doesn't fit, the kind's shortest (120 m a level on
    rail, 80 m on tram and busway track, 100 m on monorail).
  - It starts past any platform reaching in from a station that stays, and ends before the first platform of a station on the piece.
  - `edge_ops` uses it for every piece with an end that stays, straight or not. `prune` refuses only a piece with no room for it.
  - `cornerless`, `no_room`, `why` and the `stayed` swap go: a trial's reason is kept over "no room".
- **Visible change to pieces with points:** today their ramp sits in the middle of the first leg, so with the first point 2 km in, most of
  the first kilometre stays on the old level. It will ramp right after the joint, and the price follows. One rule for both is simpler than two.
- **Example:** +1 on straight track with 200 m ramps needs about 400 m between two ends that stay, about 240 m with the shortest ramps.
  An end already on the new level, or a loose end, needs none.
- Docs rewritten in place: `docs/track-and-service.md` "Rebuilding constructed track", `docs/ui-building.md` "Rebuild".

## Landing 3: stations at the pick's ends, and showing the stretch beyond
- **Fault:** `beyond` finds a station at a pick's end only when it is the joint itself (older saves) or stands at a dead end (`station_at_end`
  needs one track end). A station placed today is stored on a piece next to the joint, so T-3241's ramp beyond never starts for it.
- **`net/stations.rs`**: the "platform within a ramp's reach of this end" test inside `station_at_end` becomes its own function.
  **`wasm/rebuild.rs` `beyond`** also uses it at joints, for stations on picked pieces only. One on the neighbouring piece stays.
- **Shown today for track that changes along:** the hover and the question count the stretch in their length and price, which is enough. The
  Select tool draws it in the pick's band. With plain selecting, the usual way, **the map draws nothing** (`refreshHighlight` clears the
  band there), which isn't enough. **`map/blueprintBox.ts` `refreshHighlight`** will draw the same band there, on the stretches beyond only.

## What the player will see
- **Case read from the code** (the 550 aren't counted by shape): one straight piece of built track between two joints, level +1.
  - Before: outlined red, the hover says "This piece can't change", the click says "Nothing could be rebuilt."
  - After: "Rebuild 2.4 km to level +1" and a price, with a ramp at each end of that piece. Too short: the hover adds the reason.
- Refusals for a crossing, water, a tight curve or tram track say so in the hover before the click.

## Texts: no new strings. Existing ones the hover will now show
- Trains: "Not enough room to change level. Each level up or down needs at least 120 m of ramp." Trams and busways: the same with 80 m.
- Trains: "The platform would be on a ramp." Trams: "The stop would be on a ramp."
- "The curve is too tight. Curves need a radius of at least 25 m." High speed: 50 m. Trams: 18 m.
- "Track at ground level cannot cross water. Pick a viaduct or tunnel."
- "Viaducts and cut and cover tunnels cannot cross more than 30 km of open water. Use a bored tunnel."
- "One track is still on its ramp where they cross, so they are less than a level apart. Cross past the end of the ramp. Each level needs at least 120 m of ramp."
- "Trains can't run on tram track." and "A station can't be where tram track and train track meet."
- Already shown there: `issues.flatCrossing`, `issues.buswayTrack`. Monorail isn't offered to players yet.
- Changelog, with landing 2 (area track, `--fix`): `changing the level of one straight piece of built track works, and a refusal says why`.

## Neighbouring paths
- **Blueprint level and type buttons, and bus roads (busways):** same function (`plan_edges`), same fault, fixed by the same landings.
- **Stop or station:** changes level only with its track; landing 3 is its case. A bus station beside a busway has no level.
- **Waypoint:** has no level, and the ramps change no length, so it stays where it is. No fault.

## Track rules and goals
Rows added, removed or reworded: 0. R3 and Track 1 and 2 hold better than with ramps beyond a joint. R11: a ramp joins the levels. R9, R13:
node ids and stored joins stay. R14, R99: platforms stay flat, on their piece. R1: a one-way single is a piece like any other. R26: type
changes aren't touched. R78: planned track at the joint isn't touched. No goal is further away: nothing new is refused.

## Edit time (by reading, not measured) and derived state (none)
The quote runs when the pick, the choice or the game's network changes, not on each pointer move. On both player saves alike:
- **Landing 1:** the same trials as today; reasons are merged once per quote.
- **Landing 2:** a straight piece with an end that stays goes from no trial to two (the change and its price), what a piece with points costs
  today, plus a few curve fits of that piece per end. In a larger pick it joins the pick's one trial; a refused one adds one try alone.
- **Landing 3:** one look at the stations on the pieces at the pick's ends. No whole-network scan.
- Landings 2 and 3 run `edit-work.mjs` on the typical save, then the big one (its `blueprint-level` step uses this function). Stop if worse than master.

## Readers, from a search
- `plan_edges`: wasm/links.rs:621, :637; wasm/rebuild.rs:892. `rebuild_plan`: wasm/rebuild.rs:989, :1031; wasm/world_data.rs:166.
- `Plan` fields: wasm/links.rs:644-653; wasm/world_data.rs:167-168; wasm/rebuild.rs:894-1043. `blamed_pieces`: wasm/crossings.rs:264; wasm/rebuild.rs:752.
- `station_at_end`: wasm/bridges.rs:133; wasm/route.rs:1093; wasm/rebuild.rs:271, :306.
- `rebuild_quote`: app/src/workers/clockEdits.ts:781 (passes it on whole); app/src/game/rebuild.ts:71-84. `red`: app/src/map/blueprintBox.ts:330.

## Deletes
- Landing 1: `Plan.root`, `Plan.issues`, `keeps`/`whys`, the quote's fifth number, `RebuildQuote.red`, `REFUSALS`.
- Landing 2: `cornerless`, `Beyond.no_room`, `why`, `stayed`. No old path stays beside the new one.

## Tests and done
Extend existing functions in `wasm/rebuild_tests.rs` (fixtures `run_with_joints`, `drawn`, `stations_at`, `wet_run`), so no unnamed test is added.
- **1:** a refused straight piece has a reason; where one piece changes and one doesn't, only the second's shows; none when nothing is refused.
  Expected results that change: tests reading the quote by position lose one number.
- **2:** a straight piece between two joints, or ending at a junction, changes; its neighbours don't; quote equals charge; one too short is refused.
  Changes: `ramps_beyond_a_rebuilt_piece`, "no room beyond a station before a junction", from (0 changed, 1 refused) to (1, 0), as the piece ramps
  inside past the platform that stays; `one_refused_piece_...`, its count of dry runs, as a straight piece is now tried alone too.
- **3:** a station placed with the tool beside a joint goes along and the track beyond ramps; one on the neighbouring piece stays.
- **Against master**, from T-7799's scratch script `cmp_rebuild.mjs` (every built piece of the New York save alone at +1, -1, high speed). 1: same pieces
  refused, none without a reason, the 550 split by shape. 2: a piece accepted on master and refused now is a stop and report.
- Commands: `agent_cargo.py test`; `npm run check --prefix trainworld/app` and one game run with a screenshot (1 and 3); `gates.mjs`.

## Production files, landing 1 (about 80 min, Astra: app code; after t7815, which is changing blueprintBox.ts)
- trainworld/sim/src/track/wasm/rebuild.rs#Plan#Refusal(new)#culprits#blamed_pieces#prune#plan_edges#rebuild_quote#rebuild_pieces
- trainworld/sim/src/track/wasm/links.rs#set_edges_kind#set_edges_level#run_plan
- trainworld/sim/src/track/wasm/rebuild_tests.rs
- trainworld/app/src/game/rebuild.ts#REFUSALS#RebuildQuote#fetchRebuildQuote
- trainworld/app/src/game/issues.ts#currentSpec#describeIssue#describeIssues
- trainworld/app/src/game/world.ts#refusalText
- trainworld/app/src/game/blueprintPick.ts#sayPicked
- trainworld/app/src/map/blueprintBox.ts#refreshHighlight

## Production files, landing 2 (about 90 min, Neon: sim only; right after 1)
- trainworld/sim/src/track/wasm/rebuild.rs#ramp_in#ramp_in_at#edge_ops#prune#beyond#groups#plan_edges
- trainworld/sim/src/track/wasm/rebuild_tests.rs
- trainworld/docs/track-and-service.md
- trainworld/docs/ui-building.md

## Production files, landing 3 (about 70 min, Astra; after 2)
- trainworld/sim/src/track/net/stations.rs#station_at_end
- trainworld/sim/src/track/wasm/rebuild.rs#beyond
- trainworld/sim/src/track/wasm/rebuild_tests.rs
- trainworld/app/src/map/blueprintBox.ts#refreshHighlight
- trainworld/docs/track-and-service.md

Minutes are guesses from launch to landing of similar fixes: T-7207 78 (+33 lines), T-7197 83 (+99), T-7435 102 (+98).
**Not asked for (idea, not in the build):** with plain selecting, show the new level's colour on the map while choosing, as the Select tool does.

VERDICT: simplest
