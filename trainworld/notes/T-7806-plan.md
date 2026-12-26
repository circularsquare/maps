# T-7806 plan: a refused rebuild says why, and a straight piece can change level

**Call made mid-build, 12-25 12:04 (orchestrator, to t7806):** The review is good; one finding: a level change on tram track that mixes street tram and tram off the street falls back to regular rail words, because refusalSpec compares the spec objects. Compare what the words read (family and tightest curve), not the object. Then close landing 1: rebase onto master, agent_cargo.py test --full, wasm, typecheck, gates, the New York comparison once (master and yours in the same run; any refused or accepted piece that differs is listed with why), and one game run: a refused level change on tram track with its hover in a screenshot. Changelog item: rebuilding says why a piece can't change. Report ready to land, Fate: left with landings 2 and 3, title and context as what remains. Review: artifacts/trainworld/review/t7806-T-7806-code-written-20261225120043940812-neon.md.

**Call made mid-build, 12-25 18:55 (orchestrator, to t7806):** From the landing agent, on the orchestrator's word. Review of landing 2: FIX 1, 2. Read it in full: C:/Users/anita/projects/maps/artifacts/trainworld/review/t7806-T-7806-code-written-20261225185209275871-opus.md. (1) R3: the fallback to the shortest ramp reshapes the other ramps on an unpicked piece, unpriced, since f0 in ramp_in_at is fitted with the steep ramps too. Fit the before profile with the edge's present ramps, so the change is seen, and refused or priced whole. (2) Points left by an earlier ramp are kept as corners in edge_ops, so +1 then +2 is refused where +2 directly fits, and a repeat of +2 charges again. Drop the points where the track doesn't turn before laying ramps (allow for mm rounding on diagonal track, keep real corners' radii). Add the reviewer's rows to the existing tests: his unpicked 3,000 m piece with a station and a bridge for 1; +1 then +2 equals +2 directly, and a repeated +2 does nothing, for 2. If a finding turns out wrong on your input, say why and don't change the code for it. Also update the outdated comments that still describe the removed cornerless rule: links.rs:629-632, rebuild.rs:758 and :764, rebuild_tests.rs:242-243, blueprintPick.ts:531 (comments only). Run agent_cargo.py check and the rebuild tests you touch. Not yet: the New York comparison, edit-work, WASM, the full run. Then report Code written again; after a pass you get the closing checks.

**Call made mid-build, 12-25 18:56 (orchestrator, to t7806):** From the landing agent, three additions from the orchestrator to the findings you are fixing. (a) For fix 2, extend an existing test: +1 then +2 against +2 directly gives the same track and the same price in all, and choosing the same level again costs nothing. If the price in all can't be the same because two rebuilds each cost money, say what each costs and stop on that point instead of bending the rule. (b) Put back one line where the deleted assertion was: a wholly refused level change moves no node level. (c) For the New York comparison later (not now): a piece accepted on master and refused now is fine only where master's ramp ran through a platform; list those with the station. Any other newly refused piece is a fault to fix.

**Call made mid-build, 12-25 19:06 (orchestrator, to t7806):** From the landing agent, with the orchestrator's decisions. Second review: C:/Users/anita/projects/maps/artifacts/trainworld/review/t7806-T-7806-code-written-20261225190321611619-opus.md. Fix 1 holds. Last round of code for this landing: (1) Ramp length tried, as ONE list of lengths tried in order by one function, no branches. Picked piece: the longer of its own and its type's standard length, then its own, then the shortest (ramp_floor). Unpicked piece (beyond): its own, then the shortest ONLY if it has no other ramps. If the short length would change an old bridge's or any other ramp on it, refuse with the ramp reason. Placed track stays as it is; showing and pricing it is not enough. This replaces the 18:55 call on that point. (2) strip_straight_pis: fix the radius only of a corner that had a dropped point next to it, and a tolerance of about 1.5 mm. (3) Tests, in the existing ones: +2 then +1 gives the same track as +1 directly, beside the +1/+2 case; a three-corner piece where the same level again costs nothing; an unpicked piece with a bridge, no platform in the way, where only the short ramp would fit: refused, bridge unchanged. +1 then +2 charging price(+1)+price(+2) is right, as your test has it. (4) one_refused_piece_does_not_leave_the_rest_ramping_at_every_node, rebuild_tests.rs:631, approved change. For a piece next to the refused one: its far end is -1 and it ramps only at the refused side. For every other piece all levels stay -1 as before. Check both things; don't drop the assert for the neighbours. (5) Then the closing checks: rebase with agent-tree.mjs rebase t7806, agent_cargo.py check, all rebuild tests, WASM, the New York comparison, edit-work.mjs typical and big, held-saves if save loading changed, typecheck, gates, changelog item as the plan says. NOT the full Rust run. New York: a piece accepted on master and refused now is fine only where master's ramp ran through a platform, or where the refusal is rule (1)'s for an unpicked piece with other ramps; list each with its station or piece. Any other newly refused piece is a fault to fix. Anything else new and rare goes in the report as left, unless it changes track or money the player didn't ask for. Landing 3 stays open: end with Fate: left: landing 3.

**Call made mid-build, 12-26 00:45 (orchestrator, to t7806):** Review of T-7806 landing 3: two findings; read C:/Users/anita/projects/maps/artifacts/trainworld/review/t7806-T-7806-code-written-20261226003520339642-neon.md in full, check each against the code, fix the real ones and name any that is not real. (1) rebuild.rs beyond: with built_ok false, the walk can go through an unpicked blueprint piece to a joint that has a built station on another picked blueprint piece (plain() only checks platform_len), so a blueprint edit moves a built station, against R78. Such a joint must stop the walk. Also answer the review's note on a built station in the middle of a picked blueprint piece: can a blueprint edit move it, on master too? (2) ramp_in on the piece beyond keeps the straight ramp points of an earlier rebuild, so +1 then +2, or +1, 0, +2, gives other track, a longer ramp and a higher price than +2 at once, and can be refused where +2 at once fits. Replace that earlier ramp, but leave any unrelated bridge or ramp further along the piece alone (R3). One test case for each that fails without the fix. Then the rest of your brief: rebuild, pricing and wasm test modules, WASM, typecheck, one map look. Cores are short tonight: at most 2, no --full, the landing runs it. Update notes/T-7806.md and end with Fate.

**Call made mid-build, 12-26 00:47 (orchestrator, answering t7806's question 1):** Both OK. Review 2: replay the existing placement on the leg without its first straight pair and take the pair out only on an exact match; no match means it is the player's own and stays. Reuse the placement function itself, no second copy of its rule, and price against the true original. If this grows past about 30 lines, tell me and use the simpler test instead: the first straight pair starts where a ramp from this joint would (just past the platform's reach). Test +1 then +2 equals +2, +1 then 0 leaves the original track, and a bridge further along untouched. Review 1: fix the walk so a joint with a built station blocks it; the interior station on a picked blueprint piece is master's too, so report it as a new-task line with what a player sees. Question: "T-7806 review 2: no saved ramp ownership. To leave unrelated ramps intact I propose recognising the first pair of straight ramp points by replaying the existing placement calculation on the leg with that pair removed, matching its quantised positions and levels, then fitting on that cleaned leg while pricing against the true original. The shortest retry is allowed if the removed ramp was the only one. Alternative stripping the first level transition regardless of position can remove a bridge. OK? Review 1: master also moves an interior built station on a picked blueprint piece by reading. I pr"

**Call made mid-build, 12-26 00:55 (orchestrator, answering t7806's question 2):** Leave edit-work and the New York comparison to the landing, no rebase. Do the resumed checklist, and in the report give the landing the exact comparison command, its script path, and what must hold (a piece accepted on master and refused now is a stop). Question: "T-7806 closing: master advanced in sim and app since this tree. Plan edit-work requires a rebase and agent-tree rebase commits dirty work as WIP, while the brief asks to leave everything uncommitted. Resumed checklist specifies rebuild, pricing, wasm tests, WASM, typecheck, one map look and gates. Should I skip edit-work and NYC for this run and leave them to landing, or do you authorize agent-tree rebase for those checks? I would leave them for landing given the two core limit."

Written 2026-12-25 from master's code; nothing was run or measured. Sim paths are under `sim/src/track/`, app paths under `app/src/`.

## The rule
- **Landing 1, reasons.** A refused piece is one record: the piece and its reason (an `Issue`). Neither is stored without the other.
- **Landing 2, straight pieces.** A picked piece goes to the new level and ramps inside itself to each end that stays, as near that end
  as it fits. With no room it is refused with "Not enough room to change level...".
- **Landing 3, stations.** A station on the picked track goes with it (Anita, T-3241) also where it is stored on the piece beside a
  joint, as stations are now. Its ramp then goes on the track beyond, and the map shows that stretch.
**Differs from the brief's idea**, that a plain joint may move when the track beyond has room for a ramp. The ramp goes inside the picked piece:
- Nothing the player didn't pick changes, so no extra preview or price is needed. GOALS Track 1: "A placed track stays exactly where it is
  unless you edit that track or its own station." R3 says the same.
- Pieces with points on them do this today, and `ramp_in` already adds two points on straight track to hang a ramp on.
- It works at plain joints, junctions and planned track alike. Ramping beyond works only at plain joints.

## Why it happens (checked)
- `wasm/rebuild.rs` `prune` drops a straight piece when either end can't move, and records no reason. T-5439's notes list this as left over.
- `Plan.issues` is the last failed trial's list, apart from `refused`, so it can also hold a problem of a piece that changed in the end.
- `Plan.root` always equals `refused`: every place that fills one fills the other. The app's `red` is that second copy.
- **`REFUSALS` in `game/rebuild.ts`** hides most reasons in the Rebuild hover; the notice after a click shows them all. It dates from
  T-3321, whose scope was single track refusals. Nothing depends on it but one detail: it drops the empty string an empty answer splits
  into, which `describeIssues` would word as "That cannot be placed here." Empty entries must still be dropped.
- Refusing at a junction is right only for a piece too short for its ramps. The 550 are not split by shape; landing 1's comparison does that.

## Landing 1: every refusal is one record with its reason
- **`wasm/rebuild.rs`**
  - New `Refusal { edge, why: Issue }`: `plan_edges` keeps one list of them, and at its end `Plan.refused` (ids) and `Plan.issues` (one
    per `issue_kind`) are read from it, so their readers don't change (t7738 is editing `rebuild_pieces`).
  - `culprits` returns each blamed piece with the first issue that names it; `blamed_pieces` keeps returning ids.
  - `plan_edges` keeps one reason per piece, the last trial's, and drops it if the piece changes after all. The `stayed` and `no_room`
    swaps stay in this landing, applied per piece. A trial that names no piece gives its first issue to each piece of the group
    (`apply_checked` returns an error only with at least one issue).
  - `prune` returns `Refusal`s with `Geom:RampTooShort` and the piece's own shortest ramp.
  - `rebuild_quote` drops the "for their own sake" count: `[price, changed, stations, refused, ids...]`.
- **`wasm/links.rs`** `set_edges_level`, `set_edges_kind` leave constructed pieces out before planning, as `rebuild_pick` leaves out
  blueprint ones. The game never mixes the two (`onlyOneKind`).
- **`game/rebuild.ts`**: `REFUSALS` goes, empty entries are dropped. `red` is filled from `refused` until landing 3 removes it: its one
  reader is `blueprintBox.ts`, which t7815 holds. If t7815 has landed by then, remove it here.
- **`game/issues.ts`, which type a refusal is about.** "The curve is too tight" and "stop" or "platform" follow the open tool, so with the
  Select tool they always say regular track (25 m, "platform"), wrong for a change to high speed and for any change of tram track.
  - One new function there takes the edit (`rebuild`, `edgesKind`, `edgesLevel`) and answers the type: the one asked for, else the picked
    track's own, else (types mixed in the pick) none. `describeIssues` takes it as an optional argument, and `onTram` and `currentSpec`
    fall back to the open tool only without it, so every other tool words as today. A mixed pick keeps today's words too.
  - Its three callers: the Rebuild hover (`fetchRebuildQuote`), the notice after a click (`refusalText`, which has the edit), and the
    blueprint level and type buttons (`levelPicked` and `kindPicked` hand their edit to `sayPicked`).
**Between landings 1 and 2** a long straight piece says "Not enough room to change level", untrue of it. Both land before the next publish.

## Landing 2: a straight piece ramps inside itself
- **`wasm/rebuild.rs`**
  - `ramp_in` takes the piece's points as an argument, so it can lay a ramp to an end that stays on a piece already put on the new level,
    once per such end. The ramp has the piece's own length per level or, where that doesn't fit, the kind's shortest (120 m a level on
    rail, 80 m on tram and busway track, 100 m on monorail).
  - It starts past any platform reaching in over the joint, read from the station itself by one function on `platforms_on`, and ends
    before the first platform of a station on the piece.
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
- **It answers with the stations, and `beyond` asks them, not the joint** (a plain joint is never "built" and has no platform):
  - A planned pick never moves a built station (R78): one built station found there and the joint stays.
  - The ramp starts past the end of the platform lying over the joint, by landing 2's function. No platform over it: right after the joint.
- **A piece beyond with a station on it never moves whole**, as the walk already stops at a station that is a joint. It may take the ramp
  before the platform; else there is no room and the station at the pick stays.
- **What a station costs, `rebuild_plan`:** a built station on a piece is charged when its own level or track type changes, as the docs say.
  Its level after is the piece's new height at the platform's middle. This replaces "the piece's points change level, or both ends move".
  - **Master undercharges today, in two cases (by reading, not run).** (1) A piece that changes level along its way, with
    the station on the part not yet at the new level: only that end moves, so the station moves free. (2) Older saves,
    station at a joint: a short piece beyond that moves whole takes a built station on it along free.
  - Master also charges one that doesn't change: both ends go up to a middle already up there. "Either end moves" alone would add more
    of those (a station on the half already up), so the test is the station's own level. It covers every station that moves.
- **Shown today for track that changes along:** the hover and the question count the stretch in their length and price, which is enough. The
  Select tool draws it in the pick's band. With plain selecting, the usual way, **the map draws nothing** (`refreshHighlight` clears the
  band there), which isn't enough. **`map/blueprintBox.ts` `refreshHighlight`** will draw the same band there, on the stretches beyond only.

## What the player will see
- **Case read from the code:** one straight piece of built track between two joints, level +1.
  - Before: outlined red, the hover says "This piece can't change", the click says "Nothing could be rebuilt."
  - After: "Rebuild 2.4 km to level +1" and a price, with a ramp at each end of that piece. Too short, or any other refusal: the hover says why.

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
- **Waypoint:** has no level, and ramps change no length, so it stays put. No fault.

## Track rules and goals
Rows added, removed or reworded: 0. R3 and Track 1 and 2 hold better than with ramps beyond a joint. R11: a ramp joins the levels. R9, R13:
node ids and stored joins stay. R14, R99: platforms stay flat, on their piece. R1: a one-way single is a piece like any other. R26: type
changes aren't touched. R78: planned track at the joint isn't touched. No goal is further away: nothing new is refused.

## Edit time (by reading, not measured) and derived state (none)
The quote runs when the pick, the choice or the game's network changes, not on each pointer move. On both player saves alike: **Landing 1:** the same trials as today.
- **Landing 2:** a straight piece with an end that stays goes from no trial to two (the change and its price), what a piece with points costs
  today, plus a few curve fits of that piece per end. In a larger pick it joins the pick's one trial; a refused one adds one try alone.
- **Landing 3:** one look at the stations on the pieces at the pick's ends, and one height fit per changed piece with a built station on it.
- Landings 2 and 3 run `edit-work.mjs` on the typical save, then the big one (its `blueprint-level` step uses this function). Stop if worse than master.

## Readers, from a search
- `plan_edges`: wasm/links.rs:621, :637; wasm/rebuild.rs:892. `rebuild_plan`: wasm/rebuild.rs:989, :1031; wasm/world_data.rs:166.
- `Plan` fields: wasm/links.rs:644-653; wasm/world_data.rs:167-168; wasm/rebuild.rs:894-1043. `blamed_pieces`: wasm/crossings.rs:264; wasm/rebuild.rs:752.
- `station_at_end`: wasm/bridges.rs:133; wasm/route.rs:1093; wasm/rebuild.rs:271, :306.
- `rebuild_quote`: app/src/workers/clockEdits.ts:781 (passes it on whole); app/src/game/rebuild.ts:71-84. `red`: app/src/map/blueprintBox.ts:330.
- `refusalText`: game/world.ts:231, game/lineActions.ts:258, map/lineTool.ts:253, :271, :330, ui/inspector/LineInspector.tsx:492 (line edits: no type, as today).

## Deletes
- Landing 1: `Plan.root`, `keeps`/`whys`, the quote's fifth number, `REFUSALS`. Landing 2: `cornerless`, `Beyond.no_room`, `why`, `stayed`.
- Landing 3: `RebuildQuote.red`, `releveled`/`ends_moved`. No old path stays beside the new one.

## Tests and done
Extend existing functions in `wasm/rebuild_tests.rs` (fixtures `run_with_joints`, `drawn`, `stations_at`, `wet_run`), so no unnamed test is added.
- **1:** a refused straight piece has a reason; where one piece changes and one doesn't, only the second's shows; none when nothing is refused.
  Expected results that change: tests reading the quote by position lose one number.
- **2:** a straight piece between two joints, or ending at a junction, changes; its neighbours don't; quote equals charge; one too short is refused.
  Changes: `ramps_beyond_a_rebuilt_piece`, "no room beyond a station before a junction", from (0 changed, 1 refused) to (1, 0), as the piece ramps
  inside past the platform that stays; `one_refused_piece_...`, its count of dry runs, as a straight piece is now tried alone too.
- **3:** a station placed with the tool beside a joint goes along and the track beyond ramps; one on the neighbouring piece stays; a
  planned pick beside a built station leaves it; on a piece between two levels, a station that changes level is charged and one already there isn't.
- **Against master** (every built piece of the New York save alone at +1, -1, high speed): copy
  `artifacts/trainworld/scratch/t7799/cmp_rebuild.mjs` into your own scratch folder and run it there. Change its tree and save paths (the save is
  `trainworld/T-007-real-nyc.save`), pass four arguments to both sides (drop `old`), and leave out the quote's fifth number, which only master has.
  1: same pieces refused, none without a reason, the 550 split by shape. 2: a piece accepted on master and refused now is a stop and report.
- Commands: `agent_cargo.py test`; `npm run check --prefix trainworld/app` and one game run with a screenshot (1 and 3); `gates.mjs`.
## Order
Landings 1 and 2 are on master (123e174ff, d193d52d7), and so is t7815. Landing 3 is left: about 70 min, and it waits for nothing.
Read on master 12-25: landing 2's function for the platform reaching in over the joint is `end_reach`, which `ramp_in_at` already uses, so `beyond` gets it through `ramp_in`. `red` still has its one reader, `refreshHighlight`.

## Production files (landing 3)

- trainworld/sim/src/track/net/stations.rs#station_at_end
- trainworld/sim/src/track/wasm/rebuild.rs#beyond#Beyond#Run#rebuild_plan
- trainworld/sim/src/track/wasm/rebuild_tests.rs#ramps_beyond_a_rebuilt_piece#stations_on_the_picked_track_move_with_it_unpicked
- trainworld/app/src/game/rebuild.ts#RebuildQuote#fetchRebuildQuote
- trainworld/app/src/map/blueprintBox.ts#BlueprintBox
- trainworld/docs/track-and-service.md, trainworld/docs/ui-building.md, trainworld/changelog/next.json

## Notes

Minutes are guesses from similar fixes, launch to landing: T-7207 78 (+33 lines), T-7197 83 (+99), T-7435 102 (+98).
**Not asked for (idea, not in the build):** with plain selecting, show the new level's colour on the map while choosing, as the Select tool does.

VERDICT: simplest
