# T-8000: no blueprint edit moves or shortens a built station

**Call made mid-build, 12-27 18:12 (orchestrator, to t8000):** Three runs, three different causes, each with its reason written down first: that's fine, go on. A run costs about 12 minutes tonight because of the waits for cores, so before the next one: let the test collect what every case gives (heights at both ends, level, refusal) and print it all at the end instead of stopping at the first miss, so one run shows every remaining difference. For line 373 (got 1.0, expected 0.0) say first from the code which of the two is right for a player: the edge may have moved for a good reason, or it is exactly the free move this task should stop. If a case only needs an expected result changed, list it in the report with old and new; if the same case misses twice in a row, stop and report.

**Call made mid-build, 12-27 18:58 (orchestrator, to t8000):** Opus review: two findings, both settled at the end of notes/T-8000-plan.md on master ('Settled after the code review', read it with git show master:trainworld/notes/T-8000-plan.md). Review file: artifacts/trainworld/review/t8000-T-8000-code-written-20261227183742261236-opus.md. Build exactly that: every station on a piece with a built station keeps its place on the ground; a platform is measured against all relaid pieces, the nearest; the new cases; the answer on end-node stations. Collect all cases' values in one message as before, so one run shows everything. Then agent_cargo.py check, rebase on master, test --full, gates, and the final report with Fate: done.

**Call made mid-build, 12-27 20:13 (orchestrator, to t8000):** Opus looked again: both earlier findings are fixed, one is left. Read artifacts/trainworld/review/t8000-T-8000-final-20261227200710100241-opus.md. When a drag shortens the piece past an unbuilt station (piece 0 to 3000, unbuilt B at 300, built A at 1500, start dragged to 400), B gets distance 0 and the drag is refused with PlatformRoom; on master it goes through. Use the limit merge_op_into_plan already has (a platform's room from the end) from one shared helper, only when the station's old ground is no longer on its home piece, and add this drag, preview and edit, to case 8's test. Rebase on master first (its cores.py no longer lets an old copy hold up the queue). Then the blueprint tests, test --full once, gates, and a report ending 'Fate: done'. No further review.

**Call made mid-build, 12-27 22:06 (orchestrator, to t8000):** The close check held this landing for two things a player would meet, both read from the code, not tried: artifacts/trainworld/review/close-check-T-8000-2026-12-27.md (main tree). 1. A blueprint drag now stores a planned move with its own copy of the track type. If the player then picks another type for that track, Construct can put the old type back without a word (wasm/links.rs 610-626, net/move_plan.rs 590-601). 2. Such a planned move also makes the game refuse another station anywhere on that piece (wasm/edits.rs 451-453, wasm/stations.rs 515-517). First show each with a test that fails (drag blueprint track, pick another type, Construct: which type stands? drag, then place a station elsewhere on the piece). If one doesn't happen, say so with the test and leave the code. For those that do, the rule is: a planned move holds where the track goes and nothing else; the type is always the one the player picked last, and a planned move never forbids what plain blueprint track allows. Fix it where the move is stored, not at each reader, and say what else the move copies that could go stale the same way (level, ramps, count of tracks). If allowing the station needs a design choice, stop and report the choices. Then the tests of the modules you touch, no full run and no rebase; master moves tonight and I say when. Report short, last line "Fate: ...".

**Call made mid-build, 12-27 22:56 (orchestrator, to t8000):** Choice B is settled (orchestrator, end of notes/T-8000-plan.md on master): a new station on a piece with a planned move stays refused with PendingMove. Leave that code as it is. T-7883 is on master (a2c502f43) and changes net/move_plan.rs too: rebase now, settle conflicts so that both rules hold, run gates, agent_cargo.py check and only the move_plan, blueprint and rebuild tests (2 cores, one run). Add choice B in one line to notes/T-8000.md. No full run: it goes to the cloud. Commit in the tree as the rebase tool does, give the commit id, and end the report with 'Fate: done'.

**Landing 2 (train to tram under a built station) is dropped:** Anita 12-27: "i think this tram station case is pretty rare and not worth the effort". Only landing 1 is built.

Written 2026-12-27 from master 637e0b22f. Everything here is read, nothing was run. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/` or `app/`.

Two landings. **Landing 1 (shape) adds no refusal and can start tonight.** Landing 2 (track type) adds one refusal that no goal names, so it waits for the question below.

## Question for Anita (landing 2 only)

You can construct a station while the track under it is still a blueprint. If you then change that blueprint track from train to tram, the game cuts the built station's platform to 80 m, the longest a tram stop may be, for free and without saying so. Should the game refuse that change and say "A built station here would change length. Construct the track first."? Once the track is constructed, the same change is a rebuild, and the station is paid for.
- I'd refuse. It is what changing the elevation of that track does since this morning (T-7885).
- Track goals 4 and 9 list when a track you draw or a station you place may be refused. This is neither (a type change), and the lists don't name it.
- The version with no refusal is today's: the platform is cut for free. Leaving a 200 m platform on tram track isn't possible, because tram stops are 20 to 80 m.

## Can a player do it today?

**The setup is real.** A new station's panel has its own Construct station button, which builds the station and not its track (`app/src/ui/inspector/StationInspector.tsx` `StationConstruct`, `edges: []`; R78). The station is then built and its piece is a blueprint. `ramps_beyond_a_rebuilt_piece` already sets this up with `construct(&[], &[st])`.

| Case | Real? | What happens |
|---|---|---|
| Drag a corner | Yes | `set_edge_pis` asks only whether the piece is built (`edge_uses_move_plan`), so it lays the piece again at once. `anchor_follow_ops` then puts the station at its old distance from the piece's start, on the new line. Free. |
| Drag a corner on the next piece | Yes, not in the review | Where the joint between two pieces lies on a straight, it moves with the corner (`free_joint`), and the next piece's built station with it. |
| Drag an end, or several nodes | Yes | `move_node`, `move_nodes` ask only about the dragged nodes (`nodes_use_move_plan`). The same follow step moves the station. |
| Same drags, station's own ground untouched | Yes | Lengthening the piece's start by 500 m slides the station 500 m, because its distance from the start is what is kept. |
| Train to tram (or tram to train, under 60 m) | Yes | `family_ops` fits every station on the piece to the new kind's lengths, built or not. This includes stations at the piece's **end node**, so "a station at a piece's own end is safe" holds for shape and level, not for type. |
| `set_edge_level` | No | Nothing calls it. Delete it. |

## The rule

**A blueprint edit leaves every built station where it is, at its level and length. An edit that can't is not made on the spot.**

- **Shape:** the edit goes through. Where the new track still runs through the station's place, only its stored distance along the piece changes. Where it doesn't, the drag becomes a planned move, exactly as on constructed track: the station stays, the map shows where it will go, and Construct moves it and charges for it.
- **Level:** refused, as T-7885 did. Unchanged.
- **Type:** refused with its reason (landing 2).

Why level and type refuse and shape doesn't: planned moves already hold a shape and a station's place, but not a platform length, and level changes on constructed track are rebuilds, never planned moves.

**Why not simpler.** Sending every drag of such a piece to a planned move is fewer lines, but a piece with a planned move takes no new stations (`Issue::PendingMove`), and level and type changes on it are lost (see "Found on the way"). A player who builds one station and goes on planning would hit both after any drag. Refusing the drag needs a new refusal.

## Landing 1: shape

1. **One helper in `wasm/edits.rs`, `built_stay` (new).** It takes the edit a drag worked out. For each piece that edit lays again, and each built station in `stops_cut_on` of it, it finds the nearest point of the piece's new line to the platform's middle and to both its ends as they lie now.
   - All three within 0.5 m and the level the same: add the station's new distance along the piece to the edit, with the existing `anchor_moved_op`. 0.5 m is what `move_plan_adjust` already calls "moved" when it charges.
   - Otherwise it answers that a built station would move.
   - No built station on those pieces: the edit comes back as it was.
   It reads the edit's pieces, not the dragged piece, so the neighbour behind a joint is covered.
2. **The six drag entries** (`set_edge_pis`, `preview_edge`, `move_node`, `preview_move_node`, `move_nodes`, `preview_move_nodes`): after working out the edit, pass it through `built_stay`; if a station would move, go on as the existing planned-move versions do (`set_edge_pis_plan` and the rest). Previews and edits must take the same way.
3. **Charge, `world/history.rs` `move_plan_before`:** the pieces it searches for moved built stations are only the built ones. Search all applied pieces; keep the price sum on built ones. Without this, a station whose distance along the piece happens not to change moves for free at Construct.
4. No app change: `edgeEdit.ts`, `nodeDrag.ts` and `blueprintBox.ts` hide a blueprint piece until the answer comes, and unbuilt track with a planned move is already drawn at its planned place.

## Landing 2: type, after her yes

`wasm/rebuild.rs` `plan_edges`, the same first filter as T-7885: with `built_ok` false and a type asked for, refuse a piece when a built station on it or at its end node has a length the kind it would get (`tram_after`) doesn't allow. New `Issue::BuiltStationLength { edge }`, listed where `BuiltStationLevel` is. A built station whose length fits both goes through. Rebuilds (`built_ok` true) are untouched. The existing `PlatformLength` reason won't do: its text quotes the lengths of the current kind.
New string `issues.builtStationLength`: "A built station here would change length. Construct the track first." About 15 lines, 30 min.

## Readers, from a search

- `edge_uses_move_plan`, `nodes_use_move_plan` (owner `wasm/move_plan.rs:221`, `:227`, unchanged): `wasm/edits.rs:446, 490, 692, 760, 843, 855`. These six are the entries in step 2.
- `reshaped`: `wasm/edits.rs:449, 501`. `moved`: `:695, 767`. `moved_by`: `:836, 846, 862`.
- `anchor_follow_ops` (owner `world/reroute.rs:355`, unchanged): `world/reroute.rs:219`, `world/history.rs:642`, `world/ops.rs:279`.
- `anchor_moved_op`: `wasm/edits.rs:907`, and the new helper.
- `move_plan_before`: `world/history.rs:336, 1489, 1490, 1493`.
- `family_ops`: `wasm/rebuild.rs:870` (landing 2 reads, doesn't change it).
- `BuiltStationLevel` (pattern for landing 2): `net.rs:986`, `wasm/rebuild.rs` `culprits` and `plan_edges`, `wasm/copy.rs` `named`, `app/src/game/issues.ts:87`.

## Deletes

- `TrackApi::set_edge_level` (`wasm/edits.rs`): no caller in app, checks, tools or tests. The comment on `set_edges_level` in `wasm/links.rs` that points to it says the rule itself instead.

## What the player will see

Dragging blueprint track no longer carries a built station along. If the track still passes through the station, nothing else is different. If it doesn't, the station stays, its future place shows in blueprint blue, and the move is listed in the Build tab with its price, as when dragging constructed track. As there, new stations can't be placed on that piece until the move is constructed or discarded.

## Not asked for

Nothing.

## Edit time, derived state

Per drag and per preview: one short list per piece the edit lays, and one line fit for each piece that carries a built station. No whole-world scan. Derived state: none; a station's distance along its piece is stored today and is written in the same edit, so undo takes both back.

## Production files, landing 1

- trainworld/sim/src/track/wasm/edits.rs#built_stay#set_edge_pis#preview_edge#move_node#preview_move_node#move_nodes#preview_move_nodes#set_edge_level (`built_stay` new, `set_edge_level` deleted)
- trainworld/sim/src/track/wasm/links.rs#set_edges_level
- trainworld/sim/src/track/world/history.rs#move_plan_before
- trainworld/sim/src/track/wasm/move_plan_tests.rs#t8000_a_drag_leaves_a_built_station (new)
- trainworld/docs/track-and-service.md
- trainworld/docs/track-rules.md
- trainworld/changelog/next.json

Landing 2: trainworld/sim/src/track/wasm/rebuild.rs#plan_edges#culprits, trainworld/sim/src/track/net.rs#Issue, trainworld/sim/src/track/wasm/copy.rs#named, trainworld/sim/src/track/wasm/rebuild_tests.rs#ramps_beyond_a_rebuilt_piece, trainworld/app/src/game/issues.ts#TEXT, trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json, trainworld/changelog/next.json.

**Overlaps, landing 1:** t8006 also edits `wasm/edits.rs`, but only adds two functions beside `issue_kinds`. t8011, t8041, t7883 and T-8017's area (circuit, ring, vias, runs) share no file. **Landing 2:** t8011 edits `net.rs` and `wasm/copy.rs`, in other items; land it after t8011.

## Tests and done command

One test, fixture from `ramps_beyond_a_rebuilt_piece` (`drawn`, `stations_at`, then `construct(&[], &[st])`). Write it first and see it fail on the old code. It must show:
- a corner dragged well away from the station: the station's place, level and cash unchanged, no planned move, its platforms still on the track, one undo restores the save;
- the start of the piece lengthened straight: the same;
- a corner dragged so the track leaves the station: station and laid piece unchanged, one planned move, cash unchanged; constructing the piece moves the station and charges what the quote said, the station's price included;
- the last case again through a corner on the next piece, through an end node, and with both ends moved together;
- the preview and the edit agree on going through in each;
- with the station still a blueprint: moves along, free, no planned move, as today.

`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` filtered to `t8000`, `move_plan`, `rebuild`, `blueprint`, then `lane_preview` and `connect`; typecheck; one game run on the `straight` scene of `docs/test-scenes.md`: construct only the station, drag a track end sideways, one screenshot with the station in place and its blue future box. If it doesn't show in 2 runs, stop and report the shape needed. No benchmarks.

Changelog: `tools/changelog.py add "dragging blueprint track no longer moves a built station on it" --area track --fix --task T-8000`.

**Stop** if an existing expected result changes, if a drag of blueprint track with no built station takes the planned-move way, or if constructing a planned move on a blueprint piece charges differently from its quote.

Rule rows: none added, none removed. R78's code cell gains `wasm/edits.rs` `built_stay`. `docs/track-and-service.md`, "Moving blueprint nodes" and the reshape paragraph before it: one sentence with the shape rule. Goals: Track 1 and 6 truer, no refusal added.

## Found on the way (its own task, not in this plan)

**Level and type changes are lost on blueprint track that has a planned move.** The planned move keeps its own copy of the piece's ramps and kind (`PlannedShape`), and `change_blueprint` writes only the piece. On construct the old copy wins. By reading, a player hits it today: extend built track with a blueprint, drag the joint between them, then change the blueprint's elevation or make it high-speed. Not run. Goal Track 6 ("Anything you pick stays as you picked it").

## Estimate

Landing 1: about 70 lines plus the test, 60 to 75 min, Gemini Neon (track work). T-7885, 15 lines at one place, took an hour from launch to landing; this has six entries and one new helper, and reuses the planned-move code. Landing 2: 30 min, Sonnet.

VERDICT: simplest that keeps the goals. Fewer lines exist (every drag of such a piece becomes a planned move), at the cost described under "Why not simpler".

## Settled after the code review (12-27, orchestrator)

- **Every station on a piece with a built station keeps its place on the ground**, blueprint stations too: one rule per piece, as
  `merge_op_into_plan` has it for planned moves. A piece with blueprint stations only stays as it is (test 5).
- **A platform is measured against all the pieces the edit relays, the nearest one**, so moving a joint along straight track under a built
  platform is no move and costs nothing. The stored distance on the home piece changes while the middle is still on it.
- New cases in the same test: both kinds of station on one piece (drag by 500 m and by 800 m), and the joint moved both ways under the
  platform.
- Say from the code whether a built station stored at a piece's end node on blueprint track can exist, and what a far-end drag does to it.
- **A new station on a piece with a planned move stays refused** (22:45, after the close check; choice B of the builder): it is what
  "What the player will see" says, and what constructed track does. It only happens when a drag takes the track out of a built station; the
  player constructs or discards the move first.

## Approved after the review (orchestrator, 12-28)

A planned move also keeps one yes/no mark, `off_street`: dragging a corner of street tram track makes it ordinary tram track (T-2927), and taking the
track type out of the planned move had lost that at Construct and in the save. The save format is unchanged. Details: notes/T-8000.md, "Repair".
