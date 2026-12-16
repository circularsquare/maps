# T-6724 plan: passing tracks are Add a track beside the platform

Written 12-16 against master 7e2b05e62 (T-6570 is 0d990a204). Paths are under `trainworld/sim/src/track/` unless they
start with `docs/`, `wiki/` or `app/`. Read only; nothing here was run.
Her 12-16: "i want passing track to basically be a wrapper for 'add track next to' ... we should not have additional
complexity added by it ... i'm actualyl ok with additional refusals for passing track". Her 12-15 (T-6672-plan): "close
to a thin wrapper over just adding tracks more generally". No other wording of hers on this in rule-history.md or ARCHIVE.md.

## Simplest model and invariant
- **Passing tracks are one Add a track call** (`add_tracks_on`, already shared with the bar since T-6672/T-6674) on one
  stretch per side: the platform, then on along Add a track's own segment step (`segment_step` + `station_joint`, plain
  joints included) to one fixed length D past each platform end. D is today's full length, unchanged: the longest of
  R74's turnback, the station's curve + 21 m, and the new track's parting (`station_reach().1.max(pitch)`: 80 m for one
  pitch, 134 m beside an outward side platform). After a crossed joint the last piece still holds the whole D, as today.
- The new track's approach (its parting from the line) is Add a track's own: `ends.rs end_eases` with R89's room. No
  passing-only geometry.
- **One reaction to anything in the way: refuse.** Before D is reached, a branch, crossover, change of count, kind or
  sides, another station's platform (overlap only), or a cut the piece can't take (slope, ramp, bridge) refuses the
  button, with the split's own issue or today's `PassingHere`. The one place they stop short is a track end: there is no
  line left to meet, so they run to it, as Add a track does at a segment end (end stations keep passing tracks).
- **Invariant (I):** a station either gets exactly platform +- D on both sides (or to a track end), laid by
  `add_tracks_on`, or nothing changes. Every station that gets its full stretch on master gets the identical stretch.
  passing.rs holds no code that sizes track, except the frozen old-save stretch.

Why nothing simpler: dropping the cut (widen the whole segment, as the bar does) gives passing tracks kilometres long that
end loose; dropping plain-joint crossing refuses her own Paulstrasse. D can't be one constant: R74 and the station's curve
are other rows' lengths, and R89 needs the parting to fit before the platform.

## Code that goes
- `addtrack.rs station_segment` (:324-349): the `want < pitch` branch, the `best_windows` search, `.or(partial)`. Each
  side is one `station_stretch(...)?` at `reach = want.max(pitch)`.
- `addtrack.rs station_stretch` (:351-399): the `clear` and `partial` parameters, `last_plain` and the `RUN_OUT_M`
  fallback (R98's "last plain joint at least 20 m out"), and `direct` ("stop that side at a branch"). It returns
  `Result<Windows, Issue>`: crowded -> `PassingHere`; cut not splittable -> `split_plan`'s issue; non-step joint -> `PassingHere`;
  track end or ring -> `Ok`. These are all T-6570 and T-6579 additions that exist only for passing tracks.
- `addtrack.rs best_windows` (:235-256): moves to passing.rs unchanged, used only by `legacy_windows`.
- **T-6570's spread parts stay** (net/spread.rs `spread_group`, parting.rs `resolve_joint_claims`, `finish_branches`,
  `joint_distance`, way.rs `cut_at_merge`, `arm`). They run for every station's push, not for passing tracks:
  `t6570_narrowing_joints_without_passing_tracks_keep_one_push` is an island on 4->2, 2->1, 6->4 and 3->2 merges with no
  passing tracks. Under (I), the passing cut lies past the station's own curve, so passing tracks no longer create such
  a merge when they are added (they still can after a later lengthening, which the same code covers).
- About 30 production lines out, 22 moved.

## Track rules rows (92 -> 91; 81 words -> 55)
- **R97** old: "Add a track at a station lays along the platform to R74's reach, stopping at a branch, crossover, track end,
  change of count, kind or ways, another platform or slope."
  New: "Passing tracks are Add a track along the platform and on until they have parted from the line, at least R74's
  reach, or the track ends; where they can't, they are refused."
  Code: `addtrack.rs` `station_reach`, `station_segment`, `station_stretch`, `station_joint`, `add_tracks_on`; `passing.rs`
  `legacy_windows` (old saves' passing bit). Tests: `t6579_passing_tracks_part_past_plain_joints`,
  `t6570_rebuilt_station_passing_tracks_run_straight_and_keep_line_joined`, `t6724_passing_tracks_are_add_a_track_or_refused`,
  `t6551_old_save_0502_passing_tracks_stay_joined`.
- **R98** old: "Obstructions shorten each passing track approach independently to the turnback or curve minimum or the
  last plain joint at least 20 m out, preserving legacy cuts." New: **deleted** (the shortening is gone; old saves' cuts
  are the load rule in track-and-service.md and the held-saves check).
- **R101** old: "Passing tracks stay a full track away beside platforms without moving the line, with only the straight
  continuation carrying the station's push through each merge." New: "Past a joint where several of a station's tracks
  run into one, only the one carrying straight on passes the station's push on." (The first half is R89 and R90 already.)
  Code drops `addtrack.rs station_segment`. Tests: the t6570 narrowing, lengthening and ring tests.
- **R89**: test list drops `t6571_passing_tracks_with_branch_keep_spacing_along_platform`. R74, R82: unchanged.

## Paulstrasse and what is newly refused
- **Paulstrasse** (tram island, 80 m, plain joints 28 and 45 m past the ends, flat): laid exactly as on master now: the
  stretch crosses both joints, the last pieces take the full D, 4 m all along the platform, the line's rails unmoved.
  `t6570_rebuilt_station...` (28/45, 60/60, 100/100) and `t6579_paulstrasse_rebuilt` keep their expectations.
- **Refused where master lays shorter passing tracks** (all on master since 0.5.0.2 or T-6570):
  1. a branch or crossover within D of a platform end (master: that side stops at it, ends loose);
  2. a change of track count, kind or sides within D (master: stops there);
  3. another station's platform within D, on the same piece or past a joint (master: shortens to the turnback minimum
     with 0 m clearance, else the last plain joint 20 m out);
  4. a cut on a slope, automatic ramp or bridge, or a last piece too short before a junction (master: shorter, or the
     last plain joint). T-6570's West Drive and Bow Bridge ground shapes are refused here.
- **Newly laid:** a neighbour platform 0-1 m past the full stretch (master searched shorter; overlap is now the only test).
- **Old saves:** passing tracks in any save since T-3972 are plain track and load as saved; nothing here reads them.
  Only a save with the old `PASSING` bit goes through `lay_old_passing` -> `passing_batch` -> `passing_ops(free)` ->
  `legacy_windows`, and that must keep its cuts byte for byte: `legacy_windows`, `best_windows`, `station_reach`'s
  (base, want) pair with `piece_reach`, `station_parting`, `station_run`, `anchor_stretch` with `station_joint`,
  `crowded(n, e, a, b, clear, 0)`, `station_joint_pieces`, `loops::station_windows`, `trim_fans`, and `station_add_ops` /
  `meet_across` (shared). None changes except where `best_windows` lives.

## Changes by file
- **addtrack.rs** `station_segment`, `station_stretch` as above; remove `best_windows`; `crowded` called with `(0.0, 0.0)`.
- **passing.rs**: `best_windows` moved in (private), import list (:5) drops it. `legacy_windows` unchanged.
- **docs/track-rules.md**: R97, R98, R101, R89 rows as above.
- **docs/track-and-service.md** :1030-1042: the cut sentences become "the new tracks run on past each platform end,
  across plain joints, for the longest of the turnback distance, the stored curve's reach plus `SPREAD_CLEAR_M` + 1 m
  and the new track's parting (80 m for one pitch, more around an outward-facing platform); at a track end they run to
  it. Anything else first (a branch, crossover, change of count, kind or sides, another station's platform, or a cut the
  track can't take) refuses them."
- **wiki/station-upgrades.md** :7 (and its read/ copy per wiki/RULES.md): "stop at a nearby branch or crossover" ->
  "A branch, crossover, slope or other station close past the platform means they can't be added."

## Readers (grep, tests left out)
```
best_windows      addtrack.rs:235 (def) :339 (goes)  passing.rs:5 :48
station_segment   addtrack.rs:324 (def) :402 station_add_quote  passing.rs:74 passing_ops
station_stretch   addtrack.rs:351 (def) :334 (only caller)
station_reach     addtrack.rs:309 (def) :325  passing.rs:48
crowded           addtrack.rs:284 (def) :371  passing.rs:51 :58
platform_clear    stations.rs:1038; addtrack.rs:237 :337 (both go with the search)
passing_ops       passing.rs:72; :310 :331 (legacy, free); wasm/upgrades.rs:272 (panel sketch)
passing_quote     passing.rs:65; wasm/upgrades.rs:132 passing_cost
```

## Deletes
`best_windows` on the live path, `partial`, `last_plain`, `direct`, `clear`, the `want < pitch` branch; rule R98; R101's
first half; seven test functions, one cut down (below). No switch or probe added.

## What the player will see
- Add passing tracks is refused, with today's message "Passing tracks can't be laid at this station.", where a branch,
  crossover, change of track count or kind, slope or ramp, or another station sits within about 80 m (island) or 134 m
  (side platforms) past the platform. Everywhere else they come out exactly as today, Paulstrasse included.
- No new player text. Changelog (track): "Add passing tracks is refused where a branch, crossover, slope or another
  station is close past the platform, instead of laying shorter passing tracks."
- Changes what track can be laid, so the orchestrator files an ack (her words already accept it).

## Edit time and derived state
Faster: one walk per side instead of up to log2(want - base) trials, each with `crowded` and `split_plan`. Derived state: none.

## Tests whose expected result changes (her OK)
| test | old | new |
|---|---|---|
| offset `t6571_passing_tracks_with_branch_keep_spacing_along_platform` (branch 30, 50 m, side) | laid, stops at branch | refused; **delete**, row in new test |
| offset `t6579_passing_tracks_stop_at_a_branch_or_crossover` | crossover 30 m laid; 250 m laid full | 30 m refused; 250 m unchanged; moves into new test, **delete** |
| offset `t6579_passing_tracks_stop_at_a_change_of_count_or_kind` (100 m) | laid, stops at change | refused; **delete**, row |
| offset `t6579_node_station_shortens_at_a_slope` | laid shorter than full | refused; **delete**, row |
| spread `t6554_passing_tracks_side_platform_close_neighbor_accepted` (80 m) | accepted | refused; **delete**, row |
| spread `t6554_passing_window_half_m_from_neighbor_platform_accepted` | accepted at base | side refused; island refused unless its base is already 80 m or more (builder prints which); **delete**, row |
| spread `t6570_passing_cut_search_precedes_plain_joint_fallback` | laid 89 m / base past joint | refused; **delete**, row |
| spread `t6570_passing_tracks_uncrossable_joints_and_fallbacks` | all laid | branch 10, 30 m refused; branch 100 m laid for island only if D <= 100, side refused; short far piece, neighbour past joint, neighbour 60 m on own piece, slope past joint: refused. Dead end 10 m and quote = charge: unchanged, kept as the whole test |

Unchanged by reading: the t6570 rebuilt, lengthening, narrowing, dead-end and ring tests; t6579 plain joints, Paulstrasse,
short piece, line speed, rings; t6276, t6323; t6672 tight (still refused); overtake tests (legacy path); t6418, t6424
(track end). **Watch:** `t5578_cut_and_laid_parts_meet_at_every_end` unwraps `passing_ops` (offset_tests.rs:2395): a
refusal there is a setup question, ask. Ignored `t6551_berlin_passing_tracks` (stations 37, 41): report if refused.

**New test** `t6724_passing_tracks_are_add_a_track_or_refused` (wasm/spread_tests.rs): one table, tram and rail, side
and island. Refused rows (save byte-equal after, issue named): every refusal row above. Laid rows: plain joints 28/45,
track end 10 m, branch at D + 20 m. For laid rows check (I): each new track's window is platform +- D (or to the end), and
`passing_quote` equals the charge.

## Production files
```
trainworld/sim/src/track/addtrack.rs#station_segment#station_stretch#best_windows
trainworld/sim/src/track/passing.rs#legacy_windows#best_windows
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
trainworld/wiki/station-upgrades.md
```
Plus wasm/offset_tests.rs, wasm/spread_tests.rs, changelog/next.json (through tools/changelog.py).

## Done command, budget, estimate
`agent_cargo.py test --full` once, `node trainworld/checks/held-saves.mjs` (`best_windows` sits on the load path; expect
0 changes), `gates.mjs --change delete`. Budget row "Trip figures, sim"; no game run (no shape changes where laid). For
her, optional and read-only: `passing_quote` at the 20 stations of her Berlin save before and after, to say how many of
today's 16 become refused. One landing, Astra (gpt-6.3-astra), about 60 minutes (T-6674's 490-line refactor took 61).

VERDICT: simplest for passing tracks. Simpler beyond this task, both her call: drop the old `PASSING` bit conversion
(legacy_windows, best_windows, lay_old_passing, about 150 lines; held saves with the bit would load without passing
tracks), and refuse placing a station whose push would run into a narrowing joint (then R101 and most of T-6570's spread
code could go).
