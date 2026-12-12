# T-6215 plan: a Terminal's X joins the tracks the line runs on

Written 12-11 against master e4c10d793, read only; one probe on 8800 (her save, below), nothing else run. Starts from
notes/terminal-x-drawing-diagnosis.md. Paths are under `trainworld/sim/src/track/` unless they start with `docs/`.
Rules: track-rules.md D2 (Terminal scissors), E28 (a dropped leg stays dropped, unchanged); precedence 2 and 3 (the
line's own route stays put; the automatic X serves it).

## Her case, confirmed on her save
`artifacts/trainworld/scratch/t6215/fetched/trainsworld-helsinki-day-114.save` (docs/test-scenes.md "Her saves").
- Line 63 is id 71, non-exact, 0 trains, 1171 Suur-Sõjamäe to 1170 Kesk-Sõjamäe (Terminal, upgrades 1).
- 1170 is anchored on quad piece 1028. The station picture lists tracks 1-4 top to bottom as Westbound, Westbound,
  Eastbound, Eastbound (ways A A B B, so partners are 1-2 and 0-3 by slot), islands on tracks 1-2 and 3-4, all four with
  a platform.
- The line's runs (runRows): both runs come in on one middle track over 1033, 1032, 1030, cross on its own single
  crossover 1031 (1172-1173) and stand on track 2 at 1170. So it arrives on slot 1.
- The Terminal's X is built: singles 1034 and 1035 between nodes 1174 and 1175, both joining tracks 1 and 2 (slots 0-1).
- The station picture draws 63 on tracks 1 and 2: `terminal_alt_ends` picked slot 0, the only track with both X legs.
- That is the diagnosis exactly: arriving on slot 1, `line_turns` ties slots 0 and 2 at distance 1 and keeps slot 0;
  D2 lays the X on 0-1; the drawing follows the X. The line's own pair is slots 1-2 (tracks 2 and 3).

## Simplest model and invariant
- **Invariant:** at a Terminal end, the X joins the line's arrival track and that track's partner, and the drawn second
  platform is that same pair. The partner is the stored one (`TrackRec::partner`, kept by `Tracks::repair`).
- **One answer:** a new `other_platform_slot(net, station, edge, s_in)` in wasm/crossovers.rs, beside
  `slot_has_platform`:
  - the partner of `s_in` where it is another slot with a platform at `station`;
  - else the nearest other slot with a platform (today's rule, lower slot on a tie);
  - else the partner even without a platform (today's fallback in `line_turns`), only where it is another slot
    (plan check fix: a two-way track is its own partner, so filter `!= s_in` here as in the first bullet);
  - None where there is none of these.
- **Readers, each asking it instead of their own pick:** `line_turns` and `cycle_has_terminal_scissors` (today two
  copies of nearest-first), and `terminal_alt_ends` (today a third pick, partner-first but only among slots that already
  have both legs, which is how it landed on slot 0 here).
- **One builder of a turn need:** `line_turns` and `cycle_has_terminal_scissors` build the same `TurnNeed` from an
  arrival entry with the same eight lines. Fold them into one `turn_need_at(&self, a: PathEntry) -> Option<TurnNeed>` in
  turns.rs; both call it (the cycle check keeps its own "not a Terminal: true" and "no need: true").
- **Why nothing simpler:** a better tie-break (say, higher slot) only moves the bug to the other end of the line or to
  the other pair. Storing the X's pair per station end would be derived state every line, way and track edit has to
  repair; the partner is already stored and the read is O(tracks). Reading the pair from the line's return run through
  the throat is more exact in odd layouts but is a walk per end; the partner is what that walk finds on every layout
  with default or bracket-matched ways.
- **What it means elsewhere:** on a double nothing changes (the partner is the other track, as nearest was). A line on
  a quad's outer pair (0-3) gets its X across the middle two tracks, as its own turnback already runs; laying it
  degrades as today where it does not fit. A two-way track is its own partner, so it keeps the nearest-platform rule.
  On 3 tracks (A, two-way, B) a line arriving on slot 0 gets its X to slot 2, its partner.

## Changes
- **wasm/crossovers.rs**
  - New `other_platform_slot` (doc: the invariant, one line).
  - `terminal_alt_ends`, in the ends loop: `slot_alt` is `other_platform_slot(net, station, e_stub, slot_used)`; keep
    the platform check, the track lookup (`t_alt`) and both leg lookups (`crossover_on_side_info_net` trailing and
    facing on `[slot_used, slot_alt]`), and `continue` where any is missing. Steps A to C are unchanged. Doc: the alt is
    the arrival track's partner, from `other_platform_slot`.
- **wasm/turns.rs**
  - New `turn_need_at`: station from `path_nodes(a).1`, the anchor piece or the entry's, skip below 2 tracks or off the
    piece, `s_in` from the entry's key, `s_out` from `other_platform_slot`, `TurnNeed::at`.
  - `line_turns`: the loop body calls `turn_need_at` (dedupe by station unchanged). Doc: "the nearest other track with
    a platform" becomes "the arrival track's partner (`other_platform_slot`)".
  - `cycle_has_terminal_scissors`: the Terminal test first, then `turn_need_at`, then both legs as today.
- **docs/track-rules.md** D2: "A Terminal station always gets arrival-side scissors **on the arrival track and its
  partner**, whatever the cycle needs." Code column adds `wasm/crossovers.rs` `other_platform_slot`; test column adds
  `wasm/turns_tests.rs` `t6215_a_terminal_x_takes_the_partner_track`.
- **docs/track-and-service.md**, the Crossovers paragraph: "as arrival-side scissors for Terminal stations, on the
  arrival track and its partner (D2)".
- **Tests**
  - `wasm/turns_tests.rs` `t6215_a_terminal_x_takes_the_partner_track`: `scenes::straight(4, 4000.0, [(800, "W"),
    (3200, "E")])` (islands across all four tracks, default ways A A B B). At E's piece, `other_platform_slot` gives
    1 -> 2, 2 -> 1, 0 -> 3, 3 -> 0 (today's rule gives 1 -> 0 and 0 -> 1). Then set slot 0 two-way
    (`set_tracks_way`, as crossover_tests.rs `t5148_cleanup_quad_with_hand_two_way_rejoins`): 0 -> 1 (own partner, so
    nearest).
  - `wasm/mend_tests.rs` `t6215_her_line63_terminal_x` (`#[ignore]`, env `T6215_SAVE` with the save above as default,
    `load_real`, as `t6141_her_tallinn_badges`). Line id 71, station 1170, piece 1028, the arrival key from the line
    path's last entry, its partner's key from `edge_recs`:
    - on load: `terminal_alt_ends(71)` has no end at 1170 (the old X is on 0-1, the partner pair has no X yet); 1034
      and 1035 are still live;
    - `set_cash(1e9)`, Terminal off then on at 1170 (`set_station_upgrade`): the need from `line_turns(71)` at 1170 has
      both legs (`throat_crossover` Some for facing and trailing), `terminal_alt_ends(71)` has 1170 with `alt_track`'s
      key the partner's key, the line is not broken, 1034 and 1035 are still live (built track is the player's).
- **Existing tests:** none should move on doubles. A Terminal test on 3 or 4 tracks that now fails on which pair holds
  the X or the alt row: if the line arrives there on a slot whose partner differs from its old nearest slot, update it
  and quote old -> new in the report; anything else, stop and ask.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| Pick of the other track (3 copies) | wasm/turns.rs:398-399 `cycle_has_terminal_scissors`, :486-487 `line_turns`; wasm/crossovers.rs:1913-1944 `terminal_alt_ends` | `other_platform_slot` after |
| Partner of a slot | tracks.rs:198 `repair` (writes), :224 `pairs`; read at turns.rs:399, :487, crossovers.rs:1913 | tracks.rs |
| `line_turns` | turns.rs:460 (def), :499, :501 `ensure_terminal_scissors`, :533 `line_crossovers`; crossovers.rs:2025, :2035 `plan_terminal_scissors_ops`; stop_edit_tests.rs:646, :659 | turns.rs |
| `cycle_has_terminal_scissors` | turns.rs:385 (def), :407 `terminal_scissors` | turns.rs |
| `TurnNeed.slot_out` | crossovers.rs:1465 `arrival_start`; turns.rs:231, :235 `far_start`; built at turns.rs:192 (cycle candidates, not changed), :400, :489 | crossovers.rs |
| `terminal_alt_ends` | crossovers.rs:1855 (def); polylines.rs:570 (alt rows); platpic.rs:533 (badges); crossover_tests.rs:393, :403 | crossovers.rs |
| `line_crossovers` (its Terminal legs follow the need) | turns.rs:524 (def), :109, :117; crossovers.rs:1501 `is_crossover_used`, :1770, :1813, :2029, :2343, :2423; lines.rs:847; links.rs:259 | turns.rs |

Not changed: the cycle's own turnbacks (turns.rs:192 builds its need from the cycle's two entries); capacity's
`turn_places` (E7) and the app's `terminalEnds` (T-6200's); `assignBays` (the train shader draws a `BAY_OTHER` train
across to the other run's side, the partner side, so it now agrees with the drawn alt row).

## Deletes
- wasm/turns.rs: the copied per-arrival block in `cycle_has_terminal_scissors` and `line_turns` (station, piece, `s_in`,
  the `other` nearest-first pick and its partner fallback), replaced by `turn_need_at`.
- wasm/crossovers.rs `terminal_alt_ends`: the `partner_slot` local, the loop over every slot, `best` and `is_better`.

## What the player will see
Making a station a Terminal on a 4-track line lays its X between the two tracks the line runs on, and draws the line's
second platform on the other of those two. On her Kesk-Sõjamäe save, line 63 is no longer drawn onto the top track or
across the X; the X already built on the top two tracks stays as track she can delete. Turning the Terminal off and on
(or editing line 63) lays a new X between the middle two, which costs as any built crossover. A line on a quad's outer
two tracks gets its X across the middle two. Double track is unchanged. No new player text. One changelog item, area
track, `--fix`: "Making a station a terminal lays its crossovers between the tracks the line runs on, not on the
tracks beside them."

## Edit time and derived state
- **Edit time ok.** `other_platform_slot` is O(tracks) per line end, where today's pick already scans the slots; no
  new loop over lines, stops or the world. `terminal_alt_ends` does less (two leg lookups, not two per slot).
- **Derived state: none.** The partner is stored on the tracks and read at each use.

## Done command, fixture, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (the X the cycle may now route over moves
  routes: her 12-08)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6215_her_line63_terminal_x -- --ignored --nocapture`
- `node trainworld/checks/gates.mjs --change fix`
- **Stop rule:** the two new tests; any other failure as "Existing tests" above.
- **Fixtures:** `scenes::straight` (wasm/tests/scenes.rs:413) for the helper; her save above for the end-to-end case.
- **Budget:** "Trip figures, sim" with `--full`; no game run, no benchmark. The orchestrator's NYC figure diff at landing
  (lines ending at a Terminal on 3 or 4 tracks are the ones that can move).

## Production files and overlap
- trainworld/sim/src/track/wasm/crossovers.rs#other_platform_slot#terminal_alt_ends
- trainworld/sim/src/track/wasm/turns.rs#turn_need_at#line_turns#cycle_has_terminal_scissors
- trainworld/sim/src/track/wasm/turns_tests.rs#t6215_a_terminal_x_takes_the_partner_track
- trainworld/sim/src/track/wasm/mend_tests.rs#t6215_her_line63_terminal_x
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md
- **Overlap:** none. t6205 edits runs.rs, wasm/lines.rs, platforms.rs, stopchip.rs, ops.rs, decode.rs, exactRows.ts;
  wasm/lines.rs:847 reads `line_crossovers`, which this plan changes in behaviour only. t6206 edits net/spread.rs,
  params.rs, wasm/stubturn.rs.

## How it fits T-6200 (queued after T-6205)
T-6215 lands first. T-6200's plan needs no change: it edits `terminal_alt_ends`' Terminal test at the top of the ends
loop (to `capacity::turn_spreads`), which this plan leaves as is, and the slot pick it does not touch. Its builder
rebases two hunks of one function; its line numbers for `terminal_alt_ends` shift. Its E30 says "the Terminal still
lays its scissors (D2 unchanged)", still true, now on the arrival track and its partner. Its test (`w_e_line`, double
track) is unaffected.

## Estimate
About 40 production lines (net fewer: two copies and a loop go) plus two tests of about 50 lines. Similar: t6141b (37
added, 22 removed, 46 min), t6183 (38 added, 51 min). **40-50 min, Gemini Neon.**

VERDICT: simplest
edit time ok
derived state: none
