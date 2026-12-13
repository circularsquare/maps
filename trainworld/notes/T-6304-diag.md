# T-6304 diagnosis: extending track near a station's spread (read-only, 12-13)

From master's code and the reports on disk; nothing run, no save for the Nanjing shots. Player text is not on disk for
the 12-12 Discord ids (only pictures, `artifacts/trainworld/feedback/discord/bug-reports/`); their gist comes from
`artifacts/trainworld/scratch/orchestrator/feedback-sort-2026-12-12.md` and `notes/branch-easing-2026-12-12.md`.
Paths under `trainworld/sim/src/track/`.

## Forms

| # | Report | What they did | What they saw | Code path on master | Rule | Task |
|---|---|---|---|---|---|---|
| 1 | Her 12-11 North Sydney (`scratch/t6170/fetched/trainsworld-sydney-day-3.save`); Discord 1581209804968435783 (quad island: "blocks track between platform and spread") | Branched off a station's track between the platform end and where its tracks finish curving apart | Was refused "No room to spread out tracks here."; on master the junction lands past the S curve, not where clicked, or "Track can't branch where a station is curving tracks apart." when the slide is blocked | `wasm/draw.rs` `branch_end` (`edge_reaches`, slide); `ends.rs` `opened_spreads` -> `refused` -> `world/ops.rs` `apply_spread_updates` -> `Issue::StationCurve` | R59, E29 (an exception to R5's "starts at the clicked end") | T-6121 lifts it; T-6170 (landed) made it a slide |
| 2 | Her 8800 12-10 evening #2 (Helsinki day-105) | Drew a double off a quad station's loose end | Refused "No room to spread..."; ghost started too near the centre | `opened_spreads` per track (T-6115), `branch_end` `joins_only_loose_tracks` (T-6183), ghost (T-5881) | R66 | Fixed on master |
| 3 | Discord 1581225260601315479, 1581228630481313872 (Nanjing, beta, 5 variants) | Ran a double (an island station on it in shot 2) into two singles that part | Each single first bends back in toward the double, then out (a dip); bend speed caps 63 and 94 km/h; in two variants the singles cross | `world/reroute.rs` `end_ops` -> `ends.rs` `end_eases` (EndFrame::Laid: end aimed at the unpushed track, +-2 m, eased 80 m or the whole single) then `opened_spreads` (each single is a one-to-one partner) -> `apply_spread_updates` -> `net/spread.rs` `compute_station_spread_in` / `spread_group` lays the station's S (push to 0 over `s_len`, about 100-170 m) onto each single. Two profiles of different lengths, summed, both pulling the rail toward the single's route line, which starts on the double's centre line | R8 allows the carry; R6 covers only the new track's own taper; **no row says what a station's S does on a track that leaves the bundle** | T-6343 removes the 80 m ease half only; nothing filed for the carried S. The feedback sort put these under T-6121, which does not cover them |
| 4 | Max Xiong 12-12 general; Connor 12-12 bug-reports ("wonky visually", station tracks branching) | Branched a single off one track of a double or quad | The branch drifts toward the middle line over 80 m, then curves away | `wasm/route.rs` `route_end_targets` (shift 0) -> `end_eases` + `lateral.rs` `taper_lens` (`EASE_M` 80 m) | R5/R6 silent on which line | T-6343 |
| 5 | No player text on disk; her 12-10 yes on T-5880's refusal (asks a-2026-12-10-7) | Extended a station's track one to one into a junction, ramp or station close beyond it | "No room to spread out tracks here." though they never touched the station | `apply_spread_updates` (opened) -> `spread_group` `room_out` `Stop::Hard` -> `fit_room` None -> `NoRoomToSpread` | R8, R16; text and its i18n context describe station placement | None (wording) |
| 6 | T-6234 (her 12-11 "spreads feel long"); T-6206 Tallinn (landed) | Placed a station near a junction, or drew close to one | S shortened down to the 40 km/h length: a tight kink and a speed cap; or refused | `spread_group` `fit_room` (`S_LEAST_V`), `room_out` | R16; the S speed rule is only her ask a-2026-11-30-2, no row | T-6234 (length), T-6121 (a junction inside it) |
| 7 | Discord 12-12 Palmeiras-Barra Funda | Drew track beside a spread station, then added platforms | Outer tracks not moved out and platforms not drawn; second island refused | `wasm/beside.rs` `beside_jogs`; `net/spread.rs` `lanes_around_in` (gap measured on unpushed rails), `spread_group` `beside` / `room_out` | R16 | T-6314 (running) |
| 8 | ttcm 12-12, Discord 1581424990966775940 | Constructed a line whose end platform reaches planned track | "Built and blueprint track meet partway along the platform." | `net/stations.rs` `continues_across` (`Meets::Built`), `wasm/links.rs` `construct_line` | R41, R42 (R78 since T-6349) | T-6362 |

Older forms, all fixed and archived: a spread quad's end extended with a quad didn't line up (her 12-02, T-5230, T-5343);
a dead-end island's extension eased 40 m instead of the station's S (T-5127); extension rails jumped after the station
was deleted or lengthened (T-5880). Same family each time.

## What they share

- **A. The S zone is not stored as a thing.** It is whatever the station's pushes happen to cover on nearby pieces.
  Three readers test it, each its own way: `branch_end`'s slide window, `opened_spreads`' refusal list, and
  `room_out`'s junction stop when a spread is laid. Forms 1, 5, 6.
- **B. A rail's sideways place near a station is a sum of separately stored layers**: the piece's centre line (nodes sit
  on the bundle's middle), the slot, the new piece's 80 m end ease, and the station's S carried onto the new piece.
  Each is laid without the others or the route's own curve. Forms 3, 4, 6. Form 7 is the same split between the
  unpushed and drawn rail (`lanes_around_in`). Form 8 is a separate cause (built and planned under one platform).

## Simplest model: a station owns its throat

Store each station end's throat once: platform end + S + 20 m clear, read from `Station::spread`, which already holds
each push's span and S lengths. Invariant: **at a throat's outer end every rail sits at its piece's own place**, so
nothing laid outside a throat reads, carries or is refused by a station.
- The S closes inside the throat. A node where tracks leave the bundle (singles off a double, a branch) bounds the
  throat. The station closes its S before that node where it fits, as it already does for a junction ahead. The S is
  never carried onto the leaving track.
- The one carry left is a track continuing one to one as the same bundle off a dead-end push (R8's real case).
- A click inside a throat is a click on the station: slide to its edge (E29) until T-6121 allows a turnout there. One
  reader for the slide, the refusal and station placement.

This deletes `opened_spreads`' carry onto leaving tracks, and `edge_reaches`' three sources become one. Storing
rails per track instead (T-5489) is about 50 landings and someday. Cost here: two landings plus wording.

## Split (one landing each; minutes are guesses, not read from agent-tokens)

1. **A track leaving a station's tracks never bends back toward them** (about 75 min, Opus, plan 15 first). In
   `opened_spreads`, a partner on a narrower piece is "leaving", not carried. `apply_spread_updates` re-lays the S with
   that node as a hard stop. Where even the 40 km/h S won't fit (platform up to the node), the shape follows her
   answer below. Removing or lengthening the station re-aims leaving ends in the same edit, the step T-5880 already
   runs, so its jump can't come back. New track-rules row. Fixes form 3. Test: shot 2's shape, an island double at a
   dead end with two parting singles; each single's rail moves only outward past the node.
2. **One stored throat per station end** (about 60 min, Sonnet). `Network::throat(node)`, read by `branch_end`,
   `opened_spreads`' refusal and `room_out`'s junction test. Form 5's refusal gets its own text. Draft for her review:
   "Too close to a station for its tracks to come back together." Keeps forms 1, 5 and 6 consistent. Turns T-6121
   into a change of what a throat allows.
3. **T-6343** as filed (150 min) is over the limit; split it: (a) ends on different lines lay on the picked track's
   line, about 75 min; (b) a squeezed lead-in re-laid on that line, not dropped to the centre, about 75 min. Fixes form 4
   and the ease half of form 3.
4. Already filed, unchanged: T-6314 (form 7), T-6362 (form 8), T-6234 (form 6's length), T-6121 after 0.5 (forms 1 and
   6's refusals, on top of landing 2).

## Question for Anita

When a station's tracks part into singles right past its platforms and there's no room to bring them back together
first, should the singles carry on from where the platforms pushed them (no bend back in), or should the station's
tracks always close up first, even if that means a short slow S? Recommended: carry on from where pushed.
