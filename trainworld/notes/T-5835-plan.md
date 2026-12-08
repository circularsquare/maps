> Rejected by Anita 12-08 ~15:45: the start point stays at the click; nothing before it. Kept only for its readers list.

I couldn't save the plan file because the Write tool is turned off in this session, so the full plan is below. I read flyover.rs, its tests, track-rules R11, the Flyovers section of docs/track-and-service.md, and "Running agents" in docs/orchestrator-ref.md. The minute figures come from notes/agent-tokens.jsonl; I didn't run `agent_tokens.py stats`.

## T-5835 auto flyovers: one fixed shape, climbing behind the click

**Why.** Today `lay_flyover` (sim/src/track/wasm/flyover.rs:392-708) searches J3 positions × 7 leg shapes × case A/B × speeds × 8 ramp tries, and it puts both ramps ahead of the click. That is why a 5-degree branch needs about 950 m and often goes flat. Anita's yes (12-08) covers these points:
- the crossing leg climbs on the main about 250 m behind the click;
- it crosses one level up at the junction and comes down 12 m beside the branch to J3;
- one fixed shape;
- no room behind means no flyover (no flying-junction fallback);
- the 8-try cap and four-track mains are left out;
- no rise split.

**Invariant.** A 2-track branch off a 2-track main (the Back join, flyover.rs:427) gets exactly one candidate shape:
- It is worked out in closed form from the main's heading at J, the branch heading psi and one radius r = min(flyover target, route cap).
- It is laid if it passes the checks that exist today. Otherwise the junction stays flat and `flyover_fell_back` counts it.
- At every junction it makes (J0, J, J3), moves only merge or diverge (`junction_crosses` is false).
- The flyover is stored once as ordinary edges and nodes. Nothing re-derives it after later edits.

**The shape.** Coordinates are in J's frame: a runs along the main toward the branch, l toward the branch side.
- **J0** is a new node on the main at a = -B. The crossing leg leaves (or joins) the far track there, linked to that track only. This reuses the join code J uses today (`Join::Link` + `Op::Conns`, flyover.rs:427-452).
- The leg climbs from J0 at once. The 12-degree jog is folded into the ramp, since ramps may hold curves (`geom::vertical`).
- **Corner K** is where the far line (l = -far_gap) meets the near line (12 m beside the branch on the main's side, heading psi). K falls within about 7 m of J at every angle, since (GAP/cos psi - far_gap)/tan psi is small.
- The leg is a level up from before the main crossing until SHORE past it. Then it ramps down along the near line (RAMP_ROOM) into today's lead and S-split at J3 (flyover.rs:484-487 and :563-564).
- B (main needed behind the click) and d3 (distance to J3 along the branch) are computed once, not searched:
  - B = r·tan(psi/2) + SHORE + RAMP_ROOM, plus whatever of the arc lies behind J.
  - d3 = main crossing + SHORE + RAMP_ROOM + lead + split_len.
- My arithmetic at the default 80 km/h (r = 449 m), not measured:

  | Branch angle | B (behind the click) | J3 along the branch |
  |---|---|---|
  | 3 degrees | | about 570 m |
  | 5 degrees | about 255 m | about 470 m (today about 950) |
  | 60 degrees | about 400 m | about 350 m |

- psi comes from the existing probe (flyover.rs:405). It is re-read once along the chord from J to J3, so a branch drawn as one wide curve still works.
- A main or branch that bends enough to break the 12 m gaps fails the gap check and goes flat. That check is today's at flyover.rs:522-531, extended to the far side.
- **Levels:** J0 and the jog at ground; K through the crossing+SHORE corner at level+1; the rest at ground. It tries going up first, then down (today's order, :174). That is two fits, not a search.

**What the player will see.**
- With ramps on, a double branch off a double main now gets a flyover at shallow angles too.
- Its crossing track starts on the main behind the point you clicked: about 250 m behind on a shallow branch, about 400 m on a 60-degree one.
- It comes down beside the new branch roughly 350-570 m out, instead of up to about 1 km.
- Where the main behind is too short (a station platform, a junction or the end of the track), the junction is flat and the tag says "No room for a flyover here", as now.
- A branch clicked right out of a station now gets no automatic flyover. Today it gets one laid entirely ahead of the click.
- A flyover target speed that doesn't fit now gives a flat junction instead of a slower flyover.
- The extra junction is priced like J3 is today.

**Deleted.**
- From flyover.rs:
  - the constants `LEGS`, `SWING_R`, `J3_MIN`, `J3_STEP`, `RAMP_TRIES` and `AIM_STEP`;
  - the aims loop (:469-472), `far_side`, and case A and case B (:557-615);
  - the `'search` loop (:537-625) and `ramp_leg` (:138-160);
  - the corner-run enumeration in `ramp_levels` (:172-173).

  That is about 250 of the file's 710 lines.
- Landing 1 also deletes the opt-in four-track flying split:
  - `plan_flying_split` (flyover.rs:340-356) and `LinkJoin::Split`;
  - `PendingSplit` and `pending_splits` (route.rs:15-17, :191, :2290-2297; wasm.rs:222);
  - the pending loop in `with_flyovers` (:254-297).

  Only `set_route_outer_parting` switches it on, and nothing in app/ calls that, so players can't reach it. If it stays, the whole search stays alive for that one case, which is a four-track main her call leaves out. Once T-5255's outer parting is opened up, that parting will be flat. Record this in DECISIONS.md.

**Landings.** Similar finished sim track tasks took 44 min (T-4879), 80 (T-4754), 77 (T-3974) and 99 (T-4727).
1. **Drop the flying split** (Sonnet, about 45 min).
   - Delete the four-track split items listed above. The pending branch at route.rs:2290 becomes plain `part_route`.
   - Flip t4674_the_parting_with_flyovers_on (conns_tests.rs:504) and t3969_flying_split_at_quad_end (:686) to expect flat parting.
   - Update docs/track-and-service.md:606-608.
   - Master keeps working because today's 2-from-2 search is untouched.
2. **The fixed shape** (Opus, about 120 min).
   - Rewrite `lay_flyover` as described above.
   - Split the main at J0 with `net.split_plan` on the walk behind J (`walk` and `seg_at`, flyover.rs:95-126), with the same 10 m piece-end rule as :543.
   - Put J0 in the new-node list, so the check at :315 covers it and pricing sees it.
   - Rewrite the Flyovers rule in docs/track-and-service.md:605-652 and check :1168. Update wiki/tracks.md and wiki/levels-and-tunnels.md, plus their read/ pages.
   - Add a DECISIONS.md entry and one changelog item.

Both landings are under 150 minutes. Landing 2 waits for landing 1 because both edit flyover.rs.

**Edit time.** `with_flyovers` runs on every preview frame while a player draws a branch with ramps on.
- On T-4879's NYC replay, a flyover with no room took 98 ms of a 118 ms route op.
- The fixed shape costs one `set_radii` fit, one main-crossing intersect and two level fits: about 2-10 ms, using T-4879's figure per ramp try.
- That is about 75% off that edit's wait (about 90 of 118 ms). The saving is smaller where today's search fits early.
- Nothing new scans the whole save: the walk behind is bounded by B (under 1 km), like today's walk ahead.
- Landing 2 should ask for one `edit_bench` NYC run (the "Edit speed" row).

**Derived state.** None.
- J0, the leg and J3 are plain edges and nodes, priced through `trial_light(op)` (draw.rs:328) the same way J and J3 are today.
- `route_legs`, `route_flyover_edges` and `flyover_fell_back` are still cleared for each route (route.rs:111-113).

**Readers (from searches).**
- State and callers: route.rs:146 (`with_flyovers`); route.rs:111-113; wasm.rs:100, 104, 112, 134, 222.
- Preview drawing: draw.rs:324 draws the route pieces plus `route_flyover_edges`.
  - J0's new main half must go in the release list (`release(&pn, &pe)`, flyover.rs:286 and :329) but stay out of `route_flyover_edges`.
  - Otherwise the preview draws a stretch of existing main as new route.
- Other preview readers: leg curves draw.rs:394-405; `route_flyovers_flat` draw.rs:425; flyover target draw.rs:451.
- App: clock.worker.ts:831 (flat junction count); clockEdits.ts:838 (`set_flyover_speed`); ui.ts:540 (setting text, still true since it is now the one radius aimed for).
- Fuzz: bin/edit_fuzz.rs:293.
- Crossing checks: `junction_crosses` at flyover.rs:271 and :315.
- Tests that break:
  - flyover_tests.rs:121 and :127: J now has 3 ends, and there are 3 junctions.
  - :223 and :347: their `behind < 1` checks.
  - :290-299: delete this test (it expects a tighter flyover where the target doesn't fit).
  - :354-368: the station case flips to flat.
  - :486: expects 3 junctions instead of 2.
  - conns_tests.rs:510, :905 and :899-1000 (t4914 pairs at J); lanes_tests.rs:570.
- Docs: track-rules.md:74 (R11). Its code pointer `plan_flyover` stays valid.

**Tests** (landing 2, in flyover_tests.rs, built from `flyover_y` and `footprint`).
- **Shallow and steep from one click.** Same main, same click at x = 1000, straight branches at 5 and 60 degrees. Each should give:
  - `route_flyovers_flat() == 0`;
  - 3 junctions, none crossing;
  - J0 behind the click within B + 5 m;
  - J3 within 520 m along the branch at 5 degrees and 400 m at 60;
  - the leg at `LEVEL_H` where it crosses the main;
  - each direction's line on its own leg (the body of the t3092 test, :160-174).
- **A click just past a station.**
  - With the platform end about 100 m behind the click: flat, `route_flyovers_flat() == 1`, flat badge shown.
  - With the click 600 m past: a flyover, with J0 at least 40 m clear of the platform.
- Keep and recount: t3092 (both running hands, both sides), t3170 (high-speed plus save/load), t5246 (merge and split), t3188 shallow, the t3092 no-room test, preview and undo.
- Done command: `agent_cargo.py test --full`, since this moves routes. Workers are allowed to run it.
- If a case doesn't reproduce in 2 runs, stop and report the shape needed.

Ask Anita: a 60-degree branch needs about 400 m of clear main behind the click (a 5-degree one about 250 m), because the turn across the main starts further back. Is that fine, or should steep branches use a tighter curve to stay near 250 m?

VERDICT: simplest (PASS). One shape in closed form, the unreachable four-track split removed, no repair steps.
VERDICT: edit time ok (PASS). One candidate instead of hundreds; about 75% off a no-room branch edit (90 of 118 ms).
VERDICT: derived state: none (PASS).
VERDICT: visible: track appears 250-400 m behind the click, branches out of a station and targets that don't fit go flat (inside her yes; the 400 m steep figure goes to her).
VERDICT: gaps: none (PASS). Readers, the J0 release-versus-preview list, the done command and the tests are listed above.
