# Review of the T-5456 design (line variants)

Read only, nothing run. Sim paths are under `trainworld/sim/src/track/`. The plan-mode reminder asked for a plan file; I wrote none, since this is a read-only review.

**1. The finding is right, but end loops need more than lifting E9.**
- **Two laps (traced):** the router already routes a second lap for an end loop, barred from lap 0's directions but allowed on the stem (`net/cycle.rs:1117-1128`, `mirror_of` at 1159-1177). `line_runs_once` (`net/cycle.rs:45`) forces one lap. A loop set both ways runs both runs and halves its trains (`service.rs:471`, `app/src/game/types.ts:414`).
- **Not only E9 (traced):** about 15 other places assume an end loop has one run, and most are missing from S2's file list:
  - `net/edit.rs:384` empties run 1, and `net/cycle.rs:220,228` store no return path for lap 1.
  - `wasm/lines.rs:936`, `wasm/crossovers.rs:1787-1790,1818`, `wasm/platforms.rs:175,538,999,1299`, `wasm/turns.rs:617`.
  - `net/validate.rs:42,749,828`, `world/impact.rs:304,320`, `wasm/snapshot.rs:364,451`.
- **Unpicked end at a Terminal (traced):** capacity counts every platform track (`capacity.rs:691-697`); the map uses two (`app/src/map/terminalBays.ts:390-398`, `wasm/crossovers.rs:1833`). As the design says.
- **What an end loop has that a circle doesn't:**
  - **Stem:** both laps leave the first stop at the same second on the same track (`service/lattice.rs:601-602`). S3 fixes it; I'd move that offset into S2 so master never runs paired trains.
  - **Turn at the first stop:** capacity would count the two laps as one (`capacity.rs:798-802`); the design caught this. It missed the map: it assumes a train's next trip is on the other run (`terminalBays.ts:388`), and the second platform is built for run 0 only.
  - **Stops served twice:** the wait code treats the two laps on the stem as unrelated (`demand/kernel/search.rs:282-283`); S3 covers it. Not covered: on the stem both laps use the same platform the same way, so picked platforms must be shared between laps. The design never says how an exact end loop stores lap 1's stops. Suspected only: `span.rs` and the boarding queues also count each lap alone there.
  - **Capacity:** the stem and the first-stop turn carry the same trains as one way. Both ways adds no capacity and halves each direction around the loop. She should be told that in one sentence.

**2. Loops fit her reason; terminals partly go against it.**
- **Loops:** this plumbing already exists, and variants would never replace it.
- **Terminals:** she asked that terminal plumbing "should be reusable mostly" for branches. Only S1 is (60 of 285 minutes).
- **What variants undo later:** nothing, but S4 to S6 are not reused. All four cases cost about 4 hours more in total this way.
- **What it buys:** 0.5 in about half the work, and any train count on two platforms. The design admits the catch; the note to her should state it as that trade.

**3. The fault is real (traced).**
- A picked end gets one place (`capacity.rs:697`) at the full turn time (`upgrades.rs:59-61`).
- Every turn at a station goes into one resource keyed by station (`capacity.rs:793`), so two lines picked on different platforms add up in one place.
- The figure 15 follows from rule E7's 4 minutes; I did not trace the final sum in `push_res`.
- Every exact line ends on a picked platform, so two of them at one Terminal hit this today. S1 is worth landing whatever she picks.

**4. Three or more platforms by real route is bigger than sized.**
- Today's second platform is not routed. It is a walk over the geometry (`wasm/crossovers.rs:1854` on), two places per group, and a code that holds only "own or other" (`terminalBays.ts:390,435`); the shader slides the train sideways.
- Real routes to N platforms need a path in and out per platform, found again after every track edit, undo and load. They also need crossovers laid for them, a new "runs, but one platform is dead" state, and trains drawn on another path.
- That is a small variant inside the line, with the same derive-and-repair shape as the deleted parallel-tracks twin. I'd expect S4 and S5 at two to three times the 170 minutes.
- **On the edge:** storing the lit platforms once is right, but their paths are exactly what variants give for free.
- **Cheaper for 0.5, "all or one":** let an end be set to any platform, which is the unpicked rule already built, plus S1 and the advice. Picking a subset would wait. I did not check whether an exact line can hold an unpicked end.

**5. Missing items and sizes.**
- **Old saves (traced):** an end loop made in 0.5 by closing the stop list keeps Both ways without the player choosing it. `net/cycle.rs:186-203` sets the loop kind and never the way; only the turn tool sets One way (`wasm/route_search.rs:103`).
  - The flag cannot tell these from a real 0.4.7 Both ways, so counting them is no fix.
  - Rule needed: saves written by 0.5 load end loops as One way, older saves keep the setting, and new end loops start One way.
  - A failed lap 1 fails the whole line (`net/cycle.rs:1127`), so the load step belongs in S2 itself.
- **Not in S4:** copying a line to another game (`wasm/copy.rs`), and removing a lit platform's track.
- **Exact daily timetables** on a both-ways end loop also leave in pairs (`service/lattice.rs:572`).
- **Schematic:** I expect no change (same stations); not traced.
- **Simpler for loops, on the edge:** treat it as an ordinary there-and-back line whose way back is the other lap. That gives one set of trains and a stepper that moves by 1. She turned down trips in turn and live used two sets, so I'd keep the design's way, with one sentence saying why.
- **Sizes:** S2 is nearer 150 minutes than 85. The small way is 11 to 13 hours, not 8. Variants at 16 look light too (8 landings, about 80 files), so the order holds.

**6. Question 1 is right but needs the trade in it; question 2 is fine.**
- Two questions are missing and come first:
  - Does "several platforms" mean platforms of one station? This is in the design's doubts but not asked; if she means two joined stations, only variants do it.
  - Is "every platform or one" enough for 0.5, or must she pick which?
- I'd word the recommendation: "End loops both ways and the capacity fix now. Terminals the small way only if every-or-one is enough; if you need picked subsets or three or more platforms, that is close to variants and I'd build variants."

VERDICT: PASS WITH CHANGES - list the other one-run places and resize S2; settle where per-platform paths live or cut terminals to every-or-one for 0.5; replace "count the saves" with a load rule; add the two missing questions and the cost trade to her note.
