**T-8235 — Queens Plaza. Read-only review.** `trainworld/TASKS.md:394–396`

Paths below are relative to `.tw-trees/t8179b/trainworld/`, with `T/` standing for `sim/src/track/`.

### Simplicity first

The simplest model is one stored meeting position for each joined pair, with the continuing rail easing to it. Today the station push and the continuing rail's end adjustment independently determine that position, and the edit tries to recover which end follows from their geometry.

R9 requires joined rails to meet. R59 says the continuing track gives way at its end. R8 preserves earlier curves, R91 limits neighbouring changes, and R104 protects minimum radius. `docs/track-rules.md:43–45,51–52,59,66`

### (a) Why 3 m becomes 6 m

I decoded the supplied save directly, without running the game. `notes/T-8179.md:142–150,238–242`

- Both pieces have two tracks with base offsets +6 and +2 m. Node 1118 explicitly joins 387976→387978 and 387977→387979. `T/save/decode.rs:551–559,646–649,687–694`
- Queens Plaza stores **+3 m on both pieces**, both tracks. But 900 also stores a **−3 m entry ease** on both tracks. 949 has no such ease. `T/save/blocks/late.rs:80–102,198–228`
- These are separate, additive records. At the join, 949 draws at +9/+5 m and 900 at +6/+2 m. That accounts for the opening 3 m exactly. `T/drawn.rs:126–145,153–165`; `T/lateral.rs:323–325`
- The save is level 118. The old-join mend runs only below level 100. Stored spreads are accepted on load. `T/wasm/saves.rs:354–356`; `T/save.rs:492–494`; `T/world/load.rs:389–392`
- The spread walk compares **laid offsets without pushes**. The 3 m discrepancy says 900 holds its own shift, so the walk stops before it. `T/net/spread/way.rs:158–163,389–398,424–439`
- A connected end there stays open. Losing 900's +3 m push while retaining its −3 m ease explains the observed 6 m. This post-edit record change is a strong inference, pending the replay. `T/net/spread.rs:1580–1587`; `T/net/spread/parting.rs:115–118,151–154`
- The decisive omission is `meeting_pairs`: only joins already within **1 mm** enter the list. `stale_ends` therefore cannot make 900 follow. The existing 3 m fault disqualifies itself from correction. `T/ends.rs:21–24,286–310`; `T/world/ops.rs:454–467,500–503`
- I8 compares two samples **on the same rail of the same piece**. It never compares joined partners. The separate jump inside 938 disappears, correctly, while 1118 escapes. `T/invariants.rs:292–314`; `notes/T-8179.md:148–157`
- `places/` handles bundled line drawing from packed polylines and has no Network. It cannot own this fault. `T/places/mod.rs:1–6`

### (b) Why 180 → 200 is different

- Opening accepts yesterday's stored solution. Resizing solves afresh against today's stored pushes, faces and eases. The reverse edit uses the **180 m state** as its baseline. `T/net/spread.rs:457–469`; `T/world/ops.rs:408–418`; `T/net/spread/lanes.rs:556–579`
- Even the position chosen for lengthening reads which stored curves close at today's platform ends. `T/net/stations/shift.rs:190–216,235–244`
- The builder proved today's solution differs on 938. The save contains two −3 m pushes there, one stopping at 131.253 m. The shorter station replaces them with one. `notes/T-8179.md:148–157`
- `NoRoomToSpread` alone cannot identify the failing test. Candidates include clearance, incomplete span or ramp, insufficient closing room, and the inner track's curve limit. Both strip widths are tried. `T/net/spread.rs:1107–1114,1148–1159,1220–1225,1317–1349,1382–1386`; `T/net/spread/parting.rs:140–148`
- A neighbour whose push lies under the new platforms gives way and is solved again. Other neighbours retain protection. `T/net/spread/turns.rs:81–90`; `T/world/ops.rs:468–498`

### Scope and shortest proof

Both mechanisms are general. Any already-separated join can escape correction. Any station with stale pushes or changed end eases can face a different return solve. I cannot establish their frequency, the original offending edit, or that 1118 causes the refusal.

**One run:** load `artifacts/trainworld/scratch/t8190/saves/boston-3jez86gn.save` with cash, solve 200 without committing, then edit 1112 to 180 and back to 200. Print the anchor, pushes, end eases and joined offsets on 938/949/900 at each step, and the first failing condition with piece, key, available and required room on both width attempts. The initial solve distinguishes an already-invalid 200 m layout from damage introduced by shortening. `notes/T-8179.md:194–204`

The common ownership point is the stored join consumed by both actual and held station edits. Both currently reconstruct obligations from `meeting_pairs`. `T/net/spread/held.rs:339–350`; `T/ends.rs:286–310`

**On the edge** for the refusal: minimum-radius and clearance constraints are necessary. Whether a shared endpoint alone cures the refusal remains unproved.

VERDICT: FAIL - redo simpler: store the joined rail's meeting position and which end follows once, and solve station curves against that shared endpoint.
