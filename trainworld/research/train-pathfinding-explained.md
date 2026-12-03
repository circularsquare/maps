# How trains find their way, and why six things went wrong

This was written on 2026-12-03 for T-5410. I worked it out by reading the code only. I did not open or replay a game
(the task allowed no game runs), so the Tallinn save and the three screenshots are explained from what the code would
do with them. Where a cause depends on a detail of the save I could not see, it says so. The "Still open" section of
`notes/T-5410.md` lists the one test that would settle each of those.

## 1. How it works today

### 1.1 The map the router sees

- A **piece** is one drawn stretch of track between two nodes. It holds 1 to several **tracks** side by side. Each
  track has a **way**: one way (A to B, or B to A) or two-way. A new double track gets one track each way by the
  running side. Its tracks are 4 m apart unless the track tool's spacing setting changed that (up to 20 m).
- Each track has a **partner**, the track its return run uses. On a double, that is the other track. On two-way single
  track, it is the track itself. One-way single track has no partner.
- At every node the compile writes two tables:
  - **Moves** say which track a train arriving on one track may carry on into, on the far side of the node, running
    the way that track allows.
  - **Turn moves** say where a train may reverse. Since T-5049 these are **same-track only**: a train may reverse at a
    station or at a bare track end only if the track it is on also runs the other way. It does not jump to the
    neighbouring track. In practice **a train can reverse only on two-way track.** On a plain one-way double, no train
    can reverse anywhere until something makes a short stretch two-way.
- A **crossover** is a short single track joining two tracks of the **same piece**. Both the manual tool and the auto
  placer refuse to join two separate pieces. A crossover never reverses a train. It only moves a train to the
  neighbouring track while it keeps going the same way.

### 1.2 What a line stores

- **Run 0** (the forward run) stores its full path, entry by entry. **Run 1** (the return run) is either kept as
  stored or worked out each time: by default it is run 0's path run backwards on the partner tracks, or a separate
  route where one-way track forces one.
- A **simple** line stores a list of stations plus extras: one-way stops (`ones`), platform picks (`plats`/`picks`)
  and waypoints. An **exact** line also stores one exact stop list per run. Each entry names a station, the side the
  train arrives from, and which platform.
- A line is **broken** when `check_line` fails. It checks that run 0's path is legal entry by entry, that its stops
  fall on the path, and that a legal run 1 exists. **It never checks that run 0's last track and run 1's first track
  are joined by anything.** The turnaround at each end is not part of a line being valid.

### 1.3 The route search (one hop = from one stop to the next)

- It is a fastest-time search (Dijkstra) over (track, direction), using speed-limit running time. Reversing mid-run
  costs an extra **600 s** (`REVERSAL_SEARCH_S`). Reversing at a line's terminus costs nothing.
- Reversing is allowed only at a stop the line makes, or at a bare track end, and only through a turn move (so only
  on two-way track).
- **Simple mode** aims at a station. Where the station's platforms name their tracks, it prefers the platform the
  line's pick names, with a fallback penalty for arriving on another one.
- **Exact mode** (`find_hop_strict`, T-5244) must arrive at the stored side and platform, with no fallback. If the
  only legal way to arrive from that side is round a loop, it goes round the loop.

### 1.4 Forward and return runs

- Each run is routed hop by hop. Simple lines route run 0 and then work out run 1. Exact lines route run 0 and run 1
  separately, each from its own stored list, each starting fresh with "train arrived nowhere".
- Nothing routes the **turnaround** at a terminus. It is left to the turnback step below.

### 1.5 Auto-crossovers (two different machines)

1. **Turnback layer** (`run_line_turnbacks_core`). This runs only after a stop edit has already routed. It looks at
   each terminus or mid-run reversal where the train arrives on one track of a multi-track piece and leaves on
   another. It then reuses a suitable existing crossover or lays a new one, and sets the stretch where the train
   reverses to **two-way**. That two-way stretch is the part that actually lets the train reverse.
   - It reuses an existing crossover only if it is on the arrival side of the station, within 200 m of the platform
     end, and trailing. A facing crossover counts only for a non-Terminal station with no pinned platform or side.
     An existing "tail" turnaround or a crossover further away can also count.
   - If no crossover fits, it refuses the whole edit with "no room for crossovers". There are exceptions: the track
     is already two-way; the station already had no turnback before this edit (old saves are let off); or a train
     can turn somewhere further down the track.
   - It only runs when the **Auto-build crossovers** setting is on. That is on in the game but **off in unit tests**
     (`wasm.rs`).
2. **Route crossover planner** (`plan_crossovers_for_edit`, T-3975). This runs only when the strict route search
   finds **no** route at all. It searches again on a "relaxed" graph where a train may jump to a neighbouring track
   of the same piece for 600 s, places a real crossover where each jump happened, and checks the edit again. Mid-run
   reversals at stops and bare ends are also tried as jumps. **The turnaround at a terminus between run 0 and run 1
   is not**, because each run starts fresh.

### 1.6 Manual crossovers

A manual crossover is only track. It never sets a way. Lines do not move onto it by themselves (see 1.8). Only the
turnback layer, when it recognises it, adds the two-way stretch that makes it useful for turning.

### 1.7 One-way vs two-way, in one sentence

On one-way track, every reversal needs a crossover **and** a two-way stretch, which only the auto layer builds. On
two-way track, a train can reverse in place with nothing else.

### 1.8 Why lines end up broken instead of refused

Track edits never refuse because a line breaks. A line whose path runs over removed or changed track is "left broken,
not refused" (`reroute.rs check`). After every edit, a chain of follow-up passes runs: anchors follow their pieces,
spreads, rekeying, re-routing lines the way change broke, the exact-stop check, platform picks, picks following the
path, waypoints following the path, re-routing return runs, and shares. Any of them can quietly change or break
another line. Run 0 is **sticky**: new track never re-routes a running line ("new track elsewhere never moves it, as
for forward paths", `back_ops`). Only return runs near the edit are routed again. Removing a stop on an exact line
never refuses: if it can't route, it sets the path to empty and the line is broken (`commit_exact_removal`).

## 2. The six failures

### (a) Red Line 4 in tallinn-repro goes round a huge loop instead of using her crossover

These causes stack:

1. **Drawing the crossover does not move the line.** Run 0 is stored, and new track never triggers a new search. The
   crossover splits the pieces Line 4 runs on, and its path is then rekeyed onto the new pieces with the same shape.
   The loop stays until the line itself is edited.
2. **Even when re-routed, the crossover cannot be used to turn.** If her crossover joins the two tracks of a one-way
   double, using it to "go back" needs a reversal. Reversal needs a turn move, and turn moves exist only on two-way
   track. Her manual crossover makes nothing two-way. So the search has no legal short way, and the loop is the only
   legal route.
3. **Exact mode makes it worse.** Every stop must be reached on its stored side and platform. If the crossover would
   bring the train in from the wrong side, the strict search goes round the loop to arrive from the right side. It has
   no fallback.
4. **A detour that is legal always wins over a short way that needs a new crossover.** The crossover planner runs only
   when the strict search fails completely. Any legal loop, however long, means the planner never runs. Even a legal
   mid-run reversal costs 600 s, so a loop up to 10 minutes longer is still "faster".

I could not check which of 2 and 3 applies in the save (that needs the save loaded in a test). Cause 1 applies whatever
her crossover is like.

### (b) A double track 10 m or more apart refuses an island platform ("An island platform goes between two tracks.")

**Certain.** The island tool asks which tracks are "side by side" (`lanes_around`, `net/spread.rs`). It chains tracks
outward from the hovered one and **stops at any gap wider than 8.5 m** (`LANE_GAP_M`). That number was chosen for the
8 m gap between two pieces drawn beside each other. The track tool lets a double be laid up to 20 m apart
(`TRACK_PITCH_MAX_M`). At 10 m the chain stops after the first track, so the island tool sees one track and refuses
(`pick_plan`). This applies even inside one 2-track piece, because the spacing is read per track. In her screenshot
the two tracks also **diverge** under the platform. Separately, a neighbouring piece only counts as beside if it stays
within 1 m of the same offset across the whole platform length (`LANE_PARALLEL_M`), so a gap that widens refuses too.
The Y-wedge fallback only applies where a piece forks, not to two parallel tracks.

### (c) Adding one stop in exact mode adds several

**Certain mechanism.** An exact line has two ways to add a stop:

- The stop list's insert (`add_exact_stop_after`) adds exactly one entry.
- A **map click** on a platform (`platform_stop`, then `plan_add_platform`) runs the **simple-mode** pipeline:
  1. It picks the best place in the station list, routes, and settles one-way stops and picks.
  2. This path never touches the exact lists, so `run_line_turnbacks_core` sees them "unchanged" and **rebuilds both
     runs' exact lists from scratch** (`derive_exact_stops_for_data`). Run 1 is rebuilt from the automatic mirrored
     return run, so the new station shows up in run 0 and again in run 1.
  3. Any other station where the new route now stops (picks moved by "the path wins", one-way stations served by
     the other run) shows up too.
  4. Any hand-made return list is replaced by the mirror.

Earlier patches (T-5122 `preserve_exact_ends`, T-5348 `try_add_return_platform`, the new-duplicate guard) each cover
one case of this. None removes the cause, which is the rebuild.

### (d) Adding one stop breaks a line

Likely mechanisms, most likely first (confirm with a repro):

1. **The auto-turnback edits track in the same batch.** Adding a stop that becomes a terminus or a reversal lays a
   crossover and sets a stretch to two-way, which splits pieces. The follow-up passes then rekey and re-route return
   runs (`back_ops`) and move picks (`plat_ops`) for every line on that track. A line that can no longer be routed
   is left broken, not refused. The only guard (`guard_exact`) undoes the edit only when **the edited line itself is
   exact** and broken. A simple line, a share, or a different line can be left broken.
2. **Exact lists route each run separately.** An insert into one run leaves the other run alone, and nothing checks
   the two runs still meet at the ends (see 1.2). If an end changes, run 0 can end where run 1 doesn't start, and the
   next edit nearby can rebuild run 1 and fail.
3. The removal path already described (empty path instead of a refusal) is T-5407's ticket. It looks like "one click
   broke the line" when the click was meant as a move.

### (e) Line 16, a 2-track layout with 2 stations: after the auto-crossover was deleted it won't make one again, even after she drew one by hand (simple mode)

Line 16's tracks are a one-way double (the screenshot shows arrows). These causes combine:

1. **It can only turn with a crossover plus a two-way stretch** (1.1). Her manual crossover adds the first but never
   the second.
2. **Her crossover is used only if the turnback layer recognises it**: on the arrival side, within 200 m, trailing (or
   facing only at a non-Terminal station with no pinned platform or side). A crossover placed past the station, facing,
   or further away is ignored, as if it didn't exist.
3. **Then it tries to lay a new one and finds no room.** It can't go on a platform, needs 5 m clear of every split,
   and must fit within 200 m. Liivalaia's platform covers nearly all of the short track beyond it, and the deleted
   crossover's leftover split nodes cut up the stretch before it. So the layer returns "no room for crossovers".
   - On **one-way** track that refuses the edit.
   - The "already lacked a crossover" let-off covers only stations that were termini **before** this edit. Line 16
     had been cut to one stop (Hospidali), so Liivalaia is a new terminus and is not let off.
4. **If the plain route fails first, the planner can't help.** It plans run 0 (Hospidali to Liivalaia) and run 1
   (Liivalaia to Hospidali) separately. Each works on its own one-way track, so neither needs a jump. It returns
   "unreachable", and the click gives the plain "no route" refusal. The turnaround it actually needs is the one thing
   it never looks at.

The deletion itself didn't break Line 16: being valid never depended on the crossover (1.2), so deleting it left a
line no train could physically turn on.

### (f) The pink line works on a similar 2-track, 2-station layout with no crossovers at all

The pink tracks show no arrows, so they are **two-way**. On two-way track:

1. A train can reverse in place on the track it arrived on (same-track turn moves exist), so routing finds a legal
   turnaround.
2. When the turnback layer still wants a crossover (run 0 out on one track, run 1 back on the partner) and finds no
   room, it **does not refuse**, because the track is already two-way.
3. Validity never checks that run 0's end joins run 1's start (1.2). So the line is accepted although its trains go
   out on one track and come back on the other with nothing joining them. In effect the run switch at the terminus
   is a jump.

So pink and Line 16 differ only in the tracks' ways. That decides between "accepted with no crossovers" and "refused
even with a crossover", while nothing about the line is valid in either case.

## 3. What is tangled, and what to simplify before more patches

1. **Being valid and being able to turn are separate checks.** `check_line` accepts lines that can't physically turn.
   A separate post-step then lays crossovers. That step has its own on/off setting and four exemptions (already
   two-way, grandfathered old saves, a distant turnback, the setting itself). **Rule to adopt:** *a line is valid only
   if a train can run run 0, turn, run run 1 and turn again as one continuous cycle on real moves.* Put that in
   `check_line`. Then (e) and (f) behave the same way and broken means something real.
2. **Two route searches with different world models.** The strict search can't use candidate crossovers. The relaxed
   one runs only when the strict search fails, only jumps within one piece, and can't see the terminus turnaround.
   **Simplify:** one search, with candidate crossovers and candidate reversal stretches as ordinary edges, each
   costed by what it costs to build. Route the whole cycle as one, not two separate runs. That removes "a loop always
   beats a crossover" (a) and "unreachable although one crossover would do" (e).
3. **A turnback is an invisible pair of objects.** Reversing needs a crossover *plus* a two-way stretch, but only the
   auto layer knows to build both. Manual crossovers, deleting one, and old saves all leave half of it. **Simplify:**
   make the turnback one explicit object (a "turnback here" at a station end, with its crossover and stretch), or
   allow a reversal on any track at a stop the line makes and let crossovers be only track changes. Either way the
   player sees one thing and deletes one thing.
4. **Two stop models.** Simple lines use a station list plus `ones`, `plats`, `picks` and `vias`. Exact lines use one
   exact list per run. Map clicks on exact lines go through the simple pipeline and then rebuild the exact lists
   (c). **Simplify:** one stored model (an exact list per run) for every line. Simple mode is then just "the editor
   fills in side and platform for you". Every editing entry point edits that list and nothing else.
5. **Paths are stored, but some things re-route and some don't.** Run 0 never moves for new track, return runs near
   an edit are routed again, picks follow the path, and anchors follow pieces. **Simplify:** derive both runs from
   the stops on every edit that touches their track, or store both and never re-route. Today it is half of each, so
   (a) and (d) happen.
6. **The follow-up chain after an edit** has about 10 passes, and each can change lines that weren't edited. A failed
   line is broken rather than refused, except exact lines in one place. **Simplify:** one pass that works out the
   affected lines' cycles again and reports, in the same edit, every line it would break. The player then confirms
   or undoes it.
7. **"Side by side" means three different things.** It means same piece (crossovers, the relaxed search), within
   8.5 m (station templates), and within 1 m of parallel over the platform (also templates). The track tool can draw
   20 m apart. **Simplify:** one "corridor" idea (tracks of one piece, or pieces drawn as one bundle) used by stations,
   crossovers and routing alike. Set the gap limit from the spacing the tool allows.
8. **The tests run a different game.** Auto-crossovers default to off in unit tests and on in the game, so the tests
   seldom cover the shipped behaviour. Turn it on by default in tests and switch it off only where a test means to.
9. **Fixed 600 s penalties** for a reversal and for a jump between tracks mean "10 minutes" on a 2 km line and on a
   200 km line alike. Fine as tie-breaks, wrong as prices. With (2) they would become real costs.

Suggested order: 1 then 2 (fixes a, e, f), then 4 (fixes c), then 5 and 6 (fixes d), then 7 (fixes b). Item 7 has a
one-line fix that can go first: make the station gap limit follow the track spacing setting.
