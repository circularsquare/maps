# T-6080 design round 2: should automatic double track follow what it joins? (12-10)

**Pass 3 after her 12-10 answer:**

### For Anita

You're right that a one-way loop off a two-way double shouldn't cause conflicts. The idea of copying wasn't the
problem. The way the copying was built was. At a junction, the loop's end counted as joined to both tracks of the
double, so its one-way direction was pushed into both. The junction was also treated as if the double simply carried
on through it, so that push spread down the whole line. Your rule fixes this: a track copies the track it carries on
from when it carries on from that one track alone, and a switch or junction passes nothing on. The simplest place to
apply it is when you lay track. A double drawn off a double you made one way starts the same way. The two doubles split
off an A A B B quad start A A and B B, and each continues that way when you draw on from it. The direction arrows
under Advanced show the copied directions before you place, so you can change them. Track you've already laid never
changes direction by itself, so your saves and current layouts run as they do now, and all 28 failing tests pass
again. Single track is the one exception. It has never stored a direction; it works one out from what it joins after
every edit, and your existing single-track loops, bypasses and stubs depend on that, so it stays as it is. That
working-out already follows the same rule: it copies the track it joins. Three or more tracks also keep working out
their direction from what they connect to after you lay them, as today. Ending that is possible later but would change
how wide track you've already built reacts to edits, so it's your call, not part of this.

### 1. Why the one-way loop broke the double (from the failing tests)

- **Heathrow balloon** (balloon_tests `heathrow_with`): a double Hatton Cross, J1, J2, T23; a one-way single loop leaves at
  J1 and comes back at J2 through T4. The test builds raw track, so J1 and J2 have no per-track pairs, and a
  junction like that connects every end to every track across. Three things followed:
  - the loop's end at J1 counted as joined to **both** tracks of the double west of J1, so "trains leave J1 eastward on
    the loop" was a vote for both tracks to run east;
  - the unit tracer (`through`) carried each double track across J1 and J2 by its rank, so it treated the junctions as
    plain continuations. Hatton Cross to T23 became one unit per track, and both units got the loop's eastbound votes;
  - result: E E along the whole trunk. The two-way double turned one-way.
- **vias bypass** (`single_bypass_line`): the same shape, with a westbound single bypass between junctions ja and jb.
  Result: W W. oneleg, lanes and plats fall in the same group by the worker's report.
- **t4913, double off the middle of a quad**: the new double's ends are paired with both quad tracks next to it, so the
  one quad track the test set voted into both of the double's tracks.
- **Group 2, trackflip `scene`**: doubles W, X, M, Y, E, with a bypass paired to both tracks at the junctions X and Y.
  Reversing X to M's westbound track pairs it with both tracks across X (T-4949). That set track then voted through
  the junction into both tracks of W to X, and the same happened past Y.
- **Groups 3 and 4 are the other side of the same change.** A track that takes its way from connections says nothing to
  others; that is how the tracer avoids reading itself in circles. So once doubles took a way, they stopped giving one:
  - t4775: the single feeding a quad's new track from a double stopped feeding it;
  - t4993: a triple drawn off a double's end stopped copying the double.

So it was how the vote was built, not copying. There were three faults:
- an end met by several tracks (a junction with no pairs, or pairs to both tracks) voted into all of them;
- a junction counted as a continuation;
- a set track's way crossed a switch.

### 2. Her rule, stated once

**Invariant (continuation):** a track takes the way of the track it carries on from, where its end leads onto that one
track alone; an end that leads onto two or more tracks (a switch, a junction) takes nothing from them. A way passes
from a main track into a branch that leads only onto it, never from the branch back into the main.

There are two places to apply it.

**D. When laying (pick).**
- A new track's way is copied from the track it carries on from:
  - at the end you drew from;
  - else at the end you drew to;
  - else the running side's default.
- It is stored as its laid way. After that nothing works out a way for a double. The player's own Reverse or one-way
  setting already spreads along the track through plain joints to the next junction (`spread_ways`, `track_trace`), so
  a run you continue stays consistent when you change it later.
- Single track keeps `ways.rs` as is. 3+ keeps master's vote as is.

**E. Always on (a re-worked tracer for 2+).**
- A unit runs only through ends that lead onto each other alone.
- It takes votes only from unit ends that lead onto exactly one other track.
- A branch reads its main's worked-out way.

| Case | D (lay time) | E (always on) |
|---|---|---|
| Group 1 (16): loop, bypass, leg, quad branch | pass: the derive is master's | pass: junction ends lead onto 2+, nothing passes |
| Group 2 (7): reversed track past junctions | pass (master) | pass: W to X's ends at X lead onto 3 |
| Group 3 (2): single feeds a quad from a double | pass (master) | pass only with an ordering pass (the branch reads the double's worked-out way first) |
| Group 4 (1): triple drawn off a double, t4993 | pass (master) | pass only with the same ordering pass |
| Group 5 (2): fallback, pin | pass: neither exists | pass: neither needed |
| AA double, then draw on from it | A A (copied when laid) | A A |
| A A B B quad, doubles drawn off each pair, then continued | A A and B B, continued as A A and B B | the same |
| Her saves | run as now: nothing new is worked out | 3+ tracks stop taking votes through junctions and side singles, so they move: needs a load pin that keeps the old vote code for loading |
| A bypass deleted, so a junction becomes a plain joint | nothing moves | the automatic double beyond turns to match: rails moving for an automatic reason (precedence rank 2) |
| Cost | L1 as pass 2 (B, about 60 min, tree kept); L2 grows from about 75 to about 100 min (the pale arrows start as the copied ways) | about 150-200 min plus a review round: an ordering pass between singles, doubles and 3+, a load pin, and T-4775 test expectations to put to her |

**Pick: D.**
- It meets the rule for every count at the moment a track continues another, which is what she described.
- It keeps every existing layout running as it does now.
- It needs no new inference.

How it lands:
- **L1 (T-6082)** is pass 2's option B unchanged: the mark on every track; a double runs its way as laid; the tree is kept.
- **L2 (T-6080)** builds the copy:
  - `laid_tracks(n, pitch, ways)` gets, for each untouched arrow, the way (`slot_ways`) of the track that slot joins
    one to one (the `bundle_pick` / joint pairs at the end drawn from, else the end drawn to), turned to the new
    piece's a-to-b sense, else `default_way`;
  - the arrows show those ways pale before placing, and the price follows them (a continued A A double costs 1.2, as
    an A A double does);
  - where both ends join and disagree, the end drawn from wins and the far joint shows the converging badge (T-6081).
- **Test for L2**: a double drawn on from an A A double lays A A, automatic; two doubles drawn off an A A B B quad's
  pairs lay A A and B B.
- **Risk**: an existing test that draws a double off a reversed double and expects the default. If one shows up, that
  is this rule's intended change; the worker stops and asks.

### 3. What forces an exception

- **Single track, only.** It stores no way (its save format), and it is worked out from its joins after every edit.
  Her saved single-track layouts depend on that:
  - one-way loops and legs that follow the double they join;
  - a station at a dead end making a stub two-way;
  - a single re-pointed when the double it joins is reversed.

  Storing a single's way at laying would change how those react to her next edit. Its working-out already follows
  the invariant in substance: an end joined to one track takes that track's way. One difference: an unpaired junction
  says "both ways", where the invariant says "nothing". So singles differ in timing, after every edit instead of at
  laying, not in the rule.
- **3+ re-voting is not forced.** It is today's behaviour, and D leaves it. Dropping it would make every count above
  one behave alike after laying. It needs a load step that runs the old vote once and stores the result, and it
  changes T-4775's tested behaviour (a single linked later turns a quad track). That is a separate landing and her call.

---

(Pass 2 follows.)

## For Anita

Today a double track always runs one track each way unless you reverse a track yourself, and a track you reversed can
still be flipped back by an exact-stops click. The plan was to give every track a "set by you" or "automatic" mark and
to let automatic double track take its directions from whatever it joins, the way wider track already does. The build
showed that the second half breaks ordinary layouts. A one-way loop, bypass or balloon off a two-way double turns the
whole double one way. Reversing one track of a double between two junctions spreads into the doubles beyond those
junctions. 28 tests fail this way, and fixing them would mean several new special cases. My pick: keep the mark on
every track, but an automatic double keeps running one each way, as it does now. What you'd see: every double track
is either yours or automatic (the Direction view will draw automatic ones paler). A double track you reversed can no
longer be flipped by an exact-stops click. An exact-stops click that flips an automatic track makes it yours, so later
edits can't undo it. Shift right click turns a double track back to automatic, which means one each way again. What
you give up compared with the first plan: a new double drawn off a double you made run both tracks the same way
starts one each way at the join, as it does today. You can set that when placing track: the per-track arrows (the
second half of this work) let you lay it that way. Your saves load exactly as they run now.

## Options

| | A. Keep the tree, doubles vote | B. Keep the tree, doubles keep their laid way (pick) | C. Restart from master with B |
|---|---|---|---|
| Mark per track | set or automatic, every count | same | same |
| Automatic single | from its two ends (unchanged) | same | same |
| Automatic double | voted from connections, else laid | **its way as laid: one each way unless something lays it otherwise** (master's rule) | same as B |
| Automatic 3+ | voted, else a new whole-unit fallback | voted, else each piece as laid (master, no fallback) | same as B |
| Of the 28 failures | 0 fixed as is; each group needs a new rule (below) | all 28 should go: the derive is master's for every network | same as B |
| Old saves | `old_run` snapshot, extra derive, pin loop | doubles off their default load as set; nothing else moves, no pin beyond master's | same as B |
| Cost | 4-5 new rules plus a review round, about 150-200 min, outcome uncertain | **about 60 min, one Neon continuation, one landing** | about 85 min (save code and tests redone) |

Not picked, for the record:
- **Doubles follow only multi-track pieces joined end to end** (not singles or branches): keeps "A A continues A A" but
  still fails the set-quad cases in group 1 and all of group 2, and adds a second voting rule.
- **No flag on doubles, the stored way is the mark** (as on single track): about 20 lines less than B, but the tree
  already has B's save code, reviewed as sound, and it would lose "set at its default way" (right-click twice in the
  Direction view would go pale).
- **3+ stops voting too** (automatic = laid at every count above one): the most uniform, but reverses her T-4758 call
  ("a drawn bundle takes its directions from what connects to it") and moves 3+ tracks in her saves. Not proposed.

## Why B is the simplest model that makes the failures disappear

- **What the 28 have in common.** Groups 1-4 all exist because a double became a voter-and-voted unit (`takes_way`
  n >= 2). Group 5 is the two pieces added to manage that: the whole-unit fallback (overtake test) and the `old_run`
  pin (level-12 Part B). Remove the cause and both repairs go with it.
- **Why voting doubles is the wrong shape, not just under-tuned.** Voting infers intent from geometry. On a double that
  inference is wrong in the commonest layouts: one-way singles branch off two-way doubles in both directions (bypasses,
  passing loops, balloon loops, one-leg junctions), and a double's two tracks are meant to differ. The voter can't
  tell "this single is a westbound bypass" from "this double should run west". Every fix (ignore votes that make a
  double's tracks agree, vote only through one-to-one joins, iterate singles and bundles to a fixed point for group 3,
  carry units across a 2-to-3 split for group 4) is a new branch with its own failure cases, against her 12-03 rule.
- **Precedence.** Rank 2 ("existing things staying put") outranks rank 3 (automatic choice). A double turning because
  something was joined to it is existing rails moving for an automatic reason. Under B an automatic double moves only
  when a player act moves it.
- **Single unit.** Every track still carries its own mark and every act works on one track. The count still decides what
  "automatic" means for a double (one each way), which is today's behaviour; the gain her ack named that B keeps is the
  mark, the exact-click fix and the arrows. What B drops is the plan's "new double takes its directions from the track
  it joins" (changelog item `t6082-2`).
- **Invariant after B (I-R55b).** No edit except a player act changes a set track's way, at any count. An automatic
  double runs its way as laid, and only `set_slot_way` (a player act, which also sets it), Add/Remove a track, a running
  side switch or a load writes that way. The derive (`ways.rs`, `bundle_ways.rs`) is master's: the `set` flag on a
  double is read only by `place_flexible`, `set_way_tracks`, encode, decode and `corridor.rs#alike_across`.

## The 28, by group, under B

| Group | Tests | Cause | Under B |
|---|---|---|---|
| 1. One-way single or set quad votes a double's other track around | 16: vias x6, balloon x3, oneleg x2, lanes x2, plats x1, conns t4913 x2 | double `takes_way` | gone: doubles don't take a way (master) |
| 2. Reversed double track votes across junctions | 7: trackflip x5, trackpaths t4033, exact t5249 | neighbours' doubles `takes_way` | gone (master) |
| 3. Single Link-joined double to quad skipped in Pass 1 | 2: bundle_ways t4775, t4980 | `link_vote` skips `takes_way` doubles | gone: the double votes by its laid way again |
| 4. Double doesn't vote at a 2-to-3 split | 1: conns t4993 | `says` skips `takes_way` doubles | gone (master) |
| 5a. Fallback joins two unset 3-track pieces | 1: overtake joint_station | the new fallback | gone with the fallback |
| 5b. Pin loop pins the long quad too | 1: t6080 level-12 Part B | `old_run` pin | Part B goes: nothing moves on load |

Residual risk: a test where an exact-stops click flips a double track and a later click expects to flip it again now
finds it set. None of the 28 is attributed to that, and the kept parts already ran in the 1,757 that passed. If one
shows up it is the intended R55 change; the worker stops and asks (trainworld/CLAUDE.md).

## Worker brief, from the current tree (keep the tree)

- **Back to master, whole files:** `bundle_ways.rs`, `compile.rs`, `ways.rs`. Then one edit in `bundle_ways.rs`:
  `auto_way_of` for n == 2 returns `default_way(2, slot, rh)` (what a released double runs), so `set_way_tracks`
  lists a reversed double. n == 1 stays as master (T-6069 adds its own read).
- **decode.rs:** the load call back to master's (`pin_old_bundle_ways()` below `SET_BODY_LEVEL`). Keep the level-13 set
  read and the rule that a level-11/12 double track whose way is not `default_way` loads as set.
- **Keep as the tree has them:** `tracks.rs` (set on 2+, `repair` clears n < 2, `set_slot_way` sets, `set_slot_way_auto`
  gone, `widened` as master), `platforms.rs` (`place_flexible`, the flip through `set_slot_way`), `snapshot.rs` (2+),
  save.rs / encode.rs (level 13, `encode_level12`), `save-levels/T-6080.level`, the t4775 rename.
- **save.rs level-13 comment:** "a double's tracks also carry `SET_BIT`; below it a double whose way is not its default
  loads as set" (no pin).
- **`TrackRec::set` doc:** set on 2+: `way` is what it runs and only a player act changes it. Unset: a double runs its
  way as laid, a 3+ track takes its way from connections (`bundle_ways.rs`). A single holds none; its mark is `way != 0`.
- **Tests:**
  - delete `t6080_double_takes_its_way_from_connections` (the behaviour is dropped);
  - `t6080_exact_flip_sets_the_track`: keep the first half; drop "a single then linked to its end leaves its way"
    (nothing can move a double now);
  - `t6080_reversed_double_keeps_its_way`: as the first design round restated it (both tracks swapped);
  - `t6080_a_level12_save_runs_as_it_did`: Part A only, restated: a level-12 double with one track reversed (way off its
    default) and singles at both ends; after `encode_level12` and a load, that track is set, the other is not, and
    `all_ways` and each single's `edge_way` equal literals. Parts B and C go.
- **Docs:** R55 row: "Each track at any count is set by the player, keeping its direction until she changes it, or
  automatic: single track takes its direction from its two ends, a double runs one track each way on the running side,
  and a track of 3+ takes it from what it connects to." track-and-service.md 6.1 and wiki/read/tracks.md: restore the
  double's own rule. DECISIONS under T-4758: "an explicit pick wins at any count (R55); automatic doubles keep the
  running side's ways (T-6080 design 2)".
- **Changelog:** drop `t6082-2`; keep `t6082-1` (`--fix`, exact stops no longer flip double track you set).
- **Then:** rebase onto T-6099, `agent_cargo.py test --full`, the save checks, gates.

Minutes, one Neon worker: reverts and the two small edits about 15, tests about 15, docs and changelog about 10,
rebase plus full suite, save checks and gates about 20. **About 60 min**, one landing. The plan's edit_bench run is no
longer owed: the derive does master's work.

## What changes elsewhere

- **The plan (T-6080-plan.md):** its "What the player will see" L1 loses "new double track takes its directions from
  the track it joins". L2 is unchanged in code; its line "pale ones follow what they join" reads "pale doubles run one
  each way, pale wider tracks follow what they join".
- **T-6081:** its check put the whole-unit fallback in L1. It now leaves L1. It only matters for all-3+ units, so
  T-6081's rejoin plan decides whether it needs it, with its own pin.
- **T-6094:** its note says count-voted ways may be the cause and T-6082 removes them. Under B T-6082 changes no
  voting, so re-check it on her Helsinki save after T-5684 instead.
- **T-6069:** reads `set` on 2+ and `way != 0` on single track, as planned; for an automatic double the pale arrow shows
  the running side's default.
