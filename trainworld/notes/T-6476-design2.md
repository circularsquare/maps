**For Anita, in plain words**

Both reports come from one habit in the code: your click is not kept as a fact. The game keeps "this joint, and as a hint this track", and later steps work out again which track you meant and where that track is.
Report 1 (the double went to the west track): a double needs two tracks and only one loose track was there, so one step treated your click as a branch too close to a platform. It moved the start about 5 m up the track that carries on from the joint, which is the west one.
Report 2 (the branch starts beside the track, then the track shifts and is cut): that single is drawn 2 to 3 m aside of where it is stored, pushed there by Nisu's island platform. The branch is placed against the stored position, and placing it makes the station lay its curve again. The part toward the station moves back to the stored position and the part beyond the branch stays pushed, so they no longer meet.
The ghost looked detached because it showed the branch where it would end up, without showing that your existing track would move to meet it.
Trains can most likely still run through the cut and onto the branch, because connections are stored apart from the drawing. It is drawn wrong.
The fix: the click is recorded once as "this track end, at this drawn spot". New track starts exactly there, no step may pick another track, and laying a branch never makes a station redo its curve. If that can't be done the draw is refused with a reason.
One choice for you is in section 8.

Nothing was run and neither save was opened. Both Nisu layouts are read from the four screenshots; one read of each save confirms them (what to read is in section 2).

Paths: `app/` is `trainworld/app/src/map/`, `sim/` is `trainworld/sim/src/track/`.

## 1. The mechanism, click to laid track

| Step | Where | The clicked track | Condition |
|---|---|---|---|
| Node hit | `app/trackSnap.ts:51-77` | keeps | nearest drawn track end within 12 px |
| Pick, 2+ tracks | `app/trackSnap.ts:441-500` `pointerJoin` | keeps or drops | no pick at one piece of exactly k tracks (487-495) or within 3 px with rails drawn as one (470, 484) |
| Pick, 1 track | `app/trackSnap.ts:311-376` `pickNodeTrack` | keeps or drops | no pick where only singles meet (344-359) or rails coincide (374) |
| Sent | `app/trackDraw.ts:282-296` | hint | node id plus optional `{piece, slot, s, slot2}`; no drawn position |
| Carry on or branch | `sim/wasm/draw.rs:993-1012`, `sim/net/conns.rs:652-678` | ignores | piece across has k tracks or fewer: whole piece taken, pick unread |
| Slide off platform | `sim/wasm/draw.rs:1041-1257` `branch_end` | overrides | plain two-piece joint (1049, 1194-1222), station node (1138: first port on the pointer's side), or a point within platform reach + 5 m |
| Near a piece end | `sim/wasm/draw.rs:1264`, `1308`; `sim/wasm/stroke.rs:523-531` | can move | within 5 m of a piece end |
| Where the start is | `sim/wasm/route.rs:1713-1818` `end_target_offs` | re-derives position | stored line without the station's push (`unpushed_at`, 1764-1772), plus a hold looked up apart (`even_hold`, `sim/net/spread/parting.rs:134-152`); then a ladder by track count (1786-1811) |
| Joining | `sim/wasm/route.rs:1878`, `2027`, `1902`; `sim/net/conns.rs:757-820` | re-derives | `bundle_pick` asked again; `bundle_widen` skips loose tracks (789); pairs by lateral nearest |
| Ends eased | `sim/ends.rs:199-285` `end_eases` | follows the join | in the stored frame, pushes left out (30-33) |
| Station curve re-laid | `sim/world/reroute.rs:98-101`, `sim/ends.rs:312-382`, `sim/net/spread/way.rs:94-132` | moves placed rail | new track joins a pushed track: a branch is treated like a carried-on extension and the station's pushes are worked out again |
| Ghost | `sim/wasm/draw.rs:158-240` | same calculation as the edit | draws only the new pieces from the trial edit (189-218) |

## 2. What goes wrong at Nisu (inferred)

**Report 1, the double.**
- Layout: the east track is a track of the two-track station piece, loose at its north end. The west track carries on through a plain two-piece joint into the double from the north.
- The app sends the east track correctly (`trackSnap.ts:471-474`).
- `joins_only_loose_tracks` asks for 2 tracks on a 2-track piece, gets both, and west has a partner, so it answers "not carrying on" (`draw.rs:1011`).
- The joint is plain and a platform is within reach + 5 m, so `branch_end` slides the start onto the north double, 5.1 m in (`draw.rs:1217-1240`).
- The pick now names another piece, and the same-count rule centres the new double on the north double (`route.rs:1786-1787`).
- Condition: tracks drawn > loose tracks at a joint of exactly two pieces, with a platform within reach + 5 m.
- To confirm in the first save: pieces, track counts and joins at Nisu's north joint.

**Report 2, the branch.**
- Layout: the single was drawn from Nisu's east loose end and carries the island's push, held along it to its loose end (R85). Its rail is drawn at stored line + push; its nodes sit on the stored line.
- Ghost: the branch's start is aimed at the stored line plus `even_hold`. The trial edit then re-lays the station's pushes, and the ghost draws the branch where that leaves it. The existing rail's move is not drawn, so the ghost starts beside the rail.
- Placing: the split slices the push onto both halves (`sim/lateral.rs:285-304`). The branch counts as "on a push" (`ends.rs:365-369`) and is added to the station's carried pieces (`reroute.rs:99-101`). The re-lay stops the main way at the fork and gives each arm its own profile (`way.rs:112-130`). Nothing makes the arms agree at the node.
- Result in the picture: the half toward the station closes to the stored line, the half beyond keeps the push, and the branch meets the first.
- Condition: a branch laid on a track that a station's push holds off its stored line.
- A stored offset alone (one track of a former double) is read the same by both sides and is not the cause, as far as the code shows.
- To confirm in the second save: `push_at` on that single at the new node, and the gap between the two halves' rails there.

**T-6452** did not cause this. For a start on track with the far end on open ground it takes the same path as before. The hold and the arms came with T-6394, T-6414, T-6433 and T-6443 (12-13 and 12-14, all in her build). I infer those exposed it; no git read here.

## 3. One fault or two

Two faults with one root. Report 1 is which track: identity worked out again per step. Report 2 is where the track is: three readers disagree (the drawn rail, the stored line plus a hold, the station's re-lay after the edit). My first design fixed only the first. It needs two additions, both in section 5: the anchor carries the drawn spot, and a branch never re-lays a station's pushes.

R8 and R59 permit today's re-lay ("or branches on its push"), which contradicts R3 as she states it. R8 loses that clause; R59 keeps "a branch may start on a station's curve".

## 4. Did the branch connect for trains

Most likely yes. `pair_route_ends` pairs the two halves slot to slot and the branch with the track across (`route.rs:1954-1965`), by end id, whatever the drawn offsets (R9). So it is drawn cut, and check I5 would list the gap once a line runs there. The 0.6 to 2 m gaps in T-6473's banner list on this save may be the same family; worth telling that agent.

## 5. The simplest model

**Invariant.** A draw that starts or ends on existing track lays a track whose end sits on the clicked track end where it is drawn (1 mm) and is joined to it, ghost and edit alike, and moves no placed rail. Otherwise it is refused with a reason.

- **Stored once per route end:** `Anchor {piece, track key, end or chainage, drawn x, y, heading}`, made at the top of `route_op_as` from the pick, which the app always sends. The drawn spot comes from the one rail reader (`track_pos_at`). Zoomed out with rails drawn as one, the one resolver picks by the route's side, once.
- **Start position** is the anchor's drawn spot. The new piece stores its own offset from there (R4).
- **Station pushes** change only in a station edit or a one-to-one carry-on from a loose end. A split slices them as they are. A branch reads them and never re-lays them.
- **A later station edit** re-aims the ends joined to its tracks in that same edit (the T-5880 step, kept).
- **Later steps decide only** where the other k-1 new tracks go. A k-track draw is k single draws: track 0 on the anchor, each other on the next free track end beside it in lateral order (R57, R66), and when none is left, section 8.
- **A slide off a platform** keeps the anchor's track, followed across joints by its stored partner, or refuses. A loose anchor is never a branch.
- **Deleted:**
  - `joins_only_loose_tracks`
  - the ladder and the `unpushed_at` + `even_hold` start in `end_target_offs`
  - `branched` joining `opened` (`reroute.rs:99-101`)
  - `carry_pick_across`'s lateral fallback, `link_pick`'s heading search
  - `bundle_pick`'s aim, lean and index windows when an anchor exists; `bundle_widen`'s loose filter
  - the no-pick branches in `pointerJoin` and `pickNodeTrack`, and the T-3190 block (`trackSnap.ts:80-97`)
- **On the edge:** the hold itself (R85, R86) exists because a far rail's place is stored line + a push derived by walking from the station. Storing each rail's own place at lay time would remove `even_hold`, `even_stop` and the carry. That is a larger redo than these two reports need, so it is not in this plan.

## 6. Why each earlier fix left it open

| Fix | Covered | Why not these |
|---|---|---|
| T-3190, T-5408, T-5185, T-5231 | app picking with one track | the 2-track path is `pointerJoin` |
| T-4067 | `link_pick` | one track drawn only |
| T-5400, T-6417 | start offset, ghost display | read the stored line, and run after the start has moved |
| T-5172 | pick sent | an optional hint |
| T-4674, T-5255, T-6189 | piece wider than drawn | nothing when it is not wider |
| T-6081 | loose node of several pieces | nothing at a two-sided joint |
| T-6115, T-6183, T-6197 | fewer tracks than loose ends | needs every track of the set loose |
| T-5401 | no placed rail moves | R3 exempts a station's own spread, and R8 let a branch trigger one |
| T-6394 to T-6397, T-6414, T-6433, T-6443, T-6452 | curve shape and holds | added the hold; a fork on held track untested |
| T-3709, T-4691 | a check; the station tool | not drawing |

Shared reason: each fix added one shape to one of the steps that work it out again.

VERDICT: FAIL - redo simpler: name the clicked track end and its drawn spot once and carry them; delete the re-derivations.

## 7. Every start or end on track

| Where | 1 track | 2 tracks | 4 tracks |
|---|---|---|---|
| Loose end, single piece | carries on | centred, both join | centred |
| Loose end, double, both loose | pointer's track | one to one | centred on the pair |
| One loose track beside a joined one | clicked track | **breaks** (report 1) | **breaks**: same slide; elsewhere the loose track is skipped (inferred) |
| Middle of a single | branch at click | branch | branch |
| Middle of track held aside by a station | **breaks** (report 2) | **breaks**, same path | **breaks**, same path |
| Middle of a double | picked track | one to one | centred |
| Middle of a quad | picked track | picked pair; **breaks** when slid onto another piece (`draw.rs:1059-1073`) | one to one |
| Dead-end station end | picked track | carries on | carries on or widens |
| Through station node | **breaks** with several pieces on one side (`draw.rs:1138`) | same | same |
| Under or near a platform | slides along its piece; **breaks** across a joint | same | same |
| Joint of several pieces | pick, else own side | loose node: around the named end; two-sided: pick unread (on the edge) | same |
| Tram street | same code (`streetReq`) | same breaks | same |
| Ending on track | same steps with the second pick | same | same |

## 8. No track for the second one to meet

The docs imply the answer: tracks are the unit (R1), new track starts at the clicked end (R5), and a wider end meets a narrower one in a fan (R13). A lone single's loose end already does this. It changes what she gets at a station end, so it is hers to confirm.

Ask Anita: When you draw a double from one loose track end and the track beside it is already joined, should both new tracks come from the track you clicked (as when that track stands alone), or should the second one branch off the neighbour? Recommended: both from the clicked track.

## 9. Landings

Two fixes, not one, on a shared `Anchor`. Four landings, about 220 to 260 agent minutes. Similar tasks ran 9 to 21 min for a plan and 6 to 27 min for a build, at +96 to +250 lines.

1. **Position, T-6478, first, about 60 to 75 min, Opus.** A moved rail is the worse fault and the smaller change. `Anchor` with its drawn spot in `wasm/route.rs` `route_op_as`, `route_end_targets`, `end_target_offs`; `world/reroute.rs:98-101`; `ends.rs` `opened_spreads`; R8's clause. Test part 1 and the branch fixture.
2. **Identity, T-6476, about 60 to 75 min, Opus.** `wasm/draw.rs` `branch_end`; `wasm/route.rs` `bundle_ends`, `pair_route_ends`, `link_ends`; `net/conns.rs` `bundle_pick`. Test part 2 and the double fixture.
3. **App, about 45 min, Sonnet.** `trackSnap.ts` always sends a pick; `trackDraw.ts` `joinReq`; the page-laid ghost from the drawn end (section 10).
4. **Deletions, about 60 min, Opus, full suite.**

- T-6472 (a station's spread in one place) works in `net/spread.rs` and `world/ops.rs`, which read what landing 1 changes. Run landing 1 before it; landings 2 and 3 can run beside it.
- T-6467 (crossovers in one place) can run beside landings 1 to 3: same file `wasm/route.rs`, other functions. Run landing 4 after it.

## 10. The slow ghost at a station's loose end

Yes. The page already holds the drawn rails, so it has the anchor's spot and heading. Once new track starts there and no station re-lay follows, the page's own ghost equals the worker's and need not wait for it.

## 11. Test

**One generated test, written after each fix**, in `sim/wasm/anchor_tests.rs`: `t6476_a_draw_on_track_joins_the_clicked_end_and_moves_nothing`.
- Cases: piece width 1 to 4; each end track loose or joined; with and without an island platform at the joint; the host plain, with a stored offset, or held by a station's push; click at a loose end and mid-piece; 1, 2 and 4 tracks drawn; pointer straight, 30 degrees left and right; as start and as end.
- Part 1: `assert_rails_kept` at 1 mm; a new track end within 1 mm of the anchor's `track_pos_at`; every pair of joined ends at the touched node drawn within 1 mm; the preview's start equals the laid start.
- Part 2: `joined_ends` of the clicked end holds a route track, or the draw is refused with an issue.

**Fixtures from her saves**, loaded as `wasm/mend_tests.rs` `t6141_her_tallinn_badges` loads her Tallinn save:
- `artifacts/trainworld/scratch/t6473/fetched/trainsworld-helsinki-day-121.save`: a double from Nisu's east loose end, pick on that track, to a point 90 m north-northeast.
- `artifacts/trainworld/scratch/t6478/fetched/trainsworld-helsinki-day-121-branch.save`: a single branch off the same held single 20 m further along, to open ground.

VERDICT: simplest
