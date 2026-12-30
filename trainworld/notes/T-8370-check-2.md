The state on the train's way is the right model, and it does remove the guard. The plan isn't ready though: the step table is wrong around both-ways track, and the no-way proof would refuse lines that turn on wrong-way track. I read the code and ran nothing. Paths are under `.tw-trees/t8370c/trainworld/sim/src/track/`.

VERDICT: simplest

**1. Simpler model:** none found.
- Four values are the minimum. Own and Turned must differ on both-ways track, and Shunted has its own exits (`net/steps.rs:69-76`, `:87`).
- rule: a train that crosses onto track against its way turns before it leaves, and one that turned there leaves before it turns again; exceptions: both-ways track. Keep that one, but rewrite it (faults A and B).

**Fault A: the table refuses an ordinary turn (rows 2 and 3).**
- Layout, going out from the platform:
  - R is a platform on both-ways track B.
  - V is a crossover on B.
  - W is one-way track, and X is the crossover the line uses on it.
  - R' is the next station, within 450 m of V.
- The train turns at R onto B, so row 2 says Own. It then runs B to W.
- With the guard gone, V's walk passes X and reaches R'. Its first one-way leg is W, so `stub_for_walk` (`stubturn.rs:370-371`, `:425`) stores `stub_w(B, W)`.
- Row 3 therefore says Crossed, and row 6 refuses X. Without V, the same run is Turned and allowed.
- So building V costs the line its turn, which is the opposite of the task's goal. Today's check accepts this path (`:648-652`).
- Anita's throat has this shape, with Astoria at -141, if its platform tracks are set both ways.
- **Fix:** every reversal gives Turned, which the train keeps along stub steps.
- **Same fault in row 5:** a Turned train that comes off wrong-way track onto both-ways track over a crossover step becomes Own. If the next step is another crossover's `stub_w`, it becomes Crossed and can't leave. Row 5 needs row 6's "where `q` runs both ways it stays".

**Fault B: a run between two crossovers still gets through (rows 6 and 8).**
- The train enters at Y onto one-way W against its way (Crossed), runs onto both-ways B (still Crossed), then leaves at a crossover on B.
- That last step is an ordinary move, so row 8 says Own and the run passes with no turn.
- The mirror also passes: on at the crossover on B as Own, then B to W as Turned, then out at X.
- On landing 6 a walk ended at the first crossover, so change 7 newly opens this wherever no station lies between.
- **Fix:** decide what a Crossed train may do on both-ways track. I would refuse a step onto a single and allow running straight on, since stored ways may do that today.

**Fault C: the state is lost at every stop, and `broken_hop` could then prove "no way" wrongly.**
- The plan says `broken_hop` and `cut_off.rs` "get the way through `At`". They don't, because `At` is rebuilt at each stop:
  - `net/cycle.rs:1112`
  - `net/opposed.rs:70`, `:159`, `:167` and `:183`
  - `net/cut_off.rs:111`
- These entries are arrivals, often on wrong-way track at a far turn.
- If the plan's "starts on wrong-way track starts Turned" is applied there, row 1 refuses the reversal. `broken_hop` then says there is no round trip, and the search gives up (`cycle.rs:1231-1235`).
- This only happens after 20,000 states, so on big networks and rarely in small tests.
- **Fix:** start such arrivals as both Crossed and Turned, or carry the way through the stop.

**Your five points**
1. **Step table:** FAIL.

   | Case | Result |
   |---|---|
   | Both-ways stretch inside a wrong-way one | wrong, faults A and B |
   | Junction between two crossovers | right on one-way track |
   | Drawn station between two crossovers | right on one-way track |
   | Turning twice | right, same as today |
   | A way that starts or ends on wrong-way track | right for a finished run |

   For the closing step, the plan must also say that the resulting way has to equal the one the start assumed. "Asks the function too" doesn't say that.
2. **Searches left out:** FAIL on fault C and `hop_way.rs`.
   - `opposed.rs` is in change 1, but its resets aren't mentioned.
   - `hop_way.rs:80-81` drops the state when it hands a both-ways track to `offer`, and `:227` starts again from `p` with none. Keying `turned` by way doesn't make it agree with the router there.
   - `order_table.rs`: the reason holds, since it only ranks orders and the router routes the result.
   - `wasm/detour.rs`: the outcome is fine, but the reason is misdescribed. `detour_place` (`:40-72`) follows an already found path to place the ring.
   - `aims.rs`: the reason holds, since it is a lower bound over undirected steps.
3. **Stored ways:** FAIL.
   - A refused way sets `line_broken` (`net/derive.rs:372`). The load repairs I read are for older save levels or particular faults, and I found none that reroutes a current-level line for this. It would stand still until edited.
   - The comparison can't rule this out. It runs after changes 1 to 3, before change 7 adds the walks that create fault A's `stub_w` entries.
   - It also covers only "the saves the branch has", and a clean count there says nothing about other players' saves.
   - **Fix:** compare again after change 7, on the 38 held saves. Also name what happens to a refused line, such as rerouting it on load.
4. **The five review faults**

   | Fault | Gone? | Test |
   |---|---|---|
   | 1, junction | yes on one-way track, open through fault B | named, but must be shown failing on f0e3d6ca9 |
   | 2, drawn station | yes on one-way track, open through fault B | named, same condition |
   | 3, Terminal on or off | yes | named, table compared before and after |
   | 4, unbuilt Terminal counted as built | yes, `turn_place` goes | none; needs a Terminal drawn on the end node of built track |
   | 5, empty tests | yes | a plain and a Terminal drawn station are both named |

5. **Cost:** see question 2 below. Four values are the smallest state.

**2.** edit time risk: the growth isn't bounded.
- `way` joins the `State` key, so labels also multiply on both-ways track, not only on wrong-way stretches as the plan says. Shunted labels no longer merge with the others either.
- Removing the guard adds table rows.
- The only check is `edit-work.mjs` after everything is built, with "over 2%, I decide". The plan must count rows and settled labels on the big save against master first, and name what is built instead if they are worse.

**3.** derived state: none. The way is worked out during each search or check and never stored. One function serves both, which is better than today. Removing the Terminal dependence also removes a refresh.

**4.** visible: as asked.

**5.** limits: one gap.
- The 2% rule compares with master, which is fine.
- The removed guard's purpose is named, but its replacement leaks (fault B). It needs a test that the both-ways neighbor of each allowed turn is still refused.
- No track rule row changes.

**6.** gaps:
- Faults A, B and C, the closing step and the `hop_way.rs` state.
- The tests name no existing test to extend or merge, and no rule row. The first plan says the count of tests no row names can only go down. `no_run_between_two_crossovers` and `t5415_stub_turn_arrival_side` in `wasm/stubturn_tests.rs` are the natural homes.
- No test has both-ways platform tracks. Add Anita's scene with them set both ways, a crossover on them, and Astoria at -141.
- The plan doesn't say whether the first plan's step 1 count (table rows, 10% limit) still applies.
- I ran nothing, so I haven't checked the done commands against the worker allowlist.

**Goals**
- The task's head tag names no goal. Its own goal, "No crossover ever costs a line its way back", is still untrue: fault A; held by T-8370.
- goal Track 3: true after this plan on one-way track, once fault C is fixed.
- goal Saves 1 further away: a stored way the new check refuses would stop its line on opening, and the count as ordered can't rule that out. T-8370 should close this by rerouting on load, or Anita is asked first.
- No other goal is further away.

**To pass**
1. Rewrite rows 2, 3, 5, 6 and 8 for both-ways track.
2. Say which way each search starts with at a stop.
3. Move the stored-way comparison after change 7 and onto the held saves.
4. Put the cost count first.
5. Name the tests' homes.

CHECK: FAIL
