I couldn't save the plan file because Write is disabled in this session, so the whole plan is below for the orchestrator to save as `trainworld/notes/T-5486-plan.md`. Nothing was run or edited.

---

# T-5486 plan: the proposer gets its own function and type (L1); route_runs goes in its own task (L2)

Read-only round (Opus, 2026-12-09), written against master 7e870d35c. T-5484 (all stages) and T-5532 have landed. Paths are under `trainworld/sim/src/track/` unless they start with `docs/` or `notes/`.

## Context
- **T-5486 as filed bundles two jobs.**
  - **(a) The proposer split.** `route_cycle(c, Option<&mut Candidates>)` (net/cycle.rs:933) is both the one router and the crossover proposer.
    - 13 production calls pass `None`.
    - Three pass `Some`: `lay_input` (wasm/turns.rs:238), `check_detour_offer` (wasm/detour.rs:96) and the last pass of `pick_best_runs` (wasm/platforms.rs:1008).
    - `Cycle.laid` (cycle.rs:331) is always empty on a plain route, but every reader can still see it.
  - **(b) `route_runs` goes** (wasm/platforms.rs:374-413). The T-5681 design ("Kept after the chain") added this to the Goal.
- **The Goal's "invoke proposer only after plain cycle search fails" is wrong under R30.**
  - R30 (docs/track-rules.md:124; her 12-05 call, DECISIONS.md:50) lays a crossover that makes the cycle more than 20 s faster even when existing track closes one.
  - So `lay_input` and the detour offer have to run the proposer after a successful plain search too.
  - Two doc lines say "only when no cycle exists": track-rules.md:41-42 and track-and-service.md:424-425. They are wrong today, and L1 fixes them.
- **"Remove auto-crossover logic from validators" is already done.** net/validate.rs and world/reroute.rs have no proposer calls.
- **The 12-06 refresh in notes/T-5486.md is dropped:** its hook trait, its structural grep (no `Candidate` in cycle.rs), its `net lines <= -10`, and passing the plain cycle to the proposer as its bound. Section 1 says why.

## 1. Simplest model and invariant
- **L1 model.** Routing and proposing become two functions with two return types:
  - `route_cycle(c) -> Option<Cycle>` searches existing track only, and `Cycle` has no `laid`.
  - `propose_cycle(c, &mut Candidates) -> Option<Proposal>` searches existing track plus the crossovers that could be laid. `Proposal { cycle: Cycle, laid: Vec<Candidate> }`.
  - Both are thin wrappers over the one A* (`route_cycle_in`).
- **Invariant:** *a plain route can't carry a crossover to lay. Every crossover laid or offered comes from a `Proposal`, and only the three crossover layers ask for one.* The type enforces this, so no grep or check is needed.
- **Why nothing simpler works.**
  - **A proposer that post-processes the plain result can't work.** When no plain cycle closes there is nothing to post-process, and a cycle that closes only through a new crossover mixes existing track and candidates inside one search. So the split can only be at the API.
  - **Keeping `laid` on `Cycle` under two function names** leaves the invariant to convention. Today 8 test asserts check that always-empty field.
- **Why not the 12-06 design.**
  - **Passing `lay_input`'s plain cycle as the proposer's bound changes what R30 lays.**
    - That plain route holds Auto stops on their platforms first (`held`, cycle.rs:936; prefs on).
    - The proposer's own plain pass runs with stops free and prefs off (cycle.rs:1033).
    - A held cycle can cost more than the free one, so as the bound it would let through a crossover that beats the held cycle but not the free one by 20 s.
    - So the proposer keeps its own plain pass, as today.
  - **The hook trait** only hides the A*'s candidate branches (:842-851, :854, `Label.cand`, `fixed`) and adds code. A child module (`#[path = "propose.rs"] mod propose;` inside cycle.rs) sees `Pass`'s private fields with no trait.
- **On the edge: Step B, moving the candidate code to net/propose.rs.**
  - It adds a file and about 15 lines and simplifies nothing on its own.
  - I'd keep it: her 12-05 line names `net/propose.rs`, and T-5834 (her click-to-drop request) extends this code.
  - Step A alone gives the invariant.
- **L2 model (the derive-and-repair part).** A line's stored path is only ever a cycle the one router found.
  - Today `route_runs` writes a stop-to-stop placeholder from the old hop router.
  - `lay_line` then repairs it: it lays turnbacks, and `write_cycle_runs` (turns.rs:287) rewrites the runs.
  - Instead, an edit that closes no cycle is sketched unrouted. `lay_line` lays crossovers from the runs (`CycleInput::line` reads runs, not the path) and then routes the line.

## 2. Landings
- **L1 = T-5486, the proposer split.** About 60-70 min (Step A alone about 45). Neon. Nothing a player sees changes.
  - **After T-5348 lands** (her 12-08 order, handoff.md:72). t5348 edits cycle.rs `next`/`search`/`cycle_cost`, cycle_tests.rs :266/:480 and stubturn_tests.rs `continuous`, next to L1's hunks (`into_cands` ends at :704, and `next`'s doc starts at :706).
  - **Side by side with T-5481 L1a:** net.rs :347-420 there against :1685 here.
  - **Side by side with T-5475:** platforms.rs :7/:985/:1008 here against :36-658 there; vias.rs :250/:255 against :150-151.
  - **With T-5685:** both touch `pick_best_runs`, one line here; the second to land rebases.
- **L2 = new task, route_runs goes.** About 110 min. Opus plan round, then Neon builds.
  - `{after: T-5486, T-5475, T-5685}`: it rewrites the `commit_line_in` branch that T-5475 restructures (:590-619), and pass 2, which T-5685 moves into `choose_runs`.
  - **Its plan settles:**
    1. `write_cycle_runs` routes an empty-path line when crossovers were laid (it bails at turns.rs:289 today).
    2. Terminal scissors before a path exists (`line_turns`, turns.rs:369-371).
    3. Removals keep the line running where the new end needs a turnback (`plan_removal_ops` :496-505, the Removal branch :538-570). The T-5681 design accepted "not running" here, but removing an end stop on double track is common.
    4. Pass 2 of `pick_best_runs` (:992-1002) goes.

## 3. Steps (L1)

**Step A: the API split, in place**
1. **net/cycle.rs**
   - `Cycle` (:325-333) drops `laid`. Add `Proposal { cycle, laid }`.
   - `search_one` (:1032), `route_one` (:1025) and `route_lap` (:1002) return `Proposal` in place of `Cycle`.
   - `route_cycle_in` (:945-978) returns `Option<Proposal>`. Lap 1 takes `p.laid` as `fixed` (:957), and :964 builds the joined `Proposal`.
   - The test-only `scans::note(RouteCycle)` moves from :934-935 to the top of `route_cycle_in`, so T-5813's counts stay the same.
   - `route_cycle(&self, c)`: `held` without `cands.is_none() &&`, then `route_cycle_in(c, None, CYCLE_SETTLE_MAX, held).map(|p| p.cycle)`.
   - `propose_cycle(&self, c, off)`: `route_cycle_in(c, Some(off), CYCLE_SETTLE_MAX, false)`. This is today's work exactly.
   - :180 and :186: drop `, None`. Update the doc comments at :1-2, :23-27 and :927-932.
2. **net.rs:1685:** re-export `Proposal`.
3. **wasm/turns.rs**
   - :229 `route_cycle(&runs)`.
   - :238 `let Some(p) = propose_cycle(&runs, &mut cands)`, :244 `p.laid.first()`, :257 `lay_candidate(c, &p, ..)`.
   - `lay_candidate` (:94) takes `&Proposal` (`cy.cycle.runs` at :95, `cy.laid` at :117).
   - :331 and :360: drop `, None`. Update the :12 import and the doc at :3-5.
4. **wasm/detour.rs**
   - :95 `route_cycle(..)`.
   - :96 `propose_cycle(&inp.runs(), &mut Candidates::default()).filter(|p| !p.laid.is_empty())`; :98 reads `best.cycle`.
   - :111: drop `, None`. Update the doc at :7-8.
5. **wasm/platforms.rs:** :985 drop `, None`; :1008 `propose_cycle`, reading `cy.cycle.cost_s`; update the doc at :970.
6. **wasm/vias.rs** :250 and :255, **world/impact.rs** :54 and :276: drop `, None`.

**Step B: candidate code to net/propose.rs (on the edge)**

7. New net/propose.rs, a child of `cycle` through `#[path = "propose.rs"] mod propose; pub use propose::{Candidate, Candidates, Proposal};`.
   - **Moved unchanged:**
     - `Candidate`/`collides`/`Candidates` (:292-323);
     - `recount` (:382-394, `pub(super)`);
     - `cands` (:566-618), `far_cand` (:620-682), `into_cands` (:684-704) and `with_cands` (:905-923);
     - the clash loop (:1046-1067), as `Pass::propose_on(&mut self, starts, off, ub) -> Option<Found>`;
     - `propose_cycle`.
   - **Stays in cycle.rs:** `NEW_XO_REUSE_MAX_M`, `CycleRuns.fresh`, `Pass.room`/`.fixed`, and the A*'s candidate branches. Step B doesn't touch `next`.

**Step C: tests (mechanical)**

8. **wasm/stubturn_tests.rs**
   - `cycle`/`cycle_back` (:35-44) lose `cands` and return `Option<Cycle>`.
   - New `propose` and `propose_back` return `Option<Proposal>`.
   - `continuous(net, cy, laid: &[Candidate])` (:48).
   - :336 becomes `propose_cycle`.
9. **Callers that passed `true` switch to `propose`:** cycle_tests.rs:67, :74, :92, :114, :149; balloon_tests.rs:91, :113, :126, :131, :132, :142, :169; stubturn_tests.rs:154, :187, :331; wrongway_tests.rs:38, :53, :76; turns_tests.rs:130.
10. **Drop the asserts that a plain route lays nothing:** cycle_tests.rs:64 and :283; balloon_tests.rs:103; stubturn_tests.rs:86, :115, :155; turns_tests.rs:329. Restate cycle_tests :69-71, :93-97 and :122-138 against `.cycle`.
11. **Drop `, None` only:** cycle_tests.rs:172, :208, :261, :380, :426, :478; cycle_tests.rs:209 and :211 (add `.map(|p| p.cycle)`); runs_tests.rs:657; save/tests.rs:2118, :2130; balloon_tests.rs:220, :285, :332, :361; turns_tests.rs:131, :328; impact_tests.rs:160.

**Step D: docs and notes**

12. **docs/track-rules.md**
    - :41-42 becomes: "A separate proposer runs after the plain search: it lays the crossovers the cheapest cycle needs where none closes on existing track, or one that makes it more than 20 s faster (`R30`)."
    - R30 Code: `net/propose.rs` `cands`.
    - D1 Code: `net/propose.rs` `propose_cycle`; `wasm/turns.rs` `lay_input`, `lay_turn`. Drop the `(target: T-5486)` entry.
13. **docs/track-and-service.md:424-425** becomes: "Automatic crossovers are laid only by the proposer: where no cycle closes on existing track (D1), or where one makes the cycle more than 20 s faster (R30)".
14. **notes/T-5486.md:** the Deletes block below, plus a pointer to notes/T-5486-plan.md.

## 4. Readers, from grep, with the owner after

**`route_cycle`** (one argument after L1). Owner: net/cycle.rs.
- **Production:** cycle.rs:180, :186; turns.rs:229, :331, :360; detour.rs:95, :111; platforms.rs:985; vias.rs:250, :255; impact.rs:54, :276.
- **Tests:** cycle_tests.rs:172, :208, :261, :380, :426, :478; runs_tests.rs:657; save/tests.rs:2118, :2130; balloon_tests.rs:220, :285, :332, :361; turns_tests.rs:131, :328; impact_tests.rs:160; stubturn_tests.rs:43.
- **Comments that stay true:** validate.rs:602, :605, :612; crossovers.rs:2315; track-rules.md R20 and R21.

**`propose_cycle`** (new). Owner: net/propose.rs.
- turns.rs:238; detour.rs:96; platforms.rs:1008.
- Tests: stubturn_tests.rs:43 (new helper), :336; wrongway_tests.rs:76; turns_tests.rs:130.

**`route_cycle_in`**. Owner: cycle.rs.
- Its two wrappers; cycle_tests.rs:209, :211. D3 (track-rules.md:111) names it and is unchanged.

**`Cycle`** (no `laid`). Owner: cycle.rs.
- **Built at** :964 and :1073 (these become `Proposal`).
- **Typed readers:** cycle.rs:1010; turns.rs:94 (becomes `&Proposal`) and :307 (plain); detour.rs:97; balloon_tests.rs:78; stubturn_tests.rs:35, :41, :48; cycle_tests.rs:104, :248.

**`.laid`** (moves to `Proposal`). Owner: net/propose.rs.
- **Production:** turns.rs:117, :244; detour.rs:96; cycle.rs:957, :964, :1049, :1073.
- **Tests:** cycle_tests.rs:64, :69-73, :93, :122, :134-138, :150, :283; balloon_tests.rs:92, :103, :114, :127, :170; stubturn_tests.rs:51, :86, :115, :155, :188, :332, :335, :337; turns_tests.rs:134, :136, :329; wrongway_tests.rs:39, :54, :77.
- **Not this field:** impact.rs `info.laid`, profile.rs `plan.laid`, bundle_ways.rs:226.

**`Candidate` / `Candidates`**. Owner: net/propose.rs.
- net.rs:1685; turns.rs:12, :94, :117, :218, :225, :235, :252-253, :259, :274; detour.rs:11, :96; platforms.rs:7, :1008.
- Tests: stubturn_tests.rs:5, :43, :335; wrongway_tests.rs:76; turns_tests.rs:130; cycle_tests.rs:188.
- Not this type: crossovers.rs:2404 (a method named `turns_only`).

**Moved functions, called from cycle.rs:** `recount` (:901, and cycle_tests.rs:190), `cands` (:726, :845), `into_cands` (:849), `with_cands` (:1048, :1062).

**`Pass` items the moved code reads** (stay private, visible to the child module): `net`, `c.turn_s`, `layers`, `k0`, `room`, `fixed`, `barred()`, `search()`, `Found`, `Layer`.

## 5. Deletes
```
## Deletes
net lines: <= 30
```
- **Nothing goes by name:** every moved name lives on in propose.rs. Never list `Candidate`, `Candidates`, `XO_TIE_S`, `turns_only` or `laid`.
- **What goes:**
  - `route_cycle`'s second argument (13 production and about 20 test calls);
  - `Cycle.laid`;
  - 8 tautology asserts;
  - the 12-06 hook trait and structural grep.
- **Net non-test lines come to about +25** (`Proposal`, the wrappers, the propose.rs header). The cap stops the move from growing.
  - The old -10 target needed the shared plain search, which changes R30.
- **Gate kind:** `--change refactor`.

## 6. What the player will see
Nothing. Stop edits, auto crossovers, the detour offer and "needs crossovers" clicks lay and offer what they did, because every search runs as before. The two doc lines now match the game: an auto crossover is also laid when it makes a round trip more than 20 s faster. No player text, no changelog item.

## 7. Edit time
**Ok, no change.**
- Each lay round still makes one held plain route and one proposal, as today.
- The scan note moves into `route_cycle_in`, so the counts stay the same.
- No whole-world scan in a loop over stops, pairs or lines; no cache skipped; no whole-save work per edit or preview.
- **Left out on purpose:** folding `lay_input`'s two plain passes into one. It needs one tie rule for both the held check and the R30 bound, and today they differ. Measure it with `edit_bench` before planning it as a rule change.

## 8. Derived state
None. `Candidates::disabled` lives for one `lay_input` call.

**Heads-up for T-5834:** stored player-dropped candidates would be keyed by piece id and span, which a split renumbers. Key them through T-5532's `TrackRemap` or by position.

## 9. Production files
- **Code:** net/cycle.rs, net/propose.rs (new), net.rs, wasm/turns.rs, wasm/detour.rs, wasm/platforms.rs, wasm/vias.rs, world/impact.rs.
- **Tests:** net/cycle_tests.rs, wasm/stubturn_tests.rs, wasm/balloon_tests.rs, wasm/wrongway_tests.rs, wasm/turns_tests.rs, runs_tests.rs, save/tests.rs, world/impact_tests.rs.
- **Docs and notes:** docs/track-rules.md (:41-42, R30, D1), docs/track-and-service.md (:424-425), notes/T-5486.md.
- **Untouched:** wasm/crossovers.rs, wasm/mend.rs, net/validate.rs, world/reroute.rs.

## 10. Done command, tests, fixtures
- **Commands** (Neon may run all of them):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`. No `--full`: nothing moves routes or capacity.
  - `node trainworld/checks/track-rules.mjs --enforce`
  - `node trainworld/checks/gates.mjs --change refactor --deletes trainworld/notes/T-5486.md`
  - No WASM build, no typecheck, no NYC figure diff, no benchmarks.
- **Must hold as they are:**
  - cycle_tests Tests 8 and 9, `t5415_tie_break_15s_25s`, `t5415_candidate_at_its_turn_end`, `t5415_tie_once_per_candidate`, `t5415_settle_cap_per_call`;
  - the turns, detour, stubturn, balloon, wrongway, mend and crossover tests;
  - scan_tests `edit_scans_real_nyc`.
  - If any number moves, stop and report it.
- **New tests:** none. The type is the check.
- **Fixtures:** split the helpers at stubturn_tests.rs:35-44 into plain and `propose` forms. cycle_tests' `fixture` and `tail_cycles` (:104-115) carry the R30 cases.
- **Budget:** the "Trip figures, sim" row, without `--full`.

## 11. Estimate and builder
- **Similar finished runs:** T-5669 60 min (refactor, +83/-52), T-5677 77 (refactor, +124/-143), T-5664 66 (delete), T-5680 38 (delete).
- **L1:** about +290/-265 production lines (mostly the move), all mechanical. **About 60-70 min.**
- **Builder:** Gemini Neon, with the usual review at Code written.
- **Safe stop:** land Step A with its tests, and file Step B as the rest.
- **L2:** about 110 min. Opus plan round, then Neon.

## Task text
**T-5486 (rewrite):**
- Title: The crossover proposer gets its own function and type
- Context: notes/T-5486-plan.md (L1). `route_cycle` loses its candidates argument and `Cycle` its `laid`. `propose_cycle` returns a `Proposal` and moves to net/propose.rs; its callers are `lay_input`, the detour offer and `pick_best_runs`. R30 stays, so the proposer also runs after a plain cycle closes; two doc lines are fixed. After T-5348. Neon, about 65 min.
- Goal: No plain route can carry a crossover to lay; every auto crossover comes from the one proposer

**New task (L2), track-simplify, P1, `{after:T-5486, T-5475, T-5685}`:**
- Title: Edits that close no cycle lay crossovers before routing
- Context: Landing 2 of notes/T-5486-plan.md. `route_runs` (platforms.rs:374) writes a stop-to-stop path from the old hop router that `lay_line` then repairs. It goes, along with the turnbacks-off pass of `pick_best_runs`. An unrouted line is laid for and routed by `lay_line`. The plan settles `write_cycle_runs` on an empty path, Terminal scissors before a path exists, and removals that keep running. Opus plan, then Neon, about 110 min.
- Goal: A line's stored path is only ever a cycle the one router found, and removing an end stop still leaves the line running where a turnback fits

**Re-point:** T-5687's Goal and T-5877's Context should name L2's new id in place of T-5486 for `route_runs`. T-5834 can be planned once L1 lands.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing; two doc lines corrected to match R30
gaps: route_runs (placeholder then repair) is L2, after T-5475 and T-5685; Step B's file move is on the edge (her 12-05 line names net/propose.rs); lay_input's two plain passes stay (folding them changes R30 outcomes); T-5834's stored dropped candidates will need the remap
