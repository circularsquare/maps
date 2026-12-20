# T-6532 plan: no rider pays more than a set limit (landing 3 of notes/T-6525-plan.md)

**Call made mid-build, 12-20 12:22 (orchestrator, answering t6532's question 1):** Yes to both. Run the NYC probe only; the four standing checks run at landing (CLAUDE.md budget table: no standing checks in your tree). Edit only the fare paragraph of docs/track-and-service.md, and add your changelog item with changelog.py in your own tree. Question: "T-6532 approved plan names four standing browser checks in addition to one NYC probe, while launch budget says 1 game run and no measuring beyond it. I would run the NYC probe only and leave those four to landing unless you want all four here. Also plan touches docs/track-and-service.md and changelog/next.json shared with t6566, I would edit only the fare paragraph and add via changelog.py in my own tree. OK?"

**Call made mid-build, 12-20 12:36 (orchestrator, answering t6532's question 2):** Yes: reload with --timeout 170, then a second play.mjs do 'wait.final()' call if it needs longer. No need to ask about the tool's own suggested form. Question: "play.mjs reload trainworld/T-007-real-nyc.save --timeout 240 returned --timeout 240 is over 170 s, wait again in a second call. For the required NYC probe I would use its suggested shorter timeout 170 for reload and a second play.mjs do wait.final call as needed. OK?"

**Call made mid-build, 12-20 12:40 (orchestrator, answering t6532's question 3):** Start it yourself; that is allowed and expected: node trainworld/checks/play.mjs start trainworld/T-007-real-nyc.save --port 6199 --timeout 170 (from your tree, your own Vite on 6199 running), then play.mjs do 'wait.final()' if it needs longer. If it vanishes again, run play.mjs status and say in your report what it showed (it may have hit the 30-minute idle stop or run out of memory on NYC); don't retry more than once. Question: "Hosted :6199 game disappeared after real NYC reload and first wait.final, locator for money tab timed out, play.mjs status now shows only t7283. Can you reopen my hosted game with the NYC save so I can finish the required single probe, or advise another allowed way? I will not start it myself."

**Call made mid-build, 12-20 12:40 (orchestrator, answering t6532's question 4):** You're right, my mistake. Report now with the NYC probe as the one thing left, and say what play.mjs status showed when the game vanished. I'll resume you with the NYC game reopened by the runner. Question: "My Astra launch explicitly says use only play.mjs do sim edits reload status, do not run play.mjs start, a process you start in a tool call ends with the call. Could you restart the hosted game externally for this reason or should I report the game probe left?"

**Revised 12-20 after Neon's check (notes/T-6532-check.md, PASS WITH FIXES): all gaps folded in (items 3, 5, 6, 9, 12,
Files, Tests, Done command).**

Planned 2026-12-20 against master a99ec170e, after T-6525 (1c0a45682) and T-6531 (444369654) landed. Read only; nothing run.
Follows the 12-14 settlement at the top of notes/T-6525-plan.md: the limit is $500 plus $5 per km on the whole trip; when it is
lower, the base and the per km part are both scaled by limit / fare; the base's cut goes in `base_x`, the per km part's in
`fare_x`; transfer fares stay outside; no line for it on the fare graph. One change from that plan: it asked the builder to
print an "on" flag on five saves. Here the proof is the orchestrator's NYC (and Asia) figure diff at landing, which must show
no change at all. That is a stronger check and needs no new probe.

## Simplest model and invariant
**Invariant: a trip pays min(F, $500 + $5 x its fare km), where F is its base plus its per km part (multiples, curve and
fare zones included, transfer fares not). When held, both parts are scaled by limit / F. Route cost, mode choice, the
income extras and the trip panels all get that factor from one function, `FareCurve::held`. The limit is on only on a
graph where some fare could pass it; off, every figure is master's to the bit.**
- The two numbers live once, `FARE_LIMIT` in app/src/game/fareCurve.ts (US$ as charged, like `FARE_MAX`). The app sends
  them to the sim (`set_fare_limit`), the note reads them, and nothing stores a copy.
- The sim already puts a whole trip's fare together per station pair in the places the curve extra lives (route cost,
  `fare_col`, the two assignment walks, the trip panel). The limit goes in at exactly those places, beside the curve.
- **Why nothing simpler works:** holding only income in the app leaves riders weighing the unheld fare; holding per ride
  or line lets a trip that changes lines pay several limits; clamping the curve's points misses the line, kind, stop and
  base multiples applied after it; and without the "could any fare pass" check every ordinary game pays one more km
  pass per destination.
- Track rules: none touched. 0 rows added, 0 removed.

## Changes
**Sim (paths under trainworld/sim/src/demand/)**
1. **kernel/search.rs `FareCurve`** gets `limit`: None, or the limit's base and rate in perceived minutes.
   - `FareCurve::held(base, rest, km)` returns the factor: 1 when off or F <= limit, else limit / F.
   - `SkimKey` already compares the whole `FareCurve`, so cached skims follow the limit with no new field.
2. **api/fares.rs `put_fares`** takes the limit in US$ and converts it at `fare_w`, as `set_transfer_fare` does. After
   the multiples are set, a helper `limit_on` turns it on when the graph has fare zones, or when at 0 km, at each curve
   point up to the graph's total fare km (sum of `hop_km`), or at that total, this bound passes the limit: the base x
   the highest `st_base_at` x the highest `rn_base_mul`, plus the highest `rn_fare_mul` x the curve's part above the
   base. Where on, it fills `fare_curve.base`, `rate` and `g.rn_km` as a bent curve does.
3. **Setters `set_fare_limit(usd, usd_per_km)`** beside each `set_transfer_fare` (api/setup.rs, everyday.rs through its
   engine, intercity/exports.rs), invalidating periods the same way; fields on `DemandApi` (api.rs, plus its struct
   literal in api/readers.rs) and `IntercityApi` (intercity/api.rs). Unset is off, so tests that don't call it are untouched. All five `put_fares` callers pass it.
4. **Route cost, kernel/search.rs `DestSearch::run_by`.** With the limit on, work out `km` and `kmw` (and `mb` where
   `based`) whatever the curve, as `bent` does now.
   - Per start station: base = `curve.base` x `base_pair` x mb. Rest = `curve.rate` x kmw + the curve or zone extra
     already in `x` (zones: `zw.extra`, not the transfer-free part).
   - Subtract (1 - held) x (base + rest) from both `col` and `ent`.
5. **Income spread.** New `board_cut` (kernel/search.rs) takes the same per start station parts and spreads their cuts,
   negative, through `board_extra_in`: the per km cut onto `rn_fare_x` with hops `rn_kmw` and **`kmw` as the km slice**
   (else hops `rn_km` and `km`), so `board_extra_in` divides by the same km it spreads by and its `!(km[src] > 0)` guard
   skips a trip on 0x lines only (check gap 1: cut x km / kmw is 0/0 = NaN there); the base cut onto `rn_base_x` by
   `rn_km` and `km`, as `board_base` does. Callers:
   kernel/assign.rs `DestAssign::walk` and everyday.rs `assign_lanes`, whose gate `bent || based` gains `|| limited`,
   plus one `trip_km_on(rn_kmw)` pass when weighed.
6. **intercity/setup.rs `fare_col`** (takes `&self`, no `Params`): keep each start station's km before the column is
   overwritten. Subtract the cut from `col` with F = col + `g.fare_curve.base` (set whenever the limit is on), skipping
   `i == dst`, so the income-group weighing (`FareX`) sees the held fare.
7. **trip.rs `routes`**: after the base multiples, for each route with the limit on, F = `curve.base` x its `base_mul` +
   the sum of its ride legs' `fare`, at the route's km. Scale every leg's `fare` and the route's `base_mul` by the factor.
   TripInspector and MarketTrip read both through trip.ts `baseFareOf` and the legs, so they need no edit.
8. Doc comments: `base_extra` (api/solve.rs, everyday.rs, intercity/exports.rs) and `fare_extra` now also carry the limit's cut.

**App**
9. **game/fareCurve.ts**: `FARE_LIMIT = { base: 500, perKm: 5 }`. Also `passesLimit(nodes, baseMul, restMul = baseMul)`:
   whether the base x baseMul plus the part above the base x restMul goes over the limit at any node's km or at `MAX_KM`
   (both are straight lines between nodes, so those points decide). Kind multiples (high speed, bus, BRT, ferry) scale
   only the part above the base, a line's own multiple both.
10. **workers/demandWorkerTools.ts `setUpPops`**: `p.set_fare_limit(FARE_LIMIT.base, FARE_LIMIT.perKm)` for every
   population, after `set_fare_weight`.
11. **game/moneyRules.ts `baseTrips`**: the base extra (`extra`, from `baseX`) joins the pool whatever the line multiples are.
   Drop the `own.some(m => m !== 1)` gate. With every own multiple at 1, the rescaled weights are the same sums in the same
   order, so ordinary figures don't move.
12. **The note**, one string, under the fare rows. It shows only when the fares shown can pass the limit:
   - ui/MoneyTab.tsx `MoneyTab` and ui/AdvancedFares.tsx (the panel's place): `passesLimit(charged nodes, 1)`.
   - ui/inspector/LineMoney.tsx `LineFare` (the fare rows): `passesLimit(curve x its stops' highest scale, own, own x kind)`.
13. **Docs**:
   - docs/track-and-service.md "Fares and the ledgers": one sentence on the limit, after the multiples.
   - wiki/fares.md and wiki/read/fares.md: one short paragraph (draft below).
   - DECISIONS.md, Fares: the limit and the approximations below.
   - Changelog: one item (`tools/changelog.py add`, area fares).

**Approximations for DECISIONS:** held on each pair's expected fare and km over its strategy, as the curve extra is
(where riders split, one branch pays a little over, another under; the trip panel holds each route exactly); route
choice between lines sees the unheld rate, as with the curve; a ferry fan's choice cost adds held parts (fans are taken
only where they beat the held direct route); under fare zones a line's share of the per km cut goes by weighted km;
the fare drag preview and profit note don't know the limit; fare zones turn the limit on without the bound.

## What the player will see
Nothing in an ordinary game. When a fare as set could pass $500 plus $5 per km, the note shows under the fares in the
Money tab, Advanced fares and that line's panel. Trips past the limit pay the limit: the trip panel shows the held fare
and its base, riders weigh the held fare, and raising fares further earns nothing more from those trips.

**New player text** (16 languages, plus a context.json entry), key `moneyTab.fareLimit`, in the shown currency and
distance unit:
- en: "Riders pay at most {base} plus {rate} per {unit}", which reads "Riders pay at most $500 plus $5 per km". It is the
  wording settled 12-14.

Changelog (raw item): "Fares: no rider pays more than $500 plus $5 per km for a trip, transfer fares aside."

Wiki draft: "**A limit.** No trip costs a rider more than $500 plus $5 per km, transfer fares aside. Past that, the
base and the per km part are both cut by the same share, and riders weigh the cut fare."

## Not asked for
- Should a held fare say so in the trip panel (a line "Held at the limit" under the fare)? I'd leave it out: the note
  in the Money tab covers it.
- Should a line's panel show how much the limit took off its fares today? Only useful for players who hit it, so I'd skip it.

Follow-up, no question needed: the fare drag preview and profit note could apply the limit too (consistency).
File it only if a player meets it.

## Readers (grep 2026-12-20)
| Thing | Owner | Readers |
|---|---|---|
| `FareCurve` | search.rs:148 | fares.rs:21; SkimKey search.rs:3692, :3703; trip.rs:476; kernel/tests.rs:295, :364, :436, :497, :608, :643, :715, :782 (all `..Default`) |
| curve gates `flat()` / `bent \|\| based` | search.rs:221 | search.rs:1475-1476; assign.rs:312-313; everyday.rs:625, :662; trip.rs:476 |
| `put_fares` | fares.rs:93 | solve.rs:51, :86; everyday.rs:2216, :2274; intercity/exports.rs:174 |
| `board_extra` / `board_base` / `board_extra_in` | search.rs:1131, :1140, :1146 | assign.rs:325, :330; everyday.rs:671, :675 |
| `base_extra(g, mb)` | search.rs:1114 | search.rs:1514; intercity/setup.rs:106; fans.rs:91, :122, :128 |
| `fare_col` | intercity/setup.rs:73 | intercity/setup.rs:43; intercity/pass.rs:403 |
| `routes` | trip.rs:440 | trip.rs:916; intercity/market_trip.rs:538; kernel/tests.rs (14 calls) |
| `set_transfer_fare` (pattern for the setter) | api/setup.rs:432 | everyday.rs:2191; demandWorkerTools.ts:177 |
| `baseX` | demand.ts:48 | moneyRules.ts:246, :313; demandFeed.ts:19; demandSums.ts:400, :475, :608, :704, :869, :910; demandSteps.ts:70-79; demandWorkerAside.ts:58; demandWorkerTools.ts:267 |
| route `baseMul`, leg fares | trip.ts:261, :472 | TripInspector.tsx:184; MarketTrip.tsx:403, :454 |
| fare rows (the note's places) | MoneyTab.tsx:408-416 | AdvancedFares.tsx:232-244 (`Panel`); LineMoney.tsx:28-80 (`LineFare`) |
| `DemandApi` fields | api.rs | api/readers.rs:296 (struct literal) |

## Deletes
- moneyRules.ts `baseTrips`: the `own.some(m => m !== 1)` gate on adding `extra` to the pool. The rescale loop stays.
- Nothing else. `FARE_LIMIT_PER_POINT` never landed (grep finds none).

## Edit time and derived state
- **Edit time ok.** `limit_on` is one pass over route nodes and stations per graph. Off (every ordinary game): no added
  work. On: the km, weighted km and base-multiple passes per destination a bent curve already pays, plus one `board_cut`
  spread. No whole-world scan in a loop, no skipped cache.
- **Derived state: none stored.** `FareCurve::limit` is worked out per graph from the fares and multiples and keyed by
  `SkimKey`, the same as the curve.

## Files
- sim/src/demand/kernel/search.rs#FareCurve#FareCurve::held#DestSearch::run_by#board_cut
- sim/src/demand/api/fares.rs#put_fares#put_fare_curve#limit_on
- sim/src/demand/api/setup.rs#set_fare_limit, sim/src/demand/api.rs#DemandApi, sim/src/demand/api/readers.rs (DemandApi literal), sim/src/demand/api/solve.rs#base_extra (and its two put_fares calls)
- sim/src/demand/everyday.rs#assign_lanes#set_fare_limit#base_extra (and its two put_fares calls)
- sim/src/demand/intercity/api.rs#IntercityApi, intercity/exports.rs#set_fare_limit#base_extra, intercity/setup.rs#fare_col
- sim/src/demand/kernel/assign.rs#DestAssign::walk, sim/src/demand/trip.rs#routes
- sim/src/demand/kernel/tests.rs, sim/src/demand/api/tests.rs, sim/src/demand/intercity/tests.rs (tests)
- app/src/game/fareCurve.ts#FARE_LIMIT#passesLimit, app/src/game/moneyRules.ts#baseTrips, app/src/game/moneyRules.test.ts
- app/src/workers/demandWorkerTools.ts#setUpPops
- app/src/ui/MoneyTab.tsx#MoneyTab, app/src/ui/AdvancedFares.tsx#Panel, app/src/ui/inspector/LineMoney.tsx#LineFare
- app/src/i18n/messages/*.json (16), app/src/i18n/context.json
- docs/track-and-service.md, wiki/fares.md, wiki/read/fares.md, DECISIONS.md

## Tests and done command
- **Fixture:** kernel/tests.rs `a_lines_own_multiplier_scales_the_base_by_the_largest_on_the_trip` (two halves, stop
  multiples, a 10x line) and the zone scenes at kernel/tests.rs:364/:436. Copy their setup.
- **Rust, kernel/tests.rs:** (a) fares raised so every pair passes, with a stepped curve, a line multiple and two stop
  multiples, then again under fare zones: each pair's fare in the route cost (read as the existing test reads it) is
  500 + 5 x km at `fare_w`; the income terms (rate x pkm, `rn_fare_x`, base x trips plus `rn_base_x`) add to trips x that
  limit; no route node's share goes below 0; with one line at 0x, no `rn_fare_x` entry is NaN. (b) Same scene at normal fares with `limit` set on the Graph by hand: every
  `col`, `rn_fare_x` and `rn_base_x` equals the run with `limit` None, to the bit. (c) `routes`: base x baseMul + the
  legs' fares = the limit at the route's km.
- **Rust, api/tests.rs:** `put_fares` with US-start fares plus a 10x line and 1.25 high speed leaves `limit` None; a $600
  base turns it on.
- **Rust, intercity/tests.rs:** over the limit, `pair_km`'s column plus the base equals the limit at the pair's km.
- **App, moneyRules.test.ts:** a negative `baseX` with no line multiple lowers the pool. A zero one leaves every share
  the same to the bit.
- **Game, 1 run (play.mjs, own Vite):** real NYC save, base set to $600 in the Money tab; after calculating trips the note
  reads "Riders pay at most $500 plus $5 per km" and one trip panel's fare is at most $500 plus $5 x its km. One screenshot.
- **Done command:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `npm run check --prefix
  trainworld/app`; `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`; `npm run test:ts --prefix trainworld/app
  src/game/moneyRules.test.ts`; `node trainworld/checks/` +
  `t3578-line-base.mjs`, `t3303-fare-spike.mjs`, `t3303-local-fares.mjs`, `t3903-view-fields.mjs`; `node
  trainworld/checks/gates.mjs --change feature`.
- **Budget:** "Trip figures, sim". The orchestrator runs the NYC and Asia figure diffs at landing.
- **Stop and report** if test (b) differs in any bit, if a check above fails on expected figures, or if the landing diff
  moves any NYC or Asia figure (the bound fired on an ordinary game: report the multiple and km that passed).

## Estimate and builder
- Similar finished fare tasks: T-3758 82 min (zones), T-3784 45, T-6531 about 28 (launch 08:29 to land 08:57, 75 lines),
  T-3740 65.
- This one is about 150 Rust lines, 60 app lines, 16 locale lines and tests: **about 75 min**.
- **Gemini Neon** (the T-6525 plan's builder for all three landings). Everything in the done command is on Neon's allowlist.
- A fare rule players reason about: file `ack: no trip costs a rider more than $500 plus $5 per km` at landing.

Goals: none made less true (GOALS.md has no fare goal; ordinary games do no added work).

VERDICT: simplest
