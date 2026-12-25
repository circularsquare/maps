# T-7600 plan checks

The four checks of 12-24 on the settled design, by a separate reviewer following docs/orchestrator/plan-check.md; its report follows unchanged. All its fixes are in the plan.
The two checks of 12-23 were of an earlier design that is no longer planned; they are in git (this file before this commit).

**Not covered:** the plan was edited once more after the fourth check (commit 81560057b). Landing B now gives the nearby rate for a pair as well as the faraway one, and landing C became
step 1 of the joint switch. B needs a short look at that part before it is briefed. Landing 0 was covered by the fourth check.

**Holiday places** (`T-7600-holidays.md`, H1 to H3b), 12-24 late, a separate reviewer: PASS WITH FIXES, nine, all in; the corrected text was not checked again. The main ones: the pass makes whole sums, not differences; no stored `extras.json`; a changed faraway number needs `hol` rewritten before rows;
list numbers are people before the income factor (Jeju 6.3M, Dalmatia 0.9M); a bad list row is skipped and reported, never a stop; `border_fit.py` must read the new sums. Its scripts: `artifacts/trainworld/scratch/t7600/s3/check/`.

# Check of notes/T-7600-plan.md (read on master e64afcebc; no commit since 46c100c76 touches the demand code or the pipeline files it cites)
Rust paths are under trainworld/sim/src/demand/intercity/. "measured" = my read-only scripts here: kc.py, dev.py, ex.py, pairs.py.
VERDICT: simplest
1. For the rule itself. One simplification sits outside it: C adds `fh`, a Python writer into `dep`, and a rewritten place_elsewhere_split to keep "elsewhere" right. The app reads that number once, to pick an empty message (CityInspector.tsx:80, 167). Agents' trip_bands and fit boards use it too. The inventory proposes dropping it; the plan is silent. Say why it stays.
rule: domestic long trips go by income; nearby ones by the share of people around you in your country, faraway ones by how much of the country is far away; exceptions: resort boost off in six countries keep, Japan's 79 towns keep, closed borders counted keep (but see 4), pairs under 0.01 keep.
2. edit time ok in the formula. The stop rule is thin: at L x 1.2 the nearby part alone adds 7.3% zone pairs over the cut in the New York set, Tokyo 7.8%, Riyadh 7.7% (measured), near the 10% stop. New York can't show faraway pairs or thinly settled countries; add a second set.
3. derived state: `k_c`, `fh`, `th`, `tah`; one command writes them and plan_rows' rule hash (market_zones.py:759, 773) catches a run killed half way. Two holes, gaps C1 and C2.
4. visible: the density boost's strength. Half was her call, but half or full was put back to her tonight and is unanswered (T-7600-state.md, last entries; e9b1a8ab5 says full fits big city pairs better). The plan calls it settled (223) and leaves it out of its open questions (234-237). Full changes L, W and every figure. Also tell her in the go message: people behind a closed border do count (T-7600-model.md:20-22 says "not at all"), and the border weights are no setting of their own until T-6730's F.
5. limits: ok. Step 4 (x 1.2) is applied once, in `domestic_rule`; `fh` gets it through `k_c`, `th` and `tah` don't.
6. gaps:
(a) Trips abroad: hold to the digit as written. `g t a ta`, `zone_ng/nt` and the border factor are untouched (build.rs:322-337, intercity.rs:942-948), and borders.rs only asks about pairs whose border moved (borders.rs:176, 236, 241). A must land before C: border_fit.py:242-244 falls back to 1.0 without the levels.
(b) Readers: B's list matches every `.t`/`.ta` read I found outside tests. Missing:
 B1. **C's Rust tests cannot pass in its tree.** 11 tests that are not ignored open the real registry and rows and unwrap (tests.rs:1836, 1901, 1937, 2037, 2109, 2179, 2303, 2320, 2364, 2427; t4720.rs:16). C refuses those old rows. The plan (158) names only t1148 and longtrip_fit --check as needing new rows.
     Fix: the orchestrator makes the new rows from C's tree before the landing, then these tests, t1148 and the after-check run on them. `real_world` takes TW_REGISTRY and TW_ROWS (tests.rs:2233). Work out first what that run does to the shared data/work/market_rows.inputs.json.
 B2. The tests' `RULE` (tests.rs:718) has no `k_c`, so "refused with no k_c" breaks every made-up world, also those renaming AA and BB (877, 894, 962). Not in "Tests that change".
 B3. `fh` missing is not on the refused list, and it can't simply be added: market_pack re-opens its rows before Python has written `fh` (market_pack.rs:76, 86), and a zone's `dep` is summed before rows are read (build.rs:269, 402). Say what a missing `fh` does, and that Python adds `th x fh` only to the rows just made (`got["rows"]`, market_zones.py:1086), or a partial run adds it twice.
(c) New zones and half-done runs:
 C1. "A new zone must not move other zones' trips" (53) is not exact. The resort boost in `k_c` comes from registered places' outlines (cell_excess, market_zones.py:217-236). One place's boost is 29% of Latvia's sum (Riga), 18% of Portugal's (Lisbon), over 1% for 76 of 207 places; `six` has already left the registry (measured). So a redrawn or retired resort zone moves its country's `k_c`, and the one hash redoes all 4,944 rows. State it, or keep `k_c` out of the rule hash and redo only that country's rows.
 C2. Write `k_c` for every country on the field, not the 145 with rows (86). Else the first zone of each new country is refused, or changes the rule and redoes every row.
(d) Maths: sound. A pair's trips don't depend on which other zones are built (but for C1), and shares of a whole country can't pile up. W 0.792 does give 11.7 per 1,000 at 500 km (measured). But `tah` counts people plus 2 x jobs (build.rs:227-230) while the field sum counts people, so shares add up to 1.09 in Sweden and Norway, 1.11 in Finland, 1.22 in Bolivia.
 D1. **Done-when 3 compares with the wrong yardstick**: pot.txt summed over packs. With field sums and W refitted (about -3% in my rough fit), 10 of 81 countries are over 5% off with no bug: Nigeria -62, Oman +11, Turkmenistan -10, Bolivia +10, Nepal -10, Kazakhstan +8, Cuba -8, Saudi Arabia +7, Norway +6, Sweden +5. Remake the expected figures with field sums first.
 D2. L 0.984, W 0.792 and misses 1.50 / 1.57 are in no file under scratch/t7600 but the plan's own draft. Name the script and output.
(e) Commands: all exist; the allowlist answers as the plan says. Missing: `run_commit.py sync` after the freeze, the only way game json gets committed (docs/orchestrator/landing.md "Commits"); a run of the new test_market_zones; a command for B's "every trip bit-equal" (t1148 allows 1e-5).
(f) See 4. (g) See 1. T-7601 is not in TASKS.md; A, B and C have no task ids.
goal D6 still untrue: held by T-5549 and T-7559, not this task; dropping the tag is right.
goals: none further away
Fixes needed before her go: her answer on density, B1, B2, B3, C1, C2, D1, D2, and the sync step. A and B can stand as written once B names its proof.
CHECK: PASS WITH FIXES

## Second look, 2026-12-24 ~20:45: only what changed (plan at 4b5f7bf15; "measured" = second.py)
VERDICT: simplest
The nine fixes are in: density decided, the 11 real-world tests, the tests' `RULE`, a missing `fh`, other zones' trips stated, `k_c` for all 236 countries, expected figures on field sums, the fit's script and output named, the sync step. B's proof and the extra solve sets are in too.
Weights: right everywhere. `ta` is attraction x income factor x u^0.75 (build.rs:230, 262), what `k_c` divides by; `pop` is on zone, place and row; no country's rows differ in income (measured), so the income ratio is 1. Only the leaving side needs the flag, and the plan's split in selection.rs is right. Trips abroad still read `t`, `ta` and `zone_nt` untouched.
`k_c` out of the hash: right. With no faraway trips between near places, neither `near` nor `dep` holds `k_c` or W, so only `fh` and the corridor file follow. L stays in.
edit time ok. derived state: `far_home`, `fh`, one command writes both.
Fixes:
1. The tie to trips abroad is wider than its test. The plan pins five numbers (78-80, 212). R, A, eps, G, D1_km, u_ref_people, onset_km, d0_km and tail_onset_km also shape both kinds (steps 1-2 use them). Pin them too and name them in the rule, or "retuning trips abroad must not move domestic trips" is not true.
2. Step 1 of the order would stop today: the main tree's registry.json and market-rows.json are uncommitted, and a tree gets the committed ones (agent-tree.mjs:332, freeze.py:83). Put freeze and `run_commit.py sync` before step 1. The rest of the order holds: a tree has its own data/work, and the landing passes TW_REGISTRY and TW_ROWS on.
3. Done-when 3 asks `trip_bands` for nearby and faraway apart. It counts long trips by distance band only (api.rs:307). Compare 100-300 km and over 300 km.
4. Solve work: demand_mem reads attractions.json from the TW_GAME_JSON folder too (demand_mem.rs:94). Name the tree's app/src/game in step 3; the rows/ folder of step 4 lacks that file.
5. Dropping faraway trips under 250 km is 0.03% of the world but all of Uruguay's (1,077 a day), Croatia's (148) and the UAE's (73), and a third of Paraguay's (nearfar.txt). Say so in the exceptions row.
6. The plan's head sends the builder to inventory/report.md for every line, but its section 2 still describes `th`, `tah` and the country's second sum. Say the plan wins.
Against the model page: no contradiction in the rule or figures. Its line 18 ("either can be retuned without moving the other") needs fix 1's caveat. The page edits listed at plan 231-232 are already made.
visible: as asked. limits: ok; x 1.2 is still applied once. goals: none further away; D6 as before.
CHECK: PASS WITH FIXES

## Third look, 2026-12-24 ~21:00: the split form (plan at 6e0098f4f; "measured" = third.py, place to place, faraway part only)
VERDICT: simplest
Rule: sound. The pair factor `fh / fq` x max(d, D1_km)^G / d^1.4 times today's `tail` equals the straight formula to 2e-16 (measured), and every faraway domestic figure in the sim and app does run at the distance between two places' centres. A place hands out its pot or close to it, so a small far part can't pile up. Step 4 is in once, through `fh` and L.
Trips abroad: still equal to the digit. `t`, `ta`, `zone_nt`, G and D1_km are untouched, and the pair factor is for domestic pairs only.
Stored: right. Nothing made from W, F or `fq` is in the rule or a near total, so C1 and C2 of the first check are gone.
edit time ok. derived state: `fh` and `fq`, one command writes both.
Fixes:
1. **"Elsewhere" goes wrong.** It is a place's departures minus the mean of its trips out and in (market.rs `leaving_by`; api.rs `place_elsewhere_split`; selection.rs:448, 719). In this form places send and draw very different numbers, so built-up countries get trips to nowhere: 11% of faraway domestic trips in the US (3% today), 15% in China (6%), 23% in Brazil (5%), 14% in Russia and Australia, all of Uruguay's. No player sees it: the trip explorer's totals and the map never show it (demandSums.ts:153, CityInspector.tsx:80). Agents' trip_bands and fit boards do. Either subtract the trips the place's own residents make for domestic pairs, or do the "drop elsewhere" follow-up first, which also saves C the `dep` work. Done-when 3 is safe: it reads the bands.
2. Two tests can't be changed as the table says. tests.rs:2924 and 2940 ask for a faraway trip between places 0 and 1, which are 100 km apart, so the new factor is 0 there. They need the fifth place, with `fh` and `fq` in its row. `RULE` needs `domestic_fall` for that, against "needs no new key".
3. Give `domestic` and `domestic_fall` no default in Rust, or a registry without them loads with a wrong curve and no error.
4. Round `fh` and `fq` to 7 digits, as `zone_ng` is. Step 5 compares two runs byte for byte, and unrounded sums can differ in the last digit.
5. `rule_b` (borders.rs:163) reads the levels for a domestic pair. The answer is never used, but the line must go or C doesn't compile.
6. The list of shared constants lacks `near_km` and `min_trips` (market_zones.py:853-854).
7. Tell her in the go message about far-off territories (Bonaire 0.1 to 5.6 trips a year, French Guiana 0.7 to 2.4). It is in the plan but not in what she is to be told.
Landings A and B: unchanged and right. C's order holds, with fix 4. Model page: no contradiction.
visible: as asked, but for 7. limits: ok. goals: none further away; D6 as before.
CHECK: PASS WITH FIXES

## Fourth look, 2026-12-24 ~21:15: landing 0 and what it changes in C (plan at 78b66abfc; "measured" = fourth.py)
VERDICT: simplest
Dropping "elsewhere" first is right, and C is smaller for it: no departures to work out, one stored number a place. Correction to my third look: the fit board only reads trip_bands' distance bands (fit_board.py:310), so it never used "elsewhere"; the plan is right.
City panel: "No intercity trips are modeled here yet." would show for **0 of today's 4,944 places** (measured on today's rows). The fewest trips to other places are Yeso'nbulag's in Mongolia (33 a day each way) and Tindouf's (39). The plan's "shows a little more often" can say "for no city today".
Fixes:
1. **Landing 0 needs the world queue empty too.** A world run freezes only sim/ (world_run.py `freeze_sim`), not pipeline/. If 0 lands during a run, the new market_zones.py writes zone files without `zone_dg`, and the run's older sim refuses them (build.rs:194). An open tree with an older sim refuses such files as well. Or let `build` go on writing both until C.
2. **It clashes with A.** test_border_fit.py:15 imports `tiny_field` from test_country_parts.py, which 0 deletes. Move the helper into test_border_fit.py first.
3. Readers the list leaves out: selection.rs (427-448, 476, 711-724) and the two last numbers of a selection's answer, which demandSums.ts:27-37 (`intercityHead`) and 153 find by position; `info()[4]` (exports.rs:232), printed by market_pack.rs:91; the wire field in demandProtocol.ts:518; docs/demand-market.md:16, regional.md:45-47, data-register.md:320, code-map.md:636. The loads hash can't see a shifted selection answer: add one game run that opens a selection.
If 0 lands alone and is published: whole, given fix 1. No trip changes, old rows with `dep` still load, and the corridor file is made again with the WASM. The order 0 and A, then B, then C holds with fixes 1 and 2.
visible: as asked. goals: none further away; D6 as before.
CHECK: PASS WITH FIXES

## Fifth look, 2026-12-24 ~22:30: landing B with the faraway rate, and C as step 1 of the switch days (plan at 81560057b; read-only, nothing built or run)
VERDICT: simplest. CHECK: PASS WITH FIXES, all nine in the plan and the joint file the same night (the changed text has not been looked at again):
1. The four steps can't land one by one from one shared tree (a landing takes the whole tree as one commit): now one landing.
2. B left the arriving weights out, so the visitors step would have reopened the same callers: B's function gives all four numbers.
3. B's byte compare can't show a missed caller, since both kinds get the same numbers: a second proof with different factors, once, in the tree.
4. Landing 0 deletes a caller B named and moves its lines; the corridor compare needs the main tree's registry and rows in the tree.
5. Solve work was judged only after the landing, when its stop rule could only mean a revert: now in the tree, before.
6. The refits ran on master after the landing, with the market shut for over an hour and a second landing nobody had named: now in the tree, about 15 minutes shut.
7. The refit is the pipeline tool, given a tree's folder. 8. No tool holds "nothing else lands" from the landing to the sync: the trainworld orchestrator does.
9. Trips abroad's 1.2 is in the border table already; "domestic equal to the digit" at step 4 had no command (cmp_rows.py needs a domestic side).
B's minutes: 60 to 85. Not checked: any build, test or rows run, how long a landing takes, whether the refit gives the same border table.
