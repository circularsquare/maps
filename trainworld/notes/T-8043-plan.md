# T-8043 plan: the figure comparison solves the network the game packs

**Agreed (orchestrator, 12-27), with the check's fixes (T-8043-check.md, simplest, PASS WITH FIXES); these win over the text below.** 1. No `loadGame` in Node and no fallback: one explicit load in figure-net.mjs. Decode the save, convert its frame if it is an old one, `set_load_level(header.level ?? 0)`, `api.load(net)`, then `cs.api`, `cs.fares = loadFares(header.fares)`, `cs.borders`, `putInactive` if there are any, the bus street speeds from the local packs (`add_pack_streets`) when there are bus lines, then `buildSnapshot` -> `serviceFromSnapshot` -> `packService`. 2. demand_mem also calls `set_ferry` (T-8034 keeps it apart from NetIn), and `borders` is listed as "not used yet" so the unknown-key stop lets it pass. 3. test_worker_allowlist.py reads `figure_args` with `--meta` and `--save`: update it with the flags that go. 4. docs/orchestrator/landing.md has `--gaps` since 12-27: take it out again with the flag. 5. The builder runs master's `figures --player typical --rounds 3` in its own tree before its first edit, for the time comparison. 6. The script is started from the tree it measures (`os.path.join(TREE, ...)`). 7. The Rust test's comment names docs/demand-kernel.md, "Access and station-to-station times" and "Loading and crowding". The old landings T-7290, T-7654 and T-7243 are not run again. After T-8034.


Read 12-27 on master (f2791091a). Nothing was run. App paths without a folder are in `trainworld/app/src/workers/`.
**Go, after T-8034.** One landing for the network inputs. The fares are a second landing (see "Left for a second landing"): until it is in, the
task's Goal is only partly true, so don't close the task on this one.

## Rule
The app's own code packs the network (`buildSnapshot`, `serviceFromSnapshot`, `packService`), and `demand_mem` solves what it is handed. It has no packing of its own.
A key in the file that it doesn't know stops it, so a new input can't be forgotten.
Nothing simpler: adding the missing inputs to `pack_save_net` would be a second copy in Rust of about 250 lines of app code, which is how this gap came about.
Solving in the game's worker in Node would share more, but would put all 103 zones of the big save (2.9 GB native) in one 4 GB WASM memory.
No track rule rows, no goal touched.

## Where the network comes from today
`agent_cargo.py figures --player typical|big` cuts the track bytes out of the save and writes `sim/target/figures-<name>.net`. `demand_mem --save` loads them with `TrackApi`
and packs them itself (`pack_save_net`, demand/network.rs). No app code runs. `--snapshot FILE` reads an older hand-made export with eight fields.

**Correction to T-8034's note: a landing's run doesn't pass the gaps either.** They need `--gaps`. Only the New York runs of
12-22 and 12-23 had it. The documented command since T-7590 (12-24, `docs/orchestrator/landing.md`) doesn't, nor do the logs of T-7654, T-7790 and T-7840. So of the twelve
calls only the bus stretches get through.

| Input | What the game sends | What the landing's `demand_mem` does |
|---|---|---|
| Stations, lines, stops, run times, trains an hour | Yes | Same methods, but no ferries: big save 326 lines and 5,771 stations, the game 331 and 5,855 |
| Stand where trains carry on | In the run times | 0 |
| Line whose way back has its own stops (`backRun`) | Two one-way lines | One line, same stops both ways |
| Cars | `demandCars`, from the train type | The plain car count, so `--next` has today's riders a car for Train and High speed |
| Bus stretches | Yes | Yes |
| Shared track waits (gaps) | Yes | Only with `--gaps`; never to the market |
| Service hours and one-way stops (span) | Yes | None: trains always due, every stop both ways |
| Station complexes, with bus stop connections | Yes | None |
| Upgrades, in-building and BRT marks | Yes | None |
| Tram lines | Flag; the solver then counts 0.75 of a car | None, so a tram section is a whole car |
| Ferry lines, tram stops on the street (stairs) | Yes | None: every rail trip pays the stairs |
| Passages, separated pairs | Yes | None |
| Islands | Yes | None |
| Way back's own platforms (`back`) | Yes | None |
| Carry-on runs (`on`) | Yes | None |
| Km between stops | Track length | Straight line |
| Fares: base, per km, points, limit, weight, line and station multiples, zones, transfer | Per population, by country and city | 1.50 + 0.10 a km for all, nothing else |

Not inputs, and they stay different: the game solves each cluster on its own part of the network, with far zones coarse and the market in. The comparison solves every open zone
fine on the whole network with no market.

What the two saves hold, from the game's own export of 12-26 (`scratch/t7842/typical-net.json`, `big-net.json`):

| | Typical | Big |
|---|---|---|
| Trams, ferries | 0, 0 | 71 lines, 5 lines |
| Island places | 0 | 487 |
| Passages | 18 | 38 |
| Shared waits past 1 | 136 | 4,740 |
| Span not 1 | 1,373 of 7,070 | 20,923 of 63,200 |
| Stations with upgrades or marks | 557 | 1,032 |

**Neither save has** a tram stop on the street, a separated pair, a way back with its own platforms, or fare zones. The comparison still can't see those after this.
It will say so in its output. A change to one of them needs a test.

## Landings that had "no change" for something it can't see
Found from the comparison logs in `artifacts/trainworld/scratch` (fdtrack, orch15, t7654), the task notes and git log. Landings since 12-24 keep no list of which had
a comparison, so this can miss one.

| Landing | What was hidden | Other evidence |
|---|---|---|
| **T-7290** 12-21, complexes follow the platforms as drawn | Complexes. The New York run (109 lines, by its size the T-007 save; the file is gone) was equal to the bit, yet its notes count 254 station pairs parted in T-007 | **Uncovered for riders.** Which pairs part was counted on 53 saves and Anita chose the change. How many riders it moves was never measured |
| **T-7654** 12-24, no shared headway at a junction | Gaps and span | **Uncovered for waits.** Run times and train counts were measured on many saves. "No line changed riders by 0.1%" was found with even waits everywhere |
| T-7752 12-25, fare rules in one place | All fares but base and per km | Covered: tests for line multiples, zones and the trip limit. "The same to the last digit" says nothing about them |
| T-7310 12-21, complexes only in the sim | Complexes | Covered: checked against a whole rebuild in tests |
| T-7180 12-19, boarding only or getting off only at a platform | Span | Covered: `edge_use_tests` reads the marks from `line_span` |
| T-7243 12-21, no shift past midnight | Gaps and span | Train times covered by tests. **Riders' waits uncovered**, for the few trains near midnight |
| T-7412, T-7444, T-7517, 12-22 and 12-23, train spacing | Span | Covered for train times by tests, and for shared waits (`--gaps` was on). The effect through span wasn't measured; expect it small |
| T-7930 12-27, boats in the type table | Ferries | Covered: 97 ferry lines in 27 saves compared, hops within 1e-12 s |
| T-7595 12-26, tram room | The tram flag | Covered: demand's 0.75 wasn't changed, a Rust test and a game run |
| T-6632, T-6855 12-17, riders stay on | Carry-on runs | No comparison was claimed. Tests only |

Nothing here says a fault is live, and all three changes were wanted. I wouldn't go back to measure them.

## Change
1. **New `checks/figure-net.mjs <typical|big|file.save> <out> [--next]`**: loads the app with `loadApp` (checks/lib.mjs) and the track WASM of the checkout it runs in, as
   `t4153-net.mjs` does. It opens the save with the game's `loadGame`, then runs the three functions above and writes one JSON: every key of `DemandNetwork`, the stations
   and bus points as longitude and latitude (`worldToLonLat`, as the market gets them), and the open zones. With `--next` it calls `setChannel("next")` and
   `use_next_rules()` before the load, as the clock worker does. If `loadGame` can't run without a browser, load as `t4153-net.mjs` does and set `cs.fares` with `loadFares`.
2. **`agent_cargo.py figures --player`**: takes `typical`, `big` or a `.save` file. It checks the tree's WASM is of its sim/ (`wasm_current`), and stops with the
   build command if not. Then it runs the script and hands `demand_mem` the file. `--next` goes to the script, not to `demand_mem`.
3. **`demand_mem --network FILE`**: takes each key out by name into a `NetIn` and the six base arrays, and stops with the names of any left over. Fare keys are named as "not used yet".
   Every population gets the `NetIn`, the market too. The reader is a type in demand/network.rs, since a bin can't hold tests.
4. **Output**, before the solve: one line per input with how many entries it has and a hash, then "Not in this save: ..." and "Not used: ...". One hash of the whole network at the end.
5. The kilometres between stops come from the file. The base and per km fare stay as they are.
6. Docs: the landing's figure lines (how to read the hashes), code-map, checks/INDEX.md.

## Traps
- The app asks for zone boundaries by `fetch`. Node has none, so the fare city of a station is a stand-in. Only the fare keys read it. End the script with `process.exit`, as the retries keep it alive.
- Write 32-bit arrays with `Array.from`: the numbers come back the same to the bit.
- Station order changes (the app's list, not the order lines meet them), so loads can't equal the old tool's to the bit even with the new inputs taken out.

## Readers (grep, one owner each)
- `pack_save_net`, `PackedSave`: demand_mem.rs:34, 361, 395; network.rs:467, 482, 563, 605. Deleted. Owner after: `packService`.
- `--save`, `--save-level`, `--gaps`: agent_cargo.py:468, 487; demand_mem.rs:70, 140, 141. `--snapshot`: demand_mem.rs:150; its last users T-7355 and T-7442 are closed.
- `RealNet`: calib.rs:104, demand_mem.rs:162 (the real networks for memory runs) and demand tests. Stays.
- `figures --player` in open plans: T-7600 (with `--zones` and `--market`, still works), T-7916.

## Deletes
`save_net` in demand_mem.rs with `--save`, `--save-level`, `--gaps`, `--no-gap`, `--auto-space`, `--meta`, `--snapshot`, `--next` and `T4514_DEBUG`; `pack_save_net`,
`PackedSave` and the test `pack_save_net_includes_buses` in network.rs; the `.net` writing in `player_figures`. No old path stays.

## Reference figures: "the tool changed" or "the game changed"
There is no stored baseline: a landing runs master and the tree each time. So nothing has to be reset, but **both runs must come from the same tool**. A tree is rebased before it lands.
How to read two runs:

| Network hash | Loads hash | Meaning |
|---|---|---|
| Same | Same | No change |
| Same | Different | The trip model changed |
| Different | Any | What demand is given changed; the lines above name the input |
| The list of inputs differs | Any | The tool changed: rebase and run again |

Figures quoted from the old tool can't be compared with new ones: typical 7,635,699.9241 trips, hash e32fdff39045da8e (`notes/switch-landing.md`), and **the "before" numbers in
`notes/T-7600-plan.md` step 5**. If T-7600 is still open when this lands, its master runs are made again (three runs, about 5 minutes of solving).

## Time and memory
| | Now, from the logs | After, an estimate |
|---|---|---|
| Typical | 7 s load, 43 s solve, 190 MB | The native load goes; the script takes maybe 15 to 30 s. The solve about the same |
| Big | 4 to 6 s load, 34 min solve, 2,856 MB | The script under a minute. About 126 MB more (4%): up to 97 bytes a stop, 6,320 stops, 206 populations |
| Before the run | Native build, about 4 min the first time | The same, plus the tree's track WASM where it isn't current (some minutes) |

The script ends before the solve starts, so their memory doesn't add up. More real inputs could make the search itself slower or faster; the builder reports the typical solve beside master's
from the same run. If the whole typical run takes over half as long again as master's, stop and report. Edit time and derived state: none, no game code changes.

## What the player will see
Nothing. No strings, no changelog item.

## Proof
1. **The file is what the game packs.** One game run on the typical save in the tree: `net-probe.js` (scratch/t7842) reads the page's network. Every non-fare key equals the script's, to the bit.
   Once more with `?channel=next`, where the cars must match too. Neither has trams or ferries, so read the big save's file: 331 lines, 71 trams and 5 ferries, as in the table above, unless a landing since explains it.
2. **Nothing can be left out.** One Rust test in network.rs replaces the deleted one: a file with every key set shows each in its `NetIn` field, and one more made-up key is refused by name.
3. `test_agent_cargo.py`: `--player` with a name, a `.save` file, and stale WASM.
4. **At the landing**: the old tool on master and the new one in the tree, on the typical save and once on the big one (34 min each, side by side), riders by line. That table is the size
   of what was missing. It goes in notes/T-8043.md. It is not a pass or fail.

## Left for a second landing
**The fares** (about 60 min, Opus, after this): the rules for them sit inside `setUpPops` beside the calls to the solver, and depend on each zone's country and city.
Split out one function there that returns a population's fares as plain arrays, which the worker applies and the script writes for each zone. It changes game code, needs the zone
boundaries in Node, and shifts every figure again, so it shouldn't hide in this one. Until then a fare change needs a test, and the output says "Not used: fares".

## Production files
trainworld/checks/figure-net.mjs
trainworld/checks/INDEX.md
trainworld/tools/agent_cargo.py#player_figures#figure_args#run_figures
trainworld/sim/src/bin/demand_mem.rs#main#save_net
trainworld/sim/src/demand/network.rs#PackedSave#pack_save_net#pack_save_tests#GameNet
trainworld/docs/orchestrator/landing.md
trainworld/docs/code-map.md

## Test files
trainworld/sim/src/demand/network.rs
trainworld/tools/test_agent_cargo.py

## Size and order
New: `checks/figure-net.mjs` and `GameNet`. About 330 lines out (save_net 80, its flags 40, pack_save_net and its test 200), about 180 in. An estimate from reading.
**Opus, about 85 minutes**, plus the landing's runs. Opus because a wrong network here looks like a right one.

- **After T-8034, not in it.** `NetIn` gives the program one struct to fill, where today it would need 11 more calls for each of three populations, which T-8034 would then delete.
  Not in it, because T-8034 must change no figure and this changes them all.
- **Not first either.** T-8034's risks are swapped fields between the app and Rust. `demand_mem` fills `NetIn` by name in Rust, so it wouldn't catch those; the app-to-WASM test asked for in
  notes/T-8034-check.md does. If T-8034 stalls, this can go first with the setters, for about 15 more minutes.
- Shares demand_mem.rs with T-8034 and agent_cargo.py with T-8037. No game code.
- **Until it lands**, add `--gaps` to the two commands in landing.md: one word each, and shared waits are seen again. T-7654 is why.

VERDICT: simplest
