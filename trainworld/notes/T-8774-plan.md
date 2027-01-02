# T-8774 plan: real monorail tunnels are laid underground

Written 2027-01-02 against master d4a0f5f98. Read from the code, the map extracts and the plans kept from the 12-31 builds (`artifacts/trainworld/scratch/real63/out`), no download. The rule was tried on those kept plans with one core (levels only, no track laid, no game): `artifacts/trainworld/scratch/realstations/mono2.py` to `mono7.py` and their `.txt`.

**Worth it only as a passenger on the next rebuild of the networks, never as a rebuild of its own.** It touches 4 lines in 3 cities: 27 of 351 km, 26 of 287 stations. Most of it is Chongqing, whose monorail is the one people know.

## How it is today
- We have 21 monorail lines in 13 networks (Tokyo 5, Singapore 3, Chongqing 2, Sao Paulo 2, one each in Beijing, Busan, Cairo, Changsha, Dubai, Fukuoka, Kuala Lumpur, Osaka, Shenzhen), and 2 maglevs.
- `reallevels.py#assign` puts every monorail and maglev edge (`raised`, from `realcorridors.py#build`) at +1 from end to end. T-8474 did that because the game had no monorail below ground, and because the nearest mapped track was often another line's.
- The source does know: the track graphs (`data/work/realgraph-lines/<cc>.rgr`) hold monorail track as its own kind (4) with tunnel, bridge and layer. `realroute.py#Graph` leaves that kind out when it reads them, so nobody sees it.

| | Tagged as tunnel on the line | What it is |
|---|---|---|
| Chongqing 2 and 3 | 17 of 114 km | real tunnels, 0.8 to 4.3 km long |
| Busan 4 | 6.5 of 12 km | real, but it is a rubber-tired metro mapped on subway track |
| Tokyo Monorail (Haneda) | about 4 km of route, in tunnels of 2.8, 1.0 and 0.4 km | real; our line is drawn 40 to 570 m beside it |
| Shonan and Tama (Tokyo) | 0.9 km, in three of 0.2 to 0.45 km | real hills, too short for ramps |
| Cairo | 2 of 54 km | **not tunnels**: 17 station halls of 60 to 150 m |
| Kuala Lumpur, Sentosa, Beijing, Liziba in Chongqing | under 300 m each | halls and buildings the train passes through |
| The other 11 lines | none | |

So "tunnel in the data" alone would bury 16 Cairo stations that stand on a viaduct.

## The rule
**A monorail lies at +1, except where its own kind of track runs in a tunnel at least 400 m long: there it takes the tunnel's mapped level.**
- **Own kind only**: the nearest monorail track within 150 m running the same way. Never another railway's tunnel (the case T-8474 mended; its test stays as it is). 150 m, not the usual 15: monorail track is rare, and these lines are drawn up to 139 m off it in Chongqing.
- **400 m** is `SHORT_M`, already the shortest structure the levels keep. Measured over joined tunnel pieces (corner to corner), since the map cuts them.
- No mapped bridge means +1 too: a monorail runs on a beam. Maglevs stay at +1 (no tunnel over 50 m).
- **Busan 4** gets a row in the existing `kinds` table of `realauto.json`: `"bus": {"4": "metro"}`. Then it has metro trains on ordinary track and its real levels like any metro. Its timetable stays. Nothing simpler does it: with no monorail track mapped there, a rule would have to trust other railways' track again.

## Result on the kept plans
| | Below ground after | Stations |
|---|---|---|
| Chongqing 3 | 14.0 km at -1 to -3 | 12: Konggang Square, Jiangbei Airport T2, Longtousi, Shiziping, Zhengjiayuanzi, Jiazhou Road, Hongqihegou, Guanyinqiao, Lianglukou, Gongmao, Nanping, North Station South Square |
| Chongqing 2 | 4.8 km at -3 | 3: Jiaochangkou, Linjiangmen, Daping. Liziba stays up |
| Busan 4 | 6.9 km at -3 | 9, Minam to Banyeo Agricultural Market |
| Tokyo Monorail | 1.7 km at -1 and -2 | 2: Tenkubashi, Shin-Seibijo |

Every edge that isn't monorail kept its levels in all nine cities tried at 150 m. Cairo, Kuala Lumpur, Singapore, Beijing, Shenzhen and Changsha stay wholly at +1; Osaka, Fukuoka, Sao Paulo and Dubai have no tunnel.
**Left wrong:** Tokyo's two airport terminals stay at +1 though they are underground, because our line there is 250 to 570 m off the track. Drawing the line on its track is another task, and I wouldn't open one for it.

## Ramps and underground stations
- **Nothing new is needed.** `assign` already handles both for metros, and monorail edges would go the same way: 200 m of ramp a level (the game aims for 135 m on monorail, so there is room to spare), +1 to -2 is 600 m. A station and 10 m past its platform are level, 70 m more at a line's end. Where a hop is too short, the less sure station moves towards the other's level: Lianglukou goes to -2 instead of -3.
- **Station underground in the data**: its level is the commonest within 60 m along its edges, so it goes down with its tunnel. Platform length and name don't change.
- Rules it meets, none changed: R11 (levels meet only by a ramp, a full level apart to cross), R42 (no platform on a ramp), R109 (monorail joins only monorail), R114 (a ramp stays where it is).
- Chongqing gets 5 more places where two lines cross on one level in the plan (66 to 71 of 126). Imported track counts as grade-separated there, so no train waits.

## Changes
1. `realroute.py#Graph`: keeps monorail chains in a list of their own (points, ends, flags). Routing doesn't see them, so no route changes.
2. `reallevels.py#assign`: a new argument for the monorail edges; they sample that list by the rule above instead of taking 1. `raised` is then maglevs only. Head text too.
3. `realcorridors.py#build`: passes the two sets apart.
4. `realauto.json`: Busan's row. 5. `docs/architecture.md` "Real networks": "Monorails and maglevs stay at +1 throughout" becomes the rule.

Deletes: nothing. Derived state: none. Edit time: nothing. Save format: none. Goals: none made less true. Wiki: no page states it.

## Can the networks be changed in place? No
- A save's levels are laid by `realsave` from the corridors file; `realsave --resave` keeps the track it finds. So a city is made again: `realauto.py build cho bus`, then `ship`, a freeze and the next publish. Tokyo is hand-made and goes through `realnet.py`'s own steps.
- **Time:** Chongqing took 19 s and Busan 8 s on 12-31, without the extract. All 63 took about an hour.
- **What else changes:** everything in the map and the pipeline since 12-31 comes along. China's track graph was cut again on 01-01, and with it 37 of Chongqing's other edges already get another level.
- **So: with the joint rebuild** that T-8638, T-8744 and T-8670 wait for. Needs a `realsave` built from 0e1dfe744 or later: an older one stops at monorail track below ground.
- Games already running keep their network.

## What the player will see
In a new game on Chongqing, lines 2 and 3 dive under the hills and the centre, as they do. Busan's line 4 is a metro, half of it underground. **Costs more to run:** by the wiki's table (France's prices, before the country's wages) at least US$1.9M a day more in Chongqing and 0.8M in Busan, since a tunnel km costs 110k against 30k and an underground station 40k against 10k. No new text in the game. Changelog: one item, when the rebuilt networks ship.

## Proof
- `test_real_tram.py`, beside `test_monorail_above_subway` (which passes unchanged; the helper `_fake_graph` gets the empty list), on made-up track: a 1,500 m monorail tunnel puts its station and track below with ramps back to +1; a 120 m one (Cairo's hall) changes nothing; two joined pieces of 250 m count as one; a monorail tunnel 300 m away is ignored; a maglev stays at +1. Routing on a graph with monorail chains gives what it gave. `test_realnet_world.py`: Busan's line 4 is a metro.
- The worker runs: `venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline -p "test_real*.py"`, the gates, and its own script in its scratch folder on the kept plans (`mono7.py` as the pattern): the table above, and no other edge moved.
- At the rebuild, whoever runs it: Chongqing and Busan run every line, and one look at Chongqing's line 3 in the game.

## Order, builder, time
**Nothing lands or runs in `pipeline/` or `data/` until world data says India has ended.** After that it waits for no other task: T-8653, T-8661, T-8715, T-8744 and T-8638 change other functions. Land it before the joint rebuild.
Builder: **Astra** (the files and the rule are given, tests prove it), Neon's review. 45 minutes: 20 code, 15 tests and docs, 10 the script. No benchmark.

## Production files
- `trainworld/pipeline/realroute.py#Graph`
- `trainworld/pipeline/reallevels.py#assign`
- `trainworld/pipeline/realcorridors.py#build`
- `trainworld/pipeline/realauto.json`
- `trainworld/pipeline/test_real_tram.py`
- `trainworld/pipeline/test_realnet_world.py`
- `trainworld/docs/architecture.md`

VERDICT: simplest

## After the plan check (orchestrator, 01-02 05:35; these win over the text above)
Check: notes/T-8774-check.md, passed with fixes.
- `test_monorail_above_subway` passes `monorail_edges={0}`, so that it still tests a monorail over a subway tunnel; a maglev case stands beside it.
- The look for the monorail's own track at 150 m takes more than 8 nearest points (`query_ball_point`, or `k=40` as in the trial script).
- The scratch check on Busan leaves line 4 out of the monorails: in the 12-31 corridors it still has that kind.
- Tokyo's two stations come along only if Tokyo is made again anyway.
