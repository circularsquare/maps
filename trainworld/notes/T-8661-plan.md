# T-8661: no two real lines run the same stops
Written January 1 from the code on master, the 63 kept plans (`artifacts/trainworld/scratch/real63/out`) and the shipped saves. Scripts and full lists are in
`artifacts/trainworld/scratch/t8661/`. Nothing in the pipeline was changed. Trains an hour are at the peak.

- Rome needs no code. The Rome that ships has 40 lines, one FL6 and no line 41. The kept plan used in T-8572's proof has 42, because its map extract was cut
  without the city's leave-out list. All three doubles are on that list since a2a075a21, and every full build cuts a fresh extract.
- The real problem is Saint Petersburg (18 extra lines) and Moscow (16), then Osaka (6), Fukuoka (3), Paris (2) and one each in
  Berlin, Chengdu, Melbourne, Santiago and Taiwan. Lisbon's one goes with a fresh extract, like Rome's.
- Rule: lines of one mode with the same stops become one line. The busiest one's trains stay, not the sum. Paris, whose trains are a timetable's, is mended where its lines are made.
- Lines that are a shorter part of another stay. Lines that go back on themselves stay: the only false one was Rome's, already left out.
## The count
2,249 lines in the 63 kept plans. "Extra" is how many lines would go if each group of twins were one line (either way round counts as the same).

| Kind | Lines | Where |
|---|---|---|
| Extra twins | 57 | see below |
| Shorter part of a line of the same name | 133 | 116 are short runs of the same route; 17 are another route, 10 of those in Osaka |
| Shorter part of a line of another name | 106 | Moscow 23, Melbourne 17, Barcelona 16, Osaka 12, Saint Petersburg 11, Taiwan 4, others 3 or fewer |
| Stops at the same station again on the way back | 14 | London 4, Moscow 3, Saint Petersburg 2, one each in Dubai, Melbourne, New Delhi, Osaka, Singapore (rings not counted) |

City: lines / extra twins / shorter, same name / shorter, other name. Cities with none of the three are left out.
- mos 103/16/0/23, sai 89/18/0/11, osa 160/6/14/12, fuk 37/3/1/3, ber 122/2/10/2, par 97/2/2/0, mel 108/1/16/17, tw 53/1/2/4, hon 37/1/5/3, rom 42/1/1/1
- lis 26/1/1/0, chg 21/1/0/0, san 16/1/0/0; sha 30/1/1/0, xia 13/1/0/0, zhe 12/1/0/0 (the last three were rings, gone since T-8571)
- bar 43/0/2/16, lon 168/0/21/0, seo 42/0/12/0, gua 40/0/10/0, nyc 108/0/6/3, mum 24/0/4/2, cic 36/0/4/0, bei 38/0/3/2, ngo 69/0/3/0, tor 40/0/3/0
- ben 8/0/2/0, wdc 17/0/2/0, shz 25/0/1/2, bru 37/0/1/1, mad 33/0/0/2, sdj 17/0/0/1, spk 9/0/0/1; cai, cho, chs, ist, qin, tai one shorter line of the same name each

**The ten worst groups** (trains asked now, all together, and after):
1. Saint Petersburg, Vitebsky station - Pavlovsk: 9 lines (Oredezh, Posyolok, Pavlovsk, Cholovo, Chashcha, Novinka, Antropshino, Kobralovo, Luga), 65 > 7.25
2. Saint Petersburg, Ladozhsky station - Geroyskaya: 6 lines (Pupyshevo, Budogoshch, Nevdubstroy, Mga, Kirishi, Voybokalo), 42 > 7
3. Moscow, Leningradsky station - Alabushevo: 5 lines (Tver, Konakovo, Podsolnechnaya, Reshetnikovo, Klin), 33 > 6.6
4. Saint Petersburg, Baltiysky station - Lesnoe: 4 lines (Stroganovo, Mshinskaya, Siverskaya, Luga), 29 > 7.25
5. Moscow, Savyolovsky station - Trudovaya: 4 lines (Iksha, Dmitrov, Savyolovo, Dubna), 27 > 7.1
6. Moscow, Paveletsky station - Privalovo: 4 lines (Uzunovo, Kashira, Mikhnevo, Ozherele), 24 > 6
7. Osaka, Motomachi - Nishidai: KK and HS, 36 > 23.75
8. Chengdu, line 19 twice, 30 > 15
9. Moscow, Kresty - Bekasovo: 2 lines, 15 > 7.5
10. Saint Petersburg, Vitebsky station - 34 km: 2 lines (Velikiy Novgorod, Novolisino), 14.5 > 7.25
## Where each kind comes from
`load_osm` takes each route on the map (its master, or a lone relation) by itself, cuts the stops outside the area, and gives it trains: the mapped frequency if there is
one, else a guess of about 7 an hour. Routes never meet after that, so nothing notices two that are now the same.
1. **Different services cut short by our edge.** Nearly all of Moscow and Saint Petersburg, Berlin RE10/RB43, Santiago, Melbourne's Ballan line, Osaka's special rapids. Each got its own guess.
2. **One service mapped as two one-way routes.** Each is given a way back. Fukuoka's Nippo Line, Osaka's Mizuma Line and Miyazu Line.
3. **One service under two masters or refs.** Chengdu 19, Osaka A/G and KK/HS, Fukuoka JA, Taiwan Hsinchu - Liujia.
4. **Timetable trips split in two groups.** Paris RER A (2.1 and 12.1) and V (2 and 2). These trains are real.
5. **Not twins:** Berlin S41/S42 and Hong Kong 705/706 go opposite ways round one ring. T-8653 makes them one-way, so both must stay.
## What to do
1. **Mapped lines, in `cmd_drop`, after the keep list has picked.** Lines are one when mode, high-speed or not, and stop list are the same. Which ways round count:
   a line with two different ends matches either way. A ring (at least three stops, only the first one repeated, as `load_osm` tests it) matches only in the same
   direction, whichever station it starts at. Any other line that ends where it began, such as a loop on a stem, matches only the very same list. It comes after the keep list because Moscow, Saint Petersburg and Chengdu pick by name: merging first loses one Saint Petersburg stop list and adds one in Moscow.
2. **Which line stays:** the one with the most trains over the three periods; on a tie the first in the network. It keeps its own name, route, cars and times. What was set
   by hand for a twin moves over: every `at_station` stop, and the twin's color if it has none itself. This matters today in Fukuoka: of the two Nippo lines,
   "Yukuhashi - Nobeoka" stays and takes "Nobeoka - Yukuhashi"'s `at_station`, or the line would end off Yukuhashi's station again. Nothing looks a row of `realnet_ends.json` up by line name after that.
   One log line per group: the stops' ends, who stays, who goes, with route ids and trains.
3. **A second attempt of a build** runs `cmd_drop` on the list already merged. `kept()` then picks the same lines (tried on all three), but reports every merged name as missing.
   So `cmd_drop` marks the network JSON once the keep list has picked, and skips the keep list where the mark is. `cmd_net` writes the file anew, without it.
4. **Paris, in `build_lines`:** where a route would keep a pattern and its exact reverse as two lines (never a ring or loop), the busier one stays and takes the other's trips.
   Its timetable says direction 1 for some trips that run as direction 0. Only when both would be kept: turning every reversed pattern also moves London's trains between branches (168 > 170 lines).
   Tried on all 63: only Paris changes, 97 > 95 lines, RER A 14.25 and V 4 trains an hour, 830 in all. No second pass in `cmd_net`.
5. **Trains are not added for mapped lines:** they are guesses per route, or one frequency tagged once for each direction. Where the real railway runs more than 7 an hour, that is for T-8638.
6. **Not covered:** Sendai (`sdj`) is mapped but made by hand, so it never runs `cmd_drop`. It has no twins, nor do the other hand-made cities. Shorter lines, and lines that really go back on themselves, stay.

**What it does to the track** (laid in scratch from the kept plans, master's corridors and T-8572's realsave):

| City | Lines | Asked | Run | Trains | Track with 3 or more double tracks |
|---|---|---|---|---|---|
| Saint Petersburg | 89 > 71 | 776 > 651 | 783 > 667 | 892 > 768 | 55 > 20 km (26 km of six double tracks goes) |
| Moscow | 103 > 87 | 910 > 809 | 892 > 818 | 1,305 > 1,172 | 78 > 5 km |
| Rome, no FL6 double, no line 41 | 42 > 40 | 226 > 214 | 231 > 226 | 317 > 301 | 12 > 4 km |

Lines without a twin keep their trains: Saint Petersburg 626 > 628, Moscow 751 > 760. Rome's FL6 runs 5.97 of 6, as in the shipped save. With only the FL6 double gone it runs 2.6: line 41 was the worse one.
Asked elsewhere: Osaka 1,146 > 1,115, Fukuoka 251 > 245, Chengdu 303 > 288, Berlin 849 > 842, Santiago 147 > 140, Melbourne 424 > 421, Taiwan 310.1 > 309.8, Paris 830 both.
## What a player sees
- Saint Petersburg and Moscow: one line where up to nine lay on top of each other with the same stops, fewer trains on those railways, and far less side by side track.
- Osaka, Fukuoka, Paris and the single cases: one or a few lines fewer in the list. Paris keeps all its trains. Rome: nothing, if it is built from a fresh extract.
- Only new games. The kept line keeps its name, so one that ends at our edge can still be called "Vitebskiy vokzal - Oredezh", as today.
## Production files
- `trainworld/pipeline/realauto.py#cmd_drop`
- `trainworld/pipeline/realnet.py#build_lines`
- `trainworld/pipeline/test_realauto_rates.py`
- `trainworld/docs/architecture.md`
## Proof
- Tests: reversed twins become one; two modes, or high-speed and not, stay two; opposite rings and opposite loops on a stem stay two, a ring from another station is one; trains not added; `at_station` and color move over; a second `cmd_drop` changes and reports nothing; a route's reversed pattern adds its trips.
- **Every merged group by name**, all 63 cities, fresh extracts: `artifacts/trainworld/scratch/t8661/groups.txt` (script `groups.py`): 27 groups in nine cities, 2,235 > 2,188 lines, plus Paris. The build's log lines must say the same; someone reads both. Apart stay S41/S42 and 705/706.
- Build from fresh extracts: sai 71 lines, mos 86, osa 154, fuk 34, ber 121, chg 20, mel 107, san 15, tw 52, rom 40, lis 25, and par 95. Every line runs, Rome's FL6 at 6 an hour, Fukuoka's Nippo Line ends in Yukuhashi's station.
- **Comparing without hiding other losses.** `--accept` lets everything of a city through, so it comes last. Build each city with a merge twice from one tree, before and after this change. (a) `compare` the "before" save with the shipped one: any STOP there is not ours and gets its own answer. (b) `compare` the two builds, one city at a time so that all lines are printed. Only these STOPs are expected: lost routes that are all "goes" names in `groups.txt`, and Saint Petersburg's 15% fewer trains. Anything else is looked into before any accept. In scratch (b) gave 17 lost names in Saint Petersburg, 12 in Moscow, no lost station, and one to look at: Savyolovsky - Lobnya's trip 72 > 96 minutes. Anita gets the two cities' counts as a note.
## Order
T-8593 is on master. Then T-8573 (`realcorridors.py`), this, T-8641 (`realcorridors.py`), T-8653. T-8653 also changes `build_lines`, so it starts from this one. T-8638 and T-8657 after. The track figures above are from before T-8573 and T-8593.
## Estimate
Sonnet. About 25 minutes for code and tests, then 21 builds (nine cities twice, three once), about 75 on 2 cores.
