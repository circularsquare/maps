# T-8661: no two real lines run the same stops

Written January 1 from the code on master, the 63 kept plans (`artifacts/trainworld/scratch/real63/out`) and the shipped saves. Scripts and full lists are in
`artifacts/trainworld/scratch/t8661/`. Nothing in the pipeline was changed. Trains an hour are at the peak.

- Rome needs no code. The Rome that ships has 40 lines, one FL6 and no line 41. The kept plan used in T-8572's proof has 42, because its map extract was cut
  without the city's leave-out list. All three doubles are on that list since a2a075a21, and every full build cuts a fresh extract.
- The real problem is Saint Petersburg (18 extra lines) and Moscow (16), then Osaka (6), Fukuoka (3), Paris (2) and one each in
  Berlin, Chengdu, Melbourne, Santiago and Taiwan. Lisbon's one goes with a fresh extract, like Rome's.
- Rule: lines of one mode with the same stops become one line. Their trains are added only where they come from a timetable. Mapped lines keep the busiest one's trains.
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
1. **Mapped lines, in `cmd_drop`, after the keep list has picked.** One line per mode and stop list, either way round. Rings match only in the same direction, whichever
   station they start at. The line with the most trains over the three periods stays as it is, name and colour too; on a tie the first. Print one log line per group.
   It has to come after the keep list: Moscow, Saint Petersburg and Chengdu pick lines by name, and merging first loses one of Saint Petersburg's stop lists and adds
   one in Moscow. After it, no stop list is lost or new in any city, and a second pass picks the same lines (tried on all three).
2. **Timetable lines, in `cmd_net`,** after the lines that collapsed are dropped and before the colours: same match, trains added for each period. Only Paris has any.
   The hand-made cities don't go through `cmd_drop`, so this part can't sit there.
3. **Not added for mapped lines**, against the suggestion in the task: the numbers are guesses per route, or one frequency tagged once for each direction. Added,
   Vitebsky - Pavlovsk would ask for one line with a train every 55 seconds. Where the real railway runs more than 7 an hour, that is the guess to mend, in T-8638.
4. **Nothing for shorter lines:** short runs of one route already share its trains, and the others are services of their own.
5. **Nothing for lines that go back on themselves:** London's Hounslow, Kingston and Cannon Street loops, Saint Petersburg's tourist tram and PATH via Hoboken really do.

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
- `trainworld/pipeline/realnet.py#cmd_net`
- `trainworld/pipeline/realconfig.py`
- `trainworld/pipeline/test_realauto_rates.py`
- `trainworld/docs/architecture.md`
## Proof
- Tests (the match itself goes in `realconfig.py`, used by both places): twins one way and reversed become one; two modes stay two; opposite rings stay two, the same ring from another station is one; mapped trains not added, timetable trains added; a listed line whose twin stays is not lost.
- Build Saint Petersburg, Moscow, Osaka, Fukuoka, Chengdu, Rome and Lisbon from **fresh** extracts, and Paris its own way. No twins but Berlin's and Hong Kong's rings, line counts 71, 86-87, 154, 34, 20, 40, 25, 95, every line running, Rome's FL6 at 6.
- `realcompare` will hold Saint Petersburg (15% fewer trains, its limit is 10%) and may list lost route names in both Russian cities. Each needs its accept reason. Anita should see these counts first, together with T-8638's.
## Order
T-8593 (`realnet.py#cmd_geom`) and T-8573 (`realcorridors.py`) first, then this, then T-8641 (`realcorridors.py`) and T-8653 (`realnet.py#load_osm`, `#build_lines`). No function is shared; only `test_realauto_rates.py` and `architecture.md` meet. The track figures above are from before T-8573. T-8638 after this: it then has far fewer lines to share out.
## Estimate
Sonnet. About 20 minutes for the code and tests, 30 for the eight builds on 2 cores.
