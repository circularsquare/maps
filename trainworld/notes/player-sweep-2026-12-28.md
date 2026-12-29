# Player feedback sweep, 12-28 (after 0.5.2 and 0.5.2.1)

Continues `player-bugs-2026-12-24.md`. Read: 1,008 Discord messages (12-25 20:42 to 12-28 09:47; 73 bug reports, 432 general, 482 screenshots, 21 suggestions) and 172 in-game reports not sorted since 12-22, about 95 of them newer than the last look. Older ones were only put in a group.
Times are local. 0.5.2 went live 12-26 about 12:58, 0.5.2.1 on 12-27 at 17:36. In-game reports say their version; Discord doesn't, so there it is judged by time.
Causes were read from the reports, notes and tasks, seldom from code. Nothing was run and no save was opened. "Could hit" is a guess unless a count is named.
Twitter/X: we have no reader, so not looked at. One tweet by zsaku came in through Discord (last table).

## Bugs, most important first

| What | Who and ids | Version | Verdict | Reach |
|---|---|---|---|---|
| Trains use one or two platforms at a line's end, or limit it to 15 an hour, though the station has more or is a Terminal | In-game 1798281356, 1798345522 (supatsukuri, Kyoto), 1798332778 (tkd-alakawa, Johannesburg), 1798376448, 1798377774 (Tokyo Chuo, 4 platforms), 1798286259 (raiascos), 1798298250, 1798405070 (quad, no crossover between the rapid pair). Discord: Connor, Dale X, tengen ("spent 50b", 1586996739611566080 and on), Rai, jam | 0.5.1.1 to 0.5.2.1 | Known, open as T-7911 (P3, design for Anita). Master only explains it better (T-8116, T-8140) | About 12 players, the top complaint. Anyone with a busy last stop |
| Track and lines not drawn, though they are there | 1798294889 (Safari), 1798319385 (Brave), 1798387392 (Edge, Iris Xe), 1798444627 (Chrome, Iris Xe); older 1798108502, 1798119781, 1798140188, 1798151770 | 0.5.1.1, 0.5.2, 0.5.2, **0.5.2.1** | Known, open as T-8092 (P3), which was filed for one player. T-7650's fix isn't enough. 1798444627 had 2532 strokes and 177 coloured pixels. T-7302 (next update) changes that drawing. Suggest P2 | 8 reports, 3 since 0.5.2. Two of those 3 have the same graphics chip (Iris Xe 0x9A49), a common laptop chip |
| Map graphics lost or refused | 0.5.1.1: 1798177176, 1798203746 and 1798247744 (same phone), 1798222349, 1798257638, 1798260117 and 1798296242 (same PC), 1798278710, 1798291718, 1798258356 (kaag), 1798308116 and 1798308133 (fejo). 0.5.2: 1798358951 (baiyeawa), 1798394989, 1798401552 (fejo). 0.5.2.1: 1798451369, 1798454352 (both Mali-G52 phones). Discord: pugl 1586735681336774708 | see left | Known: T-7628 (P1), count due this evening. Two reports from 0.5.2.1 are both "won't open" on the same kind of phone | About 13 players. notes/graphics-refused-2026-12-27.md: much of the rise is better counting |
| Out of memory, mostly phones and iPads | 1798195216 (dnlumsden, 2333 stations), 1798202099, 1798211082, 1798237850, 1798301421, 1798280337, 1798272723 (kakeruojh), 1798308593, 1798376590 (0.5.2) | 0.5.1.1 but the last | Known: T-7717, T-7505 (in 0.5.2). Only one report since | 9 players; phones with big saves |
| Riders don't board at a line's end when trains call at both platforms there: trains leave empty and fill from the second stop. The panel shows 305 departures and 0 boardings at Xinzhuang | Dale X 1586970067894280328, 1586970357829468203, 1586971097339920455 to 1586971961928712345, save 1586993979713519668 | 0.5.2.1 (by time) | **New, not settled.** Setting "boarding only" didn't help. Likely cause: clicking the other platform at a line's end adds a second visit a round trip later (notes/T-7911.md). T-7671 (0.5.2) changed riders at such ends. On master that click moves the end (T-8050), so new lines shouldn't get this; whether lines already built so are mended isn't checked. His save is in `artifacts/trainworld/feedback/discord/bug-reports/`, not opened | 1 player, but Discord players teach each other this layout as the way round the 15 an hour limit |
| "No route" or strange routes though the track joins | 1798290542 (kakeruojh), 1798381441 (Yamanote loop, new Tokyo game), 1798399554 (switchback, crossover laid at a middle stop), 1798447639 (0.5.2.1), 1798377646 (taiyaki, near Ota). Discord: tengen 1586962124503126206, 1586963217673097289; Connor 1586540760822714509; Avenlos 1586844406391115837 | 0.5.1.1 to 0.5.2.1 | Can't be settled one by one. T-7906 (0.5.2.1) fixed one cause: a track of a two-track station made one way | 9 players |
| An express waits behind the slow train instead of passing | 1798337522 (Kikuna, pictures) | 0.5.2 | Not T-7193 (track lead, 12-29): the local is on the passing track and still leaves first, so it is the timetable. Sent before T-8089, which is on master since 12-28 03:32: look at Kikuna again on the next update | 1 more, 5+ in all |
| The lines listed for one track of six are those of another track; inside and outside look swapped | 1798408322 (Shin-Osaka, pictures); perhaps the same: Andy 1798209216 (picks platform 4, panel shows 3, Alabang) | 0.5.2; 0.5.1 | New, likely real. T-7971 (0.5.2.1) changed what one picked track highlights; not checked whether it fixes the list | 2 players; anyone with 4+ tracks at a station |
| Trains stand facing each other for good on single track by a junction (Braintree) | Connor 1586381441921450046, 1586381753667428384 | 0.5.1.1 | Not settled. T-8098 on master (trains waiting for each other at junctions) is near. Save attached, not opened | 1 player |
| Trains get minutes of waiting where lines merge | 1798269194 (+5:35, London), aevrin 1586282331843330140 | 0.5.1.1 | Maybe T-8098 on master | 2 players |
| Single track warning on double track | weik! 1586383315579961404, Connor, and a third player at Sinnae; 1798212237 (WeChat browser) | 0.5.1.1 | T-7829, T-7844 in 0.5.2 may have fixed it. No report since | 4 players |
| A line shows 0 riders after it is built until a stop is changed | lge4343 1798443026 (Nanjing lines 5, 6, 7; the calculation was still running), ttcm 1586596946951544845, 1586597191269482658, 1586572230047834264 (Boston, share link) | 0.5.2.1; by time 0.5.2 | Not settled. T-7944 on master may help | 2 players |
| Very big networks are slow: name toggle 7-8 s, platform change, hit testing over 1 s | lge4343 1798192379, 1798219162, 1798376979; shota_ito 1798336318 (slow since 0.5); (✿^‿^) groups of 10+ lines lag 1587118992667971796, 1587119349867483248; alain831 1798191847 (crowding "goes on forever") | 0.5.1.1 to 0.5.2 | Known: T-6494 family and the edit-speed list. The laggy group of 10+ lines is new | 3 players |
| Lines broken after opening a 0.4 save, tram loops don't work | Edoardo 1798277818, 1798278311; weik! 1586807710639198252 | 0.5.1.1 | T-7863, T-7886 in 0.5.2; T-7469 open | 2 more, many in all |
| Income falls a lot without an edit (50B to 16B over 600 days) | basemeduka40168 1798360147; Windowsy and J: Manila share 12.3 to 11.6% | 0.5.2 | Not settled; like J's and Demi's on 12-24 | 3 to 5 players |
| Crossovers the game adds land in the wrong place, or your own aren't recognised | Okamae Kosato 1798451405 (0.5.2.1), 1798184912 | 0.5.2.1, 0.5.1.1 | Known: T-7751 (landing 3 open). There is a setting to turn them off | 2 more |
| Boarding only or disembarking only, set on one line, changes other lines at that platform | Dale X 1586958818837930046 to 1586959737067675800 ("serious issue") | 0.5.2.1 | As built (T-3977, T-5274: the edge or both lines). Two asked before (g312) | 3 players |
| Station preview lists 7 tracks for 4 while a blueprint is over built track | weik! 1587101964825661572 | 0.5.2.1 | Display only; right after Construct (Dale X) | 1 player |
| Line panel can't open in old browsers (`:popover-open`) | 1798226805 (Firefox 115), 1798271366 (Chrome 111) | 0.5.1.1 | Fixed in 0.5.2 (T-7843) | - |
| Building a loop adds one-way stations again and again | 1798181125 | 0.5.1.1 | Likely fixed in 0.5.2 (T-7764) | - |
| Trips of some cities never load | kaag 1798258356 | 0.5.1.1 | Fixed in 0.5.2.1 (T-7989, T-7937) | - |
| Some trains don't follow the exact timetable | 1798333289 | 0.5.2 | Maybe T-8089 or T-8028 on master | 1 player |
| Too many train sets shown | 1798255208 | 0.5.1.1 | T-7653 on master may be it | 1 player |

## Small ones

| What | Id | Verdict |
|---|---|---|
| Anglesey has no land on the map (picture) | Emily! 1586931985064923289 | New: the island is drawn as sea, roads still there |
| Peniche is in no zone | fanassymic 1586494759260655626 | T-5059 |
| Paco Church stands in Manila Bay | juna 1586555976285425664 | New, one landmark |
| Walking -3 trips, -0.0%, in a trip length hover (Paris) | adrian 1586461266296447147 | New, harmless rounding |
| Two-line line symbols lose the diamond and split a long word | 1798307123 | Not found in the tasks (0.5.1.1) |
| Ring lines have no line symbol on the schematic | jinglinliu 1798361782 | New, g226 |
| A hover hides the dotted track direction when drawing down and right | 1798221460 | New |
| A boarding hover covers the numbers in the line view | HWTra 1586739357962866708 | New |
| Firefox says out of memory on a cached load, fine after a forced refresh | tengen 1586515131129659424 | Not settled |
| Articulated bus says peak load 88% until the headway changes | Stormy Kara 1586208213597028505 | Not settled |
| "Too close" at a junction; a branch from a crossover works | ttcm 1586932565078573176, Max Xiong | By design (5 m rule), a workaround was given |
| Track look at far zoom, line drawn wonky | weik! 1586425649273512099 | T-7302 changes this drawing |
| Riders move between neighbouring stations | HWTra 1586433802908082196 | Shown figures 4,900 and 4,700: normal |
| Riders walk 11 to 20 min to the wrong station | Kai, qiallo 1587050402417999953 | Route choice, not settled |
| Wait counted twice at timed transfers across a platform | kaz_lightnovel 1798362629 | Design question |
| Trams can run onto train track | 1798338784 | Rule question |
| Trip lengths in some Chinese cities too short | 1798279615 | Demand, not settled |
| Gone after a refresh | Rai 1586714703806332948 | Not settled, no detail |
| Political comment (Taiwan) | kaag 1798377367 | No request, g243 |

## Wishes and questions

| What | Who | Stands |
|---|---|---|
| A simpler way to build stations and passing, as in 0.4 | kimita-h 1798219967, 1798308593, 1798120143, 1798260597 (tracks added by themselves for 2 platforms); others in g340 | New group. Same root as T-7911 |
| Service patterns: short turns, commuter and express, own departure times, depots for a timetable | Rintoku 1798275990, Wildan 1798374736, 1798387802, 1798250724, 1798295401, jinglinliu 1798361673; Discord: PennRail, fluorite | T-5456, g158, g040. 8 players |
| Depots | some on Discord want them; Max Xiong, Demi, Amberley and weik! firmly don't | Decided: no depots, ever (Anita 11-29, DECISIONS.md), and no splitting or joining trains |
| Two trams at one stop, 6-car trams | Aidan 1798241493; Javer, ttcm +1 (1586629421056528449) | g262, 4 players |
| Separate names for joined stations and bus stops | nishiyamatakao 1798298409, aejormor 1798305532, massan16 1798356285 | A link button in the station header exists since 0.5; aejormor's picture shows the complex panel, which hasn't got it. g106, g207 |
| Bus stops with different roads or stops per direction | Us1_Marc, Pikaguif, adrc1 | 3 players |
| Trains above 320 km/h | 1798260104, jinglinliu 1798427683 | Anita kept 320 (T-3337). Maglev is on master |
| Fares by peak, group or mode | 1798175745; Demi, Kai | g001 |
| Add demand anywhere in sandbox | 1798347151, sagodu | g078, T-3857 |
| Merge saves, airport parking | riley; Maurice Yiu 1798275185 | g254 (said no), g299 |
| Sell unused vehicles | 1798116488 | Said no 10-17 (T-028) |
| Bigger timetable and schematic, stretch it | 1798209697 | New |
| Only-intercity mode | 1798328498 | T-3854 |
| Hard mode and challenges | hydro 1798403070; random events: weik!, Bulest, Kim Minseok | - |
| 12-hour clock; rename saves; coach buses at 100 km/h; tunnel at even height | 1798237027; 1798359040; 1798360649; 1798202400 | g193; not checked; g173; g023 |
| Load chart by hour, Translohr | Edoardo 1798278311 | - |
| Instructions in Japanese | 1798434776 | New |
| What "deactivate cities" does | Positive_Sum | A question |
| Company name and logo (Emily!); app to install (Dafisha); bus stop names from cross streets (Connor); trains per hour as track color (Fumi 1586318992404910151); platforms closer (Javer); slow Construct on phones (WestYellowstoneFanatic); quad with one high speed pair (tengen, T-6873) | Discord | One each |
| Language channels | Lucy*, Dale X | Anita made Chinese and Japanese ones today |
| Local lines in Honshu lose money even with one car; an hour of calculating per edit; 8.6 GB | zsaku, a tweet linked by ttcm 12-26 | Speed is known work |

## What they like

Station timetables, the bus schedule view, articulated buses and bus stop names (Stormy Kara), trams in Vienna (Katia), Guilin joined up (qiallo), the schematic (Amberley), "built like something the creator uses often" (Javer), that it stays simple without depots (Demi, Max Xiong). 482 of the 1,008 messages are in the screenshots channel, mostly people showing networks.

The in-game reports are all in groups in `board-requests.json`; the new groups are g380 to g401.

### Where this look stopped

Looked at 09:47 on 12-28. Newest read: bug-reports 1587119349867483248, general 1587118781665120410, screenshots 1587117662784323646, suggestions 1587117655100235837, in-game 1798454352-2a45dc8d.
