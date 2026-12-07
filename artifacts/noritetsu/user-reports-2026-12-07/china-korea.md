# noritetsu user reports, 2026-12-07: China and Korea connections

Diagnosis only: no project file was edited, nothing was built. Probes read the shipped
`dist/data/cn` and `dist/data/kr` (builds of 2026-12-02/03) and the extract they were built from
(`data/proc/cn` and `data/proc/kr`, both 2026-09-30). Scripts and outputs are in
`C:\Users\anita\AppData\Local\Temp\claude\s\908190862369\scratchpad\cnkr_reports\`.

The reports:

- **A** (Puffinman): many connecting lines (renrakusen) are not shown and cannot be recorded,
  especially in China and South Korea, where many lines are shown disconnected.
- **B** (Vulpes1agopus): the network around Yantai looks disconnected; a journey across several
  lines in China needs every interchange clicked, where in Japan one pick covers it (because
  Japan's OSM has named-train relations like Nozomi running over several register lines).

## Short version

| report | real bug? | cause | fix | cost | confidence |
|---|---|---|---|---|---|
| A | yes | Connecting track in China and Korea belongs to no line. It is drawn, but in the near-invisible grey for track no line runs over, and it can't be clicked. China and Korea have no junction nodes at all, so the page's junction routing never applies there. Worse than the curves: many register lines stop at their last station of their own and never reach the hub where they meet the next line (Beijing West, Shijiazhuang, Xining, Bengbu South, Yeongju, Gangneung, Hongseong). | cn and kr rebuild: carry line ends on to the hub or junction they physically meet, and build passenger connecting lines as short lines ending at junctions | a reader change in `cn_register.py` and `kr_register.py` (plus a served-sections rule, since OSM China has almost no route relations), a trial, then two rebuilds | high on the cause, medium on how much a fix recovers |
| B, Yantai | yes, but the cause changed | Yantai South (Yantai-nan, 烟台南) is not a station on the map at all. It closed on 2025-10-28 for a rebuild (reopening planned 2027-06-30), and OSM has tagged its whole track layout `railway=abandoned` since 2025-11-28. Around it, four lines stop short of each other, so Yantai station is reachable only by one 13.7 km line. | rebuild as in A for the line ends (Qingdao North to Yantai becomes traceable); a refresh (N-016) would **not** help now: current OSM is unchanged | as A | high |
| B, cross-line | by design, but it bites much harder in China | The trace only changes line at a station the rider clicks (the help text says so). Japan and Korea get away with it because OSM has named-train relations over the high-speed lines (Korea: 22, KTX, SRT, ITX and others). China has 39, nearly all local trains. | page-only: let a trace leg change line at a station by itself (shortest path with a change penalty) | about 150-250 lines in `index.html` and 2-4 new strings | medium: it works where the line model is whole, and picks wrong lines where it has the gaps in A |

## A. Connecting lines in China and Korea

### What a rider sees, layer by layer

**Drawing (the tiles).** Connecting track is drawn when OSM tags it main, branch or unstated
(`build_tiles.rank_of`), which is nearly all of it. But track no line runs over gets `n = 1`
in the tiles, and the page paints that `#d2d2ce` on the light map (`#303030` on dark) at 0.6 of a
branch's width, and leaves it out of click targets (`NO_LINE`, `TRACK_HIT_FILTER`, index.html
around line 989). That is Anita's 2026-10-04 call ("much more subtle gray ... almost
invisible"), made for Mexico's freight network. So a passenger connecting curve, or the
missing end of a line, reads as a gap between two coloured lines. That is the "shown
disconnected" part, and it is the drawing faithfully showing the line model.

**Line model (lines, sections, stations).** China's register lines are OSM's named track with
12306 passenger stations placed on it (cn_sources.md "Stage 1"); Korea's are the legal lines of
Korail's distance table (kr_sources.md). Both cut lines only at stations. Measured on the
shipped data:

- **No junction nodes.** China has 5 (all border points: Futian, Dong Dang, Boten, Erenhot,
  Dandong); Korea has 0. Europe's registers end 3,606 lines at junctions, and the page's
  junction machinery (through-junction offers on a line's diagram, `junctionRoute` for traces)
  is built on those. In China and Korea it never fires.
- **Connecting lines are lines only when they happen to have a station at each end.** China has
  11 lines named 联络线 or 直通线 (Wangwan, Yuhua, Anqing, Huaixiao...), each between two
  stations. Korea has 천안직결선 (Cheonan direct line) and 안산연결선 (Ansan connection).
  Korea's distance table lists the curves themselves (시흥 (Siheung), 대전남/북 (Daejeon south and
  north), 대구북 (Daegu north), 건천 (Geoncheon), 강릉삼각 (Gangneung triangle)...), but none was
  built: they have no stations.
- **Lines stop at their last own station.** `extend_ends` carries a line on to a station
  within 30 km beyond its track; past that, the rest of the line's own named track is left
  grey. Some of the biggest cases:

| place | what is missing | effect |
|---|---|---|
| Beijing West (Beijing-xi, 北京西) | Lines at the station: 京雄城际线, 西长线, 京广高速京西联络线 (the Jingxi connecting line, only as far as Yamenkou East). Neither the Beijing-Guangzhou high-speed line nor the conventional Beijing-Guangzhou line calls there. 13 km per track of the connecting line's own named track to the high-speed line is on no line. | A G train from Beijing West to Shijiazhuang, Wuhan or Guangzhou South can't be traced at all. China's best-known high-speed journey. |
| Shijiazhuang (石家庄) | 石太客专线 (Shijiazhuang-Taiyuan high-speed) is built only Yangquan North - Taiyuan South (102.9 km); its 100 km into Shijiazhuang is grey | Shijiazhuang to Taiyuan South traces on the conventional 石太线, the wrong line |
| Xining (西宁) | 青藏线 (Qinghai-Tibet line) starts at Huangyuan (湟源), about 50 km out | the whole Qinghai-Tibet network, 2,081 km and 12 stations, is an island no trace can enter from the rest of China |
| Bengbu South (蚌埠南) | 合蚌客专线 (Hefei-Bengbu) stops at Huainan East | Hefei to Bengbu South can't be traced |
| Xiahuayuan North (下花园北) | 崇礼线 (Chongli line) is built only Taizicheng - Chongli (15.9 km); 50 km to the Beijing-Zhangjiakou line is grey | the Winter Olympics trains to Taizicheng can't be traced from Beijing |
| Nanning (南宁) | 南珠高速线 (Nanning-Zhuhai high-speed) is built only Hengzhou - Yulin North | no trace from Nanning |
| Seoul / Yongsan to Gwangmyeong | 시흥연결선 (Siheung connection) is no line; 경부고속선 (Gyeongbu high-speed line) starts at Gwangmyeong | with register lines, Seoul to Busan by KTX needs Geumcheon-gu Office and Gwangmyeong clicked, and the Geumcheon-gu Office - Gwangmyeong leg only works because OSM's Line 1 Gwangmyeong shuttle (수도권 전철 1호선) happens to run there. The KTX named trains cover it in one pick. |
| Suseo (수서) | 수서평택고속선 (Suseo-Pyeongtaek high-speed) is built only Suseo - Dongtan; Dongtan to the Pyeongtaek junction (28 km per track) is grey | SRT trips continue only on the SRT named-train relation, which ends at Cheonan-Asan |
| Yeongju and Gangneung | register 영동선 (Yeongdong line) runs Bonghwa - Jeongdongjin; Yeongju - Bonghwa (13 km) and Jeongdongjin - Gangneung (12 km) are grey | 180 km, 20 stations of Yeongdong and Taebaek lines form an island for register lines (OSM's Yeongdong line reaches Yeongju, not Gangneung) |
| Hongseong (홍성) | 서해선 (Seohae line) intercity piece is Seohwaseong - Hapdeok; Hapdeok - Hongseong (24 km) is grey | the 2024 intercity line is an island of 5 stations |
| Gyeongju | 중앙선 (Jungang line) stops at Ahwa; the new alignment to Gyeongju (22 km) is grey | Cheongnyangni to Gyeongju by KTX-Eum can't be traced to Gyeongju |

**Island count** (stations joined by any section of a heavy-rail register line, so the places a
trace can go between however many stops are clicked): China 43 islands, the main one 113,862 km
of 123,025 (93%); Korea 6, the main one 3,844 km of 4,176.

**How much passenger connecting track belongs to no line.** Drawn heavy rail (`railway=rail`,
the tiles' passenger filter) that no register line covers, grouped into connected pieces, kept
where a piece touches the track of two or more register lines and is mostly `highspeed=yes`,
`railway:traffic_mode=passenger|mixed`, or on an OSM route (script
`p8_unowned.py`; km are per OSM way, so double track counts about twice):

| | all drawn track on no register line | pieces joining 2+ register lines | ... with passenger evidence | ... of them at most 40 km (curves and short line ends) |
|---|---|---|---|---|
| China | 61,597 km (4,054 pieces; most is freight) | 38,866 km (1,117) | 6,494 km (444); 3,868 km high-speed | 2,533 km (399); 1,736 km high-speed |
| Korea | 591 km (144 pieces) | 266 km (47) | 223 km (25); 176 km high-speed | 223 km (25) |

So roughly 1,250 route-km in China and 110 in Korea of passenger connecting track and line ends,
plus some 2,000 route-km more in China of whole high-speed lines that were never built (淮蚌,
乌大, 宜兴, the missing halves of 合新 and 南珠: a separate problem, station placement, not
connections). China examples of named high-speed connecting lines on no line: 上饶东南/西南联络线
(Shangrao, joining Hefei-Fuzhou and Shanghai-Kunming high-speed), 肥西联络线 (Feixi, at Hefei),
沪宁城际虹桥联络线 (into Hongqiao), 惠罗联络线 (Huiluo, at Huizhou), 何家联络线 (Hejia, at
Nanchang), 京济联络线 (Jingji, at Jinan), 长西联络线 (Changxi, at Changchun). Korea: 대구북연결선
(Daegu north), 건천연결선 (Geoncheon, Gyeongju), the Siheung and Osong curves (the Osong one is on
the KTX routes).

**The page (how a journey is asked for).** Two things: (1) the trace changes line only at
clicked stations; (2) `junctionRoute` (index.html ~8260), which routes a leg over register
lines through junctions, needs junction nodes, and with none in China and Korea it can only
follow one line, which `traceLegs` has already tried. So it always comes back empty there,
and `traceAdd` refuses the click with "No line from {from} goes to {to}."

### Proposed fixes for A

1. **Line ends to the hub (cn and kr rebuild).** Where a register line's own named track (China)
   or legal line (Korea) runs on past its last placed station and meets another register line's
   track or station, carry the line on to that station, or to a junction node there, at any
   length (today's limit is 30 km). This alone fixes Beijing West, Shijiazhuang, Xining, Bengbu
   South, Chongli, Yeongju, Gangneung, Hongseong, Gyeongju and Suseo-Pyeongtaek, and turns
   most of China's and Korea's islands into one network. Risk: a line's named track sometimes
   runs on as a freight branch; check against the 12306 or Korail through trains, as `NO_BRIDGE`
   does today.
2. **Connecting lines as lines with junction ends (cn and kr rebuild).** Build a passenger
   connecting curve as a short register line ending at junction nodes (the shape Europe's
   registers already have: "630 lines have no stop at all"). The page then needs no change:
   through-junction offers on line diagrams and `junctionRoute` in traces start working.
   Korea: the distance table already names the curves and their junction points. China: named
   联络线 track with `highspeed=yes` or `traffic_mode=passenger` joining two register lines.
   **Catch**: `build_model.drop_unridden_sections` drops a junction-ended section unless OSM
   passenger routes cover half its track, and OSM China has almost no routes (134), so China
   would need the readers to list these in `served_sections` from tag evidence. Korea's KTX
   routes cover its main curves.
3. Both together are one reader change per country, a `tools/ab.py cn kr` trial, then two
   rebuilds (cn is about 15 minutes of build plus tiles). Each needs Anita's word on compute.

## B. Yantai

### What a rider sees

Stations within the Yantai area (lon 120.6-121.9, lat 36.9-37.65) and their lines:

- **Yantai South (烟台南) is not on the map.** It is in 12306's list and in the extract
  (node 3315767559), but no line's track comes within 300 m of it.
- **Yantai (烟台)**, the old terminus, has one line: 青烟直通线 (the Qingdao-Yantai through line),
  built as Yantai - Zhifu (芝罘), 13.7 km. From Zhifu the 2024 潍烟高速线 (Weifang-Yantai
  high-speed) runs west via Fushan and Yantai West.
- **青荣城际线** (Qingdao-Rongcheng intercity) is one line in two pieces: Qingdao North ... Laiyang
  ... Taocun North, and Muping - Weihai North - Weihai - Wendeng East - Rongcheng. Nothing
  between Taocun North and Muping.
- **蓝烟线** (Lancun-Yantai) is built only Lancun - Taocun; **龙烟线** (Longkou-Yantai) only
  Fushan North - Yantai West. Neither reaches Yantai.
- Track on no line in the area, per OSM way (double track about twice): 青荣城际线 113 km,
  蓝烟线 108 km, 青烟直通线 13 km (its part from Zhifu down to the intercity line), 龙烟线 11 km,
  烟荣联络线 (Yantai-Rongcheng connecting line) 10 km, plus short pieces.

So the four railways into Yantai all stop a few km short of each other, the main station is
missing, and Qingdao North to Yantai, the city's main train journey, can't be traced. "Seems
disconnected" is exactly right.

### Is the track at Yantai South joined in OSM now?

No. Checked against the live OSM API (bbox around the station, 2026-12-07) and against the
build's extract: the railway=rail ways are the same in both, and every way through the station
(both main tracks I and II of the intercity line, the Yantai-Rongcheng connecting track III,
crossovers, sidings) is tagged `railway=abandoned`, edited 2025-11-28. That matches the
news: **the old Yantai South station closed on 2025-10-28 for a full rebuild** (5 platforms
and 11 tracks, a station building six times the size), with opening planned for 2027-06-30
(Qilu Yidian / dzplus, January 2026; Science and Technology Daily, April 2026: over half done).

So:

- cn_sources.md's note ("OSM's track breaks at 烟台南 ... Trains run through") has the wrong
  cause: OSM's break is a mapper recording the closure, not a mapping gap. Whether through
  trains to Weihai and Rongcheng still pass the building site on temporary track, or now run
  round by the Weifang-Rongcheng high-speed line, I could not confirm.
- **A refresh (N-016) would not join it.** It will once the new station opens and mappers
  restore the track, mid-2027 at the earliest. Keeping 青荣城际线 whole in two pieces
  (`KEEP_WHOLE`) stays the right call until then.
- What a rebuild can fix now is the rest: carrying 青烟直通线 on from Zhifu to its junction with
  the intercity line, and the intercity line's west piece on from Taocun North to that junction
  (fix A1 plus A2). Then Qingdao North to Yantai traces as two lines through a junction. 蓝烟线
  and 龙烟线 into Yantai are the A1 pattern; whether passenger trains still use 蓝烟线 from
  Taocun to Yantai was not checked.

## B. Journeys across several lines

### Why Japan feels different

`traceLegs` makes each leg a ride on a line calling at both clicked stations. In Japan one
named-train relation (Nozomi, Hikari...) calls at both ends of a long trip, so one pick covers
it. Korea has 22 such relations (KTX, SRT, ITX, Saemaul, Mugunghwa, the AREX express): Seoul to
Busan by KTX is one pick too. China has 39, nearly all local trains in Yunnan, Gansu, Guangxi
and Hainan (K27/28 Beijing - Dandong is the one long-distance one), so a G train over three lines needs both interchanges clicked.
The help text already says "Click the stations in order, including where you transferred", but
a rider on a through G train never transferred, so they don't know which stations to click.

A related wrong pick, found while reading the code: tracing Seoul to Busan in Korea offers the
conventional 경부선 (Gyeongbu line, 439.5 km) first, because the ranking puts a register line
ahead of a named train; the KTX relations are in the ▾ list. A KTX rider who doesn't open it
gets the old line credited.

### Proposal: let a trace leg change line at a station by itself

Where no one line calls at both clicked stations (and `junctionRoute` finds nothing), search the
station graph: states are (station, line), a step is a section of a line, a change of line at a
station costs a penalty.

- **Where**: a new `changeRoute(a, b)` beside `junctionRoute` (index.html ~8260). It returns the
  same `{route: {legs, km, gids}}` shape, so `traceLegs` (~6195) takes it as a `parts`
  candidate unchanged, and `traceRides` already saves a multi-line leg as rides back to back.
  `traceAdd` (~6104) and `traceReachable` (~6136) stop refusing a station in the same island
  (a union-find over stations per `DATA_GEN`).
- **Cost function**: km, plus a change penalty (start at 15 km, plus 0.1 of the leg's crow
  distance), register lines before operating patterns before named trains as today, and,
  where both ends are high-speed stations, non-high-speed sections weighted up (lines.json
  already carries `highspeed_sections` for every cn and kr register section; the cn bridge
  build uses the same idea, `SLOW_COST` 4). Without that last rule Shijiazhuang to Taiyuan
  South goes by the conventional line.
- **Size and speed**: about 150-250 lines including a small binary heap (`junctionRoute` and
  `pathBetween` scan their open lists linearly, fine for 4,000 states, not for a country). The
  graphs are small: China has 11,934 sections and 12,904 station-line pairs, Germany 29,804 and
  32,274. A whole-China search is a few milliseconds. Cache per (a, b, DATA_GEN) as
  `junctionRoute` does.
- **How the rider sees and corrects it**: the leg shows its lines in order, as a junction leg
  does today ("京沪高铁 · 沪昆高速线"), plus the change stations ("change at Shanghai Hongqiao").
  To correct it, click a station the train really passed: today a click only appends, so it
  needs "insert this stop into the leg it lies on", after which each part has its own ▾. A
  short list of 2-3 alternative routes (each with a different change station) would save most
  of those clicks.
- **Risks**: (1) wherever the line model has the gaps in A, the shortest path is wrong, not just
  missing: Beijing West still has no route south, and Shijiazhuang to Taiyuan South still can't
  use the high-speed line. Routing on its own hides the gaps; with fix A it becomes reliable.
  (2) It reverses a written decision: the code says station-to-station routing "was dropped
  (spec §9)" and `junctionRoute`'s rule "no change at a stop (the rider would have clicked it)"
  is deliberate, while spec §9 itself still lists routing as mode 1. Her call. (3) Strings:
  2-4 new messages (the change stations, "insert stop", maybe a note that the route was
  guessed), for her review.

## What a page change can fix, and what needs a rebuild

Page only:

- Cross-line traces with an automatic change at a station (the proposal above).
- Prefer the high-speed candidate when both ends are high-speed stations and a named train or
  high-speed line covers the leg (the Seoul-Busan wrong pick).
- Clearer refusal text when a click is refused: say the two stations are not joined by any line
  in our data, instead of only "No line from ... goes to ...". Wording is hers.

Needs a cn and kr rebuild:

- Anything about track that belongs to no line: connecting curves, line ends stopping short of
  hubs, Yantai South's neighbours, the islands. A page change can't credit track no line owns.
- Drawing connecting curves more visibly than "almost invisible" grey also needs re-tiling (a
  passenger-evidence flag in the tiles), and is moot once they are lines.
- Yantai South itself: only when OSM restores it, mid-2027 at the earliest.

## Sources

- Yantai South closed 2025-10-28, opening planned 2027-06-30:
  https://m.dzplus.dzng.com/share/general/0/NEWS3051046XKGHAMGELIQSO and
  https://m.dzplus.dzng.com/share/general/0/NEWS3036212EGLYSUWZUBNCB
- Construction over half done, opening expected 2027:
  https://www.stdaily.com/web/gdxw/2026-04/30/content_510803.html
- OSM: api.openstreetmap.org map call, bbox 121.355,37.415,121.42,37.447, fetched 2026-12-07
  (`osmapi_ytn.xml` in the scratch folder; ways 1302680293-1302680296, 1365536045-1365536056,
  320399935 and others, `railway=abandoned`, changeset of 2025-11-28).
