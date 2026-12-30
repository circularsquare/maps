# Mainland China (cn): sources, commands, what is still off

Built 2026-09-30 from Geofabrik's china-260929 extract. The reader is `cn_register.py`; its
docstring explains the method. This file is where each input came from, how to rebuild, and the
faults.

## Run

```powershell
python cn_register.py --fetch                  # Wikidata -> data/raw/cn/wd_*.json, ~8 min
curl -L -A "noritetsu-rail-map/1.0" -o data/raw/china-YYMMDD.osm.pbf https://download.geofabrik.de/asia/china-YYMMDD.osm.pbf
python extract.py --region cn --pbf data/raw/china-YYMMDD.osm.pbf     # 2.5 min, 1.6 GB file
python cn_register.py --clip                   # 1 min; after EVERY extract
python build_model.py --region cn --register cn_register:data/raw/cn  # 6 min
python build_tiles.py --region cn              # 5 min
python check_model.py --region cn
```

The plain `china-latest.osm.pbf` URL redirect-loops (as Switzerland's did); take the dated file
from https://download.geofabrik.de/asia/china.html. Delete the .pbf once the extract is checked.

`--clip` keeps what lies inside OSM's own boundary of China (relation 270056,
`data/raw/cn/cn_boundary.geojson`, fetched from
`https://polygons.openstreetmap.fr/get_geojson.py?id=270056&params=0`) and outside Hong Kong
(`data/raw/hk/hk_boundary.geojson`, relation 913110). Geofabrik's extract runs well past the
border: North Korea's northern lines, Vietnam's Lao Cai and Dong Dang lines, the Russian Far
East, Laos, Mongolia and Kazakhstan all had track in it. Hong Kong is its own region (`hk`).
**Macau is in cn**: it is inside the extract and inside China's boundary, and its light rail
(氹仔線, 橫琴線, 石排灣線) is built as OSM lines. Taiwan is not in the extract.

`python cn_register.py --traffic <pbf>` writes `data/proc/cn/traffic_mode.pkl` from the .pbf;
it was a stopgap until extract.py kept `railway:traffic_mode` (landed 2026-09-30) and is not
needed any more.

## Sources

| what | where | used for |
|---|---|---|
| OSM, Geofabrik china-260929 | extract | track (named for its line), stations, route=railway relations (national line code, name:en), metros |
| 12306 station list | `https://kyfw.12306.cn/otn/resources/js/framework/station_name.js` -> `data/raw/cn/12306_station_name.js` (public JS, no login, fetched 2026-09-30) | which OSM stations are passenger stops (3,404 names) |
| Wikidata | `cn_register.py --fetch`: lines of China (P17 Q148, subclasses of Q728937), station adjacency (P197 + P81), stations with points; CC0 | English names of lines and stations; the stage-1 cross-check |
| zh.wikipedia line articles | infobox system_length / length_in_operation, `action=raw`, 2026-09-30 | published lengths in `check_model.REGISTER["cn"]` |

User-Agent for every request: `noritetsu-rail-map/1.0`. Nothing needed a login.

## Stage 1: why this recipe (measured 2026-09-30)

`probe_cn_infra.py` and `probe_cn_lines.py`, outputs in `data/raw/cn/probe_*.txt`:

- Heavy-rail main and branch track (build_tiles.rank_of < 2): 265,027 km, double track counted
  twice. In a route=railway/route=tracks relation 95.1%, in one with a four-digit national code
  79.2%; carrying a line name on the way itself 97.9%; either 98.0%.
- "Passenger-used" track in the task's sense (in a route=train relation) is only 18,541 km,
  because OSM China has just 134 route=train relations, most of them single trains. Of it 95.6%
  is in a relation, 99.7% named. The one big hole in the relations is 青藏线 (named, in none).
- The way names are China Railway's line names and the same strings as the relations'. 1,427
  names carry 5 km or more; 826 of them (185,689 km of track) have a relation of the same name
  with a national code.
- High-speed: 245 named lines are half or more highspeed=yes (97,367 km of track); 133
  infrastructure relations look high-speed by name (高速/高铁/客专/城际).
- Wikidata: 986 lines with station adjacency, 487 in one chain (7,775 stations, 85% found in
  OSM by name within 2 km), but only 298 of those lines map onto an OSM line name; the rest are
  metros and older line splits. Not enough to say which stations are on which line.
- Metros: OSM subway route relations in 45 cities (767 relations), trams, monorails and people
  movers in about 30 more places; 25,908 km of urban track, 95.6% in a route relation.

So: named track is the register (Korea's recipe), the relation gives the code, 12306 says which
stations are passenger stops, proximity to the line's own named track says which line.

## What was built

- 864 lines: **417 register lines, 121,894 km**, of which 142 lines (48,368 km) are mostly
  high-speed; 447 OSM lines (324 subway, 63 train, 30 light rail, 16 tram, 13 monorail, 1
  funicular; 39 of them named trains, 9,220 km).
- 10,638 stations; 3,319 on register lines (3,180 with an English name).
- Register lines: 270 have the national line code as `ref`, 340 an English name.
- `dist/data/cn/lines.json` 1.2 MB (Japan's is 1.2 MB), stations.json 1.2 MB, ways.json 3.4
  MB, geom/ one file per line, about 15 MB. `dist/data/cn.pmtiles` 36.6 MB (34.9 MiB), 80,826
  tiles to z13; Japan's is 10.5 MB.

## Check (check_model.py --region cn)

30 lines against zh.wikipedia's figures: 15 high-speed, 15 conventional. 26 are within 3%,
the four below 0.95 are explained in their REGISTER notes and here.

| line | built | published | ratio |
|---|---|---|---|
| 京沪高铁 | 1305.1 | 1318.0 | 0.99 |
| 沪昆高速线 | 2250.6 | 2266.0 | 0.99 |
| 徐兰高速线 | 1398.6 | 1395.0 | 1.00 |
| 兰新客专线 | 1780.9 | 1786.0 | 1.00 |
| 京广高速线 | 2088.4 | 2118.0 | 0.99 |
| 京哈高速线 | 1224.2 | 1240.0 | 0.99 |
| 郑渝高速线 | 1074.6 | 1065.7 | 1.01 |
| 合福高速线 | 848.4 | 850.0 | 1.00 |
| 贵广客专线 | 828.0 | 857.0 | 0.97 |
| 南昆客专线 | 724.9 | 715.8 | 1.01 |
| 西成客专线 | 635.0 | 683.0 | 0.93 |
| 银西高速线 | 541.8 | 543.0 | 1.00 |
| 沪宁城际线 | 299.8 | 301.0 | 1.00 |
| 京津城际线 | 161.2 | 165.0 | 0.98 |
| 海南东环高速线 | 308.0 | 308.0 | 1.00 |
| 京沪线 | 1447.0 | 1451.4 | 1.00 |
| 京广线 | 2239.8 | 2269.3 | 0.99 |
| 京九线 | 2278.3 | 2311.0 | 0.99 |
| 京哈线 | 1237.7 | 1249.0 | 0.99 |
| 陇海线 | 1709.2 | 1759.0 | 0.97 |
| 兰新线 | 2365.4 | 2413.0 | 0.98 |
| 焦柳线 | 1633.3 | 1639.0 | 1.00 |
| 包兰线 | 980.4 | 990.0 | 0.99 |
| 滨洲线 | 929.4 | 935.0 | 0.99 |
| 湘桂线 | 979.0 | 1013.0 | 0.97 |
| 沈大线 | 393.3 | 399.0 | 0.99 |
| 广深线 | 145.4 | 147.0 | 0.99 |
| 宝成线 | 610.4 | 676.0 | 0.90 |
| 青藏线 | 1833.9 | 1971.0 | 0.93 |
| 成昆线 | 1002.6 | 1100.0 | 0.91 |

## Over the border (2026-10-04)

`CN_BORDERS` in cn_register.py: where passenger trains cross into a built neighbour, the line
here runs on from its last station to the border point (borders.py), over any heavy-rail
track (`Net`), listed in the line's `served_sections` so build_model keeps it (no OSM route
runs over either).

| point | section | km | joins |
|---|---|---|---|
| `xFutian` (borders.EXTRA; under the Shenzhen River) | 福田 - China – Hong Kong border, on 广深港高速线 (now 115.9 km) | 4.85 | Hong Kong's 香港西九龍 - border, which hk_register builds under this line's id (`c1d25d1a02a`), so 福田 -> 香港西九龍 is one ride |
| `xDongDang` (borders.EXTRA; Hữu Nghị Quan) | 凭祥 - China – Vietnam border (operator: 湘桂线's, China Railway's Nanning group) | 13.08 | a piece under the id of Vietnam's Đường sắt Hà Nội - Đồng Đăng (read from dist/data/vn/lines.json), so 凭祥 -> Đồng Đăng is one ride |

- **Why Dong Dang joins Vietnam's line and not 湘桂线**: MR1/MR2 run Nanning - Gia Lâm daily
  (since 2025-05-25, vn_sources.md), and the ride a rider enters is across the border. A
  piece of 湘桂线 would meet Vietnam's line at the border point with no line calling at both
  凭祥 and Đồng Đăng (the app never joins register lines of different ids). OSM names the
  track 湘桂线 to 2.6 km short of the border and leaves the rest unnamed. If Vietnam's build
  has no line ending at the point, the section goes on 湘桂线 instead (logged).
- **Crossings with passenger trains that still do not join** (the neighbour's side is not
  this reader's): Manzhouli - Zabaikalsk (an international train twice a week since
  2026-03-08) and Suifenhe - Grodekovo (daily since 2024-12-15) with Russia. Russia's build
  ends at Zabaikalsk station and at Grodekovo's tariff point, and borders.py has no point at
  either crossing; both need a point and Russia's side to it. Not joined, by design until
  their countries are built: Erenhot (Mongolia), Dandong (North Korea), Mohan - Boten (Laos).
  Kazakhstan: no passenger train crosses (casia_sources.md). Lào Cai - Hekou: freight only.
  **Macau** is inside cn, so its light rail at 橫琴 (Lotus) needs no border point.

## Still off, and why

- **Fixed 2026-10-04** (each point queried with its own latitude's cosine): trial build 81 ->
  1 sections with a straight end step over 1 km (渝熊线 1.1 km); 124 lines change, 52 new
  extend_ends sections reach their hubs (京广线 房山东 - 北京丰台, 西成客专线 西安西 - 西安北,
  滨绥线 into 哈尔滨); against check_model's published lengths 7 closer (贵广客专线 0.966 ->
  0.999, 西成客专线 0.930 -> 0.961, 京广线 0.987 -> 0.996), 20 unchanged, 3 further (包兰线
  0.990 -> 1.028 from a new 中宁 - 宣和 section, 南昆客专线 1.013 -> 1.027, 湘桂线 0.966 ->
  0.964). The old note follows. **`extend_ends` starts and ends its sections at the wrong
  track node.** It looks up the network node nearest a station in a k-d tree whose x is
  `lon * cos(lat)` of each node's own latitude, but queries it with the cosine of the named
  track's END's latitude, not the station's. At lon ~110, a few hundredths of a degree of
  latitude between the two move the query by kilometres: the nearest "node" comes back 2-24
  km off (measured at 福田: 6.1 km). In the shipped build 81 of the 88 extend_ends sections
  have a straight jump of over 1 km at one end of their drawn geometry (滨洲线 哈尔滨北-哈尔滨
  11.1 km, 石太线 榆次-太原东 23.5 km), and their km are off with it. The fix is to use each
  queried point's own latitude for k (two lines in `extend_ends`); `border_pieces` avoids the
  tree for the station end. Changes the 88 sections' km and geometry, so it wants its own
  trial and rebuild.

- **A line whose named track stops short of its terminus loses the last stretch** when the
  last station is more than END_LAST_M (30 km) back: 宝成线 ends at 广汉北 (not 成都), 青藏线
  starts at 湟源 (not 西宁), 西成客专线 at 西安西 (not 西安北), 京广线 at 房山东 and 京九线 at
  北京大兴 (not 北京西). `extend_ends` adds 88 sections carrying a line on to a station close
  beyond its track (滨洲线 into 哈尔滨, 贵广客专线 to 广州南); the build log lists every one.
- **Gaps wider than join_pieces allows** were 成昆线 (成都南-花棚子, 元谋西-昆明) and
  京港高速线 (the 庐山-南昌东 gap) among seven lines; since 2026-10-04 each is bridged, split
  or left whole ("Lines in pieces" below).
- **Stations by proximity, not by list.** No open per-line station list exists. A passenger
  station within 300 m of a line's named track is on that line, so where two lines run side by
  side a station can join both, and a high-speed line passing close to a conventional station
  would show it as a stop. The own-station count in the log is the check on this.
- **Mostly-freight lines with no traffic tag stay in**: 瓦日线 (1,213 km, 10 sections) and
  唐包线 (491 km, 6) are heavy-haul freight lines that OSM does not tag
  railway:traffic_mode=freight, and 12306 lists stations along them that no other line has,
  so they pass both tests. Whether passenger trains still call there was not checked; if not,
  drop them by name. The log's "no passenger station of their own" list (58 lines) is the
  other place to look; most of it is real passenger lines whose stations all sit beside a
  parallel line (石太客专线, 哈齐客专线) and short connecting lines.
- **Freight tags do not remove a line with passenger stations** (the rule since 2026-09-30,
  decided in the main session): a line with two 12306 stations placed on it is built whatever
  railway:traffic_mode says, and freight-tagged sections are only logged. Five lines are half
  or more freight-tagged and built on that rule, as (freight share, 12306 stations, km):
  胶济线 (0.65, 11, 365: 济南-淄博-潍坊-青岛北, a real passenger line), 南防线 (0.86, 14, 152),
  洛宜线 (0.69, 2, 7), 乐清湾铁路 (0.85, 2, 18) and 赤大白线 (0.97, 2, 242: one 乌丹-白音华南
  section, both stations on its own track). 浩吉线 and 广珠线 are left out by name
  (`FREIGHT_LINES`): each built as one section between two stray 12306 stations beside its
  track (乌审旗-万荣 438 km, with none of its 51 OSM stations on 12306's list; 江门-江高 122 km,
  the Guangzhou-Zhuhai freight railway). 大秦线 and 朔黄线 have no 12306 station on them and
  build no line.
- 54 of 12306's names have no OSM heavy-rail station (the Laos stations 万象, 磨丁; 广州西,
  深圳西, 清华园; some closed halts); the build log lists them.
- No line colours: China Railway publishes none for its lines, so there is no colours/cn.csv.
  Metro colours come from OSM (372 lines carry one).

## Lines in pieces (2026-10-04)

Anita, 2026-10-04 ("yes, we can continue doing bridge over shared track"): the UK fix
(gb_sources.md "Lines in pieces") carried to China. A trip is entered station to station on a
line's strip diagram, so a register line whose sections do not all connect cannot be ridden
across its gap. cn_register now has the `split_pieces` hook build_model calls after
`drop_unridden_sections`, through the shared `pieces.py`: after `join_pieces` (still first,
inside build()), a gap is bridged over the track between the pieces where trains run across,
the `borrowed` sections crediting the line whose track it is; what cannot be bridged becomes
one line per piece (the biggest keeps the id, aliases.json `pieces` moves saved rides).

**Measured** on the build shipped 2026-10-03: 7 of 418 register lines in pieces, 1,872 km
outside each one's biggest piece. By what lies in each gap (the track found between the pieces
over all heavy rail in data/proc/cn):

| line | pieces (km) | gap | cause | done |
|---|---|---|---|---|
| 京港高速线 | 1,293.6 + 829.1 | 庐山 - 南昌东 (110 km crow-fly) | shared track: the line's own 南昌 - 九江 section (昌九高铁) is being built, and until then trains run 庐山 - 南昌 on 昌九城际线 ("昌九段暂由昌九城际铁路代替", zh.wikipedia 京港高速铁路; 南昌东 joined 昌赣段 in 2025, crecg.com) | bridged, 145.4 km in 5 borrowed sections, 庐山 - 德安 - 共青城 - 永修 - 南昌 over 昌九城际线 (87 km), then 南昌 - 南昌东 over 京九线 and 杭昌高速线 (45 km) |
| 成昆线 | 758.8 + 243.7 | 花棚子 - 元谋西 | OSM's 成昆线 is the old line: 成都 - 峨眉 - the mountain line to 攀枝花 and 花棚子, and 元谋西 - 昆明. The new line between, 峨广线 (峨眉 - 广通, 552 km), carries the through trains; the old line's middle is gone from OSM | split (`NO_BRIDGE`): the generic rule bridged 攀枝花 - 元谋西 over 121 km of 峨广线, and a ride 成都 - 昆明 entered on 成昆线 would then have credited the old mountain line |
| 沈佳高速线 | 452.9 + 370.2 | 永庆 - 牡丹江 (235 km crow-fly) | no track: the 白山 - 敦化 section is not built, the nearest track joining the pieces is 457 km round by 长珲城际线 and 图佳线 | split |
| 甬广高速线 | 362.4 + 230.2 | 厦门北 - 汕头 (193 km crow-fly) | the 漳州 - 汕头 section is being built; the track between is 杭深线, 200 km of another line, which is a different railway, not this line over a shared stretch | split |
| 川藏铁路 | 139.8 + 44.5 | 雅安 - 林芝 (837 km) | two railways under one name: 成都 - 雅安 and a stretch of the Lhasa - Nyingchi line | split |
| 龙龙高速线 | 98.4 + 63.4 | 武平 - 梅州西 (84 km crow-fly) | no track: the 武平 - 梅州 section is not built (the nearest track is 487 km round) | split |
| 青荣城际线 | 150.6 + 91.0 | 桃村北 - 牟平, at 烟台南 | OSM's track breaks at 烟台南 (121.38 E): the named track stops 0.8 km either side of the station and its unnamed station roads join neither side, so the nearest track joining the pieces is 284 km round by 桃威线 and 蓝烟线. Corrected 2026-12-07: not a mapping gap. 烟台南 closed 2025-10-28 for a rebuild (planned to reopen 2027-06-30) and OSM has tagged its layout railway=abandoned since 2025-11-28 (live OSM checked 12-07, same as the extract); a refresh will not join it before OSM restores the track | left whole in pieces (`KEEP_WHOLE`): a split piece's id would vanish again once OSM joins the track |

China's settings beside the UK's (`cn_register.rules()`): OSM China has almost no train route
relations (134), so a bridge needs none under it and none is preferred (`ROUTE_SHARE` 0,
`UNROUTED_COST` 1); the line's own named track costs half and, for a mostly high-speed line,
track not tagged highspeed=yes four times its length (`OWN_COST`, `SLOW_COST`); `MAX_KM` 150
for 京港高速线's 145 km; `dense`, so a station on straight track with no OSM vertex within 150 m
joins the track graph; `NO_BRIDGE` and `KEEP_WHOLE` above. The other limits are the UK's (a
bridge at most 1.5 times the crow-fly plus 5 km), which refused 龙龙, 甬广 and 青荣 as
roundabout.

**Split lines** (biggest keeps the id; name_en from the end stops' English names):
沈佳高速线 `ca35071049a` (Shenyangdong – Yongqing) and `c0a996f6e11` (Mudanjiang – Jiamusi);
甬广高速线 `c1ce5b530e6` (Shantou – Xintangnan) and `cd9105d3189` (Xiamen North – Fuzhounan);
川藏铁路 `c50aa03014b` (Chengduxi – Ya'an) and `c7cd9e469c6` (Nyingchi – Milin); 龙龙高速线
`c5dc189a0db` (Meizhouxi – Longchuan West) and `c4442f5f579` (Gutianhuizhi – Wuping); 成昆线
`cbd359d71be` (Huapengzi – Chengdunan) and `c1b667de2bf` (Yuanmouxi – Kunming).

**Not certain**: the bridge's 45 km through Nanchang. G trains from 庐山 reach the 昌赣 line
through 南昌 (and 南昌西); OSM's 京港高速线 piece starts at 南昌东, so the bridge, the cheapest
track, runs 南昌 - 南昌东 over 京九线 and 杭昌高速线, which may not be the trains' track. The
昌九城际线 part is.

**Crediting**: 145.4 km of borrowed sections, all 京港高速线's; riding them credits 昌九城际线
(91.0 km), 京九线 (35.5) and 杭昌高速线 (15.9), the owners of the track; 4.9 km of ways beside
them have no other register line's section near and go to 京港高速线 (logged; the sum is over
both tracks, so it passes 145.4). The country's owned total (build_regions.owned_totals) goes
134,899.9 -> 134,905.1 km: the borrowed km count once, for their owners.

**Before -> after** (trial 2026-10-04): register lines 418 -> 423, 122,863.6 -> 123,009.0 km
(borrowed 145.4 among them); lines in pieces 7 -> 1 (青荣城际线, kept whole). check_model is
unchanged: its only affected row, 成昆线, sums the two pieces (0.91).

## Line ends and junctions (N-020, 2026-12-07)

From two user reports (Puffinman, 12-07: connecting lines missing, lines drawn disconnected;
Vulpes1agopus: Yantai disconnected, journeys across lines can't be traced). China had no
junctions, so the page's junctionRoute never worked here, and many lines stopped a few km short
of the line they run on to: no G train south of 北京西 traced, 43 islands. Diagnosis:
artifacts/noritetsu/user-reports-2026-12-07/china-korea.md; audit:
artifacts/noritetsu/gemini/user-reports-cnkr-audit.md. extend_ends stays capped (the audit's
call); the fix is `end_anchors`, on `pieces.track_ends` (shared with kr_register):

- **Where a line's own named track ends on another line's track** (a dead end of all its
  track; over unnamed non-freight track up to CONNECT_KM, 2 km), nothing happens when a station
  of the line is within 1500 m. Otherwise the line runs on to a passenger station of the line it
  meets within 1500 m (a high-speed line only to a station on a high-speed line): a **station
  end**. Otherwise the end is a **junction**, named after the nearest station a built line calls
  at ("娄底南附近", English "near Loudinan"; never a 12306 name no line has, such as the
  closed 烟台南). The line met is anchored at the junction too, so a line whose sections stop
  short of it (青荣城际线 at 桃村北) runs on to it.
- **Evidence.** A section to a junction is kept only where half or more of it is tagged
  highspeed=yes or railway:traffic_mode=passenger and under half freight-only (mixed counts as
  neither), and is then listed in served_sections. A station end needs no tag (the 12306
  station is the evidence) unless OSM tags it mostly freight-only: 新长线 江阴 - 长兴南 (133 km,
  99% freight) is left out. An end whose section fails is dropped and the line traced again
  without it, so where a junction split a section the section between the two stations comes
  back.
- **Connecting lines**: line names with under two 12306 stations, a connecting-line name (联络,
  连络, 疏解, 直通线, 联线, 绕行线; not 动车, 走行, 渡线, 立折, 折返, 货, 机务, 存车, 段, 预留, 试验,
  专用), 0.3-40 km, and the same passenger evidence, are built as lines with a junction at each
  end.
- **Guards**: an end on track the line's own sections already use (30 m) is no end; an end off
  a fork of the line goes (`pieces.end_forks`); an end extend_ends carries on to a station keeps
  that station (京港高速线 into 合肥, 渝贵线 into 贵阳), since a junction there would replace a
  station riders click and rides logged to it; and `pieces.drop_dangling` drops a section to a
  junction no rider could ride past (no line with stations has the junction or passes within
  60 m; the page's snap is 80 m), and a connecting line that is not one simple run between two
  such ends (a Y like 温岭北联络线, or a V entered at its middle like 长东联络线).

**Result** (trial 2026-12-07, 168 lines change, no station gone): register lines 424 -> 505,
123,025 -> 126,351 km. 81 new lines, 49 of them connecting lines with no station of their own
(261 km); 198 new junctions. Kept: 270 sections to a junction (1,937 km) and 34 station ends
(1,933 km: 渝怀线 怀化 - 铜仁, 鹰厦线 资溪 - 鹰潭, 集二线 白音察干 - 集宁南, 合新高速线 into 合肥西,
崇礼线 下花园北 - 太子城, ...); 青荣城际线 runs on from 桃村北 to the junction where 青烟直通线
leaves it for 烟台. Left out: 177 sections to a junction without the tags (6,361 km), 86 off a
fork, 79 that no rider could ride past. Owned km 202,628.9 -> 207,038.2 (+4,409): the new km
is track no line owned, and the ways that move between register lines go to the line whose
name they carry (包兰线 gives 78 km to 包银高速线, 胶济线 51 km to 胶济客专线, 沪苏湖高速线
54 km to 沪昆线), except 6.1 km
成贵客专线 -> 贵阳环线 and 4.1 km 济郑高速线 -> 京沪高铁 where a section now runs on the
other track of a pair. Six station-to-station sections are now split by a junction where a
connecting line leaves (西成客专线 西安西 - 西安北, 益湛线 双峰北 - 娄底, 济郑高速线 长清 - 济南西,
...): same stations, km within 1. Islands the page can trace across (stations joined by a
section, junctions joined to lines within 80 m) 43 -> 31. check_model unchanged but for 银西
高速线 (1.00). Every listed line can still be ridden to 100% but the same five border tails as
before. Traced on the page: 北京西 to 石家庄 and to 广州南 (京广高速京西联络线, then 京广高速线
through a junction), 青岛北 to 烟台 (青荣城际线, then 青烟直通线; 烟台南 still absent), 合肥 to
蚌埠南 (合蚌客专线), 石家庄 to 太原南 (石太客专线 offered first). tools/ride_check.py: no ride
lost.

**Not certain**: 神朔线 朔州 - 府谷 (169 km, a station end): OSM does not tag it freight and
both are 12306 stations, but no 12306 station lies between them, so passenger service over the
whole stretch is not shown. 沪昆线 上海西 - 嘉善 (87 km, a station end) runs past 上海南 and
松江, which OSM puts on other names.

**Station ends left out** (`NO_STATION_END`, review of the 34 on 2026-12-07; write-up
artifacts/noritetsu/user-reports-2026-12-07/extension-review.md). A station end takes the 12306
station at the far end as its evidence, which says nothing about the track before it. Four
ran over freight-only track past the station where the line's passenger trains turn:

- 神朔线 府谷 - 朔州 (169 km): a coal line; none of its 15 stations between is a 12306 station,
  and 府谷's only trains (K8203/K8204 to 西安) leave west through 神木北.
- 阳涉线 左权 - 悬钟 (61 km): passenger trains run 太原 - 左权 (K586-K588) and turn at 左权;
  阳泉's 2024 works added passenger facilities only 河坡 - 左权. 悬钟 is on 邯长线 by 涉县.
- 陶舒线 榆树 - 舒兰 (60 km): 榆树's trains (K5010, T5301-T5306) all run to 长春 by 陶赖昭 and
  end at 榆树.
- 大郑线 新立屯 - 大虎山 (57 km): 新立屯's trains (通辽 - 沈阳, through 彰武 and 泡子) take 高新线;
  黑山, the county town between, is no 12306 station.

Kept after the same check: 叶赤线 天义 - 叶柏寿 (the line's stations 宁城, 平庄 can only be
left by 叶柏寿 on this side; not certain), 花广联络线 广州北 - 江高 (tagged high-speed), 凤上线
凤凰城 - 灌水 (4317/4318 通化 - 丹东 take about 6.5 h, which fits only 通灌线 and this line), 峰福线
横峰 - 武夷山 (K29/K30 run 武夷山 - 南昌 through 横峰), and the rest. A tag test for long station ends
would also have dropped 峰福线, 鹰厦线, 渝怀线 and 凤上线, whose untagged track is right.
Rebuilt 2026-12-07: only those four lines change, back to their pre-N-020 km; 30 station ends
remain (1,586 km); build_regions' cn total 138,326 -> 137,979 km.

**Still off**: 177 sections to a junction (6,361 km) are left out for want of tags, nearly all
conventional track OSM leaves untagged: 青藏线 into 西宁 (西宁 to 拉萨 still does not trace),
京九线 into 北京大兴, 沪昆线 at 株洲 and 昆明. A per-line rule or GTFS-like evidence would be
needed. 北京北 to 太子城 needs 下花园北 clicked (崇礼线 now runs to it as a station end): her
12-07 call is that a trace changes line only at a station the rider clicks.

**Rider reports, 2026-12-08/09** (write-up artifacts/noritetsu/user-reports-2026-12-09/report.md).
Five China sections riders could not mark. Three had passenger trains and are now lines; two
stay out, with reasons:

- **宁启线 六合 - 南京**: the trains run 南京 over the Yangtze bridge on 京沪线 and join their
  own line at 林场; 宁启线's 33.5 km from 六合 to that junction was one of the 177 left out,
  OSM tagging the line `mixed`, never passenger. `PAX_TRACK` now counts every 宁启线 way as
  passenger track. Its second track's junction 4.5 km west on 京沪线 (towards 永宁, the
  宁西线 side) goes as before: the 六合 section to it is a bypass of the 林场 one, and the 6.4
  km between the two junctions goes in drop_dangling (no line a rider could change to passes
  its west junction). Not made general: reading `mixed` as
  passenger everywhere would add 33 sections (947 km), among them knots of junctions round
  西安东 (西康线, 7 sections) and 南宁 (湘桂线, 4) that nobody has checked. The rest of the 177
  still wait for evidence (N-020).
- **滇藏线 大理 - 鹤庆** (the 大丽 railway): the trains leave 大理 north on a 6.5 km stretch OSM
  names 大理北线, which meets 滇藏线 north of 下关. Under its own name it had one passenger
  station and built nothing, and 滇藏线's own track goes on past that point into the 下关 yard
  east of 大理, joined to 楚大线 only through crossovers, so its end was never found: the line
  began at 鹤庆. `TRACK_OF` reads 大理北线 as 滇藏线, and 大理 - 鹤庆 is a section (126.1 km).
- **西环货线 天涯海角 - 凤凰机场** (the rider's "Xihuanhuo Line"): the 三亚 - 乐东 tourist
  railway, open since 2024, uses 74 km of 海南西环高速线 and 23.8 km of 西环货线 (The Paper,
  2023): from 凤凰机场 over the new 凤凰联络线 onto 西环货线 east of 天涯海角, then 南山北, 崖州湾,
  崖州. OSM tags 凤凰联络线 nothing and 西环货线 `mixed`, so the link was no connecting line and
  the line stopped at 天涯海角. `PAX_TRACK` takes 凤凰联络线 (now a connecting line, 3.6 km,
  junctions "天涯海角附近" and "凤凰机场附近"), `PAX_END` the 西环货线 section from 天涯海角 to its
  junction (4.1 km). 西环货线's freight stub on east to the 三亚 yard stays out.
- **湛海线 south of 徐闻: left out.** OSM's 湛海线 runs 13 km on from 徐闻 to the train-ferry
  yard on the Qiongzhou Strait, and the through trains to 海口 and 三亚 do run it, onto the
  ferry. But there is no passenger station at the port (12306 lists none between 徐闻 and 海口),
  and a ride's ends are stations, so a section there could not be ridden to; riding it means
  riding the ferry to 海口, which the map does not draw (Italy's Messina berths are left out
  the same way, it_sources.md). Changes if rail ferries are ever drawn as sections.
- **青荣城际线, the whole line: nothing more missing than the closure.** The rest of the line
  is built (青岛北 - 桃村北 and on to the junction where 青烟直通线 leaves for 烟台; 牟平 -
  威海 - 荣成). What a rider cannot mark is the 28 km from that junction through 烟台南 to 牟平:
  烟台南 closed 2025-10-28 for rebuilding (reopening planned 2027-06-30) and OSM has tagged its
  track railway=abandoned since 2025-11-28, which extract.py does not keep. No train runs
  through now. A rider who went before the closure has nothing to mark it on; the not-running
  rule (spec.md, "greyed as not running", Anita 2026-09-30) would fit, but registers built
  from OSM track have no greyed sections yet (N-020).

## Station snapping, 2026-12-02 rebuild

The Badaling ground funicular, downhill (八达岭地面缆车（下行）, r17213432), goes without an alias,
as Bucharest tram 24 does (ro_sources.md). It shipped as a 14 m section between its two
stations (八达岭南线地面缆车下站 and 上站), which lie about 630 m apart: a wrong snap of the B11
kind, which `_short_snaps` now drops, leaving the line no section. Its two station ids go too:
no live station lies within 200 m, and their only neighbour on the old lines was each other.
An alias to the Badaling railway station (about 470 m off) would credit a ride on a line
nobody rode. It comes back under its own id when the relation is mended. HISTORY.md, 2026-12-02.

## 2026-12-18 extract refresh and Xi'an Metro fix (2026-12-19)

Refreshed via `tools/refresh.py run cn in --fetch-register` on Geofabrik `china-261218.osm.pbf`
(deleted after extracting) and a fresh `12306_station_name.js` (3,404 -> 3,423 stations, +19):

- **Xi'an Metro Lines 3, 4, 6, 10 and 14 restored** (plus the reverse directions of Line 9 and
  Xihu Line, and the Badaling ground funicular): OSM mappers tagged their track way members with
  `role="route"` instead of a blank role, so `build_model.py` dropped every track way. Adding
  `is_track_role` (`role == "route"`) in `build_model.py`, `build_tiles.py`, `ownership.py`, and
  `pieces.py` brings all 12 Xi'an Metro lines in cleanly (Line 3 38.0 km, Line 4 34.2, Line 6
  38.9, Line 10 33.4, Line 14 42.1).
- **2026-11-25 China Railway train-number reform**: `rules/cn.py` (`CN_TRAIN`) and
  `tools/line_types.py` (`pre_cn`) now recognise the new `N` (140 km/h, former `T`) and `V`
  (120 km/h, former `K`/numbered) prefixes, keeping all 1,145 single-train OSM routes as named
  trains (`service=True`).
- **New lines (all confirmed open to passengers)**: Chaohu–Ma'anshan HSR (`巢马高速线`, 60.3 km,
  opened 2026-11-27), Huaibei–Bengbu HSR (`淮蚌高速线`, 127.4 km, opened 2026-11-27), Dawan
  Railway (`达万线`, 156.1 km), Shanghai–Chongqing–Chengdu HSR Nantong piece (`沪渝蓉高速线`,
  12.5 km); new metros Nanjing Line 6 (32.5 km, 2026-09-29), Hefei S1 (34.5 km, 2026-11-19),
  Chongqing Line 15 (47.8 km, 2026-11-12), Changchun Line 5 (18.9 km, 2026-09-28), Urumqi
  Line 2 north section (12.8 km, 2026-11-15), Fuzhou Line 6 east extension (35.3 km,
  2026-12-01). Register lines 506 -> 522 (127,503 km); stations 10,262 -> 10,832.
- **Beijing–Shanghai HSR renamed in OSM** (`京沪高铁` -> `京沪高速线`, 1,305.1 km, 32 sections):
  `aliases.json` maps the old id `c442f379e71` -> `c6218c3b4ed`; `check_model.py` updated.
- **`SKIP_ROUTES` in `rules/cn.py`**:
  - Shenzhen Metro Line 2 (`2752374`, `9622750`) and Line 8 (`21381274`, `21381275`) trimmed
    short-turns skipped so `carry_line_aliases` remaps `m13176924` and `m21381276` onto the
    full 63.0 km combined `地铁 2&8号线` (`m21771804`), clearing all 1,434 Shenzhen pairs from
    `tools/ride_check.py`.
  - Xi'an Kunming Lake Sightseeing ART (`18140008`, rubber-tired guided bus tagged
    `railway=tram`) skipped.
- **Trip-preservation and regression fixes (2026-12-20)**:
  - `cn_register.py`: excluded metro/tram names (`地铁|轨道交通|...`) from the mainline register
    (dropping false register `广州地铁22号线`); added `绩溪北联络线` -> `宣绩高速线` in `TRACK_OF`
    (restoring the 118 km Xuancheng–Jixi HSR); improved post-`end_anchors` `extend_ends`
    (`strict=False` with multi-target hub snapping within 600 m, 40 km HSR reach, double-track
    throat check, and short-loop tip routing <= 15 km), restoring `巴南高速线` (`巴中东`, `南充北`),
    `宇松线` (`长白山西`), `新月线` (`新乡`), and `嘉峪关环线` (`嘉峪关`) without touching any
    existing `end_anchors` junction.
  - `build_model.py`: junction-to-junction aliasing in `carry_aliases` (fixing `兰渝线` and
    `前岗联络线`), per-line `line_stations` aliases in `aliases.json` (fixing `郑许线`
    `Xuchang East` -> `Xuchangdong` and `7563/7564` `Xigu` -> `Xigucheng`), and Chinese
    `上行|下行` + space-separated `A->B` direction stripping in `strip_direction` (merging
    `光谷空轨旅游线` and `八达岭地面缆车` direction pairs).
  - `rules/cn.py` `SKIP_ROUTES`: added Hong Kong–Guangzhou HSR OSM duplicate (`m21840805`,
    `21840765..21840804`), Guilin demo SkyRail (`10003054`, `10003055`), and Wuhan Xincheng
    Express short-turns (`23112525`, `23112526`).
  - Remaining non-service drops verified as intentional or upstream changes: Changsha Metro
    Line 2 `West Railway Station` (`长沙火车西站`, never opened; West Extension opened 2026-09-04
    only to Longhuling), Beijing Suburban S2 `Huangtudian` (suspended 2025-10-25 for Northeast
    Ring Line works), `福平铁路高速联络线` (2.5 km junction curve merged into `福平线` in OSM),
    and `杭深深北联络线` (1 junction improved to `Shenzhen North`). `ride_check.py`: 74 of 150,181
    pairs unplaceable (0.049%, down from 124).
- **Loop lines and Songjiang Tram fix (2026-12-29, user report Qitai Fan)**:
  - `build_model.py:stop_members` now includes `platform` nodes when `len(plats) > len(got) * 1.2`
    (not only when `len(got) < 2`), restoring Songjiang Tram Line 2 (`m9515444`: 4 -> 36 sections,
    complete closed loop) and Line 1 (`m14251885`: 3 -> 22 sections) without affecting normal
    PTv2 routes.
  - `build_model.py:place_all` now closes the missing ring-seam section on single-run closed
    loops (`is_ring`), closing Beijing Subway Line 10 (`m420835`: 44 -> 45 sections), Guangzhou
    Metro Line 11 (`m8110609`: 29 -> 30 sections), and Hainan Ring HSR (`C7401`, `C7432`).
  - `dist/index.html`: `traceRides` marks full-loop traces `whole: true`; `paintRiddenNow`
    stitches contiguous ridden sections per line (`stitchLines`) with GeoJSON `tolerance: 0.05`
    to prevent zoomed-out (z1–z5) pixel gaps.
  - Verification: `2,081 lines, 10,868 stations`; `regression_check.py` 0 blockers;
    `ride_check.py`: **0 of 200,236** live CN pairs unplaceable (`0.000%`).
