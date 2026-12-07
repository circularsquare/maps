# N-020 line extensions: real-world review (2026-12-07)

A check of the doubtful line changes in the rebuilt China and Korea data (dist/data/cn and
dist/data/kr, not deployed) against the live files at data.anita.garden, OSM (the build's own
extract in data/proc) and the web. Nothing in the project was edited.

## Verdict on deploying

- **Korea: fit to deploy as it stands.**
- **China: fit once rebuilt with the fix below (done 2026-12-07, see the end of "Same mistake
  elsewhere").** As first built, three "station ends" carried a line over freight-only track past the point
  where its passenger trains stop: Shenmu-Shuozhou (Shenshuo xian, 神朔线) 169 km, Yangquan-Shexian
  (Yangshe xian, 阳涉线) 61 km, and Taolaizhao-Shulan (Taoshu xian, 陶舒线) 60 km. Anyone who
  finished one of those lines would drop to 27%, 68% or 48%, and China's owned total gains about
  290 km nobody can ride. The fix is small (a NO_EXTEND list in cn_register.py) and needs a cn
  rebuild. Everything else checked is right or harmless.

## Per case

| # | Line | Change | Verdict |
|---|---|---|---|
| 1 | GTX-A (수도권광역급행철도에이선) | new 4.5 km piece Suseo - near Gachon Univ. | right |
| 2 | Shenshuo xian (神朔线) | 62.7 -> 232.0 km, Shuozhou - Fugu | **wrong** |
| 3 | Shanghai-Kunming (Hukun xian, 沪昆线) | +86.5 km, Shanghai West - Jiashan | right |
| 4 | Fengfu xian (峰福线) | +102, Hengfeng - Wuyishan | right |
| 4 | Shijiazhuang-Taiyuan HSR (Shitai kezhuan xian, 石太客专线) | +101, Yangquanbei - Shijiazhuang | right |
| 4 | Hefei-Xinyi HSR (Hexin gaosu xian, 合新高速线) | +101, Hefeixi - Dingyuandong | right |
| 4 | Nanning-Zhuhai HSR (Nanzhu gaosu xian, 南珠高速线) | +96, near Nanningdong - Hengzhou | right |
| 4 | Chongqing-Huaihua (Yuhuai xian, 渝怀线) | +91, Tongren - Huaihua | right |
| 4 | Baotou-Yinchuan HSR (Baoyin gaosu xian, 包银高速线) | +85 at both ends | right |
| 4 | Fengshang xian (凤上线) | 29.1 -> 108.7, Fenghuangcheng - Guanshui | right (fairly sure) |
| 4 | Yijia xian (伊加线) | +80 at both ends | right |
| 4 | Yingtan-Xiamen (Yingxia xian, 鹰厦线) | +72, Yingtan - Zixi | right |
| 4 | Chongli xian (崇礼线) | 15.9 -> 67.5, Xiahuayuanbei - Taizicheng | right |
| 5 | Chengdu-Guiyang HSR -> Guiyang orbital (成贵客专线 -> 贵阳环线) | 6.1 km | harmless |
| 5 | Jinan-Zhengzhou HSR -> Beijing-Shanghai HSR (济郑高速线 -> 京沪高铁) | 4.1 km | harmless |

Found while checking, not in the list: Yangshe xian and Taoshu xian are **wrong** the same way
as Shenshuo xian (see "Same mistake elsewhere").

### 1. GTX-A, Suseo - near Gachon Univ. (k07392cd3bd)

**Right.** In OSM the 4.5 km is a pair of ways named 수도권광역급행철도에이선 from GTX-A's own
platforms at Suseo (they are separate from SRT's) south to where it joins the Suseo-Pyeongtaek
high-speed line (수서평택고속선) at 127.1187, 37.4503. Both OSM GTX-A route relations
(수서 → 동탄, 동탄 → 수서) run over them. Seoul's Media Hub says the GTX track branches off
south of Suseo, and the ministry describes GTX-A as its own deep tunnel from Samseong to the
junction with the high-speed line, then shared SRT track from Suseo to Dongtan. GTX-A trains
have run Suseo - Dongtan since 2024-03-30, so the stretch is ridden every day. It is GTX-A's
own track, so GTX-A owning it is right.

It is an odd shape for riders: a stub that ends at a junction, named after a Bundang line
station. Nothing is lost by it: the north piece (Unjeong - Seoul Station, k0baec62f97) is a
separate line, and riding the OSM line GTX-A (m17443066) Suseo - Dongtan credits the stub in
full.

Where the south GTX-A stations are in our data:

- **Dongtan** (k5535381367, 127.0956, 37.2004): on the SRT line (수서평택고속선), the OSM GTX-A
  line m17443066 and the KTX patterns.
- **Guseong** (k1914727295, 127.1058, 37.2990): the Bundang line station; also on m17443066,
  whose sections are Suseo - Guseong 21.7 km and Guseong - Dongtan 10.7 km.
- **Seongnam**: no GTX-A station. The only Seongnam (k10787176950, 127.1206, 37.3937) is on the
  Gyeonggang line (경강선) alone. OSM's GTX-A routes in the build's extract have no Seongnam stop,
  so m17443066 runs Suseo - Guseong without it.

The register reader (kr_sources.py, GTX-A block) does list Suseo - Seongnam - Guseong - Dongtan,
but no section came of it in the old build or this one, since everything south of the junction
is SRT track. A better shape later: a register piece "GTX-A (Suseo - Dongtan)" with the 4.5 km
own track and borrowed sections over the SRT line crediting it, as the Suin line (수인선) has
over the Ansan line (안산선). Not needed before deploying.

Whether Seoul Station - Suseo opened in 2026 I could not confirm (a May report says a
rebar fault delayed it; Korean Wikipedia now says 2027). It does not change this verdict.

### 2. Shenshuo xian, Shuozhou - Fugu, 169.3 km

**Wrong.** The Shenmu-Shuozhou railway is a National Energy Group heavy-haul coal line. None
of its 15 stations between Fugu (府谷) and Shuozhou (朔州) is a 12306 passenger station
(Baode 保德, Shenchinan 神池南 and the rest are absent from 12306's list). Fugu's only passenger
trains are K8203/K8204 to Xi'an, which leave west through Shenmubei (神木北): that is the
62.7 km the line had before. No timetable shows any train Fugu - Shuozhou. OSM tags the track
nothing either way, which is why the station-end rule let it through: the rule takes the 12306
station at the far end as the evidence and needs no tag.

### 3. Hukun xian, Shanghai West - Jiashan, 86.5 km

**Right.** The Shanghai-Hangzhou part of the line officially starts at Shanghai station:
Shanghai West (上海西) 5 km, Fengbang (封浜) 19, Qibao (七宝) 31, Chunshen (春申) 40, Xinqiao
(新桥) 45, Shanghai Songjiang (上海松江) 56, Fengjing (枫泾) 82, Jiashan (嘉善) 92 (Chinese
Wikipedia, Shanghai-Hangzhou railway). The new section follows exactly that route, over the
1986 outer loop, and OSM tags most of it 沪昆线 with traffic_mode=mixed. Through conventional
trains run it (Z175 calls at Shanghai Songjiang on the way to Hangzhou; trains from Shanghai
South join at Chunshen). Two blemishes, neither a reason to hold the deploy: the 86.5 km is one
section with no stop, so a ride from Shanghai Songjiang can't be entered on it (that station
sits only on the high-speed line in our data, because it was renamed from 松江 in 2024), and
Shanghai South is not on the line.

### 4. The next biggest China extensions

All checked in the build's OSM extract (way names and tags under each new section) and on the
web.

- **Fengfu xian, Hengfeng - Wuyishan, +102.0 km. Right.** The line's own track (OSM 峰福线,
  untagged). Conventional trains run it: K29/K30 (Luoyang - Fuzhou) call at Wuyishan and reach
  Nanchang in about 4 h 20, which only fits the route north through Hengfeng. Its stations in
  between (Yanshan 铅山 and others) have no passenger service, hence no stop on the section.
- **Shitai kezhuan xian, +101.4 km. Right.** Four sections to junctions, all on track tagged
  highspeed=yes and passenger: Yangquanbei - near Jingxing 73.7, near Jingxing - near
  Shijiazhuang 22.1, then 3.0 into Shijiazhuang and 2.7 on the link to the Beijing-Guangzhou
  HSR. Before it stopped at Yangquanbei (阳泉北); the real line runs Shijiazhuang - Taiyuan, and
  its trains run into Shijiazhuang station.
- **Hexin gaosu xian, Hefeixi - Dingyuandong, +100.7 km. Right.** The Hefei - Sixian stretch
  opened 2025-12-30 from the new Hefeixi (合肥西) high-speed station, 198 km, stations Hefeixi,
  Dingyuandong, Mingguangxi, Wuhe, Sixiandong (China News). Our 205.3 km matches.
- **Nanzhu gaosu xian, near Nanningdong - Hengzhou, +95.7 km. Right.** Own track, tagged
  high-speed and passenger the whole way (1.0 in the build log). The Nanning - Yulin stretch is
  open; the end is a junction a few km short of Nanningdong where its trains go on into the
  station.
- **Yuhuai xian, Tongren - Huaihua, +90.8 km. Right.** The Chongqing-Huaihua railway ends at
  Huaihua and its passenger trains run the whole line. The junction version of the same stretch
  failed the tag test (0.0, untagged), the station end kept it.
- **Baoyin gaosu xian, +85.3 km (near Baotou - Baiyanhuaxi 52.6, near Yinchuan - Shahu 32.7).
  Right.** The whole line has been in service since 2025-12-23 (People's Daily, Xinhua). Both
  sections are tagged passenger (1.0); both ends are junctions just outside Baotou and Yinchuan
  where the trains run on into those stations.
- **Fengshang xian, Fenghuangcheng - Guanshui, +79.6 km. Right, fairly sure.** The line runs
  Fenghuangcheng (凤凰城, on the Shenyang-Dandong line) - Guanshui (灌水, km 82) - Kuandian (宽甸)
  - Shanghekou. Trains 4317/4318 Tonghua - Dandong take about 6 h 30, which fits only the route
  over the Tonghua-Guanshui line (通灌线) and this one; the long way round by Shenyang would be
  twice the distance. No timetable I could reach lists its stops, so not certain.
- **Yijia xian, Yitulihe - Kalaqi +38.8 and Alihe - Jiagedaqi +40.7. Right.** The stations in
  the middle (Kalaqi 喀喇其, Jiwen 吉文, Alihe 阿里河) are 12306 stations and can only be reached
  from the two ends, so trains run through to Yitulihe and Jiagedaqi.
- **Yingxia xian, Zixi - Yingtan, +72.1 km. Right.** The Yingtan-Xiamen railway starts at
  Yingtan; Zixi (资溪) is a 12306 station reached only from Yingtan on this side.
- **Chongli xian, Xiahuayuanbei - Taizicheng, +51.5 km. Right.** The Chongli railway leaves
  the Beijing-Zhangjiakou HSR at Xiahuayuanbei; trains from Beijing to Taizicheng run it. Before
  only Taizicheng - Chongli was there. Own track, tagged high-speed.

None of these is another railway's track that should have been a borrowed section: in every
case the added stretch is ways named for the line itself, apart from a few km at the ends where
the junction or station sits on the line met.

### 5. Ownership moves

**Both harmless, and neither is new.** Each place has two parallel pairs of tracks in OSM, and
the line's single section can only follow one track. Which one it follows changed, so the
ownership of one track of the pair swapped:

- **Jinan West:** before, Jizheng's west track (w964887255, named 济郑高速线, 4.06 km) was
  Jizheng's and its east track (w1193038930, 4.72 km) went to the Beijing-Shanghai HSR; now the
  other way round. Jizheng's km goes 405.8 -> 406.4, the Beijing-Shanghai HSR's is unchanged.
  The old section Changqing - Jinanxi is now two, split at the junction where the Dayu link
  (大玉联络线) leaves, same stations.
- **Guiyang:** between Baiyunbei and Guiyangdong four pairs run side by side (Chengdu-Guiyang,
  the orbital, Shanghai-Kunming HSR, Guiyang-Kaiyang). Ways swap among them both ways;
  Chengdu-Guiyang's km goes 646.48 -> 646.52.

A register section credits only what its own sections run over, so no rider loses anything,
and ride_check found no lost ride. The underlying quirk (one track of a line's own pair going
to the parallel line) was there before and stays: worth fixing some day, not now.

## Same mistake elsewhere

The station-end rule made 34 sections (1,933 km). I went through all of them. The pattern that
goes wrong: the line's last passenger station is a terminus served from the other side, and the
line's track beyond it to the next main line is freight-only. Found three:

| Line | Added | Why wrong |
|---|---|---|
| Shenshuo xian (神朔线) | Shuozhou - Fugu 169.3 | coal line, see case 2 |
| Yangshe xian (阳涉线) | Zuoquan - Xuanzhong 61.0 | passenger trains K586/K587 and K588/K585 run Taiyuan - Zuoquan and turn there; Yangquan's 2024 works added passenger facilities only Hepo - Zuoquan (Pingding, Xiyang, Heshun, Zuoquan). Xuanzhong (悬钟) is on the Handan-Changzhi line near Shexian |
| Taoshu xian (陶舒线) | Yushu - Shulan 59.6 | Yushu's trains (K5010, T5301-T5306) all run to and from Changchun via Taolaizhao and end at Yushu |

Settled in a second pass:

- **Dazheng xian (大郑线) Xinlitun - Dahushan 57.2: wrong**, added to the list. Xinlitun's
  trains (Tongliao - Shenyang, through Zhangwu and Paozi) take the Gaotaishan-Xinlitun line
  (高新线), and Heishan (黑山), the county town between Xinlitun and Dahushan, is no 12306
  station (only the high-speed Heishanbei is).
- **Yechi xian (叶赤线) Tianyi - Yebaishou 37.8: kept.** The line's own track, and its 12306
  stations (Ningcheng, Pingzhuang) can only be left by Yebaishou on this side. Not certain.
- **Huaguang link (花广联络线) Guangzhoubei - Jianggao 10.7: kept.** Its own track, tagged
  high-speed.

The other 25 look right (the line's own track to the main line its trains run on to).

**Done the same day:** `NO_STATION_END` in cn_register.py leaves out the four (Shenshuo,
Yangshe, Taoshu, Dazheng); trial and rebuild show only those four lines change, back to their
old km.

**Fix (made):** a list in cn_register.py (`NO_STATION_END`), keyed (line, end station):
(神朔线, 朔州), (阳涉线, 悬钟), (陶舒线, 舒兰), (大郑线, 大虎山), with the reasons in cn_sources.md. A general
rule does worse here: asking long station ends for the junction test's passenger tags would
also drop Fengfu, Yingxia, Yuhuai and Fengshang, whose right extensions are untagged
conventional track, and there is no timetable source on disk that would tell a terminus apart.

Smaller follow-up, not blocking: a station end is one section with no stops, so 12306 stations
that lie on it are skipped (Shanghai Songjiang on Hukun xian). Placing the line's own 12306
stations along a station-end section would let riders enter part of it.

## Sources

- OSM: the build's extract, data/proc/cn and data/proc/kr (way names, highspeed and
  traffic_mode tags, route relations).
- Old data: https://data.anita.garden/noritetsu/data/cn/lines.json, stations.json, ways.json
  (and kr), fetched 2026-12-07.
- 12306 station list: data/raw/cn/12306_station_name.js.
- Korean Wikipedia, 수도권 광역급행철도 A선; Seoul Media Hub, GTX-A opening (mediahub.seoul.go.kr/archives/2010603); korea.kr policy news 148910012.
- Chinese Wikipedia: 神朔铁路, 沪杭铁路, 峰福铁路, 凤上铁路.
- China News 2025-12-29 (Hexin HSR Hefei - Sixian opening); People's Daily and Xinhua 2025-12-23 (Baoyin HSR fully open).
- Timetable snippets via search (hao86, ctrip): Fugu K8203/K8204; Wuyishan K29/K30; Tonghua 4317/4318; Yushu K5010, T5301-T5306; Zuoquan K586/K587/K588/K585 (Guangming Daily 2026-07); Yangquan 2024 bond list (Yangshe passenger works).
