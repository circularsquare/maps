# noritetsu: seven missing sections reported by riders (China, Korea), 2026-12-08/09

Five of the seven sections can now be ridden: both Korean ones and three Chinese ones. The other two are left out on purpose.
cn and kr were trialled, rebuilt (model and tiles), checked, and deployed on 2026-12-10.

## Per report

1. **Korea, Gwangju Line (광주선), Geungnakgang - Gwangju Songjeong.**
   - Cause: Korail's distance table starts the line at a junction (광주선분기) on the Gyeongjeon Line, 2.1 km before Gwangju Songjeong. The 12-07 build left out its 4.5 km from Geungnakgang to that junction, because no OSM route covers it.
   - Fix: a general Korea rule, `END_JUNC` in kr_register.py. A section from a station to a junction is kept when the distance table puts a junction point right next to that station at the end of the line, and the section is within 30% (or 1.5 km) of the table's km. Not applied to connecting curves; 평택삼각선 excluded on purpose.
   - A rider now gets: Geungnakgang → Gwangju Songjeong is 광주선 4.5 + 경전선 1.9 km. Gwangju → Gwangju Songjeong is 13.8 km.
2. **Korea, Daegu Line (대구선), Dongdaegu - Geumgang.**
   - Same cause and fix. The line legally starts at 가천 on the Gyeongbu Line, 4.3 km before Geumgang; its 5.0 km there had no OSM route.
   - A rider now gets: Dongdaegu → Geumgang is 경부선 6.2 + 대구선 5.0 km. Dongdaegu → Yeongcheon is 32.2 km.
3. **China, Ningqi Line (宁启线), Liuhe - Nanjing.**
   - Cause: trains leave Nanjing over the Yangtze bridge on 京沪线 and join their own line at Linchang (林场). That 33.5 km was among the 177 junction sections left out because OSM tags the line `mixed`, never passenger.
   - Fix: a hand-checked list, `PAX_TRACK`, in cn_register.py.
   - Not taken: a general "mixed counts as passenger" rule. Measured on all of China: 33 extra sections, 947 km, including unchecked knots of junctions near Xi'an East (西安东) and Nanning.
   - A rider now gets: Nanjing → Liuhe is 京沪线 14.8 + 宁启线 33.5 km.
4. **China, Dali - Heqing (滇藏线, the Dali-Lijiang railway).**
   - Cause: trains leave Dali north on a 6.5 km stretch OSM names 大理北线. Under its own name it had one passenger station, so it built no line. The 滇藏线 track itself runs into the Xiaguan yard and joins 楚大线 only through crossovers, so its end was never found and the line started at Heqing.
   - Fix: `TRACK_OF` reads 大理北线 as 滇藏线.
   - A rider now gets: Dali → Heqing is 126.1 km. Dali → Lijiang is 157.9 km.
5. **China, Hainan West Ring freight line (西环货线), Tianyahaijiao - Fenghuang Airport.**
   - Cause: the Sanya - Ledong tourist railway (open since 2024) runs from Fenghuang Airport over the 凤凰联络线 link onto 西环货线, then Tianyahaijiao, Nanshan North and Yazhou Bay. OSM tags the link nothing and 西环货线 `mixed`, so the link was not a line and 西环货线 stopped at Tianyahaijiao.
   - Fix: 凤凰联络线 added to `PAX_TRACK` (now a connecting line, 3.6 km). A second list, `PAX_END`, keeps the 西环货线 section from Tianyahaijiao to the junction (4.1 km).
   - A rider now gets: Tianyahaijiao → Fenghuang Airport is 4.1 + 3.6 + 0.4 = 8.0 km.
   - Sanya → Yazhou Bay needs Fenghuang Airport clicked, under the 12-07 rule that a trace changes line only at a station the rider clicks.
6. **China, Zhanhai Line (湛海线), south of Xuwen to the ferry: not changed.**
   - OSM's track runs 13 km from Xuwen to the train-ferry yard, and through trains to Haikou run it. But 12306 lists no passenger station at the port, a ride must end at a station, and the ferry crossing isn't drawn. Messina is left out the same way. Later: TASKS.md N-022.
   - A rider still gets: Zhanjiang West → Xuwen, 115.8 km.
7. **China, Qingdao - Rongcheng Intercity (青荣城际线): nothing missing beyond the closure.**
   - Everything is built except the 28 km from the junction near Zhifu (芝罘) through Yantai South (烟台南) to Muping (牟平). Yantai South closed 2025-10-28 for rebuilding; OSM has tagged its track abandoned since 2025-11-28.
   - Riders from before the closure can't mark those 28 km. To be handled with all closed lines at once: TASKS.md N-021.

## Files changed
- noritetsu/kr_register.py: `END_JUNC`; `load_lists` records the distance table's end-junction rows; check in `trace`; one new build-log line.
- noritetsu/cn_register.py: `TRACK_OF` (used in `line_names`, `assign_ways`), `PAX_TRACK` (in `is_pax`), `PAX_END` (junction-section check).
- noritetsu/cn_sources.md, kr_sources.md: "Rider reports, 2026-12-08/09" under "Line ends and junctions".
- noritetsu/HISTORY.md (2026-12-09 entry), TASKS.md (N-020, N-021, N-022).
- Rebuilt dist/data/cn, dist/data/kr, dist/regions.json, closed.json, search.json.

## Trial, rebuild and checks
- Trial (`tools/ab.py cn kr`): only the intended lines changed.
  - cn: 西环货线 139.4 → 143.5 km, 宁启线 316.1 → 349.6, 滇藏线 169.6 → 295.6, new 凤凰联络线 3.6.
  - kr: 대구선 21.0 → 26.0, 광주선 7.5 → 11.9. No station gone.
- Rebuild: lines.json byte-identical to the trial.
- compare_lines: cn 505 → 506 register lines, 4 differ; kr 90 → 90, 2 differ.
- build_regions: cn 137,979 → 138,146 km; kr 5,059 → 5,069 km.
- ride_check against live data: 0 of 190,444 station pairs lost, none moving over 10%, no line id gone.
- Traced on the page: all five fixed sections. Screenshots in shots/.

## Not sure
- Korea, 1.7 km of 경부선 near 가천: one track of its parallel pair (w456367393) goes to 대구선. 경부선 rides lose nothing, but a 대경선 ride over that track credits 대구선 for it. Same one-track-of-a-pair quirk the 12-07 review called harmless.
- Korea, 호남선 서대전 - 대전조차장 (6.3 km, passenger): passes the new rule but `drop_dangling` drops it (its junction is in the yard, over 60 m from 경부선's section). Nothing changes there.
- China, 宁启线's second track joins 京沪线 4.5 km west of Linchang. Its 35.1 km parallel section is dropped as a bypass and the 6.4 km between the junctions as unriddable past. Right outcome, but it relies on those two existing steps.

## Visitor-facing text
No page strings added. New automatic junction names: 南京附近 (at Linchang), 天涯海角附近 and 凤凰机场附近 (Hainan), 공항 부근 (at 광주선분기), 수성알파시티 부근 (at 가천). The Korean ones come from the nearest station of any line (metro stations here); Korail's own names (광주선분기, 가천) would read better (TASKS.md N-020).

## Compute
One core for diagnosis and trials, two for the 20-minute rebuild; about 1 h 15 min of builds, one at a time.
