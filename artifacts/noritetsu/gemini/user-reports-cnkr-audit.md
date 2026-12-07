# Audit: China and Korea user reports on noritetsu

## 1. Interpretation

- **Report A (Puffinman)** is mostly read right: connecting track *is* drawn in the tiles when OSM tags it main/branch/unstated, but track no line runs over gets `n = 1` (`NO_LINE` in [index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L989-L999)), painting it `#d2d2ce` / `#303030` ([index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L995-L1016)) and excluding it from clicks (`TRACK_HIT_FILTER`). Visually that reads as "not shown / disconnected" and prevents recording.
  - **What is slightly missed:** Puffinman says *"many 連絡線 ... especially so for China and S. Korea"* — meaning the symptom is not unique to `cn`/`kr`. Other named-track registers without junction ends (notably Taiwan, [tw_register.py](file:///C:/Users/anita/projects/maps/noritetsu/tw_register.py#L1-L44)) have the same structural gap, even if `cn`/`kr` make it most visible because mainlines also stop short of hubs.
- **Report B (Vulpes1agopus)** is read right on both halves:
  - **Yantai:** Yantai South (`烟台南`) is missing because it closed on 2025-10-28 for a rebuild and OSM tagged its tracks `railway=abandoned` on 2025-11-28 ([cn_sources.md](file:///C:/Users/anita/projects/maps/noritetsu/cn_sources.md#L224)), while `青荣城际线`, `青烟直通线`, `蓝烟线` and `龙烟线` all stop short of each other around it.
  - **Cross-line trips:** The user correctly diagnosed that Japan's named-train relations let one click span multiple register lines, whereas China has only 39 mostly local `route=train` relations.
- **Does build fix (1) alone answer report B well enough (with automatic station-level line-changing turned down)?**
  - **For Yantai: yes.** Adding junction ends for `青烟直通线` and `青荣城际线` makes Qingdao North → Yantai traceable in one leg via `junctionRoute` even while Yantai South remains closed.
  - **For cross-line trips in China: only partially.** Fix (1) lets `junctionRoute` cross *open-line junctions and connecting curves* without clicking them (e.g., Beijing West → Shijiazhuang via `京广高速京西联络线`, or `合福高速线` → `沪昆高速线` via Shangrao's connecting curve). It **cannot** cross a line boundary at a *station* (e.g., Beijing South → Hangzhou East changing from `京沪高铁` to `沪昆高速线` at Shanghai Hongqiao), because `junctionRoute` explicitly forbids changing line at a stop ([index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L8286)). Riders on Chinese through G-trains will still hit "No line from {from} goes to {to}" at station-based line boundaries — and the current help text *"Click the stations in order, including where you transferred"* ([en.json](file:///C:/Users/anita/projects/maps/noritetsu/dist/i18n/en.json#L174)) does not tell a through-train rider that they must also click where the *railway line* changes.

---

## 2. Diagnosis

Checking each stated cause against the code and shipped data:

1. **No internal junction nodes in `cn` and `kr` — VERIFIED (minor count caveat in `cn`).**
   - `kr_register.py` never creates a junction node; it explicitly strips junctions from Korail's distance table (`if not junc` at [kr_register.py](file:///C:/Users/anita/projects/maps/noritetsu/kr_register.py#L164-L168)).
   - `cn_register.py` only creates junction nodes for international borders in `border_pieces` ([cn_register.py](file:///C:/Users/anita/projects/maps/noritetsu/cn_register.py#L974-L976)). Note `CN_BORDERS` lists **6** crossings ([cn_register.py](file:///C:/Users/anita/projects/maps/noritetsu/cn_register.py#L885-L892), including `xManpoJian`), whereas the write-up reports 5 in shipped data (I did not scan all of `dist/data/cn/stations.json` to confirm whether `xManpoJian` failed to build). Either way, China has 0 internal junctions, so `junctionRoute` and `throughEnds` never fire domestically.

2. **`extend_ends`' 30 km cap — VERIFIED FOR CHINA (INCOMPLETE), WRONG FOR KOREA.**
   - **China:** `END_LAST_M = 30000` ([cn_register.py](file:///C:/Users/anita/projects/maps/noritetsu/cn_register.py#L778), checked at [cn_register.py](file:///C:/Users/anita/projects/maps/noritetsu/cn_register.py#L798)) really does block long runs like `青藏线` (50 km), `石太客专线` (100 km), and `崇礼线` (50 km). However, `extend_ends` *also* has `END_KM = 8.0` ([cn_register.py](file:///C:/Users/anita/projects/maps/noritetsu/cn_register.py#L775)) — it only extends to a **station** within 8 km of the named dead end. That is why `京广高速京西联络线` (whose named track meets `京广高速线` at an open-line junction, not a station) is not fixed by removing the 30 km cap; it needs a junction node.
   - **Korea — misdiagnosed:** `kr_register.py` **does not have `extend_ends` at all** (nor `Net`, nor `bridge_ways`). Every Korean example in the write-up's table — Yeongju–Bonghwa (13 km), Jeongdongjin–Gangneung (12 km), Hapdeok–Hongseong (24 km), Ahwa–Gyeongju (22 km), Dongtan–Pyeongtaek junction (28 km) — is *under* 30 km. Their real causes in `kr_register.py` are:
     - `수서평택고속선` ends at a junction (`평택분기`), dropped by `if not junc` ([kr_register.py](file:///C:/Users/anita/projects/maps/noritetsu/kr_register.py#L164)).
     - For post-2024-09 alignments (`서해선` to Hongseong, `중앙선` to Gyeongju, [kr_sources.md](file:///C:/Users/anita/projects/maps/noritetsu/kr_sources.md#L334-L336)), the hub station is not in that line's 2024 distance table, and the `prox` fallback at [kr_register.py](file:///C:/Users/anita/projects/maps/noritetsu/kr_register.py#L446-L448) explicitly skips any station whose name is already in `listed_keys` on *another* line (`홍성` on `장항선`, `경주` on `경부고속선`/`동해선`).
     - For `영동선` (Yeongju, Gangneung), if the line's named track stops >`MATCH_M` (800 m, [kr_register.py](file:///C:/Users/anita/projects/maps/noritetsu/kr_register.py#L83)) short of the station over unnamed station throat or another line's track, [kr_register.py](file:///C:/Users/anita/projects/maps/noritetsu/kr_register.py#L488-L495) leaves it unmatched.

3. **`drop_unridden_sections` dropping junction-ended sections — VERIFIED (with a Korea caveat).**
   - [build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2655) sets `NEEDS_ROUTE_SHARE = 0.5`; [build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2690-L2698) drops any section with a junction endpoint unless `route_share >= 0.5` or it is listed in `served_sections` (popped at [build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2674)).
   - **Caveat for Korea:** The write-up assumes OSM KTX routes cover Korea's main curves ([china-korea.md](file:///C:/Users/anita/projects/maps/artifacts/noritetsu/user-reports-2026-12-07/china-korea.md#L119-L120)), but [kr_sources.md](file:///C:/Users/anita/projects/maps/noritetsu/kr_sources.md#L493-L494) documents that OSM's KTX routes sometimes run on the conventional line beside the high-speed track, and non-KTX curves (e.g., `강릉삼각선`, `영동`/`태백`/`중앙` curves) may have no OSM route. Korea will likely need `served_sections` too, driven by Korail's distance table.

4. **`junctionRoute`'s "no change at a stop" rule — VERIFIED, plus an overlooked trigger condition.**
   - Confirmed at [index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L8282-L8286): `if (atStop && (d.line !== s.line || d.cut)) continue;`.
   - **Overlooked detail:** `traceLegs` only calls `junctionRoute` when `cands.length === 0` ([index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L6216)). If *any* single line calls at both stations (e.g., conventional `경부선` between Seoul and Busan), `junctionRoute` never runs even after `시흥연결선` is added. Also note `JUNCTION_SNAP_KM = 0.08` (80 m, [index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L7510), [index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L7731)) and `JR_MAX_CHANGES = 4` ([index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L7519)).

5. **Trace ranking putting a register line before a named train (Seoul–Busan) — RANKING VERIFIED, DATA MISREAD.**
   - Ranking confirmed at [index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L6233-L6238): `listed(c.line) ? 0 : c.line.service ? 2 : 1` puts `경부선` (`k80dfdf4c80`, `src: "kr"`, 439.5 km) ahead of the `service: true` KTX relations.
   - **What the write-up missed in `dist/data/kr/lines.json`:** Neither KTX relation calling at both Seoul (`k5772099311`) and Busan (`k1768537544`) runs the main Gyeongbu High-Speed Line via Gyeongju and Ulsan!
     - `r10882384` (422.5 km) runs Seoul → Yeongdeungpo → **Suwon** → Daejeon → Busan (conventional line to Daejeon).
     - `r11208904` (400.7 km) runs Seoul → Gwangmyeong → Daejeon → Dongdaegu → **Miryang** → **Gupo** → Busan (conventional line south of Dongdaegu).
   - There is **no** OSM KTX relation for the main Seoul–Busan HSR route in shipped `kr/lines.json`. So defaulting Seoul–Busan to a KTX named train would still credit the wrong track.

---

## 3. Proposed fixes

### Fix (1a): Extending cn/kr line ends to hubs with no 30 km cap
- **Lines extended onto track their trains don't run on (high risk):**
  - `cn_register.py`'s own comment at [cn_register.py](file:///C:/Users/anita/projects/maps/noritetsu/cn_register.py#L798-L800) warns why `END_LAST_M = 30000` exists: *"a named end far from every station of the line is track with no stations yet (沪渝蓉高速线 past 宜昌北), not a last stretch into a hub."* Dropping the cap will synthesize 50–150+ km sections over unbuilt/unopened/freight-named stubs to whichever 12306 station happens to lie within 8 km of the far end.
  - `Net.path` ([cn_register.py](file:///C:/Users/anita/projects/maps/noritetsu/cn_register.py#L693-L719)) minimizes raw km with no `SLOW_COST` or `OWN_COST` penalty (unlike [pieces.py](file:///C:/Users/anita/projects/maps/noritetsu/pieces.py#L209-L228)), so extending a high-speed line across `Net` can route it over conventional or freight track if that is shorter.
- **Ownership / crediting / doubled km:**
  - Country/operator totals will **not** double-count because [ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L3-L19) assigns each OSM way to one owner.
  - **However, `extend_ends` can steal ownership from the hub's real line.** Unlike `pieces.bridge_gaps` (which marks shared stretches `borrowed` and pads `sec_ways` by `borrow_pad_m` so the host line keeps its ways, [pieces.py](file:///C:/Users/anita/projects/maps/noritetsu/pieces.py#L247-L260), [pieces.py](file:///C:/Users/anita/projects/maps/noritetsu/pieces.py#L576-L582)), `cn_register.extend_ends` ([cn_register.py](file:///C:/Users/anita/projects/maps/noritetsu/cn_register.py#L830-L831)) does not mark sections `borrowed`. A line extended 20–50 km over another register line's track will compete for those ways by `owner_key` (lowest `ref`, then name, [ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L117-L120)), potentially crediting the wrong line and inflating `line["km"]` against `check_model`.
- **Station / line id stability:**
  - Station ids are mostly safe: `carry_aliases` ([build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L1232-L1284)) migrates dropped ids and never aliases onto junctions.
  - Line ids have one real edge case: extending a register line can bring it within `merge_sources`'s 6% / 85% twin threshold of an OSM line (for instance, Korea's `영동선` register `ke144a8ec79` is 161.6 km vs OSM `r7796215` at 174.4 km, already flagged `"dup": true` in `dist/data/kr/lines.json`). `aliases.json` `lines` migrates rides on dropped twins, but verify station overlap (note `r7796215` uses `n4793363064` where `ke144a8ec79` uses `k14062896410`).

### Fix (1b): Building passenger connecting curves as short junction-ended lines
- **Curves credited to the wrong line / freight leaks:**
  - Putting China's `联络线` into `served_sections` from tag evidence (`highspeed=yes` or `traffic_mode=passenger|mixed`) bypasses `drop_unridden_sections` ([build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2690-L2691)). `mixed` and untagged curves can pull in freight-only links that no passenger train uses, cluttering line lists (the write-up counts 399 candidate pieces ≤40 km in China) and creating unfinishable 0-stop lines.
  - Short curves running parallel within 250 m of a mainline risk being absorbed by `ownership.py`'s single-track companion rule ([ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L43-L51), `COMP_M = 250.0` at line 101).
  - For `prune_dead_track` ([build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2747-L2836)) and `junctionRoute` ([index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L7721-L7736)) to work, each curve's junction node must either be shared with the mainline or lie within `JUNCTION_SNAP_KM = 0.08` (80 m) of the mainline's drawn section geometry, and meet `turnOk` ([index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L8287)).

### Fix (4): Preferring high-speed candidates (Seoul–Busan KTX default)
- **Do not do this as proposed.**
  - As shown in §2, for Seoul–Busan the KTX named trains in `kr/lines.json` are the **Suwon** (`r10882384`) and **Gupo** (`r11208904`) detours — preferring them credits conventional track instead of `경부고속선`.
  - Globally, ranking a named train above a register line reverses the deliberate rule at [index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L6192-L6194) (added so Narita Express wouldn't beat Yamanote) and would mis-pick KTX/Shinkansen/ICE/TGV named trains for riders who actually rode conventional trains between shared hubs (Seoul–Daejeon, Tokyo–Nagoya, Frankfurt–Köln, Beijing–Nanjing).
  - Implementation gap too: `dist/index.html` does not read `highspeed_sections` at all (only `types.json` at [index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L2095), where `경부선` itself has `"also": ["high_speed", "metro"]` in `dist/data/kr/types.json`).

### Simpler, more general fix covering the cousins too
- **Reuse the existing `junction_ends` pattern** already proven in [gb_register.py](file:///C:/Users/anita/projects/maps/noritetsu/gb_register.py#L637-L666), [tr_register.py](file:///C:/Users/anita/projects/maps/noritetsu/tr_register.py#L756-L820), and [ir_register.py](file:///C:/Users/anita/projects/maps/noritetsu/ir_register.py#L1117), and factor it into a shared helper (e.g., alongside [pieces.py](file:///C:/Users/anita/projects/maps/noritetsu/pieces.py)):
  1. **Junction ends on own named track** (`gb_register.junction_ends` + `tr_register.junction_ends`'s short unnamed-curve reach `CONNECT_KM`): wherever a register line's own named track ends on another register line's track, place a junction node there (`cj<node>` / `kj<node>`). This has **no 30 km cap**, never extends a line onto track it doesn't own, never needs `borrowed` padding, and naturally handles `青藏线` meeting `兰青线`, `京广高速京西联络线` meeting `京广高速线`, `青烟直通线` meeting `青荣城际线`, and `수서평택고속선` meeting `경부고속선` at `평택분기`.
  2. **Hub-station placement fix in `kr_register.py`** (separate from `extend_ends`): allow `prox` (or stop-node/track-contact matching) to place a station on a line whose named track passes within `PROX_M` even when that station is already in `listed_keys` on *another* line (fixing `서해선` Hongseong and `중앙선` Gyeongju), and add `bridge_ways` for unnamed station throats (fixing `영동선` Yeongju/Gangneung).
  3. **Connecting curves:** with `junction_ends`, any named curve (`联络线` / `연결선`) whose two ends touch two register lines automatically gets two junction endpoints and survives `len(anchors) < 2`; it only needs a strict passenger-evidence filter (`served_sections` from `highspeed=yes` or `traffic_mode=passenger` in `cn` — be cautious with `mixed`; Korail distance table + OSM routes in `kr`).
  4. **Cousins covered:** factoring `junction_ends` out of `gb_register`/`tr_register` lets `cn`, `kr`, and `tw` ([tw_register.py](file:///C:/Users/anita/projects/maps/noritetsu/tw_register.py)) share one tested implementation.

---

## 4. Missed items and required trial checks

### Missed in the write-up
1. **`kr_register.py` lacks `extend_ends` and `bridge_ways`**, and `kr_register.py:446` blocks `prox` on stations listed on other lines — fixing Korea is not "uncapping `extend_ends`".
2. **`kr` has no main-line Seoul–Busan KTX relation**, and `junctionRoute` is skipped whenever `cands.length > 0` ([index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L6216)), so adding `시흥연결선` will not by itself make Seoul → Busan offer `경부선 + 시흥연결선 + 경부고속선` in a 2-click trace (riders will still need to click Gwangmyeong, Daejeon, or Ulsan).
3. **`cn_register.extend_ends` lacks `borrowed` / `borrow_pad_m`**, and `Net.path` lacks `SLOW_COST`/`OWN_COST`, creating ownership-stealing and wrong-track risks if extended past short station throats.
4. **Visitor text for report B:** if automatic station-level line-changing stays off, `index.traceHelp` ([en.json](file:///C:/Users/anita/projects/maps/noritetsu/dist/i18n/en.json#L174)) still tells through-train riders only to click *"where you transferred"*.

### Trial checks to insist on before rebuilding `cn` and `kr`
1. **`python tools/ab.py cn kr`** (with own `NORITETSU_AB_DIR`):
   - Inspect **every gone station id and line id**; confirm `aliases.json` (`stations`, `lines`, `pieces`) migrates 100% of them with zero stranded rides (specifically check `kr` `r7796215` `영동선` if it twin-merges).
   - Inspect **every new 0-stop connecting line**: count, km, and spot-check against freight/unopened track (especially any `traffic_mode=mixed` curves in `cn`).
   - Check **`foot.json` / owned totals**: verify country owned km rises only by previously unowned passenger track, and no existing mainline loses owned km to an extended line.
2. **`python check_model.py --region cn` and `--region kr`**: verify published-length ratios move closer to 1.00 (`青藏线`, `宝成线`, `西成客专线`, `영동선`, `수서평택고속선`, `경부고속선`) and no line overshoots from borrowed/stolen track.
3. **100% completability & `prune_dead_track` check** (`tools/line_100_probe.js` / `pickableEnds` on trial data): confirm new junction-ended lines and curves are not pruned by `prune_dead_track` and are reachable through `throughEnds` / `JUNCTION_SNAP_KM` (≤80 m) so every new line can reach 100%.
4. **Trace regression matrix** (headless Chrome or script exercising `traceLegs` + `junctionRoute` on trial data):
   - `cn`: Beijing West → Shijiazhuang / Guangzhou South; Shijiazhuang → Taiyuan South (must pick `石太客专线`, not `石太线`); Xining → Lhasa; Hefei → Bengbu South; Beijing → Taizicheng; Qingdao North → Yantai (with Yantai South still absent).
   - `kr`: Suseo → Cheonan-Asan / Busan; Seoul → Gwangmyeong (via `시흥연결선` without needing Line 1); Yeongju → Gangneung; Hongseong → Seohwaseong; Cheongnyangni → Gyeongju.
5. **Island count & tile `NO_LINE` check**: confirm `cn` islands drop from 43 and `kr` from 6 toward a single main network, and verify `build_tiles.py` no longer tags the added curves `n = 1`.

AUDIT DONE
