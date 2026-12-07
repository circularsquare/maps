## 1. Interpretation

Overall, [japan.md](file:///C:/Users/anita/projects/maps/artifacts/noritetsu/user-reports-2026-12-07/japan.md) reads the two reproducible complaints correctly:

- **Nozomi Hakata → Tokyo (Odawara–Atami)** and **Saikyo Shinjuku → Omiya (Shinjuku–Shin-Okubo)** are both reproduced faithfully against the page's real crediting pipeline ([index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L4028-L4139)) and strip-diagram threshold `frac.get(gid) > 0.999` ([index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L7111), [index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L7404)).
- **How the user most likely entered the rides:** Either on the Nozomi / Saikyo strip diagram directly, or via "Trace a trip" (`traceLegs` in [index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L6195-L6250), which picks Nozomi for Hakata → Tokyo because it is the only line serving both, and prefers a single continuous line reaching furthest). Both paths produce the same rides.
- **The Sanyo Shinkansen claim ("not a single station of the Sanyo Shinkansen counts as ridden")** is where the write-up's speculation is thin:
  - First, in the current UI a station is marked `reached` / `visited` if *either* adjacent section has `frac > 0.999` ([index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L5002-L5009), [index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L7171-L7174)). On Sanyo Shinkansen, only Mihara–Higashi-Hiroshima is short (82.8%), so all 19 stations still have at least one ridden adjacent section and render as reached.
  - Second, [japan.md](file:///C:/Users/anita/projects/maps/artifacts/noritetsu/user-reports-2026-12-07/japan.md#L58-L60) suggests the user may be reading the Nozomi's own diagram ("lists only its 12 stops, so Shin-Kurashiki, Nishi-Akashi and the other Sanyo stations never appear there"). That does not explain *"not a single station"*, because Nozomi's diagram *does* show Hakata, Kokura, Hiroshima, Okayama, Shin-Kobe, and Shin-Osaka — all Sanyo Shinkansen stations — as reached.
  - Other plausible explanations the write-up did not consider (unconfirmed without the original Japanese or a screenshot):
    1. **Translation / wording ambiguity:** e.g. Japanese「山陽新幹線の1駅分も（1区間が）…」or「一駅（区間）乗ったことになっていない」could mean "one inter-station hop" (Mihara–Higashi-Hiroshima) rather than "not a single station", *or* the user saw Mihara–Higashi-Hiroshima unlit and misread the whole line as uncredited.
    2. **Different entry or view:** e.g. if the user entered a ride on **Tokaido Shinkansen** (Shin-Osaka → Tokyo) thinking it covered the whole Tokaido-Sanyo corridor, or looked under **JR Central** (東海旅客鉄道) expecting Sanyo Shinkansen (which is under **JR West**, 西日本旅客鉄道) to appear there — which also fits their guess *"something that should be treated as one line is treated as separate lines."*

---

## 2. Diagnosis

Every main causal mechanism checks out against the code, with two minor inaccuracies and one missed subtlety in `ownership.py`:

### Verified causes

1. **60%-within-40 m test in `register_way_lines` and `ownership.py`:**
   - [build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2648-L2649) defines `WAY_BUFFER_M = 40.0` and `WAY_MIN_FRAC = 0.6`.
   - [build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L3033-L3050) buffers each register section by `WAY_BUFFER_M * scale`, sums `got / w.length` per way across sections of the same register line, and drops ways with `f < WAY_MIN_FRAC`.
   - [ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L442-L454) reads `state["sec_ways"]` and applies the same `f < WAY_MIN_FRAC` cutoff. So tunnel ways 65–106 m from N02's geometry fail step 1.

2. **Throat rule (`ownership.py` step 2) skipping named-train-only ways:**
   - [ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L89) defines `THROAT_M, THROAT_SHARE, PATTERN_REG_SHARE = 150.0, 0.6, 0.6`.
   - [ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L592-L596):
     ```python
     us = [k for k in users.get(j, ()) if not byid[k].get("service")]
     if not us or any(byid[k].get("src", "osm") != "osm" for k in us):
         continue
     ```
     Because `us` strips out `service: true` lines, any way used *only* by named trains has `us == []` and is skipped. Steps 3–4 ([ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L628-L640)) also find no register twin or non-service OSM line, leaving `status[j] = 5` (owned by nobody). The two-directions step ([ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L671-L677)) only copies from `status[b] in (1, 2, 3)`, so when both tunnel bores have `status == 5`, neither rescues the other.
   - Why Kodama still completes Odawara–Atami and Mihara–Higashi-Hiroshima while Nozomi does not: `SIB_SHARE = 0.8` ([index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L3926)) in `creditGids` ([index.html](file:///C:/Users/anita/projects/maps/noritetsu/dist/index.html#L4044-L4074)) only fires when both endpoints of the sibling section are stops in the ride's `seq`; Kodama stops there (82.8% ≥ 80%), Nozomi does not.

3. **Way-name rule and `山手貨物線` vs `山手線`:**
   - `norm_line_name` ([build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L1451-L1510)) strips operator prefixes and turns trailing `本線` into `線` ([build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L1504-L1505)), leaving `山手貨物線` unchanged.
   - Both [build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L3008-L3009) (`wnames`) and [ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L361-L362) (`W_names`) split `tags["name"]` on `[・;/]` and test exact membership `key in W_names[j]` ([ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L465-L466), [build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L3069-L3075)). Because `"山手線" not in {"山手貨物線"}`, `named` is empty ([ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L492-L494)) and distance picks nearer `中央線`.

### Inaccuracies / subtleties in the write-up

- **"ties only within 8 m"** ([japan.md](file:///C:/Users/anita/projects/maps/artifacts/noritetsu/user-reports-2026-12-07/japan.md#L137)): That is `WAY_TIE_M = 8.0` in `register_way_lines` ([build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2651), [build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L3088)) and `TIE_M = 8.0` for `losers` ([ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L86), [ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L521)). Actual ownership in `ownership.py` only ties within **`EXACT_TIE_M = 0.5` m** ([ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L85), [ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L501)). Doesn't change the diagnosis at 2–14 m vs 24–40 m, but the stated threshold is wrong.
- **"that is also why N02's 山手線 is 1.44 times the 20.6 km published length"** ([japan.md](file:///C:/Users/anita/projects/maps/artifacts/noritetsu/user-reports-2026-12-07/japan.md#L140)): This quotes the superseded paragraph in [spec.md](file:///C:/Users/anita/projects/maps/noritetsu/spec.md#L488-L489). [spec.md](file:///C:/Users/anita/projects/maps/noritetsu/spec.md#L596-L605) explicitly corrected this: the 1.44× excess was mostly an `n02.py` station-footprint bug, fixed 2026-09-30 so checked lines are now 0.99–1.01×.
- **Step 2 measures `share` per single section, not per line** ([ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L600-L608)): Unlike step 1 ([ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L448)), step 2 checks `share >= THROAT_SHARE` against a single `s.geom.buffer(...)`. A long way straddling a station (e.g. 45% in section A, 45% in section B of the same register line) fails step 2 even if 90% of it is within 150 m of that line. This may also explain some of the 20 km of named-train-only ways not placed in the write-up's script test.

---

## 3. Proposed Fixes

### Fix (a): Let named-train-only ways into step 2 (`ownership.py`) with matching kind family and high-speed flag

- **Global blast radius:** Over 50 countries define `looks_like_service` in `rules/<cc>.py` ([build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L1176-L1203)), so this is genuinely global shared code.
- **Risk 1 — Standalone `service: true` railways bleeding into nearby register lines:** For operating patterns, step 2 guards against grabbing independent non-register lines with `min(reg_share.get(k, 0.0) for k in us) < PATTERN_REG_SHARE` ([ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L595)). Note that `reg_share` is *already* computed for `service: true` lines ([ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L580-L586) only skips `src != "osm"`). The write-up does not mention keeping the `PATTERN_REG_SHARE` check for named-train-only ways. Without it, a standalone tourist/heritage railway flagged `service: true` (e.g. `嵯峨野観光鉄道`, explicitly noted in [rules/jp.py](file:///C:/Users/anita/projects/maps/noritetsu/rules/jp.py#L12)) or a park railway running within 150 m of a register line (like JR's San'in Line at Saga-Arashiyama) will get assigned to that register line and falsely credit it. **Require `reg_share >= PATTERN_REG_SHARE` for the named trains on the way too** (Nozomi/Mizuho/Kagayaki/etc. are ~98% on register track, so they pass easily).
- **Risk 2 — Parallel conventional / European / US corridors within 150 m:** Step 2 ([ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L600-L608)) currently checks **neither** `W_names` nor `sec_hs` (only `own_op_line` at [ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L426-L428) checks `sec_hs`).
  - Adding `hs = sec_hs.get(s.gid); if hs is not None and bool(hs) != W_hs[j]: continue` (matching `own_op_line`) is essential where registers set `highspeed` / `highspeed_sections` (jp, cn, tw, kr, RINF, etc.); where a register leaves `highspeed` unset (`None`), it is a safe no-op.
  - Because `THROAT_M = 150 m` is wide, a named train running on a non-register bypass, freight chord, or parallel conventional line within 150 m of a *different* register line (e.g. Amtrak/EuroCity/Nightjet/TGV on a connecting curve, or a limited express on a freight line beside a main line) could still credit the wrong register line. Preferring `key in W_names[j]` in step 2 (as step 1 does at [ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L492-L494)) helps when the way is named.
- **Risk 3 — `OWNER_SEC_M = 160.0` projection cap** ([ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L83), [ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L751-L758)): A way accepted by step 2 (60% within 150 m) whose remaining 40% bows >160 m away will still have unprojected pieces (`P_sec < 0`) and a smaller hole. Fine for the 50–104 m Shinkansen tunnels, worth watching in `own: ... km of owned way found no section of its owner within reach`.
- **Risk 4 — Downstream `find_companions`** ([ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L700-L724)): Runs *after* step 2 and reads `owner`/`status`. Changing way owners can theoretically cause a register line to become or stop being folded as a single-track companion. Must be verified in `ab.py`.

### Fix (b): Treat a way named `X貨物線` as also naming `X線`

- **Scope:** Must be gated to `jp` (e.g. via `rules/jp.py`, NOT inside `norm_line_name` in [build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L1451), which is also called by `merge_sources` at [build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L1894-L1898) and `line_colours.py`). Traditional Chinese (`tw`) also uses `貨物線`.
- **Separate register `貨物線` lines:** In `n02.py`, any line with fewer than 2 stations is dropped ([n02.py](file:///C:/Users/anita/projects/maps/noritetsu/n02.py#L399-L401)), so freight-only lines are not N02 register lines. Even if a register line named `X貨物線` existed, *adding* `X線` to the way's name set (rather than replacing `X貨物線`) means both would match and fall back to distance.
- **Unchecked Japanese risk (`東海道貨物線`):** [japan.md](file:///C:/Users/anita/projects/maps/artifacts/noritetsu/user-reports-2026-12-07/japan.md#L181-L182) explicitly notes *"3.3 km of 東海道貨物線 owned by the Nambu, Negishi and Sotetsu Shin-Yokohama lines (not checked)."* If `東海道線` is within 40 m of any of those ways (e.g. around Tsurumi / Shin-Kawasaki / Hazawa Yokohama-Kokudai), adding `東海道線` will reassign them from Nambu / Negishi / Sotetsu Shin-Yokohama to `東海道線`. That must be inspected way-by-way before landing — some may be real Tokaido Freight track (right to move), while any mis-tagged Sotetsu/Nambu/Negishi way would break those lines.
- **Do NOT expand name-matching to `THROAT_M = 150 m` blindly** ([japan.md](file:///C:/Users/anita/projects/maps/artifacts/noritetsu/user-reports-2026-12-07/japan.md#L205-L207)): At 150 m in Tokyo/Osaka, stale or loose OSM `name` tags (which [japan.md](file:///C:/Users/anita/projects/maps/artifacts/noritetsu/user-reports-2026-12-07/japan.md#L179) itself warns are noisy) will steal track from adjacent lines where corridors diverge (e.g. `山手貨物線` near Tabata/Kami-Nakazato beside `東北線`). If the 4 ways south of Shinjuku (40–60 m from N02's `山手線`) are worth catching, a tighter radius (e.g. 60–70 m, same operator + kind + highspeed) is much safer than 150 m.

### IDs, files changed, and saved rides

- **Station IDs and line IDs:** Unchanged in Japan (`g<N02_005g>` in [n02.py](file:///C:/Users/anita/projects/maps/noritetsu/n02.py#L114), `j<blake2b>` in [n02.py](file:///C:/Users/anita/projects/maps/noritetsu/n02.py#L67-L69)), because Japan has no junction-ended sections (`drop_unridden_sections` returns early at [build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L2676)). **Caveat:** If Fix (b) were *not* gated to Japan, changing `register_way_lines` changes `route_share` ([build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L3107-L3115)), which feeds `drop_unridden_sections` ([build_model.py](file:///C:/Users/anita/projects/maps/noritetsu/build_model.py#L3776)) in junction-bearing countries and *could* drop/keep sections or move split-piece IDs.
- **Files that change:** [japan.md](file:///C:/Users/anita/projects/maps/artifacts/noritetsu/user-reports-2026-12-07/japan.md#L212-L213) says *"Only foot.json, along.json and ways.json should change"*. In fact, **`jp.pmtiles` will also change** on a full rebuild, because `build_tiles.way_colours` colours track from `ways.json` ([spec.md](file:///C:/Users/anita/projects/maps/noritetsu/spec.md#L556-L558)) — which is desirable (the Shinkansen tunnel bores and Shinjuku freight tracks get their real line colours).
- **Saved rides:** Every saved ride will keep placing (same IDs), **but credited percentages on existing saved rides will change**:
  - Saved Nozomi / Mizuho / Kagayaki / Hokuto / Shinano / Tsugaru rides will gain credit (closing the tunnel holes).
  - Saved Saikyo / Shonan-Shinjuku / Narita Express rides through Shinjuku will **gain** Yamanote Line credit and **lose** ~0.5–1.36 km of false Chuo Main Line credit. That is correct, since the Chuo credit was a bug.

### Simpler / more general fix for the cousins

- **For Fix (a):** Unify step 2 in [ownership.py](file:///C:/Users/anita/projects/maps/noritetsu/ownership.py#L588-L617) cleanly:
  1. Allow ways whose users are all OSM lines (operating patterns *or* named trains, i.e. `us = list(users.get(j, ()))` with `all(byid[k].get("src", "osm") == "osm")`) provided `min(reg_share.get(k, 0.0) for k in us) >= PATTERN_REG_SHARE` (or check `reg_share` on the named trains when no non-service user exists).
  2. Enforce `sec_hs` compatibility (`hs is not None and bool(hs) != W_hs[j]`) consistently in step 2.
  3. Sum `got` across sections of each register line `s.li` instead of requiring 60% against a single section, and prefer `key in W_names[j]` before falling back to nearest distance.
- **For Fix (b):** Keep it in `rules/jp.py` as a way-name alias helper used by `register_way_lines` and `ownership.py` (never `norm_line_name`). Consider handling `X貨物支線` → `X線` too (e.g. `信越本線貨物支線` appears in [english_names_jplines.json](file:///C:/Users/anita/projects/maps/noritetsu/tools/english_names_jplines.json#L138858)), while recognising that differently named freight/bypass lines (`品鶴線`, `梅田貨物線`, `北方貨物線`) won't be caught by a suffix rule alone.

---

## 4. Anything Missed & Required Trial Checks Before Rebuild

### Missed items

1. **`tools/ab.py` does not inspect *what* moved inside `foot.json` or `ways.json`:** [ab.py](file:///C:/Users/anita/projects/maps/noritetsu/tools/ab.py#L14-L15) only reports whether `foot.json` and `ways.json` are byte-identical. Because both fixes are *meant* to change `foot.json` and `ways.json`, `ab.py` alone will not catch wrong way reassignments.
2. **The 3.3 km of `東海道貨物線` owned by Nambu / Negishi / Sotetsu Shin-Yokohama** ([japan.md](file:///C:/Users/anita/projects/maps/artifacts/noritetsu/user-reports-2026-12-07/japan.md#L181-L182)) was left unchecked and could regress those lines if `東海道線` is within 40 m.
3. **Other countries with named trains + registers** were not tested at all ([japan.md](file:///C:/Users/anita/projects/maps/artifacts/noritetsu/user-reports-2026-12-07/japan.md#L184)).
4. **Companion folding (`find_companions`)** and **`jp.pmtiles` recolouring** were not mentioned.

### Trial checks to insist on before any rebuild

1. **Multi-country `tools/ab.py` trial** (own `NORITETSU_AB_DIR`), including `jp` plus a representative spread of countries with both registers and `looks_like_service` (e.g. `fr`, `de`, `es`, `it`, `us`, `gb`, `ru`, `kr`, `tw`, `cn`):
   - Assert **zero** changes in `lines.json` and `stations.json` (no dropped/added sections, no moved IDs, no companion-folding changes).
2. **Way-owner diff script on the `ab.py` outputs vs `dist/data/`** (for `jp` and every trialled country where `ways.json` changed):
   - Print every `(old_owner -> new_owner)` transition with way count and total km, plus sample way IDs.
   - In `jp`: explicitly verify all `東海道貨物線` ways (especially around Nambu / Negishi / Sotetsu Shin-Yokohama), `山手貨物線` (Shinjuku vs Kami-Nakazato), `東北貨物線`, and confirm no `service: true` standalone railway (e.g. `嵯峨野観光鉄道`, park railways) was pulled onto a JR line.
   - Outside `jp`: inspect the top moved `(old_owner -> new_owner)` pairs (especially any `none -> reg` or `reg A -> reg B` if step 2's `highspeed` check also applies to operating patterns) to verify every move is more right.
3. **End-to-end page crediting probe against the `ab.py` `jp` output** (same headless/crediting check as `japan.md`):
   - Nozomi Hakata → Tokyo: Tokaido Shinkansen 100% (16/16 sections, Odawara–Atami ridden), Sanyo Shinkansen 100% (18/18 sections, Mihara–Higashi-Hiroshima ridden).
   - Saikyo Shinjuku → Omiya: Yamanote Line Shin-Okubo–Shinjuku 100% (ridden), Chuo Main Line Okubo–Shinjuku 0%. (Also check Saikyo Osaki → Omiya and Shonan-Shinjuku Ikebukuro → Shibuya if the 4 Yoyogi-side ways are addressed or left as-is.)
   - Re-run the full 503-line hole count from [japan.md](file:///C:/Users/anita/projects/maps/artifacts/noritetsu/user-reports-2026-12-07/japan.md#L150-L152) and confirm holes drop cleanly with no new regressions.
4. **`tools/ride_check.py <cache> --new <ab_dir> --only jp`** ([ride_check.py](file:///C:/Users/anita/projects/maps/noritetsu/tools/ride_check.py#L6)): Confirm 0 lost rides and 0 unexpected km shifts.
5. **After real rebuild:** `tools/compare_lines.py diff jp` ([compare_lines.py](file:///C:/Users/anita/projects/maps/noritetsu/tools/compare_lines.py#L5)) and `tools/build_regions.py` per [CLAUDE.md](file:///C:/Users/anita/projects/maps/noritetsu/CLAUDE.md#L31-L32).

AUDIT DONE
