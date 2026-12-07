# Japan user reports, 2026-12-07: Nozomi and Saikyo

**Fixed later the same day** (jp and tw rebuilt, not deployed): a Nozomi ride Hakata - Tokyo now
leaves the Tokaido and Sanyo Shinkansen at 100%, and a Saikyo ride Shinjuku - Omiya leaves the
Yamanote Line whole from Ikebukuro to Shinjuku. What changed and the trial numbers:
`noritetsu/HISTORY.md` ("2026-12-07") and `noritetsu/jp_sources.md`. The diagnosis below is as
written before the fix.

Diagnosis only. Nothing in noritetsu was edited, built or deployed. All numbers are from the
current `dist/` (jp data built 2026-12-03, which is also what is live: the crediting code in the
live page is identical to dist's, function by function).

How it was checked: the rides were made in the page itself (headless Chrome, own profile) the
way the strip diagram makes them (`VIEW` = the line, `PICK` = from/to, `pickedRun`, `newRide`)
and credited with the page's own `creditFor`, so footprints, stubs, siblings and the
alongside rule are all in. A section counts as ridden in the strip and on the map only above
0.999 (`ridden: gid => frac > 0.999`). Python scripts over foot.json, along.json, ways.json and
the OSM extract (`data/proc/jp`) were used to find the cause.

## Summary

| Report | Reproduced? | Cause |
|---|---|---|
| Nozomi Hakata to Tokyo: Odawara to Atami not ridden | Yes | A 3.2 km tunnel pair the Nozomi runs through is owned by no line |
| Nozomi Hakata to Tokyo: no Sanyo Shinkansen station ridden | No, only one section is short | Same cause, one 5.3 km tunnel pair (Mihara to Higashi-Hiroshima) |
| Saikyo Shinjuku to Omiya: Shinjuku to Shin-Okubo not ridden | Yes | The Yamanote freight tracks at Shinjuku are owned by the Chuo Line |

Both are real build bugs in track ownership (ownership.py and build_model.register_way_lines),
not OSM mistakes and not a misunderstanding by the user. Under Anita's rule (riding one track
counts the parallel one, a full ride credits every register line it runs on) both rides should
leave the register lines at 100% over the stretch ridden. The user's guess ("something that
should be one line is treated as separate lines") is close: the track the train actually runs
on is not attached to the register line it belongs to.

Fix: two small changes in the build (no page change), then a jp rebuild after an ab.py trial.
Confidence: high for both causes; the Sanyo "not a single station" wording does not match what
the page shows now.

## 1. Nozomi Hakata to Tokyo

### What a user can enter

- Strip diagram on the Nozomi (m9802526), Hakata (g009033) to Tokyo (g003766): 11 sections,
  1067.2 km.
- "Trace a trip" Hakata, Tokyo: the Nozomi is the only line in the data calling at both, so the
  trace also gives a Nozomi ride. (There is no Hikari or Sakura line in the jp data.) Adding
  stops in between still picks the Nozomi, since it reaches furthest.
- Two register rides, Sanyo Shinkansen (j716fc4f689) Hakata to Shin-Osaka plus Tokaido
  Shinkansen (j0fa3a83496) Shin-Osaka to Tokyo: both lines 100%, nothing missing.
- Kodama rides over the same stretches: also complete (see below why).

### What the Nozomi ride credits now

- Tokaido Shinkansen: 99.38%, 15 of 16 sections ridden. Odawara to Atami (gid 5471, 18.58 km)
  is credited 82.8%: spans 0 to 0.772 and 0.944 to 1, a hole of 3.19 km in the middle. The strip
  draws that section as not ridden. This is exactly the report.
- Sanyo Shinkansen: 99.04%, 17 of 18 sections ridden, all 19 stations shown as reached (ringed
  in the line colour). Mihara to Higashi-Hiroshima (gid 3823, 30.89 km) is credited 82.8%, a
  5.32 km hole, and is drawn as not ridden. Okayama to Shin-Kurashiki (gid 3819) has a 2.9 km
  footprint hole too, but the alongside rule fills it (93% of it lies within 30 m of the ride).
- The Nozomi itself: 100%.

So the Sanyo report does not reproduce as worded. One section of 18 is short, not every
station. Things that could explain the wording, none confirmed: the user may be reading the
Nozomi's own diagram, which lists only its 12 stops, so Shin-Kurashiki, Nishi-Akashi and the
other Sanyo stations never appear there; or the user saw the dimmed Mihara to
Higashi-Hiroshima stretch and generalised. A screenshot or their share link would settle it.

### Cause

The Nozomi's OSM relation runs through tunnel ways that no line owns, because named trains
never own track and the register line's geometry missed those ways.

Odawara to Atami: OSM ways 326907276 and 326907262 (the two bores of the tunnel north of Atami,
3.2 km each, `highspeed=yes`, `name=東海道新幹線`). In ways.json their only lines are the
Nozomi and the Kodama (m9802560): no owner. The Nozomi's section Shin-Yokohama to Nagoya
(gid 11315) has a footprint with a gap between 0.782 and 0.792 of its length, which is these
3.2 km.

Why no owner: `register_way_lines` (build_model.py) offers a register line for a way only when
at least 60% of the way lies within 40 m of the register line's drawn sections (WAY_BUFFER_M,
WAY_MIN_FRAC). N02 draws the Tokaido Shinkansen in this tunnel 65 to 106 m from where OSM
has it; only 27% and 31% of the two ways are within 40 m. Then in ownership.py, step 2 (the
"station throat" rule, 150 m, 60%) would place them, but it only takes ways used by operating
patterns and skips any way only named trains run over. Steps 3 and 4 find no register twin and
no OSM line that is not a named train. Step 5: owned by nobody. The two-directions rule does
not help, since both bores are unowned.

The along.json test cannot bridge it either: the register section and the Nozomi section are
within 30 m of each other for only part of the tunnel (5471 is beside 11315 for 0 to 0.447,
0.508 to 0.775 and 0.918 to 1).

Same thing on the Sanyo Shinkansen:

- Mihara to Higashi-Hiroshima: ways 684870628 and 83333558, 5.36 km each, N02 80 to 86 m away,
  46% and 48% within 40 m.
- Okayama to Shin-Kurashiki: ways 849304630 and 849304629, 2.9 km each, 65 to 69 m away, 50%
  and 55% within 40 m (filled in the page by the alongside rule, as above).
- Two short bridge ways near Shin-Yamaguchi (532960229, 224443434, 60 m each) and Nozomi-only
  sidings at Shin-Osaka (200889428, 890110546).

Why a Kodama rider does not see this: the siblings rule credits a section whose two ends are
stops the ride passes and which the ride covers at least 80% through shared track. The Kodama
stops at Odawara, Atami, Mihara and Higashi-Hiroshima, and 82.8% is just over 80%, so those
sections fill. The Nozomi does not stop there, so they stay at 82.8%. A slightly bigger hole
would break the Kodama too.

## 2. Saikyo Shinjuku to Omiya

### What the ride credits now

Saikyo Line (m10372993, an operating pattern, not listed) Shinjuku (g003700) to Omiya
(g002914): 15 sections, 28.3 km.

- Yamanote Line, register (j4953e96d1a): Ikebukuro to Mejiro, Mejiro to Takadanobaba and
  Takadanobaba to Shin-Okubo 100%; Shin-Okubo to Shinjuku (gid 6530, 1.239 km) only 48.2%,
  so drawn as not ridden; Shinjuku to Yoyogi 12.5%.
- Yamanote loop as operated (m1139468): Shin-Okubo to Shinjuku (1.378 km) 46.6%, not ridden.
- Chuo Main Line, JR East (j91f7378d51): Okubo to Shinjuku 50.3% and Shinjuku to Yoyogi 2.6%.
  The Saikyo never runs on the Chuo Line, so this is wrong credit as well as missing credit.
- Akabane Line and the Tohoku Line from Akabane to Omiya: all 100%, correct.

A ride over the whole Saikyo (Osaki to Omiya) leaves the Yamanote register line at
Shin-Okubo to Shinjuku 48% and Shinjuku to Yoyogi 15%, and gives the Chuo Line 1.36 km it was
never ridden on (Okubo to Shinjuku 50%, Shinjuku to Yoyogi 84%, Yoyogi to Sendagaya 15%).
Shonan-Shinjuku Ikebukuro to Shibuya does the same (Chuo Line 1.33 km). The Narita Express,
Nikko and Kinugawa trains share these tracks and behave the same.

There is no station mismatch: the Saikyo, the Yamanote register line and the loop all use the
same Shinjuku (g003700). The siblings rule cannot help because the Saikyo does not stop at
Shin-Okubo.

### Cause

The Yamanote freight tracks through Shinjuku (OSM `name=山手貨物線`, the track the Saikyo and
Shonan-Shinjuku trains use) are owned by the Chuo Line for about 2.6 km between Yoyogi and just
north of Shinjuku. Ways checked: 155235294, 155269535, 250027744, 751605905, 859930518,
332755289, 751605903, 155269620, 1213789519, 155269588, 244492084, 1213771982, 1213771984,
250027745, 155269543, 1416783051, 1416783052, plus sidings 155269615, 250027750, 155269575,
155269536. In ways.json each starts with 中央線.

Why: through Shinjuku station N02's 中央線 is drawn 2 to 14 m from these tracks and N02's
山手線 24 to 40 m away. Both pass the 40 m test, so the nearest wins (ties only within 8 m).
The rule that a way's own name tag settles it does not fire: `norm_line_name("山手貨物線")` is
山手貨物線, which is not 山手線. Legally the freight tracks are part of the 山手線 register line
(that is also why N02's 山手線 is 1.44 times the 20.6 km published length).

For the user's stretch (north of Shinjuku: ways 155269543, 1416783051, 1416783052, 250027745,
1213771982, 155235294, 155269535, 250027744) the Yamanote register line is within 40 m for 98
to 100% of each way, so it is a candidate there and only the name rule is missing. South of
Shinjuku toward Yoyogi four ways (332755289, 751605903, 155269620, 1213789519, about 0.43 km)
are 40 to 60 m from N02's 山手線 and would stay with the Chuo Line under a name-only fix.

## How widespread

Measured in the page: every jp OSM line (503: named trains and operating patterns) ridden over
all its sections, then register sections left with a hole in the middle (credited at both ends,
below 0.999). **44 register sections, about 70 km of holes, 40 of them over 150 m.** The
largest:

| Register section | Hole | Left by |
|---|---|---|
| Hokuriku Shinkansen, Kagaonsen to Awaraonsen | 5.42 km | Kagayaki (67%) |
| Sanyo Shinkansen, Mihara to Higashi-Hiroshima | 5.32 km | Nozomi, Mizuho (83%) |
| Kyushu Shinkansen, Shin-Yatsushiro to Shin-Minamata | 5.16 km | Mizuho (88%) |
| Sanyo Main Line, Shimonoseki to Moji (Kanmon Tunnel) | 3.52 km | the Shimonoseki to Kokura local (42%) |
| Tokaido Line, Shimbashi to Shinagawa | 3.34 km | Hitachi, Ueno-Tokyo Line (31%) |
| Kyushu Shinkansen, Shin-Minamata to Izumi | 3.28 km | Mizuho (80%) |
| Tokaido Shinkansen, Odawara to Atami | 3.19 km | Nozomi (83%) |
| Muroran Line, Koboro to Shizukari | 3.10 km | Hokuto (54%) |
| Chuo Main Line (JR Central), Ena to Takenami | 2.83 km | Shinano (46%) |
| Ou Line, Jinba to Shirasawa | 2.66 km | Tsugaru (62%) |

Most of these are the Nozomi case: track only named trains run over. ways.json has 129 ways,
118 km, owned by nobody in Japan; 29 of them (65 km) are Shinkansen, all long tunnel pairs
(Hokuriku near Fukui 5.4 km x2, Sanyo 5.4 x2 and 2.9 x2, Kyushu 5.2 x2 and 3.3 x2, Hokkaido
Shinkansen approach to Seikan 4.3 x2 and 1.5 x2, Tokaido 3.2 x2). The rest are conventional
tunnels under limited expresses (Kanmon Tunnel 3.6 x2, Chitose Line 5.7, Muroran Line
1.9, Ou Line 2.4) and a few odd ones (Haruka's new Umeda underground 5.7 km, a park railway).
The Tokaido/Yokosuka tracks at Shimbashi to Shinagawa are a different, known case (two
physical track pairs N02 calls one line, handoff_notes/full_line_not_100.md).

The Saikyo case (parallel tracks of register line A, owned by register line B at a wide
station) is harder to count. A rough proxy, ways named for one register line but owned by
another, is noisy (OSM name tags are loose). Of the freight-line names only: 2.6 km of
山手貨物線 owned by the Chuo Line (this bug), 3.1 km of 山手貨物線 owned by the Tohoku Line near
Kami-Nakazato (checked: correct, N02's 山手線 is nowhere near), and 3.3 km of 東海道貨物線
owned by the Nambu, Negishi and Sotetsu Shin-Yokohama lines (not checked).

Outside Japan: not measured. Each build logs "track only named trains run over (owned by
nobody)"; an ab.py trial of the fix would show what moves.

## Proposed fix

Both are build changes; the page stays as it is.

1. **Named-train-only ways near a register line (ownership.py, step 2).** Let a way that only
   named trains run over into the throat rule: at least THROAT_SHARE (60%) of it within
   THROAT_M (150 m) of a register line of its kind family, with the high-speed flag agreeing,
   goes to the nearest such line. Tried on the jp data in a script: of the 118 km of
   named-train-only ways this places about 98 km, and every Shinkansen tunnel and bridge way
   lands on its own Shinkansen line (both Odawara to Atami bores 70 to 75 m out, the Sanyo ones
   65 to 86 m, Kyushu 80 to 96 m, Hokuriku 54 to 58 m, Hokkaido 50 to 104 m). The Kanmon Tunnel
   goes to the Sanyo Line. Not placed: the Chitose Line 5.7 km way, the Haruka underground, the
   park railway. The high-speed check matters: without it two short ways (at Tokyo station and
   near Tsuruga) picked a conventional line in my test.
2. **Freight-line names (register_way_lines in build_model.py, and the way-name sets in
   ownership.py, around line 361).** In Japan, let a way named X貨物線 also name X線 (山手貨物線
   names 山手線, 東海道貨物線 names 東海道線, 東北貨物線 names 東北線). That alone gives the
   Yamanote register line the freight tracks north of Shinjuku and fixes the reported stretch,
   and takes the wrong credit off the Chuo Line there. To also catch the four ways toward Yoyogi,
   the name could be allowed to settle it within THROAT_M rather than only among the 40 m
   candidates; worth checking in the trial that this does not pull in loose name tags.

Files: ownership.py, build_model.py (and maybe rules/jp.py if the freight-name rule is kept to
Japan). Both are shared build code, so per CLAUDE.md: `tools/ab.py jp` (plus a few other
countries for change 1, which is not Japan-specific) before any rebuild, then a jp rebuild
(`tools/rebuild.py`), `tools/compare_lines.py`, `tools/build_regions.py`. Only foot.json,
along.json and ways.json should change; sections and line ids should not, so saved rides keep
placing (tools/ride_check.py to confirm). A data deploy is needed for users to see it.

A page-only change is not a good fix: lowering the 0.999 bar or widening siblings would paint
the strip but leave the track out of every owner, so the country and operator totals would
still be short, and it would not remove the Chuo Line credit.

## Scratch

Scripts and outputs in
`C:\Users\anita\AppData\Local\Temp\claude\s\908190862369\scratchpad\jp_reports`: credit.py
(footprint credit of a ride), probe.js and probe5.js (rides in the page), probe4.js / probe4.json
(the hole count), count_ways.py / count_ways.txt (unowned and misnamed ways), throat_test.py /
throat.txt (fix 1 tried on the data), way_vs_lines.py (distances to N02 geometry).
