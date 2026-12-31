# Why nine rebuilt real networks ran fewer trains (12-31)

Diagnosis (Opus helper; builds and trials in `artifacts/trainworld/scratch/realtrains/`).

- **Cause:** where several double tracks run side by side and join at both ends, `realsave` lays each line's quickest way, which ignores how full a track is, so every line
  takes the same pair; `fit_trains` then cuts trains to what that pair holds. The plan (Python) had spread the lines. New plans have more such joins, and in Moscow and Saint
  Petersburg fewer tracks (Paveletsky line 6 pairs over 13 km, was 34; Ladozhsky 1 to 2 pairs over 20 km, was 3).
- **New York, 23 St:** B, D, F, FX, M (34 trains an hour asked) on one 359 m piece, the pair beside it empty. Old plan with today's program: B/D/F/M 6.6/8.3/10.0/8.0; new plan
  2.9/3.4/4.2/3.1. Trigger: PATH 33 St - Journal Square via Hoboken moved 3 m at 33 St. Probably 30315c645 (`nearest_drawing`), but shapes from before it do it too: a few
  metres flip it.
- **Same cause:** Rome (9 lines, Colli Albani), Stockholm (5, T-Centralen), Moscow (11, Derbenyovskaya), Saint Petersburg (6, Ladozhsky), Osaka (Motomachi - Umeda), Melbourne
  (24 lines at Flinders Street, in the shipped build too).
- **Trial, a waypoint where a line left its planned track:** New York F 4.1 to 8.9, M 2.9 to 7.4; Rome FL8 3.7 to 6.4; Stockholm 13 6.9 to 9.8; PATH Hoboken 5.3 (shipped 8.7).
  Moscow stayed poor, few pieces could be matched. Players would see the waypoints.
- **Saint Petersburg's trams 39, A, 23, 27:** a 0.25 m piece near Dalnevostochnyy prospekt 11 with a 0.1 km/h limit costs 40 minutes each way: merge nodes under about 3 m apart in
  `realshared.track_model`. Tram 61's return runs an 11 km detour; the old plan reversed it at Bolshoy Sampsonievskiy prospekt; not traced.
- **By hand:** from the code, a player's lines pile up the same way, but the full track mark shows and a waypoint mends it. Not tried.
- **0.6:** these cities are built from their old plans with today's program (scratch/t8248b/out; Rome, Stockholm t8073b/out). Toronto, Paris, Singapore accepted.
