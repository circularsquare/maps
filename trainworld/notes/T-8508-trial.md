# T-8508 trial: level track for the turnback at a line's end (12-31)

**Verdict: it can land.** 321 of 321 lines run before and after in Mexico City, Riyadh, Tokyo and London; none lost, stopped or clearly slower or thinner.

Built twice from the same inputs: master's pipeline ("old") and the t8508 tree's ("new"; only reallevels.py differs in pipeline/), both through one
realsave built from master at f55fe6aa5. Fresh extracts for Mexico City and Riyadh, Tokyo's trips made again from the census, London from the timetables in data/raw.
Files and scripts: artifacts/trainworld/scratch/trial-1231 (old/, new/, drive1.py, cmp1.py, lev1.py, cross1.py, cmp1.txt).

## What moved
- Wanted: Mexico City 7 from 9.0 to 19.1 trains an hour at peak (asks 18.5); Riyadh 2, 4 and 6 from 9.6, 9.3 and 10.2 to 18.2, 17.6 and 18.6 (they ask 18.0, 17.5, 17.8);
  Tokyo's Oedo from 9.4 to 20.2 (asks 20), Chiyoda 9.3 to 23.4, Keio 9.7 to 24.2, Saitama Railway 9.3 to 12.6.
- Largest falls in peak trains: London's Northern (Morden - Edgware) 13.2 to 13.0, one train of 29, its run 1.8 minutes shorter. The others are 0.1 or less.
- Tokyo's Inokashira Line has 14.0 trains an hour midday, 14.2 before (whole trains; its peak rose 26.2 to 27.0).
- Building cost: the same in Mexico City and Riyadh, Tokyo 418.5 to 418.4 and London 284.6 to 284.7 (US$ billion).
- No station changed level. No capacity warnings, no hops with a detour, no refused lines.

## Three hops that lost a dip or a hump
The room for the turnback pushed out a stretch at another level. No other track in the network crosses the stretch that went, so nothing new meets at one level there:
- Tokyo, Tama River Line, Kyoteijo-mae - Koremasa: -1, 1, 0 is now -1, 0.
- Tokyo, Hakone Tozan Line, Odawara - Hakone-Itabashi: 0, -1, 0 is now 0. The Tokaido Main Line crosses it by Odawara at level 0, before and after.
- London, Great Northern, Old Street - Moorgate: -2, -3, -2 is now -2. The Northern Line crosses it twice by Moorgate at -3, before and after.

## Crossings (my own rough count on the corridor models, straight from the levels' lengths)
- Tokyo: one crossing more at one level (Seibuen Line and Shinjuku Line, 345 m from Higashi-Murayama; it lies on the ramp's edge), 487 of 1,022.
- London: one fewer (DLR at Shadwell and c2c), 395 of 742. Mexico City and Riyadh the same.

## Not checked
- Nothing was opened in the game or looked at on the map; the Seibuen crossing wasn't either.
- Only these four cities. Busan, Hong Kong (its TKL ran less in the plan's trial, 7.8 to 6.0, what it asks for), Melbourne, Moscow and Taiwan were not built.
- The trial compares against master's build of today, not with the shipped saves. The pipeline tests were not run again.
- London has 44 lines under 75% of what they ask, before and after; this change doesn't touch them.

## Every line that changed
Peak/midday/night trains an hour, trains, round trip and run in minutes. Station levels would be marked.
```
## mex: lines 14 -> 14, not running [] -> [], lost [], gained []
  trains/h high, medium, low: [(241.9, 251.9), (137.9, 139.0), (17.1, 17.1)] | trains 222 231 | run min 343.9 343.9 | under 75% of ask 1 0
  report: {'pass': (True, True), 'stations': (193, 193), 'lines_first': (14, 14), 'running': (14, 14), 'routes_lost': ([], []), 'left_out': ([], []), 'cost_busd': (45.1, 45.1), 'crossings': (0, 0), 'flat': (0, 0), 'capacity_rows': ([[], [], []], [[], [], []]), 'detours': ([], []), 'save_bytes': (19138, 19144)}
  nodes with another level: 0 of 220 220 | edges whose level pattern changed: 0 whose levels moved: 2 of 206 206
  7 (El Rosario - Barranca del Muerto): asks 18.5, tph 9.0/9.0/1.1 -> 19.1/10.1/1.1, trains 8 -> 17, round trip 53.6 -> 53.5, run min 23.8 -> 23.8, km 33.8 -> 33.8, stops 14 -> 14

## riy: lines 6 -> 6, not running [] -> [], lost [], gained []
  trains/h high, medium, low: [(82.8, 108.2), (60.4, 62.5), (6.8, 6.8)] | trains 100 126 | run min 194.4 194.4 | under 75% of ask 3 0
  report: {'pass': (True, True), 'stations': (83, 83), 'lines_first': (6, 6), 'running': (6, 6), 'routes_lost': ([], []), 'left_out': ([], []), 'cost_busd': (25.7, 25.7), 'crossings': (0, 0), 'flat': (0, 0), 'capacity_rows': ([[], [], []], [[], [], []]), 'detours': ([], []), 'save_bytes': (10103, 10213)}
  nodes with another level: 0 of 96 96 | edges whose level pattern changed: 0 whose levels moved: 4 of 90 90
  2 (King Saud University - King Fahad Stadium): asks 18.0, tph 9.6/9.6/1.0 -> 18.2/10.5/1.0, trains 10 -> 19, round trip 62.6 -> 62.6, run min 28.2 -> 28.3, km 48.1 -> 48.2, stops 15 -> 15
  4 (King Abdullah Financial District - Airport T1-2): asks 17.5, tph 9.3/9.3/1.0 -> 17.6/10.4/1.0, trains 9 -> 17, round trip 57.9 -> 57.9, run min 26.0 -> 26.0, km 57.8 -> 57.8, stops 9 -> 9
  6 (King Abdullah Financial District - An Naseem): asks 17.8, tph 10.2/10.2/0.9 -> 18.6/10.2/0.9, trains 11 -> 20, round trip 64.8 -> 64.5, run min 29.2 -> 29.2, km 58.0 -> 58.0, stops 11 -> 11

## tyo: lines 133 -> 133, not running [] -> [], lost [], gained []
  trains/h high, medium, low: [(1695.8, 1739.9), (995.9, 1005.8), (266.8, 267.1)] | trains 2324 2400 | run min 4045.9 4044.8 | under 75% of ask 8 5
  report: {'pass': (True, True), 'stations': (1467, 1467), 'lines_first': (133, 133), 'running': (133, 133), 'routes_lost': ([], []), 'left_out': ([], []), 'cost_busd': (418.5, 418.4), 'crossings': (0, 0), 'flat': (0, 0), 'capacity_rows': ([[], [], []], [[], [], []]), 'detours': ([], []), 'save_bytes': (226435, 226537)}
  nodes with another level: 0 of 2283 2283 | edges whose level pattern changed: 2 whose levels moved: 37 of 2175 2175
  大江戸線 (光が丘 - 都庁前): asks 20.0, tph 9.4/9.4/0.9 -> 20.2/10.3/0.9, trains 22 -> 47, round trip 140.0 -> 139.8, run min 67.1 -> 66.9, km 80.9 -> 80.9, stops 38 -> 38
  千代田線 (代々木上原 - 北綾瀬): asks 27.0, tph 9.3/9.3/1.5 -> 23.4/14.0/1.6, trains 12 -> 30, round trip 77.7 -> 77.1, run min 35.9 -> 35.5, km 47.0 -> 47.0, stops 20 -> 20
  有楽町線 (和光市 - 新木場): asks 27.0, tph 25.3/14.0/1.3 -> 25.4/14.0/1.3, trains 38 -> 38, round trip 90.1 -> 89.8, run min 41.9 -> 41.9, km 56.4 -> 56.4, stops 24 -> 24
  京王線 (新宿 - 京王八王子): asks 27.0, tph 9.7/9.7/1.4 -> 24.2/13.6/1.5, trains 20 -> 50, round trip 124.2 -> 123.9, run min 59.0 -> 58.9, km 75.2 -> 75.2, stops 34 -> 34
  井の頭線 (吉祥寺 - 渋谷): asks 27.0, tph 26.2/14.2/1.1 -> 27.0/14.0/1.1, trains 24 -> 25, round trip 55.0 -> 55.6, run min 24.5 -> 24.8, km 25.5 -> 25.5, stops 17 -> 17
  東急多摩川線 (多摩川 - 蒲田): asks 8.0, tph 10.0/5.0/2.5 -> 10.0/5.0/2.5, trains 4 -> 4, round trip 24.1 -> 23.9, run min 9.0 -> 8.9, km 10.6 -> 10.6, stops 7 -> 7
  多摩川線 (是政 - 武蔵境): asks 8.0, tph 9.4/4.7/2.3 -> 9.5/4.7/2.4, trains 4 -> 4, round trip 25.6 -> 25.4, run min 9.9 -> 9.7, km 15.6 -> 15.6, stops 6 -> 6
  ユーカリが丘線 (ユーカリが丘 - 井野): asks 8.0, tph 8.7/5.8/2.9 -> 8.8/5.9/2.9, trains 3 -> 3, round trip 20.6 -> 20.4, run min 7.3 -> 7.2, km 7.0 -> 7.0, stops 6 -> 6
  芝山鉄道線 (芝山千代田 - 東成田): asks 4.0, tph 6.2/6.2/6.2 -> 6.3/6.3/6.3, trains 1 -> 1, round trip 9.7 -> 9.6, run min 1.8 -> 1.8, km 4.1 -> 4.1, stops 2 -> 2
  埼玉高速鉄道線 (赤羽岩淵 - 浦和美園): asks 12.0, tph 9.3/6.2/1.6 -> 12.6/6.3/1.6, trains 6 -> 8, round trip 38.5 -> 38.2, run min 16.1 -> 16.1, km 28.6 -> 28.6, stops 8 -> 8

## lon: lines 168 -> 168, not running [] -> [], lost [], gained []
  trains/h high, medium, low: [(596.5, 596.2), (526.6, 526.8), (186.5, 186.6)] | trains 910 908 | run min 7381.7 7373.9 | under 75% of ask 44 44
  report: {'pass': (True, True), 'stations': (857, 857), 'lines_first': (168, 168), 'running': (168, 168), 'routes_lost': ([], []), 'left_out': ([], []), 'cost_busd': (284.6, 284.7), 'crossings': (0, 0), 'flat': (0, 0), 'capacity_rows': ([[], [], []], [[], [], []]), 'detours': ([], []), 'save_bytes': (219848, 219644)}
  nodes with another level: 0 of 1931 1931 | edges whose level pattern changed: 1 whose levels moved: 14 of 2232 2232
  Bakerloo (Elephant & Castle LU / Elephant & Castle - Queen's Park): asks 10.4, tph 10.3/8.4/1.1 -> 10.3/8.4/1.1, trains 10 -> 10, round trip 58.3 -> 58.3, run min 26.1 -> 25.5, km 21.5 -> 21.5, stops 16 -> 16
  Northern (Morden - Edgware): asks 15.8, tph 13.2/10.9/5.3 -> 13.0/10.9/5.3, trains 29 -> 28, round trip 132.0 -> 129.7, run min 62.4 -> 60.6, km 69.5 -> 69.5, stops 31 -> 31
  Northern (Morden - High Barnet): asks 15.6, tph 13.0/9.9/6.6 -> 12.9/10.0/6.7, trains 30 -> 29, round trip 138.5 -> 135.0, run min 65.8 -> 64.2, km 73.0 -> 73.0, stops 32 -> 32
  Great Northern (Moorgate / Moorgate - Welwyn Garden City): asks 4.0, tph 3.9/2.5/0.7 -> 3.8/2.5/0.7, trains 7 -> 7, round trip 108.6 -> 109.4, run min 54.4 -> 53.8, km 68.3 -> 68.3, stops 18 -> 18
  Great Northern (Royston - King's Cross St. Pancras / London Kings Cross): asks 1.0, tph 1.2/0.6/0.7 -> 1.2/0.6/0.7, trains 2 -> 2, round trip 104.2 -> 104.2, run min 49.7 -> 48.9, km 143.8 -> 143.8, stops 3 -> 3
  Greater Anglia (Hertford East - Liverpool Street LU / London Liverpool Street): asks 2.8, tph 2.7/2.8/0.8 -> 2.6/2.9/0.8, trains 4 -> 4, round trip 89.6 -> 90.9, run min 41.9 -> 42.6, km 77.4 -> 77.4, stops 13 -> 13
  Greater Anglia (Bishops Stortford - Stratford / Stratford): asks 1.1, tph 1.4/2.1/0.0 -> 1.4/2.1/0.0, trains 2 -> 2, round trip 88.5 -> 88.3, run min 40.8 -> 41.0, km 91.9 -> 91.9, stops 13 -> 13
  Southeastern (Cannon Street LU / London Cannon Street - Orpington): asks 1.8, tph 1.7/1.8/1.0 -> 1.7/1.8/1.0, trains 2 -> 2, round trip 70.6 -> 71.0, run min 32.6 -> 31.3, km 40.5 -> 40.5, stops 10 -> 10
  Southeastern (Selling - London Victoria): asks 2.4, tph 1.3/1.3/0.5 -> 1.3/1.3/0.5, trains 3 -> 3, round trip 142.3 -> 142.5, run min 68.5 -> 68.0, km 176.7 -> 176.7, stops 11 -> 11
  Stansted Express (Liverpool Street LU / London Liverpool Street - Stansted Airport): asks 2.1, tph 1.9/0.0/0.0 -> 1.9/0.0/0.0, trains 3 -> 3, round trip 94.2 -> 93.1, run min 44.1 -> 43.4, km 118.5 -> 118.5, stops 6 -> 6
  Stansted Express (Liverpool Street LU / London Liverpool Street - Stansted Airport): asks 1.0, tph 0.7/0.7/0.8 -> 0.7/0.7/0.8, trains 1 -> 1, round trip 89.8 -> 89.3, run min 41.8 -> 41.4, km 118.5 -> 118.5, stops 4 -> 4
  Stansted Express (Liverpool Street LU / London Liverpool Street - Stansted Airport): asks 0.8, tph 0.7/0.7/0.8 -> 0.7/0.7/0.8, trains 1 -> 1, round trip 89.3 -> 88.7, run min 41.6 -> 41.1, km 118.5 -> 118.5, stops 4 -> 4
  Thameslink (Horsham - Hitchin): asks 2.4, tph 2.3/2.0/0.3 -> 2.3/2.0/0.3, trains 9 -> 9, round trip 230.1 -> 230.6, run min 109.8 -> 110.2, km 234.3 -> 234.3, stops 20 -> 20
```
