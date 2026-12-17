# T-6774 / T-6764 NYC edit_bench, 1 run, build fd01caec, run fd01caec@20261217083121-37288

Cores 12,13,14,15 held (4), demandWorkers 3; those cores 48% busy before the game, 58% over it. 306 s. Not stamped NOISY.
Two page errors: T-3896 phase tables laid out by line are 81485 phases against the 83171 counted.
Baseline: master 9b8f226c+changes (run 9b8f226c+changes@20261206025036-22280), its first sample vs this one's single sample.

## Comparison lines (ms; first = baseline's first sample)

  ghost trail px median: 12 -> 12 (0%)
  ghost trail px p90: 18.6 -> 13 (-30%)
  ghost answer ms median: 10.7 -> 7 (-35%)
  ghost answer ms p90: 22.6 -> 13 (-42%)
  ghost rest px: no baseline line
  ghost catch-up ms: 6.2 -> 50 (+706%, baseline samples 6-47)
  track piece: stand-in: 21 -> 16 (-24%)
  track piece: built: 318 -> 266 (-16%)
  station: shows: 141 -> 7 (-95%)
  station: built: 292 -> 398 (+36%, baseline samples 232-299)
  construct a line: shows: 24 -> 16 (-33%)
  construct a line: built: 397 -> 240 (-40%)
  track type: built: 338 -> 91 (-73%)
  one way on: built: 319 -> 135 (-58%)
  one way off: built: 441 -> 196 (-56%)
  station off: built: 275 -> 229 (-17%)
  stop click, removed: shows: 71 -> 13 (-82%)
  stop click, removed: panel rows: 216 -> 191 (-12%)
  stop click, removed: line path: 356 -> 446 (+25%)
  stop click, added: shows: 44 -> 11 (-75%)
  stop click, added: panel rows: 222 -> 236 (+6%)
  stop click, added: line path: 387 -> 787 (+103%, baseline samples 381-431)
  group panel: drop an end stop, shows: 8 -> 9 (+13%)
  group panel: drop an end stop, network: 728 -> 1156 (+59%, baseline samples 602-728)
  group panel: drop a middle stop, network: 634 -> 324 (-49%)
  group panel: end line here, shows: 7 -> 1 (-86%)
  group panel: end line here, network: 785 -> 469 (-40%)
  groups: merge two lines, shows: 14 -> 13 (-7%)
  groups: merge two lines, rows: 55 -> 92 (+67%)
  groups: name, shows: 9 -> 8 (-11%); rows: 62 -> 63 (+2%)
  groups: look, shows: 10 -> 6 (-40%); rows: 49 -> 56 (+14%)
  groups: split, shows: 8 -> 9 (+13%); rows: 55 -> 61 (+11%)
  click run: confirm, first click: 63.3 -> 67 (+6%)
  click run: confirm, later clicks: 2151 -> 77 (-96%)
  click run: answer, later clicks: 2182 -> 84 (-96%)
  delete a line: shows: 22 -> 6 (-73%); gone: 229 -> 213 (-7%)
  remove track (built): preview: 188 -> 145 (-23%); shows: 932 -> 14 (-98%)
  remove track (blueprint): shows: 414 -> 58 (-86%); built: 414 -> 195 (-53%)
  construct blueprints: shows: 17 -> 12 (-29%); built: 543 -> 461 (-15%)

No baseline line (new actions): track type shows, double up shows/built, one way on/off shows, station off shows, rebuild shows/built,
double up price (every question 961, slowest 961, pick to price 1033), undo after stop click shows 37 / built 731, group panel drop a middle stop shows.

Ledger: 60 lines in notes/edit-ledger.jsonl for build fd01caec.
