# T-6807 bench (builder b6807b, 2026-12-17)

Command: edit_bench --save nyc --runs 3 --only order,undo,delete --steps inside bench_hold -Cores 4. One run per build.
Run id of the tree: t6807-0268d85e25751c868ee2eae816bcdec768815235+changes@20261217160143-32752.

Median ms (n 3). "Buffers" = stateMs[1] of the dropStop line (the `buffers` lap; the tree and master answer before the lap is
written into the step list, so it is taken from stateMs).

| Action | tree | master 1d2c23475 | live 0.4.7.4 |
|---|---:|---:|---:|
| end-stop drop, built (network) | 719 | 709 | 177 |
| end-stop drop, buffers lap | 468 | 486 | 34 |
| middle-stop drop, built | 244 | 246 | 143 |
| middle-stop drop, buffers lap | 57 | 55 | 12 |
| undo after stop click, built | 298 | 296 | 183 |
| undo after stop click, shows | 24 | 24 | 23 |
| delete a line, gone | 187 | 186 | 182 |

End drop work counts, tree: nEdges 129-133, nLines 21 (master 130-133 / 21; live 2 / 1).

Station removal: edit_bench has no action for removing a station ("delete" is Delete line). Not measured.

Game run (play.mjs, ?patch=check, NYC, lines 5 and 6 grouped, panel of line "6"): the drop was clicked in the group panel
(first removable end-stop cell). Every drop logged "T-4149 check: the kept run samples of lines 5 differ from the model's".
After Ctrl+Z the line stayed dropped (32 stops -> 31 -> 31), tried after "Keep legacy" and after "Redraw all".
Also many "T-6673 check: crowding N" page errors while trips were calculating after Keep legacy.
