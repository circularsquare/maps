# T-8641: a track belongs to the lines the map shows on it
For after 0.6, with the next rebuild of the real networks. About 40 lines in four pipeline files. No graph file the game loads changes, and no network changes until it is rebuilt.
**Worth doing with that rebuild, not on its own:** tried on all 63 networks, PATH gets its own track, London's Tube gains 2 trains an hour, and no line anywhere is planned with over 5% fewer.

## Cause (`route_hops` in `realcorridors.py`)
Each hop is routed twice. The second time a track costs three times more for a line when most trains on it, the first time round, were another company's or kind's. First PATH lands on the subway's
express tracks, and those then cost more. The subway's local tracks were used by nobody in the first round, so they belong to nobody, cost nothing extra and lie a few metres nearer than PATH's own.
## The rule
**A track also costs three times more for a line when the map shows lines of this network on it and none of them is its own kind and company.** Added to today's rule, not in its place.
- "Its own" needs no names: a mapped line is ours when it runs on at least half the km one of our lines was routed on the first time. PATH's three patterns find PATH's mapped lines that way.
- Real sharing is untouched: a track mapped for both the Piccadilly and the Metropolitan belongs to both. A track with no mapped line, or only lines this network doesn't have, goes by today's rule.

## Tried on all 63 (routing only, from the kept files in `scratch/real63/out`, master's `route_hops`)
Scripts, logs: `artifacts/trainworld/scratch/plan-dakhla/` (`cut.py`, `own.py` form U, `own2.log`, `plan1-U.log`; New York's plan in `plan1-R.log`, the same three hops). Plans are master's, without T-8573. 55 networks: no hop changes. The other 8:

| | Hops that change | Km on a track mapped only for others | Trains an hour the plan holds |
|---|---|---|---|
| New York | 3 of 1,640, all PATH's | 2.4 > 0 | the same; the 1 km shared by PATH and subway is gone, no double track added |
| London | 59 of 2,224 (District 17, Metropolitan 14, Northern 6, Bakerloo 5) | 92 > 2 | Tube 233 > 235, six lines hold over 5% more, none less |
| Berlin | 84 of 2,379 (S-Bahn) | 175 > 1 | the same, 6 km less double track |
| Tokyo | 9 | 10 > 8 | the same |
| Seoul; Paris; Toronto; Hiroshima | 5; 4; 1; 1 | 4.0, 0.7, 0.1, 0.5 > 0.2, 0, 0, 0 | the same |

**Not taken**
- **The map alone wherever it names a line, today's rule elsewhere.** Simpler to say, but 13 networks change, and London's District, Circle and Metropolitan then share as in reality: 9 lines hold about 15% fewer trains.
- **The map only for tracks no line used the first time.** Same PATH and London result; leaves 14 km of London on others' track and needs one more condition.
## Changes
1. `realgraph.py` `build`, `write_graph`, `read`: the lines graph keeps, per piece of track, the mapped lines over it (numbers from `ways.json`; each piece is cut from one way). Two arrays at the end, version 3, only
   in `data/work/realgraph-lines`. Files for the game stay version 2, byte for byte. `build` keeps each way's id beside its row; the layout comment says what version 3 adds.
2. `realroute.py` `Graph.__init__`: `mapped`, the lines of each piece it keeps (class default empty, so the tests' small graphs work).
3. `realcorridors.py` `route_hops`: after the first round, which mapped lines are whose; the rule joins the set `other`. The docstring says it.
4. `realnet.py` `line_graph`: a version 2 lines graph stops with the message a missing one gives (cut it again). No silent fallback.
5. `docs/architecture.md` "Real networks", after "each hop routed over the real-network graph": a line keeps off track mapped only for other companies or kinds where it has its own.
Readers of the lines graph: `realroute.Graph` only (`realgraph.check` reads the game's). **Deletes:** none. **Derived state, edit time, track rule rows, goals:** none; the game never runs this.
## Cutting the graphs again
- **Cost:** about 6 minutes for all 29 regions on one core (`--lines-only`), up to 60 s each; the folder's other 10 regions, which none of the 63 uses, are cut with them. Nothing to download, upload or publish: these files are not world data that players load.
- 26 regions come out byte-equal to the graphs in use. **China, India and Türkiye don't:** their map extracts are newer (December 19 and 29). In their 22 networks 319 hops then run another way, and hops with no
  track to follow fall from 335 to 142 (Xi'an 115 > 0, Tianjin 21 > 0). Good, but a change of its own: look at those cities by `realcompare.py` in the same rebuild, apart from this rule.
## Order, and where it meets others
After T-8573 (same file; it edits `build` and the head comment, not `route_hops`) and T-8571 (`realnet.py`, `realcorridors.py#build`). T-8572, T-8574 and T-8593: no shared function. Then the one rebuild.
T-8572 blames PATH's 33 St crossing for PATH Hoboken's 5.3 trains against 8.7 shipped. With all three patterns on one track it should go; not built here.
## Proof
- Tests: in `test_realcorridors.py`, two tunnels side by side, the nearer mapped for another company and unused: the line takes its own; with both companies mapped on the nearer one it stays there. New `test_realgraph.py`:
  a tiny graph written and read back gives each piece its way's lines, and the game's file has the same bytes with or without them.
- Without a build: New York's three PATH hops on PATH's mapped track and no other hop changed; London, Berlin and one of the 55 as in the table.
- In the rebuild: New York on one core first. PATH 33 St - Hoboken runs at least the shipped 8.7 trains an hour, no other New York line falls.
## What the player will see
In a New York started after the rebuild, PATH has its own two tracks under Sixth Avenue from 33 St to 23 St, and the B, F and M have theirs to themselves. In London and Berlin some Tube and S-Bahn stretches move a few metres, onto the
right tracks. Saves that exist keep their track.

## Production files
- trainworld/pipeline/realgraph.py
- trainworld/pipeline/realroute.py
- trainworld/pipeline/realcorridors.py
- trainworld/pipeline/realnet.py
- trainworld/pipeline/test_realcorridors.py
- trainworld/pipeline/test_realgraph.py
- trainworld/docs/architecture.md
## Estimate
45 minutes for Sonnet, 6 of them cutting; New York's build about 10 more.
