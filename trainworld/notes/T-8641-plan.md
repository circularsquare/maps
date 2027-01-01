# T-8641: spare track belongs to the railway it runs beside

For after 0.6, with the next rebuild of the real networks. About 25 lines in one pipeline file. No graph is cut again, no file format changes, and no network changes until it is rebuilt.
**Worth doing with that rebuild, not on its own.** Tried on all 63 networks: PATH gets its own track, London changes in 10 hops, the other 61 not at all, and no line is planned with fewer trains.

## Cause (`route_hops` in `realcorridors.py`)
Each hop is routed twice. The second time a track costs three times more for a line when most trains on it, the first time round, were another company's or kind's. First PATH lands on the
subway's express tracks, and those then cost more. The subway's local tracks were used by nobody in the first round, so they belong to nobody, cost nothing extra and lie a few metres nearer than PATH's own.
## The rule
**A track no line took the first time belongs to whoever has the used track it runs beside and is joined to, and costs three times more for lines of another agency.**
- "Runs beside and is joined to" is what `track_groups` already asks of two tracks: within `NEAR` for `MIN_RUN`, same family, both in tunnel or both not, joined within `CONNECT_M`. PATH is joined to no subway track.
  Where used tracks of several owners qualify, the one beside it for the longest stretch counts.
- "Another agency" is the line's `feed`, the timetable it came from. Only New York (5 feeds), Toronto (3) and London (2) have more than one, so the rule can't act in the other 60 networks.
- Used tracks go by today's rule, unchanged.

## Three forms tried, routing only, on all 63
From the kept files in `scratch/real63/out`, with master's `route_hops`. Mended or broken: whether more or less of the hop runs on track the map shows for a line of that name, so the check doesn't lean on any of the rules.
Scripts and logs: `artifacts/trainworld/scratch/plan-dakhla/` (`trial.py` and `trial.log`, `judge.py`, `k.log`, `plan2-F.log`).

| | This plan | The same without the agency test | The map's own lines on each track (a new graph format) |
|---|---|---|---|
| PATH's 3 hops | mended | mended | mended |
| Networks that change | 2 | 11 | 8 |
| London | 10 hops, none broken | 98: 26 mended, **19 broken** | 59: 47 mended, none broken |
| Berlin | 0 | 133: 36 mended, **28 broken** | 84: 80 mended, none broken |
| Hops with no track to follow | as today everywhere | as today | as today |
| Trains an hour planned | New York and London as today | not planned | Tube 233 > 235, the rest as today |

- **The agency test can't go.** Without it an S-Bahn track nobody took is given to the regional trains beside it, and the S-Bahn is pushed off its own track. T-8573's first plan met the same at King's Cross.
- **London's 10 hops here:** c2c's 4, Fenchurch Street to Limehouse, leave the DLR's track for their own. Chiltern's 6, Marylebone to Great Missenden, stay on track mapped for its Marylebone trains. North of Chorleywood they now share
  the Metropolitan's double track, as the map shows, so London needs 8 km less double track and holds the same trains.
- **The ten longest of the map form, in each city: all mended.** London: the Metropolitan leaves the Jubilee's track from Baker Street to Wembley Park (five patterns, two hops each). Berlin: S2, S8 and S46 leave the
  main line for the S-Bahn's own track, and RB25 leaves the S-Bahn's.
- **Why not that form:** it is better in London and Berlin, but there it moves lines some metres sideways for two Tube trains an hour, at the price of a format, a second number (half a line's km) and 39 graphs cut again.
  If someone ever minds the Metropolitan or the S-Bahn, it is ready as a task of its own.
- **The number three** (`OTHER_CLASS`, already there): with 2 or 5 PATH's hops come out the same, and London and Berlin change in 1 to 7 hops, by today's rule and not by this one. It stays 3.
## Changes
1. `realcorridors.py`: the pair test inside `track_groups` becomes a helper both use. A new function gives each unused track beside a used one its owner. `route_hops` adds those to `other` for lines whose feed is not among the
   owner's. With one feed it is skipped, which saves the search. The groups of used tracks stay as they are: unused tracks must not join two of them. The docstring of `route_hops` says the rule.
2. `docs/architecture.md` "Real networks", after "each hop routed over the real-network graph": a line keeps off another agency's track, used or spare, where it has its own.

`owner` is read only in `route_hops`, `track_groups` is called only there. **Deletes:** none. **Derived state, edit time, track rule rows, goals:** none; the game never runs this.
## Order, and where it meets others
After T-8573 (same file, but `build` and the head comment). T-8571, T-8572, T-8574 and T-8593 don't touch `realcorridors.py`. Then the one rebuild.
T-8572 blames PATH's crossing at 23 St for PATH Hoboken's 5.3 trains an hour against 8.7 shipped. With all three patterns on one track it should go; that was not built here.
## Proof
- Tests in `test_realcorridors.py`, on `_fake_graph`: a used track with a spare one joined to it, and another agency's own track a little farther off. The other agency's line takes its own track; a line of the same agency may take the spare one;
  a spare track that is joined to nothing stays free.
- Without a build: New York's three PATH hops on PATH's mapped track and no other hop changed; London's ten as above; Toronto and Berlin unchanged.
- In the rebuild, New York first: PATH 33 St - Hoboken runs at least the shipped 8.7 trains an hour, and no other New York line falls.

## What the player will see
In a New York started after the rebuild, PATH has its own two tracks from 33 St to 23 St, and the F and M have theirs to themselves, as does the B. In London c2c has its own track out of Fenchurch Street. Existing saves keep their track.

## Production files
- trainworld/pipeline/realcorridors.py
- trainworld/pipeline/test_realcorridors.py
- trainworld/docs/architecture.md
## Estimate
30 minutes for Sonnet; New York's build about 10 more.

## From the check (wins over the text above)
- Read a line's feed with `l.get("feed")`: lines in the tests carry none.
- The case "the same agency may take the spare track" needs a different operator on the same feed, or it tests nothing new.
- After T-8573: it changes lines beside this one's in `architecture.md`.
