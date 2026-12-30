**Faults** (read from the code, nothing run)

1. **FIX: the mark can stay on track trains now use. `stubturn.rs` `stub_stations` (diff lines 303-313), a cousin of the case the builder found.**
   - It compares old and new turns by path entry (piece, part, direction). Adding or removing a station inside a piece renumbers the parts, so the same entry can mean a turn at another station.
   - Scene: crossover, then built station Q, then old joint station S at the piece's b end, with a single leading away. Trains turn at Q, so S is marked. Remove Q and they turn at S, but the entry pair is unchanged, so S isn't listed. Station edits list only Q (`net/stations.rs:990`), and `derive.rs:169` adds only stations inside the piece.
   - The player sees the red mark stay until a reload or another edit there. Building Q is the reverse: S's mark doesn't appear. It depends on which way the piece was drawn, and a line whose route changes there hides it.
   - `o.moves.binary_search` also runs on one crossover's moves, which only `merge_stub_parts` sorts. A miss only lists a station too many, so it can hide this fault by luck.
   - Same cause away from stations, older than this diff: a one-way crossover between two one-way singles, whose own mark depends on a turn further along.
   - **Simpler fix:** where a crossover's part changed, list both end nodes of every piece in its old and new moves. No comparison, turn test or station test, and it covers all of these. Add the Q scene to the test, with the piece drawn both ways.
2. **FIX: R58's row fails the 30-word gate (`track-rules.md:78`), so this can't land as is.** Ask Anita about this 30-word version: "A red warning shows where a track joins others but no train can go between them, or at a station turn onto it; track ends that aren't joined show none."

**Your questions**
- (1) No false mark found. Station turns, cable rings, turns back over a crossover (R121) and trams are all in the node's turns or the stub moves. One way beside a double is marked only if nothing feeds it. Blueprint track and crossovers count as usable, so they only remove marks. T-8373 is about where trains reappear, not track. A track that only a not-yet-laid automatic crossover would use is marked, as the rule says.
- (2) Undo, redo and a crossover drawn or removed are right. Lines don't affect the mark, only the track does. The gap is fault 1.
- (3) Cheap. An edit works out only the nodes it lists, stations inside a piece return at once, and `unusable_at` runs only for marked stations. The extra listed station also goes through the edit's checks, but its old problems are compared with before, so they refuse nothing. A hover does no new work.
- (4) Yes. With both singles leading away, or both pointing in, no train crosses or turns there. One way through and both ways stay unmarked.
- (5) Yes, but not by name: one more "One-way track no train can use" row under "To fix", and a click goes to the station (`SideSwitch.tsx:84`). No new text. Only for old joint stations.
- (6) Yes, `stub_stations` as in fault 1. The rest is about as small as it can be. `unusable_at` is needed to keep the mark off the dots.

Still open: the picture of the mark for Anita, which the plan asks for.

VERDICT: FIX 2
