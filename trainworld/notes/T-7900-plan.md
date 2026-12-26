# T-7900: one click places an island from either side of a single track

Written 2026-12-26 by the track lead. One landing, Claude Sonnet, about 30 min. After 0.5.2 unless there is room; no hurry.
Code read on master, and the answers below come from the WASM in `app/src/wasm/track` of 12-26, asked in Node
(`artifacts/trainworld/scratch/t7900lead/probe.mjs`, `probe2.mjs`; results in `p1.txt`, `p2.txt`). Not tried in the game itself.

**Anita, 12-26:** how does the game decide whether an island fits between two separate, mostly parallel single tracks, "it seems like
currently they need to be quite parallel". Her screenshot: two singles about 2 degrees apart, refused with "An island platform goes
between two tracks."

**Open:** the screenshot. I asked the orchestrator where the pointer was and how far apart the tracks are. If the pointer was on the outer
side, this plan is her case. If the tracks are more than 34 m apart, it isn't, and what is left for her is the refusal's text (last section).

## What happens today

One click already places the tapering island between two separate tracks. `wedge_parts` (`wasm/wedge.rs`) asks every track nearby, joined
in a Y or not, with the rule that joins two facing side platforms (`island_stretch`: 45 degrees, 4 to 30 m of platform). The 1 m rule
(`LANE_PARALLEL_M`) only decides which tracks count as lying side by side, before that.

Two singles 2 degrees apart, 100 m platform, asked at the middle of the platform:

| Between the tracks (centres) | Pointer on the track or its inner side | Pointer over 2 m to the outer side |
|---|---|---|
| under about 8 m | "No room to spread out tracks here." | "An island platform goes between two tracks." |
| about 8 to 34 m | places the tapering island | "An island platform goes between two tracks." |
| over about 34 m | "An island platform goes between two tracks." | the same |

Parallel singles up to about 8.5 m apart place from both sides. So from the outer side it does look as if tracks must be close and quite parallel.

**Cause:** `want_side` in `wedge_parts`. With the pointer more than half a track's width off a single track, only tracks on the pointer's side
are asked. On the map that is a pixel or two.

## The rule

**Hovering a single track with Island looks on the pointer's side first. Where nothing is there, it looks on the other side.**

- Tracks on both sides: the pointer still chooses, as today.
- Hovering track with two or more tracks: unchanged. A pointer past its outer track asks that side only, and otherwise the island goes
  between its own tracks.

## The change

1. `wedge_parts`: the search over `cand` runs for one side at a time (or both, when the pointer is within 2 m, as today). On a single track, a
   side that gives neither an island nor "too narrow" is followed by the other side. "Too narrow" on the pointer's side is still the answer.
2. Nothing in `island_stretch`, `lanes_around` or the app. The hover and the click both go through `resolve_edge_pick`, so they agree (R36).
3. **Test:** in `island_auto_wedge_in_y_and_undo` (`wasm/wedge_tests.rs`; no new test, since none of the rule rows names these): two singles
   2 degrees apart that never join (`y_legs` with a start 12 m to the side at the click), pointer 5 m to the outer side. The hover is the click, on both
   tracks. Then a third single on the pointer's side at 12 m: the island goes there.
4. **Docs:** `docs/track-and-service.md` "Joined island platforms and tapering wedges" and `docs/ui-building.md` (Island platform) say "between
   two diverging legs of a Y". They become "between two tracks, joined in a Y or separate", with the rule above in one sentence.
5. **Changelog:** one item. No new strings.

## What stays as it is

- **Parallel tracks place as today.** They are answered before `wedge_parts` is asked, and a parallel pair past 8.5 m gains the outer side.
- **Too near** (under 8 m between centres, and not parallel within 1 m): refused with "No room to spread out tracks here.", from both sides now.
  Two facing side platforms don't join there either. Parallel tracks that near are pushed apart; doing that to tracks at an angle is
  another job, and not one she asked for.
- **Too far** (over 34 m): refused with "An island platform goes between two tracks."

## Cost

Counted per hover, in WASM instructions: a refused outer-side hover goes from 0.08 M to about 0.4 M, because it asks the other side. Where the island
now fits, it costs what the same hover on the inner side does, about 1.8 M (a parallel pair 5 m apart: 3.4 M). Hovers that place today
cost the same: the second look only happens when the first finds nothing.

## Production files

- trainworld/sim/src/track/wasm/wedge.rs#wedge_parts
- trainworld/sim/src/track/wasm/wedge_tests.rs#island_auto_wedge_in_y_and_undo

## Not in this plan

- **The text for tracks too far apart.** "An island platform goes between two tracks." is what she got between two tracks, so it can
  mislead. Only if her screenshot turns out to be that case: a second text, for her review, such as "These tracks are too far apart for an
  island platform."
- A track that starts or ends beside the platform: with the other track beginning 25 m before the click or later (100 m platform) the island is
  refused. It fits from 40 m on. Nobody has asked about it.
