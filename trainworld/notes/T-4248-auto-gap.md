# T-4248 — Automatically laying the two stations

**12-29 evening: the gap is always at 180 (Anita).** So nothing looks for a place: a piece drawn over 180 is cut there, with an end and a station on each side. Two notes below no longer hold: finding an empty interval, and never placing the pair at 180. The walk over 180 comes first (T-8265). With the rail ends close together the centres are about one platform apart, so 200 m platforms fit the 300 m walk with room to spare. Count it again before planning.


**Simplicity first.** Make the drawing tool leave two ordinary track ends with ordinary stations. The walk is the connection. Store no pair, special joint or permanent relationship between them. Nothing needs repairing after a later edit.

I read `trainworld/notes/T-4248-plan-2.md:1–97`, `trainworld/notes/T-4248-ring.md:72–92`, `trainworld/notes/T-4248-walk-gap.md:1–73`, the text guide and source at `origin/claude/t-4248-l3` (`f692d0316`). Read only. No build or tests.
Below, **S** = `trainworld/sim/src/track/`, **D** = `trainworld/sim/src/demand/`, **A** = `trainworld/app/src/`. Proposed behaviour and counts are my inference. The walk-gap work is excluded.

## (a) Drawing, price and undo — real change

- Preview and click enter separately at S`wasm/draw.rs:293–302,759–773`. Give both the same closing-piece proposal, only after ordinary seam placement fails for a crossing. S`wasm/seam.rs:64–78,102–126`. A failed seam move alone is insufficient.
- Find an empty longitude interval beside the chosen end, then lay the shortened route in the resulting plane. Check the whole proposed geometry against every occupied span. S`net/seam.rs:156–181,232–245`. This is the principal new sim work.
- **Reuse `free_station`** at S`wasm/stations.rs:680–738`. It sketches `route_op`, plans platforms, removes the sketch and passes the route and station together to `station_ops_with`.
- Reuse `resolve_place` and `station_ops_with` at S`wasm/stations.rs:571–603,741–808,898–932`. The latter already makes one `Op::Batch`. `attempt_with` trials the cost difference and commits the edit at S`wasm/stations.rs:418–421,452–476`.
- **Important:** `place_planned` gives multiple parts one station identity, S`wasm/across.rs:406–431`. The two sides need distinct identities. Reuse the placement operations without giving both sides that shared identity.
- Show both platforms, the interrupted track and their combined price in the ordinary ghost. Retain the existing price row at A`map/trackTagRows.ts:286–311`. Real change to the preview answer and drawing. The local substitute currently replaces geometry at A`map/trackDraw.ts:441–443`.
- Keep the actual new endpoint for continuing the drawing. Match the quote to the click, including real-track requests. A`map/trackDraw.ts:113–130,211–226`. Name new stations through S`wasm/stations.rs:648–676`.

## (b) Where the gap goes — real change

- Try an existing terminal at either end first. Keep its station, platform and track untouched. End the incoming track short of it and place one station. S`wasm/route.rs:855–865,942–951`, S`net/stations.rs:484–502`.
- `station_at_end` allows an anchor within ramp reach. Check the actual station position before accepting it. Avoid the ordinary extension that shifts the old end, S`wasm/draw.rs:216–249`.
- Otherwise put the gap near the final click. If it lands on existing track, place the second station there. If it lands on open ground, retain enough of the drawn track beyond the gap to hold the second platform. A station cannot stand on an isolated point.
- **On the edge:** an open-ground stub may serve nothing yet. Also, an occupied longitude elsewhere can prevent either endpoint from qualifying. Refuse the proposal if neither end works. Never silently move the gap to an unrelated place.

## (c) How short — small arithmetic, real placement check

- Regular rail starts at **200 m**, adjustable from 60 to 400 m. A`game/ui.ts:537–539,559–568`, S`params.rs:155–157`.
- An ordinary end anchor sits half a platform plus **3 m** back from the rail end. S`wasm/stations.rs:15–17,993–1001`, S`net/stations/shift.rs:6`. Required platform clearance is 1 m, S`net/stations.rs:1026–1032`.
- **I would choose 1 m of empty track between facing rail ends.** With two straight default platforms that gives 7 m between platform ends and **207 m between station centres**. The formula is `(L₁ + L₂)/2 + 6 + 1` metres.
- There is no unique smallest positive opening in the design. The seam midpoint is rounded to millimetres, S`net/seam.rs:238–245`, S`params.rs:1355–1358`. One metre is my proposed margin, not an existing rule. Require a clear longitude interval too.
- Measure the actual short-way ground distance between the resulting stop positions, including latitude. S`wasm/stations.rs:1050–1059`, D`kernel.rs:402`, D`kernel/search.rs:408–425`. Two 300 m platforms already give 307 m. Preserve the selected length and refuse if the walk exceeds 300 m.
- **On the edge:** 7 m between platforms falls inside the 50 m complex rule, S`complexes.rs:13–17,185–199`. If separate complexes are required, choose **45 m between rail ends** instead, giving 51 m between platforms and 251 m between default centres. Anita asked for two stations, which needn't be separate complexes.

## (d) One line through both stations — real change

- Keep existing lines and their stops. Normal station placement already carries line records and may reconsider turnbacks, S`wasm/stations.rs:918–924,1061–1063`. Check that the proposal preserves existing service.
- Clicking the second station invokes normal stop insertion, S`wasm/lines.rs:339–348,981–1008`. A train cannot step across disconnected ends, S`net/validate.rs:653–665`.
- **It may find the railway round the other way.** Preserve that legal route and explain it. Otherwise refuse the added stop, leaving the first one. I haven't proved which route the search will find on a full-size ring.
- Use the existing refusal notice and fault tag at A`map/lineTool.ts:354–364`, A`game/routeFaults.ts:53–71`. Recognize the actual cross-cut walk from the walk-gap work. Don't infer a permanent pair from station IDs.

## (e) Other edits and kinds of track

| Case | Proposed behaviour and size | Source |
|---|---|---|
| Drag or move | Small. Ordinary edit. Refuse an illegal crossing. A longer walk can cease to work. Never recreate stations. | S`wasm/edits.rs:459–460,510–511,826–837,900–905` |
| Delete one station | Small. Ordinary deletion and undo. Leave the other station and track alone. | S`wasm/stations.rs:1889–1894` |
| Blueprint | Small. Both new stations start unbuilt. Quote together. Ordinary Construct and removal thereafter. | S`wasm/stations.rs:731–738`, A`workers/clockDemand.ts:435–446` |
| Parallel tracks | Real. Cover the drawn bundle using its normal platform choices. Independently drawn neighbouring pieces must leave the same longitude free. Don't cut existing track. | S`wasm/stations.rs:707–719`, S`wasm/across.rs:406–431`, S`net/seam.rs:164–167` |
| Bridge or tunnel | Small if level platforms fit. Reuse crossing, ramp and water checks. Refuse an unsuitable site. | S`net/stations.rs:1110–1127,1137–1151` |
| Real network | Real. Cut the traced geometry, preserving its bends and snapped ends. It already produces a route request. | A`map/trackDraw.ts:94–116,319–325`, S`wasm/draw.rs:606–635` |

## Exact new player text

Following `trainworld/docs/text-style.md:43–49,61–74,126,130–136`. Draft English, no text pass run.

| Where | Proposed |
|---|---|
| Successful preview | “Riders walk {distance} between these stations.” |
| No suitable site | “There isn’t room for two stations within walking distance here.” |
| Platforms too long | “These platforms put the stations more than {distance} apart.” |
| Refused stop | “Riders can walk between these stations, but trains can’t cross the gap.” |
| Successful long route | “Trains reach this station the other way around the Earth.” |

Use the formatted actual walk in the preview and formatted 300 m in the length refusal. Retain existing specific platform and construction refusals.

## Count and verdict

**Approximately 450–800 additional production lines, three landings plus tests.** Low confidence on curved routes, independent parallels and line diagnosis.
1. Sim proposal, endpoint choice, station operations, quotation and undo, 220–380 lines.
2. Preview, click, continuation, traced routes and parallel cases, 150–270 lines.
3. Stop diagnosis, notices and wording, 80–150 lines.

**Networks that never close a ring must see zero change.** Keep the ordinary successful drawing path untouched. No new save field, demand rule, background scan or move/delete repair. Prove identical ordinary quotes, edits, service and undo before enabling it. I cannot certify zero regression risk by reading.

The simpler scope is automatic placement only beside an existing terminal, with the ordinary walk-gap refusal elsewhere. That removes the disconnected stub and two-new-station case, at the expense of Anita's preferred open-ground gesture.

**VERDICT: A later landing of its own, after the walkable gap.** The ordinary-station model passes the simplicity test. Automatically choosing and quoting the right geometry is substantial work.

## For the planner (track lead, 12-29)

1. **The opening is 60 m**, not this note's 1 m between rail ends: T-4248-walk-gap.md's rule wins, since it keeps the pair from being one complex and
   out of reach of the parallel track code. Equal platforms can then be up to 234 m long; the default 200 m gives a 266 m walk.
2. **A middle size to count:** the pair is laid when the piece ends on existing track, at a station or not (with none there, the second station goes on
   that track). Only an end on open ground gets the refusal. A piece that really joins the two sides of a network ends on existing track, so this
   still gives "just draw a track across" and drops the stub that serves nothing.
