# T-8232: a click on a loop's stem gives one stop each way, also on a long stem (12-29)

For cloud builder B, on top of `claude/t-8239`. Found by Opus (`t8232-opus2.md` point 1) and in the game; two tries here didn't do it.

**Rule** (`docs/track-and-service.md`, "adds a stop each way"): on an Exact end loop that runs both ways, a click on a station the stem passes both ways adds one stop on the way out and one on the way home, one in each lap, whatever the times are. Which lap gets which is settled by the order, never by seconds. A station only one way passes, or on the loop itself, is as you built it: each lap's own quickest place.

**Seen:**
- Game, stem 2.4 km, long tail past K: a click on B adds a stop to each lap, both at the same platform; the other direction ("Track 1, Westbound") stays unlit. A second click takes both off.
- Test shape `A K A` with stem_len 2100 and B at x = 1900: got `B K A B` in both laps, wanted `A B K A | A K B A`.
- Cause of the test shape: the "balloon's longer stem" candidate at the end of the `lap_hops` branch (`stop_places.rs`) is 60 s quicker than the best lap hop in two of the four choices, so it wins before the laps are asked. Not confirmed that the game case goes the same way.
- `stop_spread` splits level hops in lap 0 along its path and can take the way home there (Opus).

**The try here** (first mend, which passes two of three shapes): lap 0 takes the first level hop; lap 1 keeps the other way unless the same way saves more than 5 s. The 5 s is a guess: don't keep it. Expected results already approved: `X K B A X` in both laps becomes `X B K A X | X K B A X`; new `A K A` rows.

## The try's diff

```diff
diff --git a/trainworld/sim/src/track/wasm/slot_price.rs b/trainworld/sim/src/track/wasm/slot_price.rs
index e5b8ca5e9..788fd7d53 100644
--- a/trainworld/sim/src/track/wasm/slot_price.rs
+++ b/trainworld/sim/src/track/wasm/slot_price.rs
@@ -8,13 +8,14 @@
 
 /// Whether candidate `(c_new, r_new, ld_new)` beats `(c_old, r_old, ld_old)` under `choose_runs`'s single ranking:
 /// lower cycle cost wins, ties within `0.001` s broken by click order (appended after `d0`'s last stop), then smaller
-/// `stop_spread` (cached in `old_spread`, when both have routed lines), then earlier candidate.
+/// `stop_spread` (cached in `old_spread`, when both have routed lines; not with `level_first`), then earlier candidate.
 fn beats_choice(
     net: &Network,
     id: u32,
     d0: &LineData,
     old: (usize, crate::track::net::RouteCost, &Runs, Option<&LineData>),
     old_spread: &mut Option<f64>,
+    level_first: bool,
     new: (usize, crate::track::net::RouteCost, &Runs, Option<&LineData>),
 ) -> bool {
     let (i_old, c_old, r_old, ld_old) = old;
@@ -34,7 +35,7 @@ fn beats_choice(
     if a_new != a_old {
         return a_new;
     }
-    let (Some(a), Some(b)) = (ld_old, ld_new) else { return i_new < i_old };
+    let (Some(a), Some(b), false) = (ld_old, ld_new, level_first) else { return i_new < i_old };
     let spread = |ld: &LineData| {
         let rr = ld.run_rules(net);
         super::route_search::stop_spread(net, ld, ld.rules(&rr, id))
@@ -74,6 +75,8 @@ pub(super) struct Slots<'a> {
     pub left_out: &'a [Runs],
     /// Whether the stop may be a second one at its platform ("Add a stop after").
     pub allow_dup: bool,
+    /// Of level places the earlier one wins, `stop_spread` not asked.
+    pub level_first: bool,
 }
 
 /// What `price_slots` asks of one place, and all its price depends on but the question itself (`Hover`).
@@ -158,7 +161,7 @@ pub(super) fn choose_runs_where(
     initial: Option<Price>,
     through: Option<u32>,
 ) -> Option<Choice> {
-    choose_slots(net, id, d0, &Slots { n: cands.len(), line: &|i| Some(&cands[i]), floors: None, left_out: &[], allow_dup: false }, auto_xo, initial, through)
+    choose_slots(net, id, d0, &Slots { n: cands.len(), line: &|i| Some(&cands[i]), floors: None, left_out: &[], allow_dup: false, level_first: false }, auto_xo, initial, through)
 }
 
 /// None where no place has a route, and where the hover pauses (`Hover::paused`).
@@ -345,7 +348,7 @@ fn price_slots(
             let wins = match &mut best {
                 None => true,
                 Some((b, ..)) if other_kind(b) => own.on_track,
-                Some((b, least, spread)) => beats_choice(net, id, d0, (b.0, *least, &(slots.line)(b.0)?.circuit.runs(), b.2.as_ref()), spread, (i, cost, cand, routed.as_ref())),
+                Some((b, least, spread)) => beats_choice(net, id, d0, (b.0, *least, &(slots.line)(b.0)?.circuit.runs(), b.2.as_ref()), spread, slots.level_first, (i, cost, cand, routed.as_ref())),
             };
             if wins {
                 let least = best.as_ref().filter(|(b, ..)| !other_kind(b)).map_or(cost, |b| b.1.min(cost));
@@ -370,5 +373,5 @@ pub(super) fn choose_runs(
     left_out: &[Runs],
     allow_dup: bool,
 ) -> Option<usize> {
-    choose_slots(net, id, d0, &Slots { n: cands.len(), line: &|i| Some(&cands[i]), floors: None, left_out, allow_dup }, auto_xo, None, None).map(|c| c.0)
+    choose_slots(net, id, d0, &Slots { n: cands.len(), line: &|i| Some(&cands[i]), floors: None, left_out, allow_dup, level_first: false }, auto_xo, None, None).map(|c| c.0)
 }
diff --git a/trainworld/sim/src/track/wasm/stop_places.rs b/trainworld/sim/src/track/wasm/stop_places.rs
index cbf09c6d7..c20e055d6 100644
--- a/trainworld/sim/src/track/wasm/stop_places.rs
+++ b/trainworld/sim/src/track/wasm/stop_places.rs
@@ -169,18 +169,28 @@ pub(super) fn choose(&self, left_out: &[Runs], auto_xo: bool) -> Option<Choice>
 
     /// `choose` where `Network::cut_off` has said already that there may be a way.
     pub(super) fn quickest(&self, left_out: &[Runs], auto_xo: bool) -> Option<Choice> {
-        let choose = |lines: &[&LineData]| {
-            choose_slots(self.net, self.id, self.d, &Slots { n: lines.len(), line: &|i| Some(lines[i]), floors: None, left_out, allow_dup: false }, auto_xo, None, None)
+        let choose = |lines: &[&LineData], level_first: bool| {
+            let slots = Slots { n: lines.len(), line: &|i| Some(lines[i]), floors: None, left_out, allow_dup: false, level_first };
+            choose_slots(self.net, self.id, self.d, &slots, auto_xo, None, None)
         };
         HopBounds::scoped(self.net, || {
             if let Some([out, back]) = &self.lap_hops {
-                // Each lap is a trip of its own, so its quickest hop doesn't depend on the other's.
+                // Each lap is a trip of its own with its own quickest hop. Of level ones the first lap takes the way out
+                // and the second the way back, which it keeps where the other is only slightly quicker.
                 let mut hops: Vec<usize> = (0..out.len()).collect();
                 let one_lap: Vec<LineData> = out.iter().map(|&hop| put_in_laps(self.net, self.d, RunStop::auto(self.new.station), &[(0, hop)])).collect();
                 let mut best = None;
-                while let Some(k) = choose(&hops.iter().map(|&k| &one_lap[k]).collect::<Vec<_>>()).map(|won| hops.remove(won.0)) {
+                while let Some(k) = choose(&hops.iter().map(|&k| &one_lap[k]).collect::<Vec<_>>(), true).map(|won| hops.remove(won.0)) {
                     let at = k * back.len();
-                    best = choose(&(0..back.len()).map(|j| self.line(at + j)).collect::<Option<Vec<_>>>()?).map(|won| (at + won.0, won.1, won.2, won.3));
+                    best = choose(&(0..back.len()).map(|j| self.line(at + j)).collect::<Option<Vec<_>>>()?, false).map(|won| (at + won.0, won.1, won.2, won.3));
+                    // `back` is from its lap's end, so the other way from hop `k` is its `k`th.
+                    let other = at + k.min(back.len() - 1);
+                    if best.as_ref().is_some_and(|b| b.0 != other) {
+                        let over = choose(&[self.line(other)?], false);
+                        if over.as_ref().zip(best.as_ref()).is_some_and(|(o, b)| !b.1.ahead(o.1, auto_xo, SAME_WAY_GAIN_S)) {
+                            best = over.map(|won| (other, won.1, won.2, won.3));
+                        }
+                    }
                     if best.is_some() || self.net.hover.paused() {
                         break;
                     }
@@ -190,20 +200,20 @@ pub(super) fn quickest(&self, left_out: &[Runs], auto_xo: bool) -> Option<Choice
                     return best.filter(|_| !self.net.hover.paused());
                 }
                 let at: Vec<usize> = best.iter().map(|b| b.0).chain([longer]).collect();
-                return choose(&at.iter().map(|&i| self.line(i)).collect::<Option<Vec<_>>>()?).map(|won| (at[won.0], won.1, won.2, won.3));
+                return choose(&at.iter().map(|&i| self.line(i)).collect::<Option<Vec<_>>>()?, false).map(|won| (at[won.0], won.1, won.2, won.3));
             }
             if self.past_ends.is_empty() {
                 let floors = self.net.hover.step(|| FloorsAsk { runs: self.d.circuit.runs().clone(), station: self.new.station }, || self.floors())?;
-                let slots = Slots { n: self.filled.len(), line: &|i| self.line(i), floors, left_out, allow_dup: false };
+                let slots = Slots { n: self.filled.len(), line: &|i| self.line(i), floors, left_out, allow_dup: false, level_first: false };
                 return choose_slots(self.net, self.id, self.d, &slots, auto_xo, None, None);
             }
             let mut ends: Vec<_> = self.past_ends.iter().filter(|(_, at)| at.iter().any(|&i| self.line(i).is_some_and(|l| !left_out.contains(l.circuit.runs())))).collect();
             let between: Vec<usize> = (0..self.filled.len()).filter(|i| !self.past_ends.iter().any(|(_, at)| at.contains(i))).collect();
             loop {
                 let lines = ends.iter().map(|e| Some(&e.0)).chain(between.iter().map(|&i| self.line(i))).collect::<Option<Vec<_>>>()?;
-                let won = choose(&lines)?;
+                let won = choose(&lines, false)?;
                 let Some((_, at)) = ends.get(won.0) else { return Some((between[won.0 - ends.len()], won.1, won.2, won.3)) };
-                if let Some(one) = choose(&at.iter().map(|&i| self.line(i)).collect::<Option<Vec<_>>>()?) {
+                if let Some(one) = choose(&at.iter().map(|&i| self.line(i)).collect::<Option<Vec<_>>>()?, false) {
                     return Some((at[one.0], one.1, one.2, one.3));
                 }
                 if self.net.hover.paused() {
@@ -295,6 +305,9 @@ fn ring_places(net: &Network, d: &LineData, station: u32) -> Option<(Vec<LineDat
     Some((edits.iter().map(line).collect(), past_ends))
 }
 
+/// What the way the first lap took must save on the second to be taken there too.
+const SAME_WAY_GAIN_S: f64 = 5.0;
+
 /// The hops of each lap of exact loop `d` that may take `stop`, None for any other line and a loop run one way. The second
 /// lap's from its end: of two level hops, the way out and the way back over a stem, each lap takes another one.
 pub(super) fn lap_hops(d: &LineData, stop: RunStop) -> Option<[Vec<usize>; 2]> {
```

## The rows that fail (test file, against the try's)

```diff
--- .tw-trees/t8232/trainworld/sim/src/track/wasm/balloon_tests.rs	2026-12-29 04:21:05.828115800 -0500
+++ artifacts/trainworld/scratch/t8232/balloon_tests.failing-row.rs	2026-12-29 04:21:05.682220200 -0500
@@ -732,7 +732,7 @@
     let mut s = teardrop(TeardropShape::default());
     let a = &mut s.a;
     let [x, b, c] = [(1000.0, "X"), (1300.0, "B"), (1700.0, "C")].map(|(at, name)| {
-        let e = piece_near(a, 800.0, 0.0);
+        let e = piece_near(a, at, 0.0);
         assert_eq!(a.add_station_as(3, e, at, 0.0, 60, name.into(), TEMPLATE_SIDE, 2, at, 0.0), 0, "{}", a.issues());
         station_named(a, name)
     });
@@ -757,11 +757,12 @@
     for stop in [b, x, b] { assert_eq!(a.toggle_stop(l, stop), 0, "{}", a.issues()); }
     assert_eq!(runs(a, l), [vec![x, b, s.k, s.first, x], vec![x, s.k, b, s.first, x]], "B clicked again");
     // a station on the stem gets a stop on the way out and one on the way home, also with `K` past the middle of the lap
-    for shape in [TeardropShape::default(), TeardropShape { stem_len: 1200.0, loop_scale: 4.0, ..Default::default() }] {
+    let short = TeardropShape { stem_len: 2100.0, ..Default::default() };
+    for (shape, at) in [(TeardropShape::default(), 800.0), (TeardropShape { stem_len: 1200.0, loop_scale: 4.0, ..Default::default() }, 800.0), (short, 1900.0)] {
         let mut t = teardrop(shape);
         let a = &mut t.a;
-        let e = piece_near(a, 800.0, 0.0);
-        assert_eq!(a.add_station_as(3, e, 800.0, 0.0, 60, "B".into(), TEMPLATE_SIDE, 2, 800.0, 0.0), 0, "{}", a.issues());
+        let e = piece_near(a, at, 0.0);
+        assert_eq!(a.add_station_as(3, e, at, 0.0, 60, "B".into(), TEMPLATE_SIDE, 2, at, 0.0), 0, "{}", a.issues());
         let b = station_named(a, "B");
         assert_eq!(a.construct_all(), 0, "{}", a.issues());
         let l = exact_line(a, &[t.first, t.k, t.first]);
```

## Left after 0b97f51ad (Opus, 12-29)

**1. FIX: a stem station between the last stop and the loop still gets the way out only, in both laps.**
- **Shape:** Exact `A C A` both ways, with C on the stem and no stop on the loop itself. The game makes this when a line's end is right-clicked round a loop (`docs/track-and-service.md:2131`, `:2155-2156`). The player then clicks D, between C and the loop.
- **Why:** trains pass D out and home within the single hop C to A. `passing_hops` counts hops, not passes (t8232-stem.diff:473-474), so each lap gives one hop. `stem_hops` needs two (`:481`) and answers None.
- **What happens then:** the old choice by times runs. Each lap can only take `A C D A` or `A D C A`, and an unpinned stop is made at the first pass in its hop (`runs.rs:292-300`). That is the way out in both.
- **What a player sees:** both laps stop at D's outbound platform and the homebound one stays unlit. Riders from D to A go round the loop first. This is the same symptom as the game report. It isn't new with this commit, but it breaks the rule "one out, one home, whatever the times are".
- **Fix:** have the walk return passes (hop and arrival side) and take the first pass of lap 0 and the last of lap 1. Where both passes share a hop, the second lap's stop must also store its arrival side, because its place in the order can't say which pass is meant. Add an `A C A` row with D past C.

