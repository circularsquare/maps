# T-7697 rule list: docs/track-and-service.md 6.1 to 6.3, sittings 1 to 3

Every sentence of the text before, in order. `K`: still in the file, word for word apart from task ids (first
60 characters shown). `CUT`: the whole sentence, and where it stands now.
Sentences kept 1605, cut or moved 58.

### 6.1 Track and stations

1. K Track, station, turnback and line-routing rules: `docs/track

#### Geometry and drawing

2. K **One track type**, anywhere: over roads at normal cost, ove
3. K No buildings to demolish, no yards, no depots.
4. K Ground is flat in shape: levels are heights above or below t
5. K **Geometry: straights and circular arcs**, tangent-continuou
6. K **Track is stored as points of intersection (PIs)**: it runs
7. K A PI's radius is auto unless set: the largest that fits half
8. K A set radius is the widest that corner may take: where its l
9. K A curve under the minimum radius is refused ("The curve is t
10. K A route starting or ending on existing track gets a lead-in 
11. K A split needs 5 m of track each side (`SPLIT_ROOM`), so a ro
12. K The same applies to a crossover where the tracks continue th
13. CUT **Drawing through points** (the only way to draw, Anita 2026-10-15): click where the track starts (open ground, a track end, a node, or track: a new junction, built flat), then where it goes, at the level selected.
   -> in ui-building.md "Drawing track" ("Clicks", "The tag by the cursor", "Curve labels", "What a click joins"); built flat: this file, "Junctions"
14. CUT The second click places the segment at once and later clicks never change it; Shift held chains the next segment from its end, Backspace takes the last segment of a chain back (one undo step each), Escape or Enter stops.
   -> in ui-building.md "Drawing track" ("Clicks", "The tag by the cursor", "Curve labels", "What a click joins"); built flat: this file, "Junctions"
15. CUT While drawing, the ghost shows the segment with its curve's radius and speed limit, the curve's whole circle faintly, and the cursor the segment's length, average cost multiplier (level, water and terrain over its length), price and tightest curve, the level placed and the lowest speed limit, the roughest terrain class it crosses where it is charged and water's +2.5 where it crosses water, or why it cannot be built; a click on a refused segment does nothing.
   -> in ui-building.md "Drawing track" ("Clicks", "The tag by the cursor", "Curve labels", "What a click joins"); built flat: this file, "Junctions"
16. K **The segment's shape**: from a track end, a node or track t
17. K For a click d away at an angle a off the heading the radius 
18. K Up to a quarter turn the edge has one auto-radius PI on the 
19. K **A wider turn, up to 350 degrees** (a loop or hairpin past 
20. K **Where that arc would be wider than the design radius**, th
21. K At r = the design radius the straight is nil, so the shape g
22. K **The design radius** follows the Build tab's target max spe
23. K **A cable's corners are always laid on 3 m**, whatever the t
24. K When one of its ends or the corner there is dragged, the pie
25. K The lead-in curve of a drawn segment or a moved end has the 
26. K Above 160, a corner the tool makes or the player clicks whos
27. K So drawn track keeps its shape and existing track is untouch
28. K A real line's snapped route is fitted with its auto radii ca
29. K Trains still run at most their top speed.
30. K A segment from a free point is straight.
31. K A segment ending on track or a node joins it like a turnout,
32. K Refused: a curve under the track kind's smallest radius (the
33. K The preview gives the arc's circle (centre and radius, `Trac
34. K Segment ends are plain joints.
35. CUT **Multi-track drawn through points** (`docs/track-rules.md` R1-R2): a quad or wider piece is drawn as one piece of parallel single tracks about its centre line (legacy pre-bundle two-pair quads in older saves keep their separate edges when loaded).
   -> in track-rules.md R1, R2; this file "Quad track" (one piece, legacy two-pair quads); "On the track's line" (about the centre)

#### Pieces, reshaping and moving

36. K **One piece per segment** (Anita: deleting one stretch shoul
37. K A route edit given clicked corners (`pis`, as the real-netwo
38. K The delete tool, Construct for a clicked piece (in the selec
39. K The joints are not drawn and cost nothing; trains pass them 
40. K A station inside a piece normally stays where clicked.
41. K Its platform follows its tracks across joints when each cont
42. K Track count, type, spacing and construction status can chang
43. K The station takes its kind from the piece under its middle.
44. K Lengthening follows the same tracks.
45. K A refusal names the obstruction (a track end, junction, flat
46. K A red dot marks the node.
47. K If no nearby spot fits, the tag gives the longest platform t
48. K A click closer to a loose end than half the platform plus 1 
49. K The platform normally stops 3 m short.
50. K A longer platform takes the place nearest to today's that fi
51. K With automatic crossovers on, lengthening removes every cros
52. K For a blueprint station inside a piece, built crossovers sta
53. K Each affected line can reuse a reachable crossover or get a 
54. K Replacing a built crossover costs full price.
55. K Unused crossovers come out without a refund.
56. K A running line left with nowhere to turn back is broken (R33
57. CUT A platform may not reach a crossing with track on the same level (a flat crossing, 6.2), within 1 m of its ends, nor lie on a ramp.
   -> in track-rules.md R42 (junction, flat crossing, ramp); within 1 m: this file 6.2 "Flat crossings"
58. K **Reshaping blueprint track**: a selected stretch of bluepri
59. K A set radius that a drag leaves no room for stays set and th
60. K A joint between two pieces of a route (a plain node on the s
61. K Constructed track is reshaped the same way into a planned mo
62. K A station on reshaped blueprint track goes to the point of t
63. K **Moving blueprint nodes**: with the select tool, a track en
64. K The edges' PIs stay where they are, except that a node where
65. K A track end's heading follows its edge.
66. K Lines over it keep their stops and paths; their times change
67. K A selected constructed node, or one where constructed track 
68. K A branch planned off constructed track has two places while 
69. K Rail lines that wait for Construct, and their stops, are dra
70. K The preview of a stop or waypoint uses that layout too.
71. K Dragged itself, the branch's joint slides along the track.
72. K Track drawn onto such track joins it at the planned place, w
73. K So does track drawn onto track a planned station pushes: the
74. K An edit's own word brings the pushes it changed (`MapPatch.h
75. K With Show blueprints off the tool picks the rails as drawn, 
76. K The preview solves no station, so where the push runs on int
77. K A blueprint's elevation or type changes at the planned place
78. K Constructing it brings the move, switched off or not; Constr
79. K Until then its old place, which the map doesn't show, is in 
80. K Split, each part keeps its share of the move.
81. K Discarding the move, or deleting the moved constructed track
82. K **Several nodes together** (`move_nodes`, the Select tool's 
83. K All must be movable, or nothing moves.
84. K **Drags keep the design speed**: in any reshape or node drag
85. K A corner the edit adds (a new PI or lead-in) with an auto ra
86. K A moved auto corner (a dragged PI, or the PI moving with a n
87. K At 160 nothing is set and corners stay auto.
88. K Committing a reshape or node move whose quantised corners or
89. K **Adding a point** (`add_point`) splits blueprint or built t
90. K A platform may span the new joint.
91. K The split is free and lines keep running.
92. K With a move pending the point goes into the planned alignmen
93. K Crossovers are refused.
94. K Within 5 m of an end or planned junction the click picks the
95. K A new cut on a ramp is refused.
96. K Either end of a blueprint platform drags the station node by

#### Placing stations, curve speed and levels

97. K **Placing stations**: click on track, which stays one piece;
98. K Its ends are ordinary loose ends, so later track joins them 
99. K The edit's own checks refuse it as any track or station (wat
100. K A station's name suggestions (`map/stationNames.ts`, worked 
101. K **the real station**: the real station (noritetsu's, `map/re
102. K The name is in Latin letters as the game writes place names:
103. K Skip a missing name or one already in use.
104. K A new station within 150 m of the real station can reuse its
105. K Ferry ports never take a real station name automatically.
106. K Bus stops and bus stations wait for the region's stations ev
107. K Train and tram tools use the names already loaded at the cli
108. K **the cross street**: the nearest named street on the basema
109. K **the neighbourhood**: the nearest OSM neighbourhood, quarte
110. K It reaches 1.5 times as far from its label as that nearest f
111. K **the city or town**: the OSM city, town, village or hamlet 
112. K No street, neighbourhood or tile label ending in "station" (
113. K A city, town, village or hamlet keeps its name even then (Hu
114. K .
115. K **In the player's script and English/local setting**: Settin
116. K Under **Auto**, with the game in Japanese, Chinese (either) 
117. K Under **Auto** in English, or under **English** in any langu
118. K Under **Local**, suggestions prefer the local name in the lo
119. K A place's name drops one administrative suffix where its OSM
120. K A name in use gives way to 東世田谷 / 上海南 / 동대구, else 世田谷2.
121. K A station's own footbridge, passage or exit on the basemap (
122. K Stations already named keep their names.
123. K In Settings > Defaults > **New station names**, choose **Rea
124. K The 300 m kinds above all follow the train setting.
125. K Try that source first, then the remaining sources in the ord
126. K Bus stations and ferry ports follow Bus stops.
127. K On Cross street a bus station first tries a real station wit
128. K Both then try a street on screen within 400 m, then a neighb
129. K For a street bus stop, look up to 150 m along the route each
130. K Skip the bus's own road (any name within 15 m running within
131. K Try the nearest free name coming within 10 m of the route at
132. K A real station must be within 150 m.
133. K After the neighbourhood, try the nearest place of any kind o
134. K For a street bus stop, stop after the town and leave it unna
135. K A place name in use gives way to another place at most 800 m
136. K The player can rename it or cycle through the suggestions ([
137. K Before the click, the placement ghost ([ui-building.md](ui-b
138. K **Curve speed** `v = sqrt(a_lat * R)`, **a_lat = 1.1 m/s²** 
139. K **Minimum radius 25 m** on rail (`MIN_RADIUS`; the Chicago L
140. K A track more than 2 m inside its piece's centre line keeps t
141. K A curve turning less than **0.017°** (`MIN_TURN`) limits not
142. K Each piece of track runs at the **lowest of its curve speed,
143. K **A ramp is a limit too**: **0.8 km/h per metre of ramp per 
144. K The ground's own slope plays no part.
145. K Ramps on track from before T-3027 (`EdgeData::ramp` 0) are 2
146. K **Levels** -30 to +30, **8 m apart** (+1 viaduct, -1 cut and
147. K Shift-click an arrow of Any level moves 0.2 (the buttons sta
148. K Track at 0.4 prices as 0.6 of level 0's and 0.4 of level 1's
149. K Flat track at a fraction under a whole level is refused over
150. K Roads and crossings read metres: 0.4 pays for roads and 0.6 
151. K The game's tools step by whole levels from where they start.
152. K Settings' Track levels picks what the level buttons offer: -
153. K Prices past -5 and +5 carry on the tables' outermost step (`
154. K Colours (`levelColour`), +5 down: light violet, light purple
155. K Shift+1 to Shift+7 stay on +3 to -3.
156. K **Ramp length per level** is the piece's (`EdgeData::ramp`, 
157. K Automatic flyovers follow the same rule (`ramp_for` at each 
158. K A drawing has a level per PI, the one selected when it was c
159. K With the ramp switch on, a single change of one level can mo
160. K Where a ramp there would cross other track less than a full 
161. K A level or type change, a moved junction and a bridge over w
162. K Laid track stores where its ramps are (`EdgeData::ramps`, `t
163. K A drawn ramp longer than its leg spreads into the legs eithe
164. K Where those legs together are too short it takes all they ha
165. K Shorter ramps are refused ("Not enough room to change level.
166. K Each level up or down needs at least 120 m of ramp.").
167. K A route with a level change that its ramps' length gets refu
168. K The preview colours the ramp by its speed and labels, as a c
169. K A piece is never cut where a ramp is.
170. K Nodes and platforms sit at any fifth of a level, so a climb 
171. K Tracks cross freely where their heights differ by a level or

#### Track settings

172. K **A cable** is a kind of track, always double, one track eac
173. K It runs at +1 or higher at 21.6 km/h, cannot cross track at 
174. K It costs US$10M a km including towers.
175. K Its tracks end straight in a station; that the wire goes rou
176. K A station costs US$10M at any level, even over water.
177. K It has two 20 m side platforms and takes neither Terminal no
178. K At a middle station you can start or end another cable on th
179. K Place a separate station on it and give it its own line.
180. K The new end station stands 13 m along its cable from the old
181. K Riders can change between them under the usual 100 m rule.
182. K Each vehicle has one cabin.
183. K The line uses Simple schedules and automatic stops only.
184. K **What the player builds**: a **route** drawn as one stroke,
185. K (Anita, 2026-10-08; not individually drawn tracks.)
186. K **Single track** is the track bar's other count (except busw
187. K A new station with a platform each way gets a passing loop o
188. K At a station with just one track, trains cannot pass, howeve
189. K Built or blueprint single track can be rebuilt as double ("R
190. K **Single track meeting double track** (notes/T-3137.md "C2 a
191. K A join counts only at a node of three or more ends, or the l
192. K The drawing tool sets it: `set_route_pick` names the picked 
193. K At a joint, a pick on the outgoing side follows its straight
194. K Without a pick, drawing fewer tracks on from a wider loose e
195. K The stretch is priced at the wider count and uses the player
196. K An end's width is how many distinct places its tracks end at
197. K At other nodes the route can take the track on its side of t
198. K The sim supplies the drawn positions ("Where tracks are draw
199. K **On the track's line**: a route is one curve from the middl
200. K A piece's line is that curve, so it may end beside its node:
201. K An end on open ground is where it was clicked.
202. K The tracks lie evenly about the line, and leave it only wher
203. K A single-track route that makes a junction of a plain joint 
204. K Splits keep each outer end's join on its half, joined pieces
205. K **No track purpose** (retiring T-3973): every track is open 
206. K Saves from TWT7 body level 9 may hold line sets and a track'
207. K **Where tracks are drawn** (`track/drawn.rs`, `TrackApi::tra
208. K A two-way single drawn onto one track that the compile also 
209. K Two single tracks with a move between ends that don't meet g
210. K Ends are drawn at the node's point: a track end's place acro
211. K New track's stored end bends (`ends.rs#end_eases`, `end_room
212. K **The way single track runs**: every single-track piece runs
213. K The player's `EdgeData.oneway` decides where set (1 a to b, 
214. K Otherwise the piece takes the way of its **run** (`ways.rs` 
215. K Each run end votes: a join gives the way trains keep to on t
216. K A station inside the run, or at a join that counts, says not
217. CUT A game saved before 0.4 (save level 18 or lower), when any station on a run made it two-way, loads with each such run that now takes a way pinned both ways (oneway 3, `Network::pin_station_runs`), so its lines run as they did.
   -> in code (track/ways.rs, comment on pin_station_runs)
218. K The run runs one way where its votes agree (at least one) an
219. K For **two singles merged manually** (`merged_leg`): where tw
220. K A line of a loaded save whose path runs against a way its tr
221. K The player sets a way on the selection bar's track picture: 
222. K A track's joins and pairs stay as laid.
223. K Where the joined track can't feed the set way, the junction 
224. K **A set way spreads** (the T-3662 fix, `spread_ways` in wasm
225. K So a one-way leg never ends up one way part of the way.
226. K **One track of a double** (`TrackApi::set_tracks_way`, the t
227. K Automatic takes the running side of the picked piece before 
228. K If the piece has only one track, a player-set direction or n
229. K The piece's records then hold every track's way (`Tracks::se
230. K Changing direction leaves track value unchanged and costs no
231. K Its lines are moved, or shown broken, as above.
232. K A station at an end of a piece that gets ways of its own kee
233. K A one-track station keeps its platform on its track, its way
234. K A station whose every track runs the same one way is a stati
235. K A single track joined to such a double reads the joined trac
236. K Removing one track names it by slot and keeps the other's wa
237. K T-4797: on a piece of 3 or more (or taking 2 out at once) th
238. K **Stored ways and lay-time copying on 2+ tracks** (R55, `net
239. K A direction copied from a track the player set counts as set
240. K A single track holds no `set` flag; its stored `way != 0` is
241. K On a new quad or a reset to automatic, use A B A B unless **
242. K Stored zero still means A A B B, so changing the setting lea
243. K When a 2+ stroke is laid, `bundle_widen` pairs outer tracks 
244. K Once all joins are made, including those to loose ends of ad
245. K After laying, only a player track edit changes a 2+ track's 
246. K Odd `n >= 3` bundles default to the middle track (`n / 2`) r
247. K From TWT7 body level 13 a double's tracks also carry `SET_BI
248. K From body level 16, bit 10 of a piece's flags marks a crosso
249. K Every walk along track asks one question of it (`is_crossove
250. K A single the player draws gets the mark as it is laid if it 
251. K Trains can still turn back over a drawn link without it (`st
252. K Older saves mark recognizable crossovers once on load, and o
253. K A host already made single in an older save cannot be distin
254. K Route searches (`route_cycle`, `loop_back`) and `check_line`
255. K An edit that changes a run's way moves each line it left run
256. K Every two-way open rail line stores its return run's path on
257. K On load and reload (`Network::keep_backs`, which also puts e
258. K A return that passes the route and gap checks stays put.
259. K After repairs, a running line whose return failed those chec
260. K With Auto-build crossovers off, this final pass routes the l
261. K Every load step routes a line whose saved route was all buil
262. K An open two-way line keeps its return stops even when no ret
263. K A stored return is judged as stored by `check_line`; an edit
264. K A line with no way back is broken (`check_line`) and is look
265. K Setting the flag also moves the **forward** path of every li
266. K A platform row appears only when the set of (node, place) pa
267. K An unknown place matches any place at the same node.
268. K Swapping platforms between runs stays quiet.
269. K A line with no other way is listed as stopping and shows bro
270. K A line already on its way keeps it.
271. K A line already broken never refuses it, and runs again when 
272. K Splitting a piece keeps the flag on both halves; pieces join
273. K Capacity: single track that runs one way, set or by its run,
274. K Platforms and stations on it are unchanged.
275. K The map draws per-track chevrons along one-way single and bu
276. K **Quad track**: the other setting.
277. K **One piece**: the 4 button lays one piece of 4 tracks, pric
278. K At the default 4 m spacing the outer two lie 6 m from the ce
279. K For routes of 3 or more tracks, `route_min_radius` adds the 
280. K The network's check (`Network::check_edge`) refuses any edit
281. K A station on it has a platform on the tracks its template an
282. K One router finds both of a line's runs (R21).
283. K Legacy older saves may still hold two-pair quads as two side
284. K Carrying on from two double tracks side by side in one bundl
285. K A station's name the player typed is flagged (`StationData::
286. K A station is bound to its complex's name, or unbound with a 
287. K .
288. K Its stored `name` is its part in the complex's name either w
289. K A new station starts unbound with its placed name when the g
290. K Saves of level 26 and older load all bound, then the app unb
291. K A station building keeps only a name the player gave it (emp
292. K **Old saves and turnbacks**.
293. K The game tries to repair every 0.4 rail line that fails toda
294. K It first tries real crossovers for free.
295. K Where a train reversed partway onto the other track, the gam
296. K None is laid at a track end partway yet, since it would move
297. K A line that finds none is tried once more after the save's t
298. K Once the line has a round trip, that last try keeps another 
299. K A repaired line that still takes a detour once the load's tr
300. K A save from 0.5 (save levels 42 to 115) doesn't say which li
301. K Both of these include one-way loops, which the line view mar
302. K A working real turn stays even if it runs slowly.
303. K A line still without a cycle loads broken, as it would in a 
304. K A line whose saved route was built gets the planned track on
305. K Lines from a save before full cycles that turn back more tha
306. K The [save update card](ui-panels.md#save-update-card) shows 
307. K **Crossovers** (`docs/track-rules.md` R13, D1): manual cross
308. K Automatic crossovers are laid only by the proposer (where no
309. K Where the platform tracks have come together on the line's t
310. K Elsewhere each platform gets a crossover straight to the lin
311. K One is laid at a time, and what is still missing is asked ag
312. K The line then takes its quickest way over them, and what its
313. K A running line waits for a new crossover only when the playe
314. K Where none of these opens a way, both crossovers go on the l
315. K Where the same edit laid a crossover beside the platform for
316. K Where a platform picked at a Terminal still lacks a way afte
317. K A load repair lays them too, once the save's joins are store
318. K The ends of a save from before the lists (`Network::ends_old
319. K Where a Terminal end of a line laid again or moved on openin
320. K The game first looks for a line's turnback crossover up to 4
321. K Because turning past the platform adds the run out to revers
322. K If the line still turns back more than 450 m past its platfo
323. K It keeps the first crossover that fits and shortens the roun
324. K **High-speed track** (design notes/T-817.md): the third sett
325. K An edge flag (`EdgeData::hsr`, `TrackApi::set_route_hsr`), s
326. K It costs `HSR_COST` (1.5x) double track's price at the same 
327. K It meets ordinary track at plain nodes like any two pieces; 
328. K Blueprint track changes type with the Select tool's bar (`Tr
329. K High-speed track's cap is 320 km/h, which only a line's high
330. K The track inspector shows the limit.
331. K **Some tracks of a piece**: a piece is high speed if any of 
332. K `set_edge` keeps one form: all ordinary is an ordinary piece
333. K Each track has its own type's top speed and pays its equal s
334. K Rebuilding some tracks moves no rail and pays for the tracks
335. K A track still in the blueprint beside built ones changes typ
336. K A crossover is as the slower of the two tracks it joins.
337. K **Tram track** (design notes/T-2921.md): a third kind of tra
338. K Single, double or quad (single tram is 0.6x its price and up
339. K The track bar's Tram type (`TrackApi::set_route_kind(3)`, al
340. K Snapped to the real network (its own switch; ui-building.md 
341. K Tram track (both kinds) joins regular and high-speed track a
342. K A node where they meet is rail's (`Network::node_kind`): a j
343. K No station stands where they meet (`StationFamily`: "A stati
344. K They also cross flat (T-3032 below).
345. K A stop is a station with a 20 to 80 m platform (default 40, 
346. K A train line that has a route with a tram stop among its sto
347. K A train line is routed over rail track only, but with a tram
348. K A train or tram line takes no station without track as a sto
349. K A tram line that loses its last tram stop stays one.
350. K The stop tool hides tram stops once a line has only train st
351. K A tram line (its figures are the `TRAM` row of `TRAIN_TYPES`
352. K A tram car is 0.75 of a car to the trip model (demand-rules.
353. K **Street tram track** (`TrackKind::StreetTram`): tram track 
354. K It may run at ground level over water ("Water, bridges and r
355. K With Tram picked, Snap to streets (on by default, remembered
356. K The street graph joins the end of a street's bridge or tunne
357. K The street line is fitted as corners (`TrackApi::trace_kind`
358. K From or to track with a heading, the lead-in is long enough 
359. K While the pointer moves, the last fitted route's ghost and t
360. K Once a fit finishes, the search and fit for the pointer's ne
361. K An older answer can replace the temporary street line but ne
362. K A click asks for its own spot at once.
363. K Each curve whose middle lies more than 5 m from its two legs
364. K A pointer with no street within 100 m draws ordinary tram tr
365. K Add a point on the way." Street track reshaped by hand becom
366. CUT Both kinds look alike on the map: bare track takes rail's widths, Line-view tram lines (and the diagram's) are 0.75 of a train line's width at every zoom, and Traffic-view tram lines keep rider widths as rail.
   -> moved to ui-map.md "Widths and double track"
367. CUT Tram strokes carry two thin wires along the middle, white in light and near white in dark (`tramWire`), at their true width with no cut-off (drawn fainter when under a pixel, as high speed's white is).
   -> moved to ui-map.md "Widths and double track"
368. CUT Wires on a line move onto its tracks as a double's tracks part (4 m from 7 to 10 px on screen), so on single track the two meet as one down its middle; bare track keeps one along each track once drawn apart; blueprint's only then.
   -> moved to ui-map.md "Widths and double track"
369. K **Snap to roads** (rail with Regular or High speed; notes/T-
370. K While it is on the roads rail may follow are tinted orange o
371. K It is the street snap with a rail profile (`StreetSnap`, `Sn
372. K The road's line is fitted as rail corners (`TrackApi::trace_
373. K A curve slower than the target is slow, never refused (the t
374. K Add a point on the way." It is placed as an ordinary route t
375. K Ctrl held draws by hand, free to the pointer (ui-building.md
376. K A pointer with no road within 100 m draws an ordinary segmen
377. K An old two-pair quad on roads carries both pairs on from a l
378. K **Remove a track** (`TrackApi::remove_outer_track`).
379. K The selection bar's minus follows the same side as Add acros
380. K Only the widest pieces lose a track, so 4, 4, 2 becomes 3, 3
381. K The last track stays.
382. K In the same edit, a platform on a removed track moves one tr
383. K If that side already has a platform, including an island, th
384. K Planned platforms stay planned.
385. K A platform on an unselected piece keeps the track under it a
386. K A legacy station without platform records goes as with Remov
387. K The move is free and the track has no refund.
388. K Remove on an arrow selection still takes its platforms too.
389. K **Add a track** also lays the station stretch for Passing tr
390. K From a station's platform picture (`TrackApi::add_platform_t
391. K The bar (her 11-21 call, `TrackApi::add_track`; it replaced 
392. K No limit of the game's own (her 11-23 call): the model holds
393. K A busway takes none; street tram track takes one and stays s
394. K One undoable blueprint edit for the whole pick; a segment th
395. K Its side: the one asked for (the track picture's +), carried
396. K The track carries on through the segment.
397. K At each end it joins the nearest free track end across withi
398. K Existing pairs and ways stay put.
399. K The new track copies the joined track's way, starting end fi
400. K Without a way to copy it runs opposite the first one-way tra
401. K A double then becomes A B A then A B A B.
402. K Beside a single the default is its slot's direction.
403. K Partners follow the bracket rule (A B A leaves it unpaired).
404. K **Connecting**: single track drawn from or to a node, the po
405. K The pointer on a connected track links nothing (the join as 
406. K Existing tracks keep their exact offsets, ramps, and station
407. K Beside a platform, the station's spread bends the new track 
408. K When `side == 0` (automatic), if the roomier side is refused
409. K A station inside the segment or at its end keeps its platfor
410. K Refused with `AddTrack`: "Tight" (a curve bending toward the
411. K Other track, water or a bridge beside the segment are not ch
412. K Priced by the track count (cost.rs `tracks_share`).
413. K Price and upkeep are 0.2 of double track per piece plus 0.4 
414. K Four tracks on one piece cost 1.8 times double.
415. K Two separate doubles each cost 1.0.
416. K On constructed track the new track is **blueprint beside bui
417. K No line runs on it until then (`entry_built`: a path or retu
418. K A two-way single keeps running both ways after Construct too
419. K A station by its node's axis there is priced on its built tr
420. K On 3 or more tracks the station tool may put a platform on a
421. K Upkeep and station capacity count built tracks only; a rebui

#### Routes beside track, crossovers and junctions

422. K **A route beside track** (`TrackApi::set_route_beside(from_e
423. K Where the start's side is unknown, the largest offset on eit
424. K A placed start whose end is off the track or on track that d
425. K Distances and sides are taken from the fitted track, curves 
426. K The line is on the start's side, so the route never crosses 
427. K A start on the line (a node within half the spacing of it, o
428. K Any other start comes in: its route keeps its lead-in and tu
429. K A line that would fold on the inside of a curve tighter than
430. K Every PI is at the end's level (the run's ramps are not copi
431. K Otherwise it is an ordinary route: the same checks, its own 
432. K The drawing tool's side is [ui-building.md](ui-building.md) 
433. K **Drawn crossovers**: single track drawn with no corners fro
434. K On built track the piece stays whole: each end is a planned 
435. K At each node it is linked to the track it was drawn from, an
436. K It runs between the two clicks, each end where it was clicke
437. K Its speed is its S's, the highest it allows up to its kind's
438. K The ghost draws that S (the preview's vertices are its two c
439. K A direct single-track draw with no corners whose ends fall o
440. K On double track whose tracks run opposite ways no through li

##### Detours and crossover offers

441. K **Time between stops** (R123, `HOP_LATE_S`).
442. K Check the chosen round trip of an out-and-back line.
443. K Between consecutive stops without a waypoint, allow at most 
444. K Count turns and stands along the way.
445. K Exclude the stand and turn at departure and charges for layi
446. K Loops are exempt.
447. K Compare only track of a kind the line can use.
448. K For a built route count built pieces, the line's own crossov
449. K For a planned route or a route already waiting on blueprint,
450. K Without a comparison there is no limit.
451. K A search rejects the whole trip if any segment exceeds the l
452. K It does not try a more expensive trip or a blueprint alterna
453. K A caller that allows new crossovers can still try them.
454. K Saved routes keep their paths until routed again.
455. K **Long detours** (`TrackApi::line_detours`).
456. K A line has a detour when its trains go much farther between 
457. K Count the distance trains really go.
458. K The shorter way has to be track they may run on in that dire
459. K It is not a detour if the longer way is quicker, or if a way
460. K Skip broken lines and one-way circles.
461. K Mark a junction only if allowing a track change there lets t
462. K After an edit, a line with a detour is routed again when the
463. K **Crossover offers** (`wasm/crossovers.rs`, `wasm/detour.rs`
464. K With `Auto-build crossovers` on, every edit of a line (its s
465. K With it off, a stop goes where trains reach it on existing t
466. K New crossovers lead onto unbuilt track only where no way ove
467. K With it off, a click that adds a platform at a line's end of
468. K While the platform is in the list, those crossovers count as
469. K Where a crossover was deleted since, the click that needs it
470. K The price shown is what you pay for the new blueprint, junct
471. K Track edits lay a mid-run crossover only for a line that can
472. K Drawing track that connects a broken line's stops and waypoi
473. CUT **Old crossovers** (design notes/T-334.md; gone with T-3974): the tool that made two diagonals between two parallel tracks (edge flag 32, a flag the game no longer writes) is removed, and so is `EdgeData.crossover`.
   -> in code (track/save.rs OLD_CROSSOVER_KMH, track/save/decode.rs, Network::loaded_crossovers); history
474. CUT A save that holds them loads each diagonal as a plain piece of its own track count with a 50 km/h piece limit (`save::OLD_CROSSOVER_KMH`), left out of the legacy bundle search (`Network::loaded_crossovers`, cleared after it), so its trains run as before.
   -> in code (track/save.rs OLD_CROSSOVER_KMH, track/save/decode.rs, Network::loaded_crossovers); history
475. CUT The pieces are priced, built, removed and kept as any other track (nothing is paired any more); a crossing between the two diagonals is an ordinary flat crossing.
   -> in code (track/save.rs OLD_CROSSOVER_KMH, track/save/decode.rs, Network::loaded_crossovers); history

##### Junctions and flyovers

476. K **Junctions**: with the ramp switch off, a new junction is b
477. K **Flyovers** (`wasm/flyover.rs`): with the ramp switch on, a
478. K Mid-way branches/merges involving 3+ track bundles stay flat
479. K The route's first stretch, as drawn, J to **J3** (a new node
480. K The other direction gets a **crossing leg**, one-way single 
481. K **Where the route ends a level or more from the main**, both
482. K The route's ramp moves toward J onto the plain leg: it start
483. K Of a ramp of more levels only the first moves; the rest stay
484. K Where that doesn't fit, or the route is laid as several piec
485. K Into J3 the crossing leg runs along the route, 12 m from the
486. K On a high-speed route both legs are one-way single high-spee
487. K Its ramps follow the track tool's grade rule (`ramp_for` at 
488. K **Flyover speed** (the track bar's Advanced row, 80 km/h by 
489. K J3 is the first point 150 m or more out along the route (and
490. K The route at J3 may leave the main at anything from 80 degre
491. K Curves are as wide as their legs hold up to the target max s
492. CUT Measured on a route drawn as one curve at 160 km/h: a 30-degree branch takes about 519 m of the main at 80 km/h (424 m as tight as it goes, 1.45 km at 100), a 60-degree one 842 m at 80 (392 m tight; over 80 does not fit); a branch at 3 to 12 degrees 477-889 m at 80 km/h.
   -> measurement -> notes/T-7697.md
493. K Which direction crosses comes from the running side: the mov
494. K At J and J3 every move then merges or diverges, so no crossi
495. K Each leg is set one way and joins, at J and at J3, the track
496. K The legs are ordinary track, priced as such; J3 is a junctio
497. K The leg is drawn in the preview after a gap (`preview_route`
498. K **No room:** the junction stays flat and the drawing tag say
499. K A route the checks refuse anyway gets no note; single, quad 
500. K Each end of a route that makes a junction gets its own flyov
501. K The junction inspector's flyover flag stays as the fix for a
502. K **Branching from a station** (`branch_end` in `wasm/draw.rs`
503. K A branch from a through station's node or inside its reach (
504. K The move follows the clicked track through its joins, includ
505. K If the clicked track ends before the next station, the strok
506. K Drawing back over a loose track at a joint with other pieces
507. K A platform needs 5 m (`PLAT_TURNOUT_CLEAR`), and a track wit
508. K The new flat junction goes on the side the route's next poin
509. K A plain joint within 8 m of that point takes the junction; a
510. K A click that names no single track (a station's marker) star
511. K A station at the end of its track is extended from its node 
512. K Drawn back toward its approach from either its node or its p
513. K Refused only where another station's platform is in the way 
514. K (Gap: a platform split over a fork still refuses a branch dr
515. K The junction takes the track's level there and the branch ra
516. K On an old two-pair quad only the pair clicked branches; high
517. K It is part of the route edit, so the ghost, the click, the r

#### Water, bridges and ramps

518. K **Ground track crosses up to 100 m of unbroken water** measu
519. K Both water limits count through a junction only to the oppos
520. K A planned junction counts from its position on the host trac
521. K The drawing counts gaps of one sample (12.5 m) or less as wa
522. K The mask misses some water at each bank, so 90 m counted sta
523. K Validation of laid track keeps the 100 m limit plus two samp
524. K A finished drawing is refused wherever it lies low over more
525. K A bridge with no room refuses nothing by itself.
526. K The whole crossing counts even when only part of it lies low
527. K Street tram track has no such limit because the street has i
528. K Off-street tram track, including street tram track reshaped 
529. K At ground level a station's middle must be dry on every kind
530. K Its platforms must also stay clear of water of any length ex
531. K Water adds 2.5 to ordinary double track's multiplier even at
532. K The mask is 25 m pixels in the city pack; water narrower tha
533. K A point counts as water where the 0/1 values of the four cel
534. K A 50 m channel keeps a band about 35 m wide, which the sampl
535. K The world's coarse mask is read by its cell, without this.
536. K Outside every pack's mask the world's coarse mask decides (z
537. K Ground level means within half a level (4 m) of the ground, 
538. K Flat track at a fraction below a whole level also counts as 
539. K **A bridge by itself** (`track/bridge.rs`): a route drawn at
540. K The ramp up (the route's length, "Levels": 200 m at 160, 400
541. K Everything else stays level 0.
542. K Crossings less than two ramps and their shores apart (429 m 
543. K The shape is unchanged and gets no corners: the ramps are st
544. K An old two-pair quad bridges each pair on its own.
545. K One edit and one undo step; the preview (`preview_route`) an
546. K Another level is left as drawn.
547. K A new end (a free click, not track already there) over water
548. K A segment drawn at ground level from or to an end already at
549. K A segment from or to a dead end of blueprint track at ground
550. K ; if lifting fails the checks, the dead end stays at ground 
551. K With no room even at the floor (water within `floor` + 25 m 
552. K **Ramping over track** (`wasm/bridges.rs` `shaped`, `bridge:
553. K It is the bridge above with the crossings as the stretches t
554. K When the ends are one level apart, straight and curved route
555. K Extra level changes you select while drawing stay.
556. K A crossing with a station within 400 m of it (any track's) i
557. K At level 0 going up the water is bridged in the same pass.
558. K With both ends on the same level, a new end with no room for
559. K With ends one level apart on land, a straight or curved rout
560. K The route tries the preferred way, then the other, then a fl
561. K An old two-pair quad's express pair ramps on its own the sam
562. K The drawing tool sends the switch with each route (`ramp`); 
563. K The preview and the edit share the code.
564. K With the switch on, new junctions on double track are also l

#### Stations

565. K **Stations** are nodes on a route, platform length 60-400 m 
566. K Through a station the platform is centred on the node; at a 
567. K At the end of a running line where blueprint track lies unde
568. K Track drawn on from a dead-end station leaves the platform w
569. K **Track removal** (`TrackApi::plan_removal`) follows one uni
570. K Past a joint 1 m or more from the platform (`PLATFORM_CLEAR_
571. K Where every track goes, a ramp less than 1 m from the cut go
572. K With only some of the tracks removed the ramp stays, and the
573. K A removal is refused with `StationTrack` only when nothing w
574. K Removing a selection (`TrackApi::delete_pick`) also removes 
575. K The map draws it there, at its true length and bent as the t
576. K Platform length caps train length (20 m cars).
577. K Platform tracks = the route's tracks, unless the station is 
578. K Riders change between stations up to 300 m apart on foot, an
579. K Stations whose platforms come within 50 m form a station com
580. K The player can also take apart stations the distance rules j
581. K Removing a passage between stations the rule joins keeps the
582. K An edit that takes a pair out of joining range (a move) lets
583. K A station removed takes its passages and pairs with it, insi
584. K Riders change between any two stations of a complex on foot,
585. K A bus stop takes no passage (its stops place themselves agai
586. K A **station building** joins stations too (below).
587. K **Station templates** (notes/T-3963.md; `TrackApi::add_stati
588. K On single and double track (each pair of an old two-pair qua
589. K Each new loop end bends within that run-out at or above the 
590. K On constructed track the second track waits in the blueprint
591. K A loop is a piece of double track no longer than the longest
592. K Loops and stub turns count tracks joined at either end (`Net
593. K If none are joined, all count.
594. K Adding a loose track beside a connected one leaves the loop,
595. K A platform lengthened past its loop extends the loop into th
596. K The platform switch to both tracks on single track lays it t
597. K A saved station with its loop only drawn (from before) has i
598. K All the pieces of such a station are doubled in one edit (`l
599. K In a save a 0.4 build wrote (`Network::legacy_04`), a statio
600. K Where a loop cannot be laid (a cut on a ramp, or a line that
601. K An island on standalone single track (`lanes.len() == 1`, no
602. K On standalone one-way single track every template places one
603. K For all track counts and parallel bundles, `lane_window` pic
604. K The pointer is read where it is, against the tracks as drawn
605. K Platforms are stored flat per track and keep their tracks th
606. K A placement aligned within 12% of platform length (`STATION_
607. K On a constructed station those added platforms land as bluep
608. K The ghost previews the tracks along the platform, each with 
609. K Tracks that part (a Y) get a box each, along the line the bu
610. K **Across pieces** (`wasm/across.rs`): the tracks side by sid
611. K Parallel pieces in one bundle stay together however far the 
612. K A click's window (`lanes_at`) stays within the unbroken run 
613. K The window runs left to right in the clicked piece's directi
614. K A window covering another piece puts one anchor on each cove
615. K Each new platform joins the station beside its own track, el
616. K Legs beside two different stations join one each, with no is
617. K A covered piece with a station aligned within 12% of platfor
618. K A window wholly on the clicked piece is placed on it as abov
619. K **Joined island platforms and tapering wedges** (notes/T-516
620. K Hovering **Island platform** between two tracks, joined in a
621. K Within 2 m of a single track's centre line it looks both way
622. K Near a track end the platform slides back onto the track.
623. K A gap under 8 m refuses with `NoRoomToSpread`; a single trac
624. K Placing a **Side**, **Outer** or **Single** station facing a
625. K `Join to station` (`join_station`) also joins facing side-pl
626. K Neither tracks nor diverging legs shift for a joined island,
627. K Derived island stretches render as a fused tapered/curved bo
628. K **Copy layout** (`wasm/layout.rs`; the station panel's butto
629. K A station by its node's axis reads as Single for one platfor
630. K **Platforms take room** (notes/T-3976.md; `Network::station_
631. K The template sets the faces over its whole window: Side plat
632. K A face between two tracks stands on a 6 m strip where the tr
633. K Tracks already 8 m or more apart stay put, and a laid platfo
634. K A strip at the middle pushes half each way.
635. K Moving outward, each gap needs 4 m plus its strip (6 m, or 4
636. K Any spare room above 10 m absorbs the inner track's movement
637. K Side-by-side faced stations on adjacent parallel pieces whos
638. K So an island on a double moves both tracks 3 m and side plat
639. K A moved track is moved along the platforms, with an S at eac
640. K An S runs on through a plain joint where its track carries o
641. K New track off a station's curve starts on the drawn rail and
642. K Where the new track already holds the shift, the station's c
643. K Later edits to that station ease only the new track's end on
644. K Where such an edit moves a joint between two pieces of two o
645. K You can draw track up or down straight from a station's end,
646. K The station's tracks come back together on the ramp or after
647. K Only the platforms have to be level.
648. K The S keeps 5 m (`SPREAD_CLEAR_M`; 20 m on pre-`LSS1` loads)
649. K Where tracks part or continue as a narrower bundle before th
650. K Other bundles follow the normal S through the joint.
651. K Before a hard obstacle the hold applies only if the full S s
652. K Facing stations measure from the platforms so their pushes m
653. K Otherwise each uses at most one full S length.
654. K A loose outer track stays open if it ends alongside a held i
655. K Drawing another track leaves an existing station push on a s
656. K A platform edit works out the spread for both tracks again.
657. K Short of that room an S is shorter, laid for the speed its l
658. K Platform edits are refused (`NoRoomToSpread`) where a moved 
659. K Platforms from before faces, and those `add_station` places,
660. K Only unfaced stations marked on loading an older save offer 
661. K Each station's spread is worked out and stored once when pla
662. K Only player station/platform edits may recompute spreads or 
663. K A crossover or other single joined onto one track of a wider
664. K A station edit that moves that track eases the single's end 
665. K A station pays for the tracks it moves over the platforms an
666. K On each piece, the longest moved track costs 0.6 of the doub
667. K Each other moved track costs 0.4 of that rate for its own mo
668. K Road crossings are paid once with the piece.
669. K An S extending past a joint uses each piece's rate for the p
670. K Built value counts only the moved tracks already constructed
671. K The quote is the difference between the completed spread and
672. K Trains run moved tracks at the piece's length, held to each 
673. K The map draws it from `TrackApi::spreads`.
674. K **What an edge is for** (notes/T-3977.md; `face_use`, `Track
675. K A track with an edge on each side is the Spanish solution (o
676. K The station panel's picture sets both (ui-inspectors.md "Sta
677. K Riders follow the edges as the panel shows them: nobody boar
678. K Platforms from before faces on a piece (except single-track 
679. K **Held until Construct** (notes/T-4829.md; `face_plan`): on 
680. K The edit is undoable and costs nothing; setting the sides ba
681. K The station is in the blueprint meanwhile (Construct All, it
682. K The room check reads both.
683. K On a station still in the blueprint a change takes effect im
684. K In that case the platform sides wait for Construct.
685. K Whenever a held change moves track (on a built or unbuilt st
686. K A blueprint platform added to a constructed station whose ro
687. K **One-track stations** (notes/T-3332.md; `StationData::one`,
688. K On double track (each pair of an old two-pair quad) the plat
689. K A line through it both ways stops the way it can; a line end
690. K Removing or moving a station platform with stopping lines su
691. K The half dots and chevrons show the way (`line_stop_ways`).
692. K Stored as the way along a fixed axis (`one_for_travel`: 1 ea
693. K It is drawn as every one-platform station is: one box over i
694. K On two-way single track it is a stop where trains cannot pas
695. K Placed only on track running through, the same tracks both s
696. K Priced as a single-track station; switching a built one to b
697. K A one-track station has no terminal, and has passing tracks 
698. K Single track rebuilt double makes it an ordinary station; do
699. K Demand: a pass boards, alights and changes nobody (`span` -1
700. K A station of the same complex on the other way's track makes
701. K **Station buildings** (`track/building.rs`, `wasm/buildings.
702. K Its members are every station whose platform touches it, at 
703. K Worked out again whenever stations or outlines change, never
704. K US$2,000 a m² of floor, paid at once, upkeep as a station up
705. K Not in the undo history (`Network::buildings`, saved in a tr
706. K Refused (`Building*` issues): fewer than 3 or more than 200 
707. K Over water and other track is fine.
708. K A station removed leaves its building standing, empty.
709. K The clock worker's edit ops `addBuilding`, `reshapeBuilding`
710. K The tool and panel: ui-inspectors.md "Station buildings".

#### Station upgrades

711. K **Station upgrades** (`track/upgrades.rs`, notes/T-1281.md),
712. K Saved as bits 4 to 7 of the station's node flags (old reader
713. K Upkeep: each constructed upgrade, passage and station buildi
714. K The buy buttons' hovers give it under the price ("Upkeep $5k
715. K **Terminal** (turnback sidings): a train turning at a line's
716. K A train reversing partway keeps to one platform, terminal or
717. K The map draws no sidings and no train past the platform; it 
718. K **Passing tracks** (`track/passing.rs`, notes/T-3972.md): th
719. K At any station on two or more tracks or on one-way single tr
720. K Passing tracks cross plain joints and crossovers and seek th
721. K At a loose end they run to the end without needing room to m
722. K Within the platform's clearance (`platform_clear`) they foll
723. K The edit is refused where a track starts or ends beside the 
724. K Past that clearance, a branch or change in track count, kind
725. K Where several pieces meet across the end, a crossover counte
726. K Without that room they end at the last crossover or plain jo
727. K With none, nothing is laid: `TrackApi::passing_cost` gives `
728. K When a platform, slope at the cut or short last piece blocks
729. K Around outward-facing platforms the search keeps the longest
730. K Cuts keep 1 m clear of other platforms except at the minimum
731. K If the minimum fails, the passing tracks can end at the last
732. K The button lays one more track each way outside the outermos
733. K On constructed track the new tracks wait in the blueprint fo
734. K Nothing is marked: overtakes read the tracks the lines take.
735. K A slower train's stop is a passing point only where it arriv
736. K A move that lands farther across a node than the straightest
737. K A passing track has another track the same way beside it, pa
738. K A change to built track or station platforms sorts the runni
739. K Changing a running line's stops, platform choices, route or 
740. K Planning never sorts.
741. K Cutting a piece or joining two is no change of track.
742. K If a new line runs as soon as it is drawn, the same edit can
743. K If the new line needs its own crossovers, the earlier stop m
744. K Construct clears undo, so Ctrl+Z cannot reverse that move.
745. K Where all lines end, nothing overtakes and the platforms sta
746. K Elsewhere a lone stop takes the passing track.
747. K Where speeds differ, slower lines move to the passing track 
748. K Then the fastest takes the platform nearest that track which
749. K A list with the passing track in it holds no platform.
750. K Slower lines that made room for a fastest line go back in if
751. K Lines ending here rank last, and lines running through rank 
752. K Next come fewest stops per km on the way out (within 10% cou
753. K Equal lines keep their platforms if all tie.
754. K Only automatic stops without a platform list can move.
755. K Each run must pass the same stations in order and change len
756. K The first search holds every platform.
757. K If it fails, a second search may meet only some targets, pro
758. K A waypoint that keeps one stop on its track leaves the other
759. K An edit or hover sorts only the stations it changed: on a li
760. K Where a line left (deleted, shortened, routed elsewhere, sto
761. K A line that doesn't run doesn't count.
762. K Older saves sort all built passing stations once on load, af
763. K The map's `trainGuard` keys occupancy by track so trains on 
764. K Old saves' `PASSING` bit is cleared on load and laid free as
765. K The save update card names stations that lost their passing 
766. K A tram stop has the terminal too, at the tram kind's level t
767. K **Park and ride**: a ride to or from the station costs 10 pe
768. CUT Drawn as a car park beside the complex (below).
   -> kept; points to ui-map.md
769. K **Waiting room**: a wait for a train there counts at 0.8 of 
770. K Drawn on one box of the complex as an annex as deep as the b
771. K **Shared by a complex** (notes/T-1528.md): each stays a bit 
772. K The complex view builds park and ride or the waiting room at
773. K However many of a complex's stations have one, it is drawn o
774. CUT **How they are drawn** (`map/facilityPlace.ts`, placed in the clock worker): from zoom 14.
   -> moved to ui-map.md "Platforms and station buildings"
775. CUT The waiting room joins one box's side at its middle, one outline and one white round box and annex: of the stations with one and both sides of each, the spot with the fewest other platforms, tracks, car parks and the name label's patch nearby, else outside the platform's bend; a station with one platform (a one way station, a single-track station with no passing loop) has it on the platform's side, joined to its bar.
   -> moved to ui-map.md "Platforms and station buildings"
776. CUT The car park is a lot of its own outside the boxes (`map/parkingLots.ts`), drawn under the track and stations, true to size: a 6 m aisle with a row of 2.5 by 5 m spaces either side (a bay, 16 m), one bay for each station with park and ride up to three, as long as the longest such platform within 80-300 m, rounded to whole spaces, along a platform of the complex.
   -> moved to ui-map.md "Platforms and station buildings"
777. CUT Its spot is the first found, nearest first (near edge 20, 30, 42, 56 or 72 m from the platform's centre line, past a box drawn at zoom 14; along that platform's middle, then a quarter and a half of it either way; each platform of the complex, those with park and ride first; the side away from the name label first) that comes within 18 m of no platform's centre line, 6 m of no track and 4 m of no waiting room or other lot, and misses the label's patch (below the complex for an east-west platform, to its right otherwise, as the names are placed); failing that one bay, then 0.6 of the length (at least 60 m); failing all, the spot with the least in the way.
   -> moved to ui-map.md "Platforms and station buildings"
778. CUT The surface and its lines are a little off the land's colour (`lot`, `lotLine` in shadeTable.ts); the spaces' lines fade in once they are 2.5-4.5 px apart (about zoom 16).
   -> moved to ui-map.md "Platforms and station buildings"
779. CUT Its hover names park and ride, the station and how many stations share it, and a click selects that station's complex.
   -> moved to ui-map.md "Platforms and station buildings"
780. CUT A terminal's hover is on its buffer stop: a dark bar only at the end of its platform where the track ends (a station with one track leaving it, flag 512); a terminal with track on both sides has none.
   -> moved to ui-map.md "Platforms and station buildings"
781. CUT Station flags 32 (the room drawn on this box), 64 (its side), 128 (park and ride), 256 and 512.
   -> moved to ui-map.md "Platforms and station buildings"
782. K **Passage**: the link above, priced US$10M plus US$90M a km 

#### Train length

783. K **Train length** (`TrackApi::set_line_cars`, `build_line` in
784. K ; headways the player made the default in the schedule windo
785. K Train, Metro and Intercity are choices on a single mode and 
786. K A platform later shortened below it caps the trains while th
787. K Riders a train holds (160 a car at its rated load, 100%, and
788. K One undoable edit, buying any cars it needs as other fleet g

### 6.2 Capacity and junctions

789. K **The graph.** Nodes (end, junction, station; the kind follo
790. K **Flat crossings are not nodes**: where two edges cross at t
791. K Each rail intersection confirms the nearest eligible centre-
792. K Both must be at least 25 m from a shared node and less than 
793. K A flat crossing within 1 m of a platform is refused whicheve
794. K A flat crossing costs money and loads capacity, but splits n
795. K Track a full level (8 m) or more apart passes freely; nearer
796. K A refusal is at a ramp: one passing track less than a level 
797. K .
798. K The one crossing left to its junction instead is a branch's 
799. K **Tracks** (T-3444 stage 3a1, `compile.rs`): an edge stays o
800. K It holds its tracks as records (`tracks.rs`): 1 to 16, each 
801. K **Connections**: each track end has an id of its own (`Track
802. K Every edit stores the pairs of the track it lays (R9, `lay_j
803. K **Drawing** (`end_join`, R66) chooses the rails at each end 
804. K The curve aims halfway between the outermost joined rails in
805. K The preview rings and saved pairs use that same choice.
806. K `pair_route_ends` resolves the track ids after a trial cut, 
807. K The game saves pairs at a split (its halves carry on slot to
808. K Onto a 2+ piece across, each drawn track pairs with the sing
809. K The drawn tracks sit toward the side the route leaves to (a 
810. K When a 2+ track route splits a wider piece with a picked adj
811. K **At a picked end** (`Network::clicked_ends`, `end_pick`), c
812. K At a joined track, the selection stays on its piece if it fi
813. K A loose track takes only adjacent loose ends, including thos
814. K The second slot breaks ties, then the direction of the bend,
815. K Extra tracks fan onto the nearest selected end.
816. K A plain extension using every track of the only piece keeps 
817. K **Without a pick**, at a tangent X each drawn track pairs pe
818. K When the tracks across several pieces add up to the drawn co
819. K Two singles sharing a point still each take both tracks of a
820. K Into a single wider piece, `Network::bundle_pick` prefers ad
821. K For explicit pairs, `bundle_ends` links each drawn track (`J
822. K Picked tracks are always side by side and keep the route one
823. K A crossover's single, which lies on the track it is linked o
824. K **From a narrower end without an explicit selection** (`Netw
825. K So 4 tracks from a double's end come out A A B B (B B A A in
826. K A drawn piece of 2+ tracks meeting a piece of the same count
827. K A body level 7 link becomes ids and a pair on load.
828. K **Partners** follow one rule whenever tracks are laid or way
829. K A line's path names a track by its key, and routing runs ove
830. K At a plain joint (two pieces end to end), tracks can fan int
831. K Joins stay in order across the node whatever ways the tracks
832. K Every joint stores its track-end ids and pairs when track is
833. K Edits and `mend_one` use `lay_joins` to store each new pair 
834. K Each new pair between multi-track pieces is stored with the 
835. K If a rail cannot reach a second partner, only the pair it me
836. K At the end of `lay_joins`, each end still without a pair, ha
837. K On load or paste below `STORED_JOINS_LEVEL`, `settle_old_joi
838. CUT Deleting or adding a track changes no other track's joins and never shifts or merges placed tracks.
   -> in track-rules.md R13 (joins survive track additions and deletions), R3 (placed rails stay)
839. K A new track laid beside placed tracks first joins a new trac
840. K Only after these pairs are made across the whole node can re
841. K Passing tracks take the joins of the track beside them, cros
842. K Before a fan they merge on the approach where there is room 
843. K Legacy passing stations use Auto until the batch is complete
844. K Load keeps one-to-one hand links, crossover hosts included.
845. K A save below `MEETING_JOINS_LEVEL` then has each join betwee
846. K Below `MET_PAIRS_LEVEL`, load then adds any missing pairs fo
847. K Between multi-track pieces of different widths, a fresh cut 
848. K A new narrower piece takes only the matching tracks of a pla
849. K A new wider piece can fan into a narrower piece.
850. K Storing a join creates no turning place.
851. K A stub turn through a single uses a crossover, a direction-c
852. K Widening a single at a junction also keeps its fan when both
853. K Where counts differ and the wider piece carries on, the narr
854. K A station on a track end or a joint is stored on its home pi
855. K Its pieces may differ in count: a train on the other piece s
856. K Only a station with no track goes by its node's axis, and an
857. K A station whose platforms name their tracks (on its home pie
858. K A station is a record with an id of its own (`StationId`) an
859. K Join to station (`join_station`) puts every stop node of one
860. K Make a separate station (`separate_station`) gives one stop 
861. K Upkeep and prices stay per stop node, each with its own plat
862. K An edit of a shared field through one stop node goes to ever
863. K The save lists the stop nodes after a station's first in `LS
864. K A stop node holds any number of platform edges, each on one 
865. K A one-track station is a single platform (for by-track stati
866. K An anchor is a node with no ports at its platforms' middle, 
867. K The station tool places one inside a piece (`add_station` ki
868. K A split of its piece moves the anchors past it to the far ha
869. K Such a relay keeps the push of every track the station alrea
870. K A track the edit adds is set beside its kept neighbour with 
871. K Removing one makes the two parts either side one again on ev
872. K Dragged alone, an anchor slides along its piece to the neare
873. K An edit that would leave a platform off its piece's tracks i
874. K A path entry names a **part** of its track: part k is the st
875. K At a cut a train runs straight on into the next part of its 
876. K `TrackRemap` (`world/remap.rs`) writes a path in parts at a 
877. K The app is sent a path's parts run in a row as one entry.
878. K An old save's station node that joins two pieces becomes an 
879. CUT A node stays a node at a track end (on its home piece) or a junction, beside unlike pieces (another bundle, tracks, way, limit or built state, a piece or track in the blueprint, ways of their own), where the joint must stay a corner, where the joined piece's upkeep rate (its dearest structure) would not be the two pieces', within a platform of another station, on single track with a passing loop, at a station with a platform past its two, and where a line turns back, closes its loop, has a one-way stop the player set, or would break from the merge (keeping only the stations on that line as nodes); neighbours join in rounds.
   -> in code (track/legacy.rs enum Unmerged and station_merge_within; track/world/load.rs merge_old_stations)
880. K Only the save decides: water, terrain and roads are not read
881. K Every line keeps the rates by slot it was loaded with.
882. K Saves at level 47 or lower (`save::OLD_NODE_STATIONS`) are m
883. K A real network's start loads at its pack's header level like
884. K Its stations are already merged when the pack is built or re
885. K Each hop after a line's first leaves by the moves and turns 
886. K The compile gives each track an id of its own, kept while th
887. K `(edge, direction)` is the segment in SPEC 2.1's keyframes; 
888. K At a node, every edge end leaves along the node's heading or
889. K That heading, the node's **axis**, is the mean line of where
890. K A station stored on its home piece (`Where::End`) instead po
891. K Everything that goes "by its node's axis" (a stop's side at 
892. K In rank order on each side, piece ends share a place while e
893. K Ends sharing a place use their drawn offsets, including prof
894. K A piece end alone keeps its stored offsets so tracks easing 
895. K The next group starts 4 m beyond the previous group's outerm
896. K A crossover or tail merge takes no place in that order and l
897. K These places join tracks and pick the straightest way on.
898. K **What crosses goes by the ends' order, worked out for each 
899. K Where they start apart (no rail of one within 2 m of a rail 
900. K Where they share a start, the places above decide, except wh
901. K Coming together at a node both pieces end at is no crossing,
902. K A crossover's end lies on its linked track here too.
903. K The node's **moves**, compiled on every edit with its ports,
904. K Routing, a line's check, the badge, junction capacity and th
905. K Each track has a **partner**, the track a return run uses: o
906. K Apart from the moves, the compile makes the node's **turn mo
907. K A line's path turns back (arrives and leaves on the same sid
908. K In a **junction**, two moves conflict when their paths cross
909. K A plain double-track Y has one crossing pair.
910. K Single track joined to the double's track beside it and runn
911. K Running both ways, it reaches both tracks whichever it is jo
912. K One-way single track that no train can use (pieces pointing 
913. K A **flyover** removes it: real one-way legs that send the cr
914. K The map's flat-junction badge marks a junction only where tw
915. K A **flat crossing** makes every move on one route conflict w
916. K A junction's crossing moves are the same.
917. K A **tram or a bus on a busway** runs on sight and gives way 
918. K Monorail yields to no one.
919. K Where rail and monorail cross, each counts against the other
920. K Where a tram or bus gives way, only its route has a crossing
921. K Each tram or bus pass takes 45 s, each train pass 120 s and 
922. K For example, a tram crossing rail has room for `(3600 - 120 
923. K Tram passes never count against the train's capacity, delay 
924. K On the map a train never waits for a tram there and a tram w
925. K A node where only two edge ends carry running lines is plain

#### Resources and utilisation

926. K **Resources and utilisation.** Everything shared has an occu
927. K track section (a run with the same set of lines, on through 
928. K Tram track (both kinds) holds 60 s + v / 0.6 (41 an hour at 
929. K single-track section between passing points (every station w
930. K platform track: each train holds the platform track it arriv
931. K A single-track platform shares both directions.
932. K A one-track station on double track has the platform on its 
933. K A train held for a platform it does not stop at (or a juncti
934. K turning at a station (Anita 2026-11-10: a dead end and a thr
935. K E7's whole-station pool (`capacity::turn_places`) is 1 at a 
936. K Each turn carries its own platform set (E30, T-7000/T-7005):
937. K Clicks on the platforms set the list (R93); without one it u
938. K A new end, and an automatic one whose station gets a termina
939. K `Network::turn_ways` finds the ways: from the platform outwa
940. K A crossover the player placed counts like any other.
941. K `build_nodes` builds one turning resource for the whole stat
942. K Thus picked ends, terminals missing a scissors leg, non-term
943. K Each platform track on a multi-track station adds its own pl
944. K Everything a turn takes at its station lives in these Turnin
945. K **Turning on another line's platform track**: where another 
946. K Through trains do not load the turn and are never limited by
947. K Turning on a track of its own (a bay, pocket or stub no thro
948. K A track end with no station has one place.
949. K Unused blueprint extensions add no active platform capacity.
950. K A station's turning is wire kind 3, so the hint is "build a 
951. K Where all trains turn beyond the station, on no more platfor
952. K **Why an end uses one platform**: `Network::end_turn` gives 
953. K At a Terminal, a missing leg of its crossover that has no sp
954. K A turning resource on one platform carries the reason its tu
955. K The turning dot, the platform buttons' hover (no Terminal), 
956. K Before the click, the Terminal hover gives the same warning 
957. K **Build at ends** previews both ends together and names each
958. K The hover and the notice stay silent where a line ending the
959. K **A reversal partway turns on its arrival platform track**: 
960. K No track section joins across the turn; the stretch a switch
961. K A line's own trains at the turn and on that stretch are one 
962. K The map's reversal icon shows only where the turn limits its
963. K a loop line: a circle's first stop is a stop on the way arou
964. K A balloon's first stop turns as any line's end.
965. K The loop itself is plain track, so a balloon has no turnback
966. K A loop that one-way track takes round only one way runs one 
967. K junction move, with the moves it crosses; flat crossing, all

#### Delay and slower trains

968. K **Delay per train** (seconds), Kingman's queueing formula wi
969. K mix = 1 - sum over (line, direction) streams of (share of tr
970. K W = 0.2 x mix x s x rho / (1 - rho) rho <= 0.9; straight-lin
971. K One line alone has no queueing delay (its trains are evenly 
972. K On two-way single track that holds for both its directions t
973. K The lie: a real pair of trains also waits at the meeting sta
974. K Different lines on one stretch still queue.
975. K A 90 s junction shared by two equal lines: 27 s at 75%, 81 s
976. K **Behind slower trains** (notes/T-1900.md N1; Anita 2026-11-
977. K A faster line on a stretch of track it shares with a slower 
978. K A shared stretch is a run of path entries both lines take on
979. K Lines on different tracks of a multi-track piece share no tr
980. K Over the stretch the slower line takes `D` longer than the f
981. K **Timetabled together** (notes/T-2413.md): behind one slower
982. K That one closes the gap `H - 2s` to the slower train ahead b
983. CUT So a fast line catches a slow one only when it gains more than the gap: 180 km of high-speed track with ordinary trains at all seven stations every 30 min and high-speed ones at three every 30 min, the high-speed train loses 11.7 min of the 36.9 it would gain; every 10 min each, 31.7 min (each besides the queue on the shared track, a minute or two).
   -> worked figures (measurement) -> notes/T-7697.md
984. K Two lines that differ by less than 30 s (`FOLLOW_TIMED_MIN_S
985. K **Behind several slower lines** on one stretch, where no pha
986. K A high-speed train behind ordinary trains on high-speed trac
987. K Stretches of one direction with different slower lines that 
988. K The loss is a hold like the others, so it is in round trips,
989. K It is run off as slower running over the whole stretch: one 
990. K A loss too big even at 0.5 m/s (`FOLLOW_CRAWL_MIN_V`) waits 
991. K Behind the one slower line it is timetabled with, the drawn 
992. K A train loses at most the averaged loss plus its stand at th
993. CUT On t1965's track (8 km, a station a km, one train each): own losses 6-154 s a run against 35 averaged.
   -> measurement -> notes/T-7697.md
994. K Elsewhere the faster train closes on the one ahead while tha
995. CUT Worked example (20 km, a station every km, 10 locals an hour, 6 expresses from the second station to the end, double track, `express_behind_local_takes_about_its_time`): the local takes 33.4 min one way, the express 8.0 min free and 29.5 min behind it.
   -> measurement -> notes/T-7697.md; in code (capacity/tests.rs express_behind_local_takes_about_its_time, seven_express_and_local_on_one_double_track)
996. CUT An express and a local on one double track every 3 minutes each, as New York's 7 runs (16 km, a station every 800 m, the express at every fourth, `seven_express_and_local_on_one_double_track`): the express loses more than all of its 16.7 minute gain behind the local, and the track is 142% full.
   -> measurement -> notes/T-7697.md; in code (capacity/tests.rs express_behind_local_takes_about_its_time, seven_express_and_local_on_one_double_track)
997. K A line's following losses are built again whenever any edge 
998. K **Waiting for faster trains** (`track/overtake.rs`, notes/T-
999. K Where the slower run stops at a station with passing tracks 
1000. K A line never passes the station where it ends, wherever its 
1001. K Per demand level, from the two lines' headways and free prof
1002. K The headways are those the timetable runs to (`overtake::pat
1003. K At every place either run stops, each train keeps `s` behind
1004. K A headway over 4 hours is timetabled as 4 hours (`HEADWAY_MA
1005. K The faster line's trains are placed at the one of 24 offsets
1006. K Averaged over the cycle, the slower line's wait at each pass
1007. K The departures placement (6.3) puts the faster line's trains
1008. K These averages are the figures: round trips, trains needed a
1009. K **The drawn timetable is worked out train by train** (T-3346
1010. K Before the first passing point there is nowhere to step asid
1011. K Past the last passing point (`timing::tail_follow`), faster 
1012. K A run keeps at most 255 versions of its timetable per slot (
1013. K A merged version can wait longer at a station than one of it
1014. K Each weekday departure names its version by its place in the
1015. K Weekends of a line's own run the slot's timetable (the versi
1016. K A train whose own version runs longer than the slot's stands
1017. K **Round trips on the trains' own waits** (Anita 2026-11-21; 
1018. K A whole gap moves no departure, so the waits stand: `LineSvc
1019. K For both kinds `line_end_k` is part of the timetable: search
1020. K When a search moves `line_end_k`, `TrackWorld::retime` resol
1021. K A count line's search starts from the round trip and rate it
1022. K Letting count lines that share a merge have this wait would 
1023. K **The floor**: on a count line sharing a merge, on a daily t
1024. K All of them, since a late one alone would overtake the train
1025. K There, a run whose trains on their own versions would on ave
1026. K On any line, a moved train, one whose next departure is move
1027. K A train no move touches keeps its own version.
1028. K The one exception is a train beside a moved one, on a headwa
1029. K Every moved train is checked, one moved earlier too, as `lin
1030. K `line_end_k` is in `timing::cluster_key`, so the second timi
1031. K The lie (DECISIONS 2026-11-19): riders choose, and fleets ar
1032. K When the headways are multiples of each other every slower t
1033. CUT Worked example (180 km of high-speed track, stations every 30 km, high-speed locals at all seven and expresses at three, passing tracks at the five between, `passing_tracks_let_the_express_by`): free, 49.3 and 38.6 min one way; every 10 minutes each, the express loses 8 s to overtakes (9.3 min behind the local without them; 3 min with locals every 30) and the local waits 117 s and 277 s at two stations, 7.7 min more in all; locals every 30 minutes, the express loses nothing and the local 7.1 min.
   -> measurement -> notes/T-7697.md; in code (overtake/tests.rs passing_tracks_let_the_express_by, passing_tracks_on_headway_lines)
1034. CUT Both still pay the queue on track two lines share (about a minute at 12 trains an hour).
   -> measurement -> notes/T-7697.md; in code (overtake/tests.rs passing_tracks_let_the_express_by, passing_tracks_on_headway_lines)
1035. CUT The same with both lines keeping a 10 minute headway (`passing_tracks_on_headway_lines`): the same waits, 12 locals and 9 expresses.
   -> measurement -> notes/T-7697.md; in code (overtake/tests.rs passing_tracks_let_the_express_by, passing_tracks_on_headway_lines)

#### Capacity limits in the clock worker

1036. K **No resource carries more trains than its capacity**: `rho`
1037. K **Full track is first come, first served**.
1038. K A line keeps the trains an hour it ran just before the edit,
1039. K So a new line, one given more trains or one rerouted onto fu
1040. K Nothing extra is saved: the saved rates are each line's plac
1041. K A save with no settled rates starts every line level.
1042. K **Room that shrinks** (a track edit that lowers a limit, exa
1043. K A line cut further somewhere else leaves the rest of its sha
1044. K After the cut, what a line got is its place, so the last tra
1045. K **Lines that start in one edit** (constructed together, or p
1046. K A headway line asks for its headway, even where its whole tr
1047. K **A line whose stops, waypoints, route or run times the edit
1048. K Several share it by the same percent.
1049. K One whose track was only split under it has not moved.
1050. K **A stop clicked off and straight back on** (or on and off, 
1051. K After any edit in between, or a change of the Auto-build cro
1052. K On an exact line a click changes only its own stop.
1053. K **Exact daily timetables** are never cut.
1054. K Track 99.99% full (`FULL_RHO`) has no room.
1055. K **The boxes hold what runs.** After the settle, each row of 
1056. K The last of those may wait at the ends for part of its round
1057. K A row that ran no trains gets its first only where there is 
1058. K A row that ran keeps at least one, however slow, on a load t
1059. K A row over several slots takes its fullest, so it keeps one 
1060. K The weekends do the same on their own rates.
1061. K A line not on full track keeps what is set, and so does a bl
1062. K Changing how a line is set (counts or headways) buys and sel
1063. K **A row the game lowers keeps the number it had** (`Network:
1064. K Nothing goes up by itself: the player puts it back with a bu
1065. K A second cut keeps the first number.
1066. K The row forgets it when the player sets another number or it
1067. K Undo and redo bring it back with the row's number, and undoi
1068. K A number a row was only asked for and never ran isn't kept, 
1069. K A count level held this way counts as settled, so an edit el
1070. K Nor is a line the edit changed that ran nothing at that leve
1071. K The settle's trial step, which finds how round trips answer 
1072. K Every settle, weekdays or weekends, starts by cutting the li
1073. K **Settled in the clock worker before demand runs.** Whole-li
1074. K Delays and derived frequencies feed back until settled, with
1075. K Each level settles on its own (levels share no capacity): a 
1076. K On an edit, a line within 0.0001 trains of its fleet is left
1077. K Sharing counts as it was before the edit too, so removing a 
1078. K An undo or redo is not settled: it puts back every rate, tra
1079. K A bus or ferry line shares no track, so it is stepped exactl
1080. K On edits the step's 1% probe reads each round trip's rise fr
1081. K Below capacity the lines probe upward together so their chan
1082. K A line over its fleet on full track probes downward because 
1083. K The same fill limits the probe and the step.
1084. K If it leaves a line short of its fleet at most 0.01% of grow
1085. K A save carries the settled rates to the bit, so a load witho
1086. K A load that repairs lines settles once, after the last repai
1087. K A save without rates (older ones, or one changed to another 
1088. K A line a save loads at a frequency rather than trains takes 
1089. K The underlying capacity pass is incremental: an edit rebuild
1090. K Each delay is baked into the line's run-time profile per dem
1091. K So trains visibly crawl or queue at a tangle.
1092. K Exception: a delay on a directed double-track section out of
1093. CUT **Shown** on the map as a round dot on every resource at 75% and up, for the demand period in force (its slot's); nothing shows below 75%.
   -> moved to ui-map.md "Capacity dots"
1094. CUT It is a gauge (before it a clock face whose hand was the wait): a white disc with a ring whose colour runs from yellow at 75% through orange at 90% to red at 100%, red when over 100% or full with some line's trains waiting for room (overloaded).
   -> moved to ui-map.md "Capacity dots"
1095. CUT Inside, a three quarter dial and a needle at the utilisation (full scale at 100%, so lower right when full or over).
   -> moved to ui-map.md "Capacity dots"
1096. CUT No number on the dot; the wait is in the hover.
   -> moved to ui-map.md "Capacity dots"
1097. CUT Hovering it shows three lines: what it is and its utilisation ("shared track at 81% of capacity", ">100%" when over), its trains an hour against the most it takes ("20/25 trains per hour"), and the wait per train in the period in force ("Slows trains by 1m21s in the morning peak", at midday, in the evening peak, in the evening, at night; no line without a wait).
   -> moved to ui-map.md "Capacity dots"
1098. K Each resource has a kind the app words by (`Capacity::wire_k
1099. K Its trains wait for it at that node, so its point is the nod
1100. K On a Y two lines run, the way towards the main line is a mer
1101. K A line whose fleet is cut shows an alert under its schedule 
1102. K Only whole trains count: a fleet that runs all but part of a
1103. CUT Dots sit over the network, under station names and the demand views' bubbles.
   -> moved to ui-map.md "Capacity dots"
1104. CUT Like station names, they hide below zoom 12; each sits on its resource's point, and where two would touch the larger delay wins, then the higher utilisation; names never move or hide them ([ui-map.md](ui-map.md) "Station names and capacity tags").
   -> moved to ui-map.md "Capacity dots"
1105. CUT A junction's dot, like the junction itself, opens the junction inspector.
   -> moved to ui-map.md "Capacity dots"
1106. CUT The junction inspector ([ui-building.md](ui-building.md)) lists the junction's moves (from one station or direction to another), with the lines on each, trains an hour at the level in force, the wait per train, which moves each crosses, and the busiest crossing's utilisation.
   -> moved to ui-building.md, junction inspector paragraph
1107. K The line panel's round-trip split, waiting at busy track amo

### 6.3 Trains, lines, schedules


#### Trains and lines

1108. K **Train kinds**: **normal** (top speed 140 km/h) and **high 
1109. K How a type of train runs (top speed, dwell, turnaround, ride
1110. K A line stores no dwell or turnaround: they are its type's ro
1111. K (`Network::stands`), and a save's old ones are read past.
1112. K A line stores its type (`LineData::pick`).
1113. K Each edit that stores the line settles it (`Network::store_t
1114. K Without stops, a type the player picks (`TrainType::PICKS`: 
1115. K A picked type becomes Tram where the line has a route with a
1116. K Else the type stays while any stop can take it, so a tram st
1117. K A search or price for stops a line doesn't have yet takes th
1118. K A line that changes type with more cars than the new one run
1119. K The player picks (`TrackApi.set_line_type`) only on a line t
1120. K A save below `LINE_MODES_LEVEL` gets its lines' types by the
1121. K The line panel's choices are `picksFor` in app/src/game/trai
1122. K Maglev trains reach 600 km/h, accelerate at 1.4 m/s² and sta
1123. K Up to 16 cars carry 100 riders each at rated load and 150 fu
1124. K Maglev track joins only its own kind (R109).
1125. K Its minimum radius is 100 m, with about 25.3 km needed for 6
1126. K Full speed needs 750 m of ramp per level.
1127. K Double track costs US$168.75M a km at ground level and about
1128. K Below ground and for terrain and water it costs 4.5 times re
1129. K A cable's cabins (10 riders) turn onto the other track at ea
1130. K At most 300 an hour run, one every 12 s (`TrainSpec::min_gap
1131. K A normal train carries 150 riders a car (225 packed), and a 
1132. K .
1133. K Each type's row sets its braking rate, its acceleration and 
1134. K At 1.0 trains accelerate at 1.0 m/s² to 60 km/h, 0.5 m/s² to
1135. K The whole train must be under a limit before it may speed up
1136. K The line panel's stop times carry a hover with the top speed
1137. K **A line's speed limit** (Anita 2026-11-10, for realism on m
1138. CUT Saved in the `LSL1` block (count, then line index and km/h), save level 13; old saves load with none.
   -> in code (track/save.rs module comment on that block: layout, and what a save without it loads)
1139. K Bus and ferry lines ignore it.
1140. K Where the limit slows trains, see "Running cost" below for t
1141. K **A piece's speed limit**: any piece of track may carry a li
1142. K Street tram track's top here is tram track's, as it may run 
1143. K It lowers the piece's cap (`Network::v_cap`; the kind's own 
1144. K The track panel's curve and ramp speed limits and the curve 
1145. K A split keeps it on both halves; pieces join under a new sta
1146. CUT Saved in the `LPS1` block (count, then edge index and km/h), save level 20; old saves load with none.
   -> in code (track/save.rs module comment on that block: layout, and what a save without it loads)
1147. K **Lines**: ordered stops, plus the exact path between them s
1148. K Splitting an edge rewrites the paths through it; deleting on
1149. K Removing a station a line stops at takes it out of the line'
1150. CUT The removal itself is never refused for a line (R35).
   -> in track-rules.md R35
1151. K One undo restores both.
1152. K The two pieces left either side of a removed station become 
1153. K A line may pass a station without stopping, and may stop at 
1154. K In the station list, consecutive repeats count once (`distin
1155. K **Per-direction stops and smart allocation** (T-3348 stage 1
1156. CUT Clicking a one-way station adds only that station; click the station on the other track to stop there too.
   -> in this file "Stations on one-way track" ("Clicked alone...")
1157. K A stand-in already stored (from an older save or picked in t
1158. K On a constructed line, a run goes past a stand-in that isn't
1159. K A run has to pass only the stops it makes itself: one only t
1160. K Both runs keep a one-way middle stop where both already stan
1161. K On load of an older save (`stops_on_route`), each run keeps 
1162. K A free click adds a station where the round trip is quickest
1163. CUT Clicking another platform of a station moves the line's stop there (or adds another stop on an unstopped second pass, or when Exact stops has a picked platform).
   -> in track-rules.md R67; this file "Platform stops" (a platform passed without stopping adds a stop)
1164. K Shift-clicking a one-way station adds it when not on the lin
1165. K Ends and stops where trains turn back keep both directions.
1166. K A plain tap takes out the stop at its listed node or another
1167. K A separate one-way leg remains a stop of its own.
1168. K These nodes show as stops.
1169. K Other nodes use the ordinary route tiers.
1170. K A tap on a free node applies the platform click rule (R67) t
1171. K A save from before stored picks gets its stand-ins from the 
1172. K Capacity, boarding, money and the stop ways read each run's 
1173. K Demand follows: the snapshot gives a line's run stations whe
1174. K The map draws the return run's station as a stop of the line
1175. K **Stations on one-way track** (notes/T-3565.md; `track/perdi
1176. K A line stopping at one is served there once a round trip, by
1177. K The cycle router places stations on one-way track in the run
1178. K The other run keeps the stop in its per-stop arrays as a pas
1179. K An edit to the stops, waypoints or one-way stops of a line t
1180. K A new line runs, and so keeps to built track even beside qui
1181. K Its own blueprint crossovers count as built: those it runs o
1182. K For stop edits eligible under R77, `commit_line_in` compares
1183. K The hop table ranks moves near the edit and then across the 
1184. K It can miss a shortcut that needs a new crossover.
1185. K Only a routed improvement greater than 0.001 s wins.
1186. K A refused reorder or one that would stop a running line fall
1187. K Hover previews, station deletion, End the line here and edit
1188. K While you point at a station, the other markers and the stop
1189. K Clicked alone, a station on one-way track is added only for 
1190. CUT Shift-clicking a one-way station on the line in both runs (a stored stand-in or kept detour) drops the stand-in or keeps the quicker run; on the line in one run it is refused (`OneTrackStop`).
   -> in this file "Per-direction stops and smart allocation" ("Shift-clicking a one-way station...")
1191. K Any number may sit on a leg, none on the other included.
1192. K Half dots and the departures board show each one served once
1193. K A line's end at a station on one-way track (`Network::end_on
1194. K A run that goes on round a one-way loop without turning back
1195. K The leaving run's trains still start from that stop, where t
1196. K **One-way stops the player sets** (Anita 2026-11-18, `RunSto
1197. K It is served once a round trip as a station on one-way track
1198. K Its way is the one with the quicker round trip; where both a
1199. K No later edit changes its way: a shift-click changes the cli
1200. K A shift-click on a station on one-way track (`leg_stop`) goe
1201. K A middle stop in both runs always takes the click, a half do
1202. K **A shift-click on an end** (`one_way_end`) serves it one wa
1203. K Its route is picked with no new crossover at a track end par
1204. K If they turn back there, nothing changes and the click says 
1205. K An end they already run straight through (a half dot) is one
1206. K Plain clicks never split a line that can run without it.
1207. K So a stop on each leg of a split single goes in side by side
1208. K On a loop run both ways a one-way stop is in one lap; the lo
1209. K A one-way stop that becomes an end loses the setting.
1210. K Shift-clicked again, it is served both ways, back between th
1211. K Taken out, it loses the setting.
1212. K Saved in the runs (`LRS1`, flag 16; older saves take it from
1213. K The case: legs that split and join again with one leg two-wa
1214. K **Platform stops** (Anita 2026-11-29: "one for each stoppabl
1215. K A through station that can be a one-way stop the player sets
1216. K Off to on: a station not on the line goes in as itself (comp
1217. K On to off: a through station served both ways becomes a one-
1218. K At the line's ends a through station's two are one stop (it 
1219. K T-4773: where a side has two or more platforms (a station on
1220. K A click on another platform of that station moves the visit 
1221. K A platform passed that way without stopping on another pass 
1222. K On an exact line another node also adds a stop (R67).
1223. K The line is routed with its other picks as they are, and, tr
1224. K Where a line turns back, each platform has one circle, on th
1225. K At a Terminal a click adds the platform or takes it off, els
1226. K A list the player clicked, down to one platform, holds the l
1227. K A list the game gave, or a pick without one, leaves the rout
1228. K So a player's list is dropped where the line's way already g
1229. K A normal line's last stop lists the circles of the lit one's
1230. K The side is weighed again on later edits as any one-way stop
1231. K T-5140: in exact stops mode, `by_track` stations offer platf
1232. K **Platform picks** (stage 2b of notes/T-4758.md; `track/plat
1233. K Its stored path wins: after every edit (`apply_runs`), a loa
1234. K A pick steers only a fresh route (a stop edit, a reroute): t
1235. K A stop with no platform yet leans by 1.5 s toward the one fe
1236. K While crossovers are laid, the lean off platforms others run
1237. K A loop's closing hop arrives on the platform it leaves from 
1238. K **Free platforms for a new end** (`pick_free_platforms`): an
1239. K Best first: fewest other lines stopping, turning or passing 
1240. K The first that existing track reaches with at most 60 s more
1241. K The game picks before laying crossovers only if the round tr
1242. K The best two at a terminal that trains get into but lack a w
1243. K With automatic crossovers off, only platforms that already h
1244. K It is an automatic end's list, of one platform too, so later
1245. K Buying a terminal gives an end no one picked the platform be
1246. CUT One router finds and stores both runs (R21).
   -> in track-rules.md R21
1247. K A way change never moves a line silently: the question lists
1248. K **Exact stops** (stage 11a of notes/T-3444-design/04-stops.m
1249. K A stop point is what a run already has: the station it stops
1250. K Switching back keeps the runs but can change the line's ride
1251. K On switching back, an intermediate stop served in only one d
1252. K What exact changes is pinned stop points and Add a stop afte
1253. K No bus or ferry line is exact.
1254. K A copy of an exact line is.
1255. K The line panel switches it and lists the visits (ui-building
1256. K A line holds each stop once, where trains arrive at it, with
1257. K **Every click on an exact line changes one stop**: an open l
1258. K A new stop is priced in every gap of the ring, and next to a
1259. K An end taken off passes to the stop before it, or to a one-w
1260. K Where two stops come to share a pick up or drop off only set
1261. K Where the quickest place can't be built, a click or shift-cl
1262. K **Where none can** (`nearest_runs`), the stop goes in where 
1263. K The ends and the 8 places between stops nearest in a straigh
1264. K A place where the click would be refused (a stop twice at on
1265. K An exception to D4: a station no track joins to the line has
1266. K Where the place taken is a new end, picked on one-way track 
1267. K A way with a route goes first, then one on existing track, t
1268. K With no route either way, or one that can't be laid, it stay
1269. K So too for the end left by a stop taken off, or on an exact 
1270. K The first that can be laid is kept.
1271. K **A rail line that is already stopped**, exact or not, gets 
1272. K The first with a route is taken, and where none has one the 
1273. K Finding out that a place has no route takes longest, so no o
1274. K **Only a line's ends turn its trains**, on any rail line (`t
1275. K An automatic stop of the station there changes places with i
1276. K A stop both laps start at always stays in both, and on a loo
1277. K It stays as it is where the shortest track to the stops befo
1278. K Undo gives the turning end back.
1279. K **The ends are where trains turn around** (R110): each time 
1280. K No stop, order or way changes.
1281. K A line saved with a route that holds keeps its ends on openi
1282. K A click on a circle that shows several numbers takes off the
1283. K Zoomed out, a click on a station adds a stop each way, or on
1284. K On the stem of an end loop run both ways the first lap gets 
1285. K Demand packs two runs that share no order as two one-way lin
1286. K Riders pay on their own run's stretches, and the boarding ac
1287. K Left for later: clicks on a stop point's circle, a station s
1288. K **Waypoints** (notes/T-4929.md, notes/T-5175.md; `track/vias
1289. K A line has one list per run, out and back, with its stops an
1290. K A waypoint belongs to its own run alone, like an exact stop:
1291. K It counts only on the stretch the trains travel (`travelled`
1292. K A new route is judged as if the drawn crossovers it turns by
1293. K One whose track is gone is passed over, and one no loop-free
1294. K Trains cannot take waypoints on tram track, and neither trai
1295. K On a stopped line a waypoint goes where it adds the least st
1296. K On a tie try the way out first (the original direction for a
1297. K Search one place per direction.
1298. K Keep automatic ends' platform lists and retry without them o
1299. K On an exact loop that went around without reversing partway,
1300. K With Auto-build crossovers on, each search can include new c
1301. K A row gets only its own direction, even on one-way track.
1302. K The first trip found goes through the usual commit.
1303. K With no trip the waypoint stays in the first place and the l
1304. K On a running line an unreachable waypoint uses the same dist
1305. K A row pinned to the wrong direction on one-way track still r
1306. K Where the quickest place cannot be built, the same trials as
1307. K Unpinned placement (`add_line_via`) estimates every hop on b
1308. K Each search on existing track tries all places without estim
1309. K Among places with estimates it checks at most 15 more after 
1310. K For a line with a waypoint, where the game may build crossov
1311. K A running line's near trip that waits on something unbuilt m
1312. K Without that order, a waypoint one row off its place, which 
1313. K A stop still weighs the first two by cost, where a waypoint 
1314. K Crossovers laid for it stay only if the line's final trip cr
1315. K With Auto-build crossovers off, and when a save opens, exist
1316. K A crossover that saves more than 20 s is laid once the place
1317. K A waypoint on a piece that a new crossover cuts stays at its
1318. K Every stop and waypoint of a line has one number, its place 
1319. K Next to a stop, a new waypoint goes in the hop after it.
1320. K Next to a waypoint, both searches use only the place next to
1321. K Whatever was asked, the waypoints of a hop are kept in the o
1322. K Adding a stop there splits the waypoints between the two new
1323. K Taking a stop off an open line takes it off the line's ring 
1324. K Trains run on to it and turn there.
1325. K Any other edit compares each run with itself, by station, wh
1326. K So where stops were only put in or taken off, a waypoint sta
1327. K Where the stops come in a new order, a waypoint between P an
1328. K Else it goes where its run has Q right before P, two of them
1329. K No edit is refused over the way a waypoint faces: where no t
1330. K The route decides only the order within a hop, never the run
1331. K Only a waypoint whose track is gone is dropped, and a hop wi
1332. K Where the line has no route, and where the other run's waypo
1333. K The line's rows also list stops only the other run makes, so
1334. K A loop the player set to One way, and a line set so that the
1335. K On setting it, those that moved come off too when the loop h
1336. K On load of an old save, any waypoint whose own run's path do
1337. K Free; no dwell, riders or departures.
1338. K No bus or ferry line has any.
1339. CUT Forward-run waypoints are saved in `LRW1` (save level 53) and return-run waypoints in `LRW2` (after `LEX1`, `save-levels/T-5175.level`), both counted in the line's rows; a load puts them in the line's lists once (`own_vias`), those of a run still without stops when it gets them.
   -> in code (track/save.rs module comment on that block: layout, and what a save without it loads)
1340. K The line tool puts one with a Shift click on track and takes
1341. K **Boarding-only and disembarking-only stops** (`LineData::on
1342. K A direction whose trains do not stop there (`LineSvc::runs_a
1343. K Keyed by station node in `LineData::only` (rail and bus stat
1344. K Removed stops lose it, and copies keep it.
1345. K Demand reads each run's bits through the service span (`Line
1346. K The line panel's split stop circle sets it (ui-inspectors.md
1347. CUT Saved in `LBO2` (after `LFC1`, save-levels/T-4333.level: count, then per rail or bus line its index, count, and per stop its index in `line_stops` or `plan_route` and packed kind); legacy `LBO1` (level 38) decodes as both directions.
   -> in code (track/save.rs module comment on that block: layout, and what a save without it loads)

#### Line groups

1348. K **Line groups**: a grouping for the player's eyes only, each
1349. K A group is a number on each line (`LineData::group`, 0 for n
1350. K **Groups nest** to any depth: a line also carries the groups
1351. K `TrackApi.set_group_members(lines, groups, group, parent)` p
1352. K A joining line takes the group's chain.
1353. K A group lasts while at least one line carries it at any dept
1354. K `set_line_group_name` renames the group on every line in it 
1355. K Copy line puts the copy in its source's group, making a new 
1356. K The service never reads the group: a group edit rebuilds the
1357. K Saved in a trailing `LGR1` block (architecture.md, the save 
1358. K The group's bullet set by hand (`group_look`, text and colou
1359. CUT A group in another is saved in `LGN1` (each such group, the group around it and that one's name and bullet); a save without it loads no group in another.
   -> in code (track/save.rs module comment on that block: layout, and what a save without it loads)
1360. K The Lines and Stations tabs' hand order is a rank per line a
1361. K The group view edits stops (`wasm/lines.rs`): `take_stop(lin
1362. K A loop's two ways both start again at the first station both
1363. K `end_line_at(line, i)` drops the stops past `i` toward the n
1364. K `stop_passed(line, station)` makes a station the path passes
1365. K Each is one ordinary service edit and one undo.
1366. CUT Per `docs/track-rules.md` R35, `take_stop` never refuses for a rail line even if a train turned back there or the line stops running (`take_stop` and `end_line_at` do not apply to bus or ferry lines; `end_line_at` requires an interior stop on a 3+ stop rail line).
   -> kept, reworded shorter; the rest in track-rules.md R35
1367. K A line with one stop or none is inactive: no route, no train

#### Reversals and loops

1368. K **Reversing partway** (notes/T-797.md): a line's path may tu
1369. K Such an unbuilt one counts as passed only on a longer turn (
1370. K A run against a track's way, between two places where the tr
1371. K The router, the reach tool, the no-way proof and the line ch
1372. K A station only drawn on built track counts as built for the 
1373. K A shunt passes stations with no platform on its track.
1374. K On built track it also passes planned platforms on its track
1375. K A shunt can follow built two-way track across several single
1376. K A proposed turnback past a platform and a shunt against a tr
1377. K One-way entries and exits use `StubTurns::shunt_in` and `shu
1378. K The train takes the first usable continuation at each joint 
1379. K A shunt is measured from the first switch on the way in that
1380. K Then the nearer switch with room counts.
1381. K The train retraces the same track (`shunt_walk`, `reversal`)
1382. K The first reversal after a run end's stop is that stop's tur
1383. K A reversal short of E follows the ordinary turn rules.
1384. K It needs a stop, a track end or a turn point lent by an end 
1385. K A station at a track end that is no stop of the line is turn
1386. K An edit that builds past a line's track end routes the line 
1387. K Nothing stores it: a reversal is two path entries arriving a
1388. K A line's partway reversals are its changes of ends per round
1389. K The route search may reverse at a hop's first stop for the l
1390. K (`docs/track-rules.md` R21/R28: effective seconds only, no f
1391. K Away from a stop, braking to the reversal and starting again
1392. K A reversing train stands the line's turnaround there, not it
1393. K A turn back at no stop is no stop: the profile stands the tu
1394. K On 2+ track, a partway reversal at a stop gets an automatic 
1395. K The stand is inside the run's duration, so the round trip, f
1396. K **Loops** (notes/T-797.md): a line whose last stop is its fi
1397. K A **circle** carries straight on through its first stop A (i
1398. K Closing an open line stores `LoopKind::Circle`; a loop with 
1399. K A reroute after a deletion or removing a circle's first stop
1400. K **Turning around a loop at an end** (notes/T-2988.md): where
1401. K Each lap keeps the stations either run stopped at: it stops 
1402. K A second lap that would miss every stop on the loop itself i
1403. K The laps keep the platforms picked on the open line.
1404. K From an open line either end may be turned (the line is reve
1405. K Offered only when the turned line, routed on existing track 
1406. K On a balloon, the open marker sits at its rejoin stop, read 
1407. K At an open line's terminus, reversing in-place on a turnback
1408. K **Only the right click turns an end** (`TrackApi::add_stop`,
1409. K A balloon's stem still grows past its turning stop (`slot_or
1410. K A stem with a loop at each end becomes a circle round both w
1411. K **A one-way circle's lone branch is its end** (`Network::bra
1412. K A circle run both ways, or with two such turns, is left as i
1413. K **A loop stops at every pass** (`every_pass`): after every s
1414. K The path is kept.
1415. K So a turned line's stem is served both ways, a circle whose 
1416. K Switching One way off gives the other lap its stops by `lap_
1417. K `open_loop` takes a loop back to the stops up to where they 
1418. K On a loop set both ways, run 0 goes around one way and run 1
1419. K As on an open line, a stop only one lap makes has an empty r
1420. K Each lap has its own trains and ends at its starting station
1421. K A circle stands the dwell there and a balloon stands the tur
1422. K Where both laps share track in the same direction (an end lo
1423. K **One way** (`LineData::one_way`, toggled in the line panel,
1424. K Its lattice's `off` is infinite, so it has no departures, tr
1425. K Riders going the other way ride around the long way or take 
1426. K A train line starts both ways, a new bus or ferry line one w
1427. K Run 1 exists unless `line_runs_once` (`made` in `net/cycle.r
1428. K The direction is the one drawn: no reverse state (redrawing 
1429. K **How many laps a loop runs** (`Network::runs_once`, D3, E9,
1430. K A loop set both ways runs two laps or none: when one-way tra
1431. K Closing an open line into a loop on existing track that goes
1432. K End loops saved or copied at levels 42 through 95 load One w
1433. K Through level 41 and from level 96, the saved direction coun
1434. K If the old-save mend cannot restore a second lap in a 0.4 sa
1435. K A loop whose return run has track of its own (one leg of a s
1436. K **Which way a stop is served** (`TrackApi::line_stop_ways`, 
1437. K Every other line serves every stop both ways.
1438. K The map's half-filled markers, the stop list's half dots and
1439. K Stops closed into a loop whose lap only runs out and back th
1440. K There is no manual mode (T-3109 dropped T-3023's): a stop li
1441. CUT A save that has a trailing `LMN1` block (lines once in manual mode) loads each listed line whose stops and path read the same both ways (`[A, B, C, B, A]`) as its open line (`[A, B, C]`, both ways; `save::decode::fold_manual`); any other listed line loads as the normal line with those stops.
   -> in code (track/save/decode.rs comment on fold_manual)
1442. CUT Nothing writes the block now.
   -> in code (track/save/decode.rs comment on fold_manual)
1443. K Empty and one-stop lines are valid inactive drafts with an e
1444. K Older saves can list manually ordered lines in `LHO1`.
1445. K The reader skips those indices and loads the saved stops in 
1446. K R77 applies at the next stop addition or removal on a normal
1447. K Copying preserves stops, exact path, cars, colour and custom

#### Scheduling

1448. K **Scheduling**: every line sets a whole number of trains on 
1449. K High runs 6-20 (the morning peak, midday and evening peak), 
1450. K The track side keeps its figures per period (`SLOTS`, slot =
1451. K **Hours**: the five hours a line's day splits at (`params::C
1452. K Whole hours, each stretch two hours at least (high on a line
1453. K Demand's periods never move: a row reaching into another per
1454. K A row's borrowed hours run no more often than the row does i
1455. K Weekends keep the same hours.
1456. K **Weekends** (from GabrielMoraez's PR 13; `LineData::weekend
1457. K A line's weekends are a **percent** of its weekdays, 10% to 
1458. K Or **manual weekend rows** independent of weekday settings.
1459. K A headway set manually takes the trains it needs as the roun
1460. K Without a round trip a line keeps its stored trains on both 
1461. K A line in an inactive city keeps its stored manual weekend c
1462. K A count stays fixed.
1463. K Switching to counts keeps the current weekend trains and cle
1464. K The panel keeps the percent, and picking a percent again dro
1465. K One edit sets every line's percent (`set_weekend_share_all`)
1466. K Every line runs at once on weekends too, so where any line's
1467. K An edit settles and places the weekends of the lines sharing
1468. K With no line's weekends other than 100% there is no weekend 
1469. K A weekend-only edit settles only the weekends (no weekday se
1470. K The track limit a line's weekend count is capped by and the 
1471. K The fleet a line needs is its most trains on either kind of 
1472. CUT Saved in a trailing `LWE1` block (save level 21).
   -> in code (track/save.rs module comment on that block: layout, and what a save without it loads)
1473. K A load keeps the exact saved weekend rates unless a line's w
1474. K A saved hold matching the line, slot and exact rate stays va
1475. K A stale line and those sharing its track settle their weeken
1476. K Saves without end waits use the stored manual weekend counts
1477. K A line on a daily timetable takes its weekend rates from the
1478. CUT Without the block every line runs weekends at 100%.
   -> in code (track/save.rs module comment on that block: layout, and what a save without it loads)
1479. K New rail lines start at 0 / 0 / 0 and each level is set on i
1480. K The panel shows the integer allocation and resulting headway
1481. K Frequency is derived from the capacity-adjusted round trip, 
1482. K A line whose round trip jumps as its rate passes a threshold
1483. K One within 0.05 trains of its fleet (0.25 on headways) that 
1484. K One whose circle reaches past that, within 3% of its trains 
1485. K Lines sharing track are settled this way one at a time, and 
1486. K Either stays so while its rate, round trip, trains and headw
1487. K Extending track or changing congestion adjusts the headway w
1488. CUT It never exceeds what the line's track can carry (6.2): trains beyond that wait at the ends.
   -> in this file "Headway mode" ("A line never has, runs or buys more trains...") and 6.2 "Capacity limits in the clock worker"
1489. K **Lines set by count at a merge**: each runs the headway its
1490. K Two branches with nearly the same headway drift in and out o
1491. CUT Give both the same headway to keep them even (6.3 "Departures").
   -> kept; its link now names "Spacing from other lines"
1492. K An open line's round trip includes both runs and the stand a
1493. K Where a train carries on into the next run without reversing
1494. K Timetable slack still applies.
1495. K A turn beyond the platform or a nearby turn using the end's 
1496. K Route choice prices both ends as turns even when the train c
1497. K Riders stay on there.
1498. K A reversal on track beyond an end's stop is that end's turn,
1499. K A two-way loop's lap is a run and its closing stand.
1500. K Its round trip is twice the longer lap, and its count is eve
1501. K Resources used by count schedules keep continuous delays so 
1502. K Legacy saves preserve their original frequencies until a sch
1503. K **Headway mode** (`LineData::auto`, `Op::AutoTrains`): inste
1504. K Its counts are then derived: the fewest trains with round tr
1505. K **The headway set is the headway run** (`Network::running_tr
1506. K Only a fleet short of the headway (the 0.5% above, or held b
1507. K A line never has, runs or buys more trains than its track ca
1508. K A shorter headway never gives fewer trains.
1509. K The panel stops at the same limit before it sends an edit (`
1510. K A copy, the game's defaults and Construct are set to what ru
1511. K A game-wide change edits the lines following the game's sche
1512. K Automatic follow-ups to line edits belong to those edits.
1513. K A count takes the lowest limit across its row's slots, with 
1514. K Exact daily schedules are excluded.
1515. K Every edit that changes the line, its track or shared track 
1516. K On track exact daily trains alone fill past its capacity the
1517. K A count that grows buys cars as any fleet growth does (6.4),
1518. K A hand-set count ends the headways; switching to headways st
1519. K Switching either way buys and sells no train: that edit keep
1520. K Saved in a trailing `LAU1` block of the track save (line ind
1521. K **Departures** (`Service::run_deps`): per stretch of one lev
1522. K So a train belongs to the period in force when it reaches th
1523. K A loop's middle is half a lap from its first stop (the same 
1524. K A stretch followed by no service (the evening before a line'
1525. K Trains still run end to end.
1526. K A whole-line fleet's reverse departures are offset by the fo
1527. K A two-way loop offsets lap 1 by `(t0 + h / 2 - t1) mod h` at
1528. K **Spaced from other lines** (notes/T-1900.md D1): every depa
1529. K At a flat junction move the trains need only the crossing's 
1530. K A merge comes first: it counts 25 times any other meeting (`
1531. K **Where the spare time stands**: a headway line's share of i
1532. K Each end has room for `(end_places - others)
1533. K * headway - (end_stand + 60 s)` of spare per train (at least
1534. K The share stays inside the range `[min(lo, hi), max(lo, hi)]
1535. K Only lines with trains in a period count in it.
1536. K A line that meets no other stands half its spare time at eac
1537. K Where only one end's track is shared with another running ra
1538. K Where both ends or neither are shared and it meets another, 
1539. K Meeting lines with spare time, those that shared track with 
1540. K So both directions take even turns through a merge; a flat j
1541. K A fleet set by count has no spare time and one phase serves 
1542. K A pair timetabled together (6.2, "Behind slower trains") is 
1543. K A pair that passes at passing stations is placed by what its
1544. K Greedy on edits: only the lines an edit changes directly are
1545. K Outside the undo history (a refused or trial edit puts the p
1546. K **On weekends**: a line whose weekend rates differ from its 
1547. K Every other line runs its weekday departures on weekends too
1548. K A line with no weekend phase or share stored uses its weekda
1549. K A quieter weekend track cannot shorten the round trip used t
1550. K The run times are the weekdays': weekend trains run their sl
1551. CUT Saved in a trailing `LWP1` block (save level 32); a save without it places them on load.
   -> in code (track/save.rs module comment on that block: layout, and what a save without it loads)
1552. K **Nudged** (notes/T-3742.md): a rail line's row nudged in th
1553. K Weekends are nudged on their own: a weekend row's offset and
1554. K A weekend nudge holds every line timed with the nudged one (
1555. K Back at 0 the row is released and placed again at its line's
1556. K A line timed behind a slower one (`Capacity::follow_pairs`) 
1557. K A nudge settles nothing.
1558. K It calculates trips only where it moves the wait on a shared
1559. K A nudge cannot keep an express from catching a local far dow
1560. K When the pattern changes (a new period, or an edit) a new de
1561. K **Moved trains** (notes/T-4511.md; `track/moves.rs`, `move_t
1562. K No train enters or leaves service for it: a `Trip` carries i
1563. K **Range** (`move_range`, on each trip's own timetable as it 
1564. K Lookups widen by the line's own moves (`Service::move_reach`
1565. K A step past a limit goes to the limit; the next is refused w
1566. K **Kept**: the player's moves are the network's, per line (`N
1567. K A departure takes the nearest key of its run within half its
1568. K A move no departure is that near waits: not run, kept, saved
1569. K The seconds run are clamped to the room there is now on a da
1570. K `Op::Nudge` rewrites the keys with the phases it moves; a li
1571. K Saved in `LMV1`, after `LOF1`, with the auto-space flags (sa
1572. K A line with a move is held as with an offset (`Service::move
1573. K **Timed partners**: the trains `retime` timed directly with 
1574. K Reset takes a partner's move away too, without asking for ro
1575. K **Weekends**: a move belongs to its kind of day (`Move::row`
1576. K `retime` takes each train's moved stand off its room and che
1577. K **A train that has left** keeps running as it did: the arrow
1578. K **Lies**: capacity's queueing and the spacing see the even p
1579. K **Stop time**.
1580. K In Exact, select a station above the departures board to set
1581. K Every departure on both kinds of day uses the longer of that
1582. K Entering the normal time clears the choice.
1583. K Passing waits come on top.
1584. K A continuing end counts once, on arrival, and trains cannot 
1585. K Reversals keep their turnaround.
1586. K The platform counts the full stop and its usual margin.
1587. K Overload can add delay and require more trains but leaves Ex
1588. K The choice stays with the visit through edits and changes of
1589. K New visits and copies start without one.
1590. K Confirming Simple drops all choices with the daily schedule.
1591. K **Exact daily trains** (pairing with T-3346 Exact mode; `tra
1592. K Switching to Exact keeps the line's trains: it takes the cur
1593. K On each kind of day with departures both ways, it balances t
1594. K It takes an interior departure with the closest neighbours, 
1595. K With just two left it takes the last unmoved one, stopping i
1596. K A train moved by more than about 30 s can still cost one mor
1597. K Leaving Exact asks before dropping them and restoring period
1598. K Until then no edit to the line itself changes the Simple sch
1599. K **Changing the count** (`set_line_daily_count`, `step_line_d
1600. K A kind of day that is empty, or whose trains were spaced by 
1601. K On any other day, one switched from Simple included, + adds 
1602. K Typing a count, adding, removing or moving a train on that d
1603. K With no + left, - takes out the train whose neighbours are c
1604. K A typed number adds or takes out until that direction has th
1605. K Emptying all directions lets the next count space trains eve
1606. K An exact line in an older save counts as changed.
1607. K The schedule window uses the stored second for each departur
1608. K The board inside the schedule window follows it.
1609. K Running trains on the map and the separate station window ke
1610. K Individual trains may be added on the timetable or chart (`a
1611. K Each departure takes the profile of the slot in force at the
1612. K Each trip (and each empty one) is as long as its own slot's,
1613. K A train may leave up to 30 s before its turn is over, at mos
1614. K Saved in a trailing `LEX1` block (after `LBO2`; flags 2 and 
1615. K **The 90 s gap** (`track/gap_pass.rs`, `MIN_GAP_S`): at ever
1616. K It runs once per `TrackWorld::retime` pass, after the player
1617. K An owed edit reads a line's own part of that key, and of the
1618. K Each kind of day is worked out on one fixed day of the plain
1619. K What it reads never depends on what it moved: each train's n
1620. K At a pair under 90 s the train of the line that runs less of
1621. K Its moves are `MoveKind::Gap`, worked out again on every edi
1622. K Pairs no move clears are counted (`gap_pairs_left`, in diagn
1623. K A player's step is refused when it would leave a pair under 
1624. K `TrackWorld::gap_on` switches the pass and the real-gap wait
1625. K **Lie**: retime's passing holds, worked out after, can bring
1626. K **Auto-space** (`gap_pass/auto.rs`, `Network::line_autospace
1627. K In each component's pass a flagged line's trains (line id or
1628. K A train stays put when the train before or after it on its o
1629. K A pause is a period of the line's own timetable with no trai
1630. K The score is the least sum of squared gaps at the hops they 
1631. K A pause never counts in it: a train that may move has its ow
1632. K The player's moved trains stay; a weekday partner timed with
1633. K The 90 s pass then starts from where auto put each train; th
1634. K **Caveat**: as in the 90 s pass, each day is taken alone, so

#### Trains on a running line

1635. K **Trains join and leave at the ends** (notes/T-206.md).
1636. K An edit that changes a running line's departures (its train 
1637. K A train running when its profile changed is drawn from where
1638. K At each terminal trains are handed over (`Service::hand_over
1639. K Its stand ends when that departure leaves, even if moved ear
1640. K An empty terminal starts a train only if the line has room i
1641. K Otherwise that departure does not run.
1642. K A train that finds another already waiting, or no departure 
1643. K A train standing at a terminal when a change makes its run q
1644. K So an added train enters at a terminal, a removed one finish
1645. K At a change of period the new departures share the fleet alr
1646. K A train that had left service before a change never comes ba
1647. K A line that had trains and stopped only to wait for its own 
1648. K Every other line that starts fills from its ends.
1649. K In steady service with a fleet set by count every train is r
1650. K Each drawn trip names the trip its train runs next: the four
1651. K The app looks it up by those two (`nextTrip` in map/profiles
1652. K Eras are dropped once no train of theirs can be drawn (an ho
1653. K Deterministic: the drawn trips are a function of the service
1654. K **Changing a train count** (notes/T-229.md).
1655. K The stepper shows the new count at once (`game/world.ts` `pe
1656. K The headway stepper (`pendingRowHeadway`) and the train leng
1657. K The worker sends a service-only state for it: no geometry mo
1658. K A count or headway edit takes effect a moment ahead of the c
1659. K The renderer stages the state (`renderer.stage`) and puts it
1660. K The edit's charge, fleet and panel figures change at once.
1661. K Any other state puts in the staged ones first.
1662. K **Trip times on the stops list**: each stop shows the time f
1663. K Grand Central 1m23s, Long Island City 2m59s), and the panel 
