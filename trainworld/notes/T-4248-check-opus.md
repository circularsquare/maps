I read the plan against the code and ran nothing. The core idea holds: one seam per network, with positions stored unwrapped, is simpler than wrapping in every reader. The plan needs the fixes below before landing 1, mostly because it treats the move as a sim-only matter.

**The invariant**

1. **The 4 degree rule refuses networks that don't circle the Earth.**
   - "An edit that leaves no empty stretch of 4 degrees is refused" (plan line 40) also counts lone stations and unconnected networks.
   - A worldwide player with stations in Recife (34.9 W), the Azores (31 to 25 W), Cape Verde and Iceland has about 3.5 degrees free in the mid Atlantic. Alaska, Hawaii, Samoa, Tonga, Fiji and New Zealand break up the Pacific. These longitudes are from general geography, not your zone list.
   - That player's next station would be refused with "can't go all the way round the Earth", far from 180. Today it is allowed, so "nobody loses anything" (line 41) is wrong.
   - Fix: any gap wide enough to hold a cut is enough. If there is none, keep the current seam and refuse only the object that crosses it. Never refuse an edit that crosses nothing, and never fail a load.

2. **The real limit hits the feature people asked for.**
   - Transatlantic ferries work today: `notes/T-4808.md:30` has New York to Lisbon, 5,514 km.
   - A player with that ferry, a network across Eurasia and then a US to Japan ferry is refused. Worldwide players are the likeliest to build all three.
   - Anita should decide this from that example, not from "right round the Earth".

3. **"Empty" must mean spans, not points.** A ferry can have two route points tens of degrees apart. Occupied longitude has to come from whole pieces, bus and ferry legs, cable cars, buildings, berths, kept stops and move plans. The plan says "a point of the network" (line 29) and "compares one longitude per click" (line 32).

4. **The 2 degree margin moves the seam for people who never cross.** Gisborne (178.0 E) and anything in Fiji trigger it on load. On a crowded map with a narrow gap, it can trigger again and again. Move only when something would cross the seam, or when the view needs both sides.

**The edit that moves the seam**

5. **Demand is missing from the cost, and it is the largest part.**
   - Station positions go to demand as raw world x in Float32 (`app/src/workers/demandPack.ts:100`). They are hashed into every cluster and period signature (`demandClusters.ts:498`, `532-533`).
   - A move shifts x by 40,030 km for everything between the old and new seam, which can be all of the Americas. Every cluster with a moved station solves again.
   - The big save takes 749 s from load to final demand (`notes/T-7397.md:43`). The plan's 2.0 s covers only the native sim on 60 lines.

6. **Rider figures can shift far from 180.**
   - New York is at x = -8.2 million, where Float32 steps are 0.5 m. After a move it is at +31.8 million, where they are 2 m.
   - Catchments and the station merge grid (`sim/src/demand/api/service.rs:57-71`) read those values.
   - Fix for 5 and 6: always send demand x in -180 to 180, whatever the seam is. Signatures then never change. Only the 1 km join (`demandClusters.ts:134-138`), the zone grid (`150-170`) and the merge need to look across 180.

7. **A plain `reload()` is the wrong call.**
   - It drops owed train work (`world/load.rs:406-407`). `reload_paid` exists for this (`wasm/world_data.rs:256-259`).
   - In a game never loaded from a save, `rates_from_save` is false, so train counts settle again everywhere (`load.rs:413`). The comment at `load.rs:967-969` says a settle is path dependent and once moved lines with no edit.
   - `reslot` already does it properly: it keeps settled rates and phases, eras and shifts (`load.rs:774-779`). Copy that.
   - Test: every line's trains, departures and figures are equal before and after a move, including a line in another continent.

8. **Undo coordinates look fine, undo rates are unproven.** `set_node` homes x on write (`net/edit.rs:348`), and landing 1 adds the other writers. But an undo puts rates back only where it finds them as the edit left them (`world/history.rs:685-698`), so a resettle in between can make it skip them. Add a row: edit, move, undo, then compare rates and departures.

9. **The other workers have their own frame.**
   - `getWorldFrame()` is one constant per thread (`game/cities.ts:80-81`). It is used in `commuters.worker.ts:39`, `demandSums.ts:92`, `demandPack.ts:148` and `demandClientCores.ts:394,409`. `realRoute.worker.ts:610` builds its own `TrackApi`.
   - The plan sends the seam only with the clock's anchor post (line 59). A job posted before a move and answered after it would mix two seams.
   - Fix: put the seam on each message holding world x, or keep those messages in -180 to 180 as in 6.

**Readers that break once x runs past the old seam**

10. **Zone lookups break for New York, not only near 180.**
    - After a move, `toLonLat` gives New York as 286. `cityNear` then falls off its grid and compares raw longitudes (`cities.ts:134-141`), and `boxCells` clamps to the edge (`191-199`).
    - Fix: `toLonLat` returns -180 to 180 for all lookups, and only map drawing uses the running longitude. Then `realms.ts:245`, `trip.ts:491`, `regionMoney.ts:111`, `clockGround.ts:681-707` and `locate.ts:116` need no change.

11. **Bus street speeds are missing from the plan.** `rework_buses` compares running longitudes with a pack's box (`world/load.rs:956-964`), and `StreetGrid::at` subtracts raw longitudes (`streets.rs:169-171`). After a move, American buses miss their street speeds and change running time.

12. **World data that touches the new seam gets a box as wide as the world.**
    - A terrain block ending on the seam's whole degree has its east edge homed to the west end (`world_data.rs:95-110`). Every edge in its latitude band is priced again, and `drop_terrain` (`net/edit.rs:823-831`) refuses to free it.
    - Road tiles do the same (`world_data.rs:208-216`).
    - `GeoMask::new` would build a lattice about 20,000 columns wide (`cost.rs:73-95`).
    - Fix: home one corner and measure the others from it. "Masks' bounds again" (line 54) doesn't cover this.

13. **Drawing depends on the copies code even at New York.** Local offsets are fine if the anchor is homed too (`map/geo.ts:61-68`, `126-147`). But moved track then sits one world over from the map's main copy, so any layer missed in landing 3 vanishes at home. Test New York with the seam moved, not only "New York unchanged".

**Saves, shares and the server**

14. **The seam block can't be "read before any node" (line 55).** Blocks are written after nodes and lines (`save/encode.rs:148-156`) and read last (`save/decode.rs:178-185`). Bad kept stops are skipped silently (`save/blocks/mid.rs:327-328`), so with the old seam in force they would be lost.

15. **Simpler: don't save the seam.** Write x in -180 to 180, as today, and pick the seam at load from the network, before anything is derived. `WORLD_W` is a whole number of millimetres, so nothing is lost. There is no block, no order problem and no second reload on opening, and `pipeline/readsave.py` keeps working. A level file is still needed in landing 4, so old builds refuse crossing track.

16. **The server is fine.** It checks only the save's outer shape (`shonei-server/CLAUDE.md:256-257`). I found no longitude check on shared drawings, which are schematics.

**Landings**

17. **Landing 3 is not safe alone.**
    - It moves the seam at load and on anchor moves, but the list of positions held by the page and its tools waits for landing 4 (line 100). A half-drawn line would be a world off. Move that list into 3.
    - The refusal at 180 is described only for "an edge" (line 56). Ferries, buses, buildings, berths and kept stops use `inside_world` (`ferry.rs:160,186`, `bus.rs:743`, `building.rs:365`, `net/keeps.rs:41`), which will follow the seam. They could cross 180 before 5 and 6. The refusal must cover all of them from landing 1.

18. **The others are safe in order.** 1 and 2 are invisible or small fixes, given 7, 11 and 12. 4, 5 and 6 are safe once the refusals in 17 exist. 7 is safe after the table passes with buses, ferries, water, roads and held layouts, which are still unproven (line 23).

**What a player far from 180 could notice as planned:** a refused edit (1), a long recalculation (5), small rider shifts (6), changed trains (7), wrong zones (10) and slower or faster buses (11). With the fixes, only a short pause on the edit that moves the seam.

**Is there a simpler way?** Not for the main rule: wrapping in each reader is the 50-file plan. Within it, three cuts remove most of the risk: don't save the seam (15), keep it out of demand and lookups (6, 10), and move it only when something would cross (4).

CHECK: PASS WITH FIXES
