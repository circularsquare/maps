//! The network part of a save (SPEC 11, notes/T-008.md 4.6): inputs only, ids renumbered densely,
//! varints, positions as millimetre deltas. Compression (deflate, `CompressionStream` in the
//! browser) is the caller's. Derived geometry is rebuilt on load and is bit-identical, because
//! positions and radii are already on the 1 mm grid.
//!
//! Split into `save/{blocks,encode,decode,frame,tests}.rs` (T-5110, T-6464).

use super::net::{GroupLook, Join, Network, PlatformAt, SavedStops, TrackRec, Tracks, Where};
use super::params::*;

mod blocks;
mod decode;
mod encode;
mod frame;
mod migrate_runs;
#[cfg(test)]
pub(crate) mod tests;

pub use decode::{decode, decode_at, decode_read};
pub use encode::encode;
#[cfg(test)]
pub(crate) use encode::{encode_at_level, encode_old};
pub use frame::convert_frame;
pub use migrate_runs::SavedVia;

#[cfg(test)]
use decode::decode_read_at;

/// TWT4 (T-104) is the oldest format read (TWT2 and TWT3 stopped loading, T-1146). A line carries
/// its whole-line train allocation; derived frequencies are not saved for allocated lines. A line
/// saved without one (a flag of 0, then its trains per hour) is given trains from them when the
/// network is derived (`TrackWorld::allocate_unallocated`). An old edge may carry drawn-through
/// points (tracks | 8, then count and points like PIs, no radius): read and dropped on load, never written.
/// Optional trailing blocks follow the lines: `LUI1` (line numbers and symbols) and, when the
/// player linked stations, `LNK1` (T-197: count, then node pairs in the dense ids). A save without
/// them loads with none. An edge's flags `| 32` marked a crossover's diagonal (T-338; never written now, and read as a plain piece limited to
/// `OLD_CROSSOVER_KMH`, T-3974), `| 64`
/// high-speed track (T-817); older saves have none; bits 11-12 give one-way single track (T-3094: 0 not set, 1 a to b, 2 b to a, 3 both ways, T-3137), bits 13-14 and 15-16 the joins of its ends a and b (T-3137, `TrackRec::join`, `Join::code`). A trailing `LHS1` block (T-817) lists the
/// lines running high-speed trains; a trailing `LTY1` block (T-7929, last) the lines the player picked Metro or Intercity
/// for (count, then index and code: 1 Metro, 2 Intercity; any other code is a newer build's). Without either a line's pick
/// is Train. A trailing `LBS2` block (T-1465;
/// `LBS1`, T-1464, is the same without a kind per point) gives the bus lines their routes; without
/// it there are none. A trailing `LRT1` block (T-1787) carries the settled rates of the lines with
/// trains to the bit, and the lines the settle left circling; without it a load settles in full.
/// A trailing `LFR3` block (T-2193, T-2450, T-3435) makes stations ports (their berths) and gives the ferry
/// lines their routes; without it there are none. `LFR2` and `LFR1` are the same with their speeds searched at 32
/// and 25 km/h in open water, raised on load (`ferry::v_from_lfr2`, `v_from_lfr1`).
/// A trailing `BLD1` block (T-2217) carries the station buildings; without it there are none.
/// A trailing `LBD1` block (T-2871) carries the day each constructed station, edge and line was
/// first built; without it, or where it is damaged, they read as built before recording began.
/// A trailing `LBP1` block (T-2885) gives the bus lines with a stop spacing of their own theirs (count,
/// then index and metres); without it every bus line's stops place themselves.
/// A trailing `LXS1` block (T-3980, after `LPF1`) lists the rail lines on exact stops (count, then indices); without it none is.
/// A trailing `LRW1` block (T-4929), after `LXS1`, gives the rail lines' forward-run waypoints (count, then per line
/// its index, its count and per waypoint its piece, its track's slot, its chainage in decimetres and its exact hop
/// index); without it none has any. Return-run (`run == 1`) waypoints follow in `LRW2` (T-5175, after `LEX1`) in the
/// same format, indexed into the return run's stop list.
/// A trailing `LXD1` block (T-5834), after `LKU1`, gives each rail line's dropped auto-crossover spots (`LineData::xo_drops`):
/// count, then per line its index, count, and a point per removed crossover on the 1 mm grid; without it none has any.
/// `LXT1` after `LXD1` gives each rail line's planned crossovers of offers the player took (`LineData::xo_taken`): count, then
/// per line its index, count and an end id per crossover; without it none has any.
/// `LLT1` after `LXT1` stores the retired revision, line count and each line index with its count of legacy end station ids.
/// `LLG1` after `LLT1` stores the count of stations still offered a legacy redraw and each one's first dense stop node id.
/// At or above `LEGACY_LEVEL`, absence means none. Older saves infer the offer once after station conversion.
/// A trailing `LFC1` block (T-3976), after `LRW1`, gives the platforms' faces (`PlatformAt::On`): count, then per stop node its index,
/// its count and per platform with a face its track's slot on the anchor's piece and the faces; without it none has any.
/// Older saves may list manually ordered lines in `LHO1` (count, then indices). The saved stops already carry their order.
/// A trailing `LMN1` block (T-3023, written until T-3109 dropped manual mode) lists lines that were in manual
/// mode (count, then indices); a plain out-and-back among them folds into its open line (`fold_manual`).
/// A trailing `LBH1` block (T-2891) gives the bus lines whose stops the player places those stops
/// (count, then per line its index, its stop count and the stops like PIs, no radius); without it
/// no line's are.
/// A trailing `LOW1` block (T-2981) lists the lines whose loop runs the other way from their mode's
/// default (count, then indices): a train line one way, a bus or ferry line both ways.
/// A trailing `LSL1` block (T-2987) gives the rail lines with a speed limit of their own (count, then
/// index and km/h); without it none has one.
/// A trailing `LPC1` block (T-3233, read only) gave the lines an older version held to another line's headway at a merge
/// (count, then index and the three levels' headways as f32 bits); a load only notes them (`Network::held_rest_old`).
/// A trailing `LTW1` block (T-3333) gives the lines run on both pairs of quad track and their hidden
/// twins (count, then index and kind: 1 a line on one pair for now, 2 on both, 3 a twin, then its
/// line's index); without it no line has one. Superseded when line shares are used by `LTW2`
/// (T-5004, after `LRW2`): count and `(index, shares)` for each switched player line (`shares >= 1`),
/// then count and `(index, parent, k)` for each derived share row (`k >= 1`); share rows omit
/// stops, picks, path, return run and stop-indexed blocks (rebuilt on load) while keeping their
/// rates, phases, offsets, weekends and moved trains in the existing per-line blocks.
/// A trailing `LPS1` block (T-3405) gives the pieces of track with a speed limit of their own (count,
/// then edge index and km/h); without it none has one.
/// A trailing `LWE1` block (T-3521) gives the lines whose weekends are other than the default
/// (`LineData::weekend`): count, then per line its index, its percent, 1 and three counts where they
/// are set by hand (else 0); without it every line runs its weekday trains every day. Then 1 where
/// weekends were settled on their own (`Network::rest_solved`), and then their rates and kept lines
/// as `LRT1` gives the weekdays'.
/// A trailing `LOS1` block (T-3711) is read from saves made before stored runs (level 72) into the load table, and
/// written only when such a save is written back before a load (frame conversion): count, then per line its index, its
/// count and per stop its place in the line's stops and the side (2 not yet fixed). A line's one-way stops, stand-ins
/// and platform picks are in `LRS1`.
/// A trailing `LPD1` block (T-3542) is written when the game or some line sets other than three rows
/// (`Network::rows`): the game's rows, the lines with their own (count, index, rows), the lines of four
/// or five rows' midday and afternoon trains, headways, weekend counts and weekend headways (count,
/// index, eight numbers), then a mask of the midday and afternoon slots worked out and, if any, per
/// line their phase bits, split bits and 0 (older saves: a headway held, as `LPC1`), then per kind of day settled (weekdays, then weekends) the
/// rated lines' rates there and the kept lines there as `LRT1`'s with the slot in place of the row.
/// The other blocks keep three rows: each from the row's slot (`ROW_SLOT`), so a line of four or five
/// rows reads there as its rush or morning, evening and night. Without it every line sets three.
/// A trailing `LHR1` block (T-3542) gives the hours lines split their day at (`params::Cuts`) where
/// they are other than the default: the game's five, then the lines with their own (count, then index
/// and five); without it every line splits it at the default hours.
/// A trailing `LFZ1` block (T-3740) gives the stations with a fare zone (`StationData::fare`): count,
/// then node index and code; without it none has one. Level 26 also brings the header's `fares.zones`.
/// A trailing `LSN1` block (T-3759) gives the stations not bound to their complex's name
/// (`StationData::own`): count, then node index and the name the station shows; without it every station
/// is bound.
/// A trailing `LFD1` block (T-3758) gives the lines that pay the distance fare in a game with fare
/// zones (`LineData::fare_dist`): count, then line indexes; without it every line pays zone fares.
/// Level 29 (T-3767): bus and ferry lines set their rows and hours as rail lines do (`OLD_BUS_ROWS`).
/// A trailing `LGN1` block (T-3423, level 30) gives the line groups that sit in another group: count,
/// then per such group its number, the number of the group around it and that one's name, bullet text
/// and colour (as `LGL1`'s); without it no group sits in another.
/// A trailing `LRA1` block (T-3027, level 31) gives the pieces of track drawn since T-3027 with their ramp per
/// level (`EdgeData::ramp`): count, then edge index and metres; without it every piece is older track.
/// A trailing `LWP1` block (T-3735, level 32), written where `LWE1` gives the weekends' rates, gives
/// where the lines running other rates on weekends leave then (`Network::line_phase_rest`,
/// `line_split_rest`): a mask of the slots worked out (a
/// bit per slot), then the lines whose differ from their weekdays' (count, then index and per slot of
/// the mask its phase bits, split bits and 0, or a headway held as `LPD1`); every other line's are its weekdays'. Without it a
/// load places the weekends again.
/// A trailing `LFB1` block (T-3892, level 33) gives the ferry lines whose boat is other than Medium:
/// count, then line index and `ferry::Boat::code`; without it every ferry line's boats are Medium.
/// A trailing `LBR1` block (T-3907, level 34) gives the bus lines on BRT (`BusRoute::brt`): count, then line
/// indexes; without it no line is.
/// A trailing `LBT1` block (T-3378, level 35) makes stations BRT stations (`StationData::road`): count, then
/// node index and road heading as f32 bits; without it no station is.
/// A trailing `LBQ1` block (T-3944, level 36) gives the constructed bus lines whose BRT lanes are in the blueprint
/// (`BusRoute::brt_bp`): count, then line indexes; without it none is, and `LBR1`'s lines have theirs built.
/// Level 37 (T-3378) adds no block: an edge's kind 4 in its flag bits 8-10 is a busway. An older build refuses the
/// save by its level (T-4014; builds before that played it without writing it, T-1826).
/// A trailing `LBE1` block (T-4069, level 39, after `LBO1`) gives the by-hand bus stops placed exactly
/// (Ctrl+click, `HandAt::Exact`) that no station takes: count, then per line its index and those stops as
/// `LBH1` has them; without it every stop near a station is that station's.
/// A trailing `LBA1` block (T-6490, after `LBE1`) gives the by-hand bus stops placed at a station (`HandAt::Station`):
/// count, then per line its index, its count and per stop its place in the line's `LBH1` list and the station's node
/// index. A trailing `LBY1` block (T-7544, after `LBA1`) gives the bus routes with an end at a station (`BusRoute::ends`):
/// count, then per line its index and per end the station's node index plus one, 0 for none. A trailing `LBW1` block
/// (T-8198, after `LBY1`) gives the by-hand bus stops that serve one direction (`HandStop::way`): count, then per line its
/// index, its count and per stop its place in the line's `LBH1` list and the heading as f32 bits. All three come before
/// every block whose reading plans a bus line's stops (`LAF1`, `LBO2`).
/// A trailing `LBK1` block (T-4080, level 40, after `LBY1`) gives the kept bus stops (`bus::keep`): count, then per
/// kept stop with a name or a connection that holds its place (mm, from the last one's), its name and those connections
/// (count, then per connection 0 and a node index for a station, 1 and a kept stop's index here for a kept stop);
/// without it there are none.
/// A load then drops those no bus stop took (`Network::drop_keeps_except`).
/// A trailing `LAP1` block (T-4048, level 41, after `LBK1`) gives the station pairs the player separated
/// (`Network::apart`): count, then node pairs in the dense ids, as `LNK1`; without it none are.
/// A trailing `LAF1` block (T-4380, level 42, after `LAP1`) gives the by-hand bus lines whose route start is no stop
/// (`BusRoute::first_off`): count, then line indexes; without it every start is one.
/// A trailing `LOF1` block (T-3742, level 43, after `LAF1`) gives the slots of lines a player held at an offset from
/// where the spacing placed them (`Network::line_offset`): count, then per slot the line index, the slot and the
/// offset's f32 bits; without it none are held. The saved phases already include the offsets. A slot of at least
/// `SLOTS` is a weekend one (`Network::line_offset_rest`, slot minus `SLOTS`) and has one more value, its held
/// phase's f32 bits (`line_hold_rest`), which `LWP1` does not carry.
/// A trailing `LMV1` block (T-4550, level 44, after `LOF1`) gives the trains the player moved off their pattern
/// (`Network::line_moves`, waiting ones included) and the lines with auto-space on (`line_autospace`): count, then per
/// move its line index, run, 0 (the player's) or 1 (moved with another train), kind of day (`WEEKDAYS`, `WEEKEND`), its
/// key's f64 bits and its seconds' f32 bits (`moves::Move`); then count and the line indexes with auto-space on. Without
/// it no train is moved. A move no build writes (`moves::saveable`) or a line past the save's refuses the save as damaged.
/// A trailing `LBO1` block (T-4013, level 38, legacy) gave rail lines' both-ways boarding-only or disembarking-only
/// stops; decoded as both runs. `LBO2` (T-4333, after `LMP1`) replaces it with per-direction packed kinds (`pack_only`)
/// on both rail and bus lines: count, then per line its index, its count and per stop its place in the line's stops
/// (rail `line_stops`, bus `plan_route`) and its packed kind.
/// A trailing `LBN1` block (T-3949, level 44, after `LOF1`) gives the pieces'
/// bundles (`EdgeData::bundle`): count, then per bundle its pieces' count and per piece its edge index and slot, the
/// ids renumbered 1 up in order. Written whenever the bundles are known, even with none; a save without it is from
/// before bundles and finds them once on load (`legacy::find_bundles`).
/// A trailing `LSJ1` block (T-4043, level 46, after `LMV1`) gives the stations with more than one stop node: count, then
/// per stop node after its station's first (in node order) its node index and the first's; without it each stop node is
/// a station of its own. No tool makes one yet (Join to station, T-3964).
/// A trailing `LPX1` block (T-4517, level 47, after `LSJ1`) gives the stop nodes with platforms past the two their axis
/// names (a station on 4 tracks has four): count, then per stop node its node index, its count and each platform's
/// place as the platforms block's (bundle + 1 or 0, slot, middle in mm), all as long as the node's others; without it
/// every stop node has at most the two. A platform's id is not saved: a load numbers them again, node by node.
/// Trailing `LPF1` (T-4771, level 49, after `LPX1`, keyed by stop index) and `LPF2` (T-4910, after `LSS1`, keyed by
/// dense node id) blocks are read from saves made before stored runs (level 72) into the load table; `LPF2` is written
/// only when such a save is written back before a load (frame conversion): count, then per line its index, its count
/// and per pick its station's dense node id, the side and the platform's slot (at an anchor its track's slot on the
/// piece). A line's one-way stops, stand-ins and platform picks are in `LRS1`.
/// A trailing `LFC1` block (T-3976, level 55, after `LXS1`) gives the platforms' faces (`PlatformAt::On`): count, then
/// per stop node with a platform that has one its node index, its count and per such platform its track's slot on the
/// anchor's piece and its faces; without it no platform has one (every platform from before takes no room). From level
/// 57 (T-3977) until `T-8689.level`, bits 2 to 5 said what each edge is for (`blocks::mid::OLD_USES`).
/// A trailing `LSS1` block (T-5170, after `LTW2`) gives each station's stored spread pushes (`Station::spread`): written
/// whenever spreads are known and at least one live station is faced or has pushes (even with count 0, so a Side
/// station with track later drawn beside it stays unspread across reload); without it, older saves auto-compute
/// spreads once on load (`Network::init_legacy_spreads`).
/// A trailing `LTE1` block (T-5403, after `LXS2`) gives each piece's stored per-track end tapers/eases (`TrackEase`):
/// count, then per piece its dense edge index, ease count, and per ease its track slot, `[da, db]` and `[pos_a, pos_b]`
/// (signed 0.1 mm), and `[len_a, len_b]` (unsigned 0.1 mm); without it, older saves load with empty eases. It is only
/// read now: each record loads over the whole piece in its piece's shape (`LTE1` pieces were never joined).
/// A trailing `LTE2` block (T-5418b, after `LTE1`'s place) is what is written instead: the same per piece, a track's slot
/// repeated for each of its records, each record followed by its window `[w0, w1]` (signed 0.1 mm, an open bound as
/// `i32::MIN` / `i32::MAX`) and its shape (unsigned, `lateral::Shape::code`).
/// A trailing `LBZ1` block (T-5565, after `LRS1`) gives the bus lines whose buses are other than Standard: count, then
/// line index and `bus::BusSize::code`; without it every bus line's are Standard.
/// A trailing `LBL1` block (T-5729, after `LBZ1`) lists the closed rail loop lines stored as balloons: count, then
/// line index; without it every closed rail loop is a circle (older saves below `BALLOON_LEVEL` fill it once from
/// `lap_kind` on load).
/// A trailing `LKU1` block (T-5667, after `LBL1`) lists the closed rail loop lines whose loop kind is not set yet
/// (`LoopKind::None`): count, then line index.
/// Level 44 (T-3953) also writes the network as TWT7 (`MAGIC_TWT7`); the blocks above follow its body unchanged. TWT7's
/// own changes go by its body level (`BODY_LEVEL`), not this one.
/// TWT7 body level 3 and up (T-3959) holds stations' platforms as records.
/// Level 44 is the track rework's (T-3444, tracksync of 11-28: `LBN1` and TWT7 after master's 39 to 43). Its builds
/// before that wrote 39 to 42 for `LBN1`, TWT7 and its body levels, so a save at 39 to 42 may hold `LBN1` and TWT7 or
/// master's blocks of those levels; every read goes by a block's tag or the magic, none by a level from 39 to 44.
/// T-3974: the speed limit, km/h, a save's old crossover diagonal (T-338) loads with: the 50 km/h it was held to.
const OLD_CROSSOVER_KMH: u16 = 50;
const MAGIC: &[u8; 4] = b"TWT4";
/// TWT5 (T-125) is TWT4 byte for byte except that the metres are in the Lambert conformal world
/// frame (`frame.rs`). TWT4 and older are always the legacy equirectangular frame, and a network
/// in that frame still encodes as TWT4, identical to what earlier builds wrote.
const MAGIC_TWT5: &[u8; 4] = b"TWT5";
/// TWT6 (T-306) is TWT5 byte for byte except that the metres are in the Mercator frame of the whole
/// Earth (`frame.rs`); the origin fields keep the game's home origin, which the frame does not use.
/// Radii are ground metres, as the player set them.
const MAGIC_TWT6: &[u8; 4] = b"TWT6";
/// TWT7 (T-3953, track rework stage 3b, notes/T-3444-design/07-saves.md) is what this build writes, in every frame: the
/// same 20 bytes as TWT6 (magic, origin), then its body level, the frame (`FrameKind`), the running side, and a body
/// of nodes, stations naming their node, line sets, and bundles of tracks (`body`), then the lines as TWT6's but for
/// each path entry's track slot and the line's kept return run (body level 2, `path_out`), and every trailing block as
/// TWT6's. Until the rework's later stages each piece is one bundle, `LBN1` still groups pieces into quad,
/// and a station is still its node. TWT4 to TWT6 are read as the old model (`read_old_body`) and written again as
/// TWT7; the app keeps the old bytes (`old-model-<slot>`).
const MAGIC_TWT7: &[u8; 4] = b"TWT7";
/// T-3953: the layout of TWT7's body this build writes and reads up to, counted on its own (07-saves "The body
/// level"). A higher one is a newer build's layout: the decoder reads nothing of it and says so (`NEWER_FORMAT`).
/// Level 2 (T-3954): a line's path entries name their track's slot, and a line keeps its routed return run; level 1
/// reads as before, its returns routed on load. Level 3 (T-3959, stage 4a1): a station's platforms are records of their
/// own after the stations, and each line stop has its stored out and back stop points (none yet); levels 1 and 2 read
/// a station's platform length and one-track way from the station.
/// Level 4 (T-4031, stage a): a bundle with any track end joined (left, right or loose) sets its flags' bit 8, and
/// then each track's varint is followed by its joins (end a in bits 0-1, end b in 2-3, `Join::code`); levels 1 to 3
/// held single track's two joins in the flags' bits 8-11.
/// Level 5 (T-4085): a track still in the blueprint on a constructed bundle (`TrackRec::planned`) sets bit 4 of its
/// joins, which are written whenever a track of the bundle is joined or planned; levels 1 to 4 hold none.
/// Level 6 (T-4520): a constructed track held running both ways until the planned track beside it is built
/// (`TrackRec::held`, `Tracks::holds`) sets bit 5 of its joins; levels 1 to 5 hold none.
/// Level 7 (T-4067): a track end linked by hand (`Join::Link`) sets bit 6 (end a) or 7 (end b) of its joins, its code
/// there 0, and each such end's link follows as a varint, a's first; levels 1 to 6 hold none.
/// Level 8 (T-4826): a track end with an id (`TrackRec::end`) sets bit 8 (end a) or 9 (end b) of its joins, its id following
/// as a varint, a's first, and a linked end (bits 6 and 7) has no link number after it; after the bundles, the nodes'
/// pairs of track end ids (`Network::node_conns`): a count, then per node its number, a count and the pairs. Level 7's
/// link numbers fold into ids and pairs on load (`fold_links`).
/// Level 9 (T-3973): the line sets are filled in. Each is a track's purpose, "Only for" its lines: its count, then its
/// lines as the dense indexes the lines are written under (a line no longer there left out). A track open only to a set
/// writes purpose 1 in bits 2-3 of its varint (the way word, not the joins') and the set's place in the table after it,
/// before its joins; purpose 0 is any line, as levels 1 to 8 hold every track. T-5501: purposes are retired; a load
/// reads past the sets and a track's set place and drops them, and a save writes no sets and purpose 0.
/// Level 10 (T-4754): node and vertex levels are in fifths of a level (`Lv`); levels 1 to 9 hold whole levels.
/// Level 11 (T-4775): a track whose way is the player's (`TrackRec::set`) sets bit 10 of its joins (`SET_BIT`); below it
/// none is, and a load pins the ways of 3+ tracks as they ran then (`pin_old_bundle_ways`).
/// Level 12 (T-4727): a track with a base offset of its own (`TrackRec::off`, single track's) sets bit 4 of its varint, the
/// offset profile 07-saves reserved: after its joins, the offset in cm and its spread zones' count (0; a zone is counted
/// unread). Below it no track has one.
/// Level 13 (T-6082): a double's tracks also carry `SET_BIT`; below it a double whose way is not its default loads as
/// set.
/// Level 14 (T-6108): 3+ tracks keep their stored ways instead of taking them from connections; below it (levels 11-13)
/// a load stores what unset 3+ tracks ran (`store_old_votes`).
/// Level 15 (T-6119): level 15-16 saves may hold `OPEN_BIT..OPEN_BIT + 2` (dropped D5 openings), which a load
/// promotes to the track's player-set way.
/// Level 16 (T-6611): bit 10 of a piece's flags records that it was laid as a crossover.
/// Level 17 (T-7128): single-track ends laid as a branch set bits `BRANCH_BIT` and `BRANCH_BIT + 1` of their track's joins.
/// Level 18 (T-7959): a piece's corners have no levels, and after them come its ramps (`EdgeData::ramps`): a count, then per
/// ramp where it starts and its length in 0.1 mm and the level it reaches; the planned pieces of `LMP1` the same. Below it a
/// load places the ramps from the corners' levels, once (`decide_ramps`).
pub const BODY_LEVEL: u32 = KIND_BODY_LEVEL;
/// T-4754: the first body level whose levels are in fifths. Its own number, so a landing at a body level another change
/// took renumbers this one line (`BODY_LEVEL` follows).
const FIFTHS_BODY: u32 = 10;
/// The body level that holds track end ids and node pairs (T-4826), and the bit of a track's joins where its ids start
/// (end a, then end b). Reading and writing key on these two and nowhere else: when another change takes body level 8
/// first, this one moves to the next level by changing the first number (and `BODY_LEVEL` to the newest level any record
/// uses); a save below it still reads its links as level 7 wrote them.
const CONNS_BODY_LEVEL: u32 = 8;
const CONNS_ID_BIT: u32 = 8;
const _: () = assert!(BODY_LEVEL >= CONNS_BODY_LEVEL);
/// The body level from which a save may hold track purposes (T-3973: the line-set table and purpose 1 in a track's
/// varint), which a load reads past (T-5501).
const PURPOSE_BODY_LEVEL: u64 = 9;
const _: () = assert!(BODY_LEVEL as u64 >= PURPOSE_BODY_LEVEL);
/// The body level that holds a track's set way (T-4775) and its bit in the track's joins, their own constants like the two
/// above: another change taking body level 11 or bit 10 first moves these (and `BODY_LEVEL`).
const SET_BODY_LEVEL: u64 = 11;
const SET_BIT: u32 = CONNS_ID_BIT + 2;
const _: () = assert!(BODY_LEVEL as u64 >= SET_BODY_LEVEL);
/// The body level that holds a track's base offset (T-4727), its own constant like the ones above: another change taking
/// body level 12 first moves this (and `BODY_LEVEL`).
const OFFSET_BODY_LEVEL: u64 = 12;
const _: () = assert!(BODY_LEVEL as u64 >= OFFSET_BODY_LEVEL);
/// The body level from which a double's tracks also carry `SET_BIT` (T-6082, R55).
const WAYS_BODY_LEVEL: u64 = 13;
const _: () = assert!(BODY_LEVEL as u64 >= WAYS_BODY_LEVEL);
/// The body level from which 3+ tracks keep their stored ways; levels 11-13 store their old voted ways on load (T-6108).
const LAID_BODY_LEVEL: u64 = 14;
const _: () = assert!(BODY_LEVEL as u64 >= LAID_BODY_LEVEL);
/// Read-only body level and join bits for level 15-16 saves that may hold dropped D5 exact-stop openings.
const OPEN_BODY_LEVEL: u64 = 15;
const OPEN_BIT: u32 = SET_BIT + 1;
const _: () = assert!(BODY_LEVEL as u64 >= OPEN_BODY_LEVEL);
const XO_BODY_LEVEL: u64 = 16;
const _: () = assert!(BODY_LEVEL as u64 >= XO_BODY_LEVEL);
/// Single-track branch-end marks (T-7128): bit `BRANCH_BIT` for end a, `BRANCH_BIT + 1` for end b.
const BRANCH_BODY_LEVEL: u64 = 17;
const BRANCH_BIT: u32 = OPEN_BIT + 2;
const _: () = assert!(BODY_LEVEL as u64 >= BRANCH_BODY_LEVEL);
/// The body level from which a piece's ramps are stored where they lie (T-7959).
const RAMPS_BODY_LEVEL: u32 = 18;
const KIND_BODY_LEVEL: u32 = 19;
const _: () = assert!(BODY_LEVEL >= RAMPS_BODY_LEVEL);

/// T-3953: the network bytes are in the model from before the track rework (TWT4, TWT5, TWT6), which a load converts.
pub fn is_old_model(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && (&bytes[..4] == MAGIC || &bytes[..4] == MAGIC_TWT5 || &bytes[..4] == MAGIC_TWT6)
}

/// T-3948: the error `decode` gives for a network in a format newer than this build reads.
pub const NEWER_FORMAT: &str = "a track save from a newer version";

/// T-3948: whether a network's magic is one this build cannot read because a newer build wrote it: `TWT8` and
/// later (builds before the track rework refuse `TWT7` the same way). The app makes the same test
/// (`isNewerTrackFormat`, workers/saveFile.ts).
pub fn is_newer_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[..3] == b"TWT" && bytes[3] > b'7' && bytes[3].is_ascii_alphanumeric()
}

/// One trailing block in `BLOCKS`: its 4-byte wire tag, optional writer (`None` for read-only
/// legacy blocks), reader (run past the tag, where the save has the block), and a step run before it whether the save
/// has the block or not.
pub struct Block {
    pub tag: &'static [u8; 4],
    write: Option<Writer>,
    read: Reader,
    before: Option<fn(&mut blocks::DecodeCtx)>,
}
type Writer = fn(&mut W, &blocks::EncodeCtx, &[u8; 4]);
type Reader = fn(&mut R, &mut blocks::DecodeCtx) -> Result<(), String>;

const fn rw(tag: &'static [u8; 4], write: Writer, read: Reader) -> Block {
    Block { tag, write: Some(write), read, before: None }
}

const fn ro(tag: &'static [u8; 4], read: Reader) -> Block {
    Block { tag, write: None, read, before: None }
}

const fn after(before: fn(&mut blocks::DecodeCtx), block: Block) -> Block {
    Block { before: Some(before), ..block }
}

/// T-1826: the trailing blocks this build reads, in the order they are written. A block it does not
/// know stops the decoder, which then reports the bytes left over (`decode_read`).
pub const BLOCKS: [Block; 82] = [
    rw(b"LUI1", blocks::early::write_lui1, blocks::early::read_lui1),
    rw(b"LNK1", blocks::early::write_lnk1, blocks::early::read_lnk1),
    rw(b"LAU1", blocks::early::write_lau1, blocks::early::read_lau1),
    rw(b"LHS1", blocks::early::write_lhs1, blocks::early::read_lhs1),
    ro(b"LBS1", blocks::early::read_lbs::<false>),
    rw(b"LBS2", blocks::early::write_lbs2, blocks::early::read_lbs::<true>),
    rw(b"LRT1", blocks::early::write_lrt1, blocks::early::read_lrt1),
    rw(b"LGR1", blocks::early::write_lgr1, blocks::early::read_lgr1),
    rw(b"LGL1", blocks::early::write_lgl1, blocks::early::read_lgl1),
    rw(b"LOR1", blocks::early::write_lor1, blocks::early::read_lor1),
    rw(b"LPH1", blocks::early::write_lph1, blocks::early::read_lph1),
    rw(b"LSP1", blocks::early::write_lsp1, blocks::early::read_lsp1),
    ro(b"LFR1", blocks::early::read_lfr::<1>),
    ro(b"LFR2", blocks::early::read_lfr::<2>),
    rw(b"LFR3", blocks::early::write_lfr3, blocks::early::read_lfr::<3>),
    rw(b"BLD1", blocks::early::write_bld1, blocks::early::read_bld1),
    after(blocks::early::undate_planned, rw(b"LBD1", blocks::early::write_lbd1, blocks::early::read_lbd1)),
    rw(b"LBP1", blocks::early::write_lbp1, blocks::early::read_lbp1),
    ro(b"LHO1", blocks::early::read_lho1),
    ro(b"LMN1", blocks::early::read_lmn1),
    rw(b"LBH1", blocks::early::write_lbh1, blocks::early::read_lbh1),
    after(blocks::early::default_ways, rw(b"LOW1", blocks::early::write_low1, blocks::early::read_low1)),
    rw(b"LSL1", blocks::early::write_lsl1, blocks::early::read_lsl1),
    ro(b"LPC1", blocks::early::read_lpc1),
    ro(b"LTW1", blocks::early::read_ltw1),
    rw(b"LPS1", blocks::early::write_lps1, blocks::early::read_lps1),
    rw(b"LWE1", blocks::early::write_lwe1, blocks::early::read_lwe1),
    rw(b"LOS1", blocks::early::write_los1, blocks::early::read_los1),
    rw(b"LPD1", blocks::early::write_lpd1, blocks::early::read_lpd1),
    rw(b"LHR1", blocks::early::write_lhr1, blocks::early::read_lhr1),
    rw(b"LFZ1", blocks::early::write_lfz1, blocks::early::read_lfz1),
    rw(b"LSN1", blocks::early::write_lsn1, blocks::early::read_lsn1),
    rw(b"LFD1", blocks::early::write_lfd1, blocks::early::read_lfd1),
    rw(b"LGN1", blocks::mid::write_lgn1, blocks::mid::read_lgn1),
    rw(b"LRA1", blocks::mid::write_lra1, blocks::mid::read_lra1),
    rw(b"LWP1", blocks::mid::write_lwp1, blocks::mid::read_lwp1),
    rw(b"LFB1", blocks::mid::write_lfb1, blocks::mid::read_lfb1),
    rw(b"LBR1", blocks::mid::write_lbr1, blocks::mid::read_lbr1),
    rw(b"LBT1", blocks::mid::write_lbt1, blocks::mid::read_lbt1),
    rw(b"LBQ1", blocks::mid::write_lbq1, blocks::mid::read_lbq1),
    ro(b"LBO1", blocks::mid::read_lbo1),
    rw(b"LBE1", blocks::mid::write_lbe1, blocks::mid::read_lbe1),
    rw(b"LBA1", blocks::mid::write_lba1, blocks::mid::read_lba1),
    rw(b"LBY1", blocks::mid::write_lby1, blocks::mid::read_lby1),
    rw(b"LBW1", blocks::mid::write_lbw1, blocks::mid::read_lbw1),
    rw(b"LBK1", blocks::mid::write_lbk1, blocks::mid::read_lbk1),
    rw(b"LAP1", blocks::mid::write_lap1, blocks::mid::read_lap1),
    rw(b"LAF1", blocks::mid::write_laf1, blocks::mid::read_laf1),
    rw(b"LOF1", blocks::mid::write_lof1, blocks::mid::read_lof1),
    rw(b"LBN1", blocks::mid::write_lbn1, blocks::mid::read_lbn1),
    rw(b"LMV1", blocks::mid::write_lmv1, blocks::mid::read_lmv1),
    rw(b"LSJ1", blocks::mid::write_lsj1, blocks::mid::read_lsj1),
    rw(b"LPX1", blocks::mid::write_lpx1, blocks::mid::read_lpx1),
    ro(b"LPF1", blocks::mid::read_lpf1),
    rw(b"LXS1", blocks::mid::write_lxs1, blocks::mid::read_lxs1),
    rw(b"LRW1", blocks::mid::write_lrw::<0>, blocks::mid::read_lrw::<0>),
    rw(b"LFC1", blocks::mid::write_lfc1, blocks::mid::read_lfc1),
    rw(b"LMP1", blocks::mid::write_lmp1, blocks::mid::read_lmp1),
    rw(b"LBO2", blocks::mid::write_lbo2, blocks::mid::read_lbo2),
    rw(b"LEX1", blocks::mid::write_lex1, blocks::mid::read_lex1),
    rw(b"LRW2", blocks::mid::write_lrw::<1>, blocks::mid::read_lrw::<1>),
    ro(b"LTW2", blocks::late::read_ltw2),
    rw(b"LSS1", blocks::late::write_lss1, blocks::late::read_lss1),
    rw(b"LPF2", blocks::late::write_lpf2, blocks::late::read_lpf2),
    ro(b"LXS2", blocks::late::read_lxs2),
    ro(b"LTE1", blocks::late::read_lte::<false>),
    rw(b"LTE2", blocks::late::write_lte2, blocks::late::read_lte::<true>),
    rw(b"LRS1", blocks::late::write_lrs1, blocks::late::read_lrs1),
    rw(b"LBZ1", blocks::late::write_lbz1, blocks::late::read_lbz1),
    after(blocks::late::default_circles, rw(b"LBL1", blocks::late::write_lbl1, blocks::late::read_lbl1)),
    rw(b"LKU1", blocks::late::write_lku1, blocks::late::read_lku1),
    rw(b"LXD1", blocks::late::write_lxd1, blocks::late::read_lxd1),
    rw(b"LXT1", blocks::late::write_lxt1, blocks::late::read_lxt1),
    after(blocks::late::place_runs, ro(b"LLT1", blocks::late::read_llt1)),
    rw(b"LLG1", blocks::late::write_llg1, blocks::late::read_llg1),
    rw(b"LPN1", blocks::late::write_lpn1, blocks::late::read_lpn1),
    rw(b"LEK1", blocks::late::write_lek1, blocks::late::read_lek1),
    rw(b"LES1", blocks::late::write_les1, blocks::late::read_les1),
    rw(b"LOT1", blocks::late::write_lot1, blocks::late::read_lot1),
    rw(b"LWT1", blocks::late::write_lwt1, blocks::late::read_lwt1),
    rw(b"LTY1", blocks::early::write_lty1, blocks::early::read_lty1),
    after(blocks::mid::assign_marks, rw(b"LNB1", blocks::mid::write_lnb1, blocks::mid::read_lnb1)),
];
/// T-1826: the save level this build writes into the game header (`level`) and reads up to. Raised
/// with every new block, every new field inside a header field (a new top-level header field is seen
/// as unknown on its own) and every new meaning of existing bytes, so an older build knows a newer
/// save even when it has nothing left over, and refuses to open it (T-4014). Saves from before it have none, read
/// as 0.
/// T-5044: it is not a number in any file a change edits: it is save-levels/BASE plus one for each `*.level` file in
/// that folder (build.rs, `TW_SAVE_LEVEL`; the app's `SAVE_LEVEL` counts the same in vite.config.ts), so two trees that each
/// raise it add two files and land in either order. A change that raises it adds `save-levels/<task id>.level`: the first
/// line says what the level adds, an optional `blocks: LXX1 ...` line names the blocks it adds to `BLOCKS`
/// (`every_written_block_is_listed_and_counted_in_the_level` checks them against the count). A task that raises it twice adds two files.
/// Levels up to 59 are history, kept here: Level 48 (T-3961) adds no bytes: a save at 47 or lower has its station nodes
/// joined into anchors on load (`OLD_NODE_STATIONS`). Level 49 (T-4771): `LPF1`. Level 50 (T-3980): `LXS1`. Level 51 (T-4826):
/// TWT7 body level 8, track end ids and each node's pairs. Level 52 (T-3973): TWT7 body level 9, tracks open only to
/// some lines. Level 53 (T-4929): `LRW1`. Level 54 (T-4754) adds no bytes: TWT7 body level 10 holds
/// levels in fifths, which an older build's header check refuses before it reads them.
/// Level 55 (T-3976): `LFC1`.
/// Level 56 (T-4775) adds no bytes: TWT7 body level 11 holds tracks whose way is the player's, a bit in their joins.
/// Level 57 (T-3977) adds no block: a platform's face byte holds what each of its edges is for.
/// Level 58 (T-4727): TWT7 body level 12, single track's base offset.
/// Level 59 (T-4829) adds no block: a platform's face byte holds the sides it is to have once Construct runs.
pub const LEVEL: u32 = parse_level(env!("TW_SAVE_LEVEL"));
const fn parse_level(s: &str) -> u32 {
    let b = s.as_bytes();
    let (mut n, mut i) = (0u32, 0);
    while i < b.len() {
        n = n * 10 + (b[i] - b'0') as u32;
        i += 1;
    }
    n
}
/// T-5474: the first level whose tracks' `LTE2` records hold where their ends meet the rails across their nodes; a save
/// below it has them stored once on load (`TrackWorld::store_missing_ends`).
pub const ENDS_LEVEL: u32 = 73;
/// T-5600: the first level whose stored platform slots and stop sides at a node read its axis from all its ends
/// (`derive_node`); a save below it read the lowest end's, and is turned once on load (`remap::home_saved`).
pub const AXIS_LEVEL: u32 = 76;
/// T-5656: the first level whose platform faces are stored against their own piece's direction; a save below it stored
/// them against the compass, and has them turned once after its first derive (`Network::faces_onto_pieces`).
pub const FACE_LEVEL: u32 = 77;
/// T-5729: the first level whose balloon loop lines are stored in `LBL1` (after T-5656's level 77); a save below it
/// fills `line_balloon` once from `lap_kind` on load.
pub const BALLOON_LEVEL: u32 = 78;
pub const LEGACY_04_LEVEL: u32 = 41;
pub const TWO_WAY_END_LEVEL: u32 = 96;
const _: () = assert!(LEVEL >= TWO_WAY_END_LEVEL);
/// T-6029: the first level whose `LRS1` flag 16 stores `RunStop::one` (a player's one-way stop); a save below it sets
/// `one` once from its pins on load (`runs::ones_from_old_pins`).
pub const ONES_LEVEL: u32 = 81;
/// T-6111 / T-6146 / T-6150 / T-6551: the first level whose joints all store their track-end ids and pairs (no guessed
/// pairs or non-meeting multi-joins between 2+ pieces); a save or clip below it settles joins once after its first derive
/// (`Network::settle_old_joins`).
pub const STORED_JOINS_LEVEL: u32 = 94;
/// First level with linked singles' end ramps in their own stored profiles (no new bytes).
pub const LINKED_ENDS_LEVEL: u32 = 98;
const _: () = assert!(LEVEL >= LINKED_ENDS_LEVEL);
/// First level whose stored joins between 2+ track pieces meet within `LEAD_M`; saves below it ease unmet ends once on
/// load (`Network::meet_old_joins`, no new bytes).
pub const MEETING_JOINS_LEVEL: u32 = 100;
const _: () = assert!(LEVEL >= MEETING_JOINS_LEVEL);
/// First level where every unpaired rail of a 2+ track piece meeting another within `LEAD_M` at a node is paired,
/// including hand-linked ends and onto an already-paired rail; saves below it pair missing meets once on load
/// (`Network::pair_met_ends`, no new bytes).
pub const MET_PAIRS_LEVEL: u32 = 103;
const _: () = assert!(LEVEL >= MET_PAIRS_LEVEL);
/// First level where lines through passing tracks already keep the straight through track; saves below it route rail
/// lines that take a passing stretch's side track without stopping there again once on load (no new bytes).
pub const THROUGH_TRACK_LEVEL: u32 = 104;
const _: () = assert!(LEVEL >= THROUGH_TRACK_LEVEL);
/// First level whose `LEK1` rows hold headway lines as well as count lines, each counted without the stored wait itself,
/// on every train's own timetable and with each wait behind a faster line once (`capacity::stretches`), count lines at most `timing::TRAINS_PER_END_GAP`'s share; saves below it search
/// every line's whole-gap end stands once on load (`Network::end_k_old`, no new bytes).
pub const END_GAPS_LEVEL: u32 = 141;
const _: () = assert!(LEVEL >= END_GAPS_LEVEL);
/// Older Manual plain bus stops predate BRT station snapping.
pub const BUS_STATIONS_LEVEL: u32 = 109;
const _: () = assert!(LEVEL >= BUS_STATIONS_LEVEL);
/// First level whose placed bus stops store the station they are at (`LBA1`); saves below it store it once on load
/// (`bus::store_hand_stations`).
pub const HAND_STATIONS_LEVEL: u32 = 112;
const _: () = assert!(LEVEL >= HAND_STATIONS_LEVEL);
/// First level whose bus routes store the stations their ends are at (`LBY1`); saves below it store them once on load
/// (`bus::store_end_stations`).
pub const END_STATIONS_LEVEL: u32 = 114;
const _: () = assert!(LEVEL >= END_STATIONS_LEVEL);
/// Older saves sort unpicked stops at built passing stations once on load.
pub const LOCALS_OUT_LEVEL: u32 = 135;
const _: () = assert!(LEVEL >= LOCALS_OUT_LEVEL);
/// First level whose lines hold no detour an older load's repairs stored; a save below it, but from after 0.4, has its
/// lines with one routed again once on load (`relay_detours`, no new bytes).
pub const DETOURS_LEVEL: u32 = 116;
const _: () = assert!(LEVEL >= DETOURS_LEVEL);
/// First level whose deletes keep the kept track of a narrowed stretch joined; saves below it join the cut ends once on
/// load (`Network::join_cut_singles`, no new bytes).
pub const CUT_JOINED_LEVEL: u32 = 117;
const _: () = assert!(LEVEL >= CUT_JOINED_LEVEL);
/// Older lines may have a stop on just one run without its LRS1 one-way mark.
pub const ONE_WAY_MARKS_LEVEL: u32 = 129;
const _: () = assert!(LEVEL >= ONE_WAY_MARKS_LEVEL);
/// First level whose `LRS1` lists hold the platforms trains turn back on at a line's end; in saves below it one is an end
/// open to any platform, and their ends are given the platforms their trains used once on load (`light_old_ends`).
pub const LIT_LEVEL: u32 = 131;
const _: () = assert!(LEVEL >= LIT_LEVEL);
/// First level whose lines all keep the rule for running against a track's way (`Network::ways_along`); in saves below it a
/// line whose stored way breaks it takes another once on load (`route_broken_lines`).
pub const ONE_CROSSOVER_LEVEL: u32 = 133;
const _: () = assert!(LEVEL >= ONE_CROSSOVER_LEVEL);
/// First level whose `LTY1` names every type of train a line runs; saves below it name the types a player picks, and the
/// others are found on load (`give_types`).
pub const LINE_MODES_LEVEL: u32 = 138;
const _: () = assert!(LEVEL >= LINE_MODES_LEVEL);
/// First save level that distinguishes new unfaced stations from legacy stations.
pub const LEGACY_LEVEL: u32 = 93;
/// Historical boundary for saves written with station pushes separate from ramps. Loading keeps both as saved.
pub const PUSHFREE_LEVEL: u32 = 87;
const _: () = assert!(LEVEL >= STORED_JOINS_LEVEL);
const _: () = assert!(LEVEL >= LEGACY_LEVEL);
/// How many blocks `BLOCKS` held at save-levels/BASE; each `*.level` file that adds one lists it.
#[cfg(test)]
const BLOCKS_AT_BASE: usize = 54;
/// T-3759: the last level from before stations could be unbound from their complex's name; a typed
/// station there showed its own name, so loading one makes such a station unbound (the app's pass).
pub const OLD_BOUND_NAMES: u32 = 26;
/// T-3750: the last level whose station buildings all carry a name, a copy of a station's for one the
/// player never named; from 24 an empty name is none, and the building shows its complex's.
pub const OLD_BUILDING_NAMES: u32 = 23;
/// T-3767: the last level whose bus and ferry lines always set three rows at the default hours, whatever the
/// game's; such a save's bus and ferry lines take those as their own (`pin_old_buses`), so it runs as it did.
pub const OLD_BUS_ROWS: u32 = 28;
/// T-3961: the last level written while stations were nodes joining two pieces (4b's `legacy::station_merge` makes them
/// anchors on load, `TrackApi::load`).
pub const OLD_NODE_STATIONS: u32 = 47;
/// T-3647: the last level written by builds where a station on single track made its run two-way (v0.3.5 and
/// older; T-3386 changed the rule after it, and v0.4.0 wrote 21).
pub const OLD_STATION_WAYS: u32 = 18;
/// The last level written before a line had to run one full cycle; such a save's lines that ran then but close no cycle
/// now are mended once, free, as it loads (`wasm/mend.rs`), as old turnbacks were (`OLD_TURNBACKS`). A
/// fixed literal (not `LEVEL - 1`), so later save-level bumps never run the mend again.
pub const OLD_CYCLES: u32 = 73;

/// T-5668: first save level where a loop's laps must close (I1) and runs-once is read from the stored return;
/// saves below this level have any loop whose lap does not close mended once, free, on load (`wasm/mend.rs`).
pub const LOOPS_LEVEL: u32 = 80;
/// T-5049: the last level written before turns ran over real turnback crossovers. Such a save's build laid them as it
/// loaded, so a line it holds with no way back ran then and is one the mend takes too.
pub const OLD_TURNBACKS: u32 = 63;

/// The step a part takes in an entry's slot varint: slot + 1 runs 0-16.
const PART_STEP: u64 = 17;

/// An edge's kind in the flag bits 8-10. Regular and high speed write nothing here (high speed keeps
/// bit 6), so their saves are byte for byte what earlier builds wrote and earlier builds read them.
#[cfg(test)]
fn edge_kind_bits(kind: TrackKind) -> u64 {
    if (kind as u8) < 2 { 0 } else { (kind as u64) << 8 }
}

enum OutPlace {
    At(PlatformAt),
    Slot(u8),
}

/// Line `l`'s stop blocks from an older save not yet loaded (`load_table`, for `convert_frame`); empty once loaded.
fn saved_stops(net: &Network, l: u32) -> &SavedStops {
    static NONE: SavedStops = SavedStops { ones: Vec::new(), picks: Vec::new(), plats: Vec::new(), back: None };
    net.load_table.lines.get(l as usize).unwrap_or(&NONE)
}

struct W(Vec<u8>);
impl W {
    fn tag(&mut self, tag: &[u8; 4]) {
        self.0.extend_from_slice(tag);
    }
    /// A counted list: how many items there are, then each as `put` writes it.
    fn count<T>(&mut self, items: impl IntoIterator<Item = T>, mut put: impl FnMut(&mut W, T)) {
        let items: Vec<T> = items.into_iter().collect();
        self.u(items.len() as u64);
        for x in items {
            put(self, x);
        }
    }
    /// The block `tag` with its counted list, left out for an empty one; whether it was written.
    fn list<T>(&mut self, tag: &[u8; 4], items: impl IntoIterator<Item = T>, put: impl FnMut(&mut W, T)) -> bool {
        let mut items = items.into_iter().peekable();
        let any = items.peek().is_some();
        if any {
            self.tag(tag);
            self.count(items, put);
        }
        any
    }
    /// A `list` of the `ids` (`blocks::picked`) with a number, each its place in the save and the number.
    fn numbers(&mut self, tag: &[u8; 4], ids: &[u32], of: impl Fn(u32) -> Option<u64>) -> bool {
        self.list(tag, blocks::picked(ids, of), |w, (i, v)| w.all([i, v]))
    }
    /// A `list` of the places in the save of the `ids` that are `marked`.
    fn marked(&mut self, tag: &[u8; 4], ids: &[u32], marked: impl Fn(u32) -> bool) {
        self.list(tag, blocks::picked(ids, |id| marked(id).then_some(())), |w, (i, ())| w.u(i));
    }
    /// A `list` of the `ids` that have a list of their own, each its place in the save and that list, counted.
    fn lists<T>(&mut self, tag: &[u8; 4], ids: &[u32], of: impl Fn(u32) -> Vec<T>, put: impl Fn(&mut W, T)) {
        self.list(tag, blocks::picked(ids, |id| Some(of(id)).filter(|v| !v.is_empty())), |w, (i, v)| {
            w.u(i);
            w.count(v, &put);
        });
    }
    /// Numbers one after another, with no count.
    fn all(&mut self, v: impl IntoIterator<Item = impl Into<u64>>) {
        v.into_iter().for_each(|x| self.u(x.into()));
    }
    /// A counted list of numbers, each as the step from the last.
    fn deltas(&mut self, v: impl IntoIterator<Item = u32>) {
        let mut prev = 0i64;
        self.count(v, |w, x| {
            w.i(x as i64 - prev);
            prev = x as i64;
        });
    }
    /// A point as the mm step from `at`, which moves to it.
    fn step(&mut self, at: &mut [f64; 2], p: [f64; 2]) {
        self.mm(p[0] - at[0]);
        self.mm(p[1] - at[1]);
        *at = p;
    }
    fn points(&mut self, pts: impl IntoIterator<Item = [f64; 2]>) {
        let mut at = [0.0; 2];
        self.count(pts, |w, p| w.step(&mut at, p));
    }
    /// A line group's bullet.
    fn look(&mut self, look: &GroupLook) {
        self.s(&look.symbol);
        self.u(look.colour.map_or(0, |c| c as u64 + 1));
    }
    fn u(&mut self, mut v: u64) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                self.0.push(b);
                return;
            }
            self.0.push(b | 0x80);
        }
    }
    fn i(&mut self, v: i64) {
        self.u(((v << 1) ^ (v >> 63)) as u64);
    }
    fn mm(&mut self, v: f64) {
        self.i((v / QUANT).round() as i64);
    }
    fn s(&mut self, v: &str) {
        self.u(v.len() as u64);
        self.0.extend_from_slice(v.as_bytes());
    }
    fn tenth(&mut self, v: f32) {
        self.u((v as f64 * 10.0).round().max(0.0) as u64);
    }
    fn f64(&mut self, v: f64) {
        let v = if v == 0.0 { 0.0 } else { v };
        self.0.extend_from_slice(&v.to_le_bytes());
    }
}

struct R<'a>(&'a [u8], usize);
impl R<'_> {
    fn take_tag(&mut self, tag: &[u8; 4]) -> bool {
        let found = self.0.get(self.1..self.1 + 4) == Some(&tag[..]);
        if found {
            self.1 += 4;
        }
        found
    }
    fn each_index(&mut self, mut f: impl FnMut(usize)) -> Result<(), String> {
        for _ in 0..self.u()? {
            f(self.ux()?);
        }
        Ok(())
    }
    /// A counted list (`W::count`).
    fn list<T>(&mut self, mut item: impl FnMut(&mut Self) -> Result<T, String>) -> Result<Vec<T>, String> {
        (0..self.u()?).map(|_| item(self)).collect()
    }
    /// `N` items one after another, with no count.
    fn array<T: Default, const N: usize>(&mut self, item: impl Fn(&mut Self) -> Result<T, String>) -> Result<[T; N], String> {
        let mut out = std::array::from_fn(|_| T::default());
        for x in &mut out {
            *x = item(self)?;
        }
        Ok(out)
    }
    /// `W::deltas`'s numbers, as written (a damaged save's can be any size).
    fn deltas(&mut self) -> Result<Vec<u32>, String> {
        let mut prev = 0i64;
        self.list(|r| {
            prev += r.i()?;
            Ok(prev as u32)
        })
    }
    fn step(&mut self, at: &mut [f64; 2]) -> Result<[f64; 2], String> {
        *at = [quant(at[0] + self.mm()?), quant(at[1] + self.mm()?)];
        Ok(*at)
    }
    fn points(&mut self) -> Result<Vec<[f64; 2]>, String> {
        let mut at = [0.0; 2];
        self.list(|r| r.step(&mut at))
    }
    fn look(&mut self) -> Result<GroupLook, String> {
        Ok(GroupLook { symbol: self.s()?, colour: self.u()?.checked_sub(1).map(|c| (c as u32) & 0xff_ffff) })
    }
    fn skip_rest(&mut self) {
        self.1 = self.0.len();
    }

    fn u(&mut self) -> Result<u64, String> {
        let mut v = 0u64;
        let mut sh = 0;
        loop {
            let b = *self.0.get(self.1).ok_or("truncated")?;
            self.1 += 1;
            v |= ((b & 0x7f) as u64) << sh;
            if b & 0x80 == 0 {
                return Ok(v);
            }
            sh += 7;
            if sh > 63 {
                return Err("bad varint".into());
            }
        }
    }
    /// T-4550: a count or index, refused when it does not fit (a cast would wrap on wasm32, landing on another item)
    fn ux(&mut self) -> Result<usize, String> {
        usize::try_from(self.u()?).map_err(|_| "a number too big".to_string())
    }
    fn u32(&mut self) -> Result<u32, String> {
        u32::try_from(self.u()?).map_err(|_| "a number too big".to_string())
    }
    fn u32_capped(&mut self) -> Result<u32, String> {
        Ok(self.u()?.min(u32::MAX as u64) as u32)
    }
    fn u16_capped(&mut self) -> Result<u16, String> {
        Ok(self.u()?.min(u16::MAX as u64) as u16)
    }
    fn bits(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn i(&mut self) -> Result<i64, String> {
        let u = self.u()?;
        Ok((u >> 1) as i64 ^ -((u & 1) as i64))
    }
    fn mm(&mut self) -> Result<f64, String> {
        Ok(self.i()? as f64 * QUANT)
    }
    fn s(&mut self) -> Result<String, String> {
        let n = self.ux()?;
        let b = self.0.get(self.1..self.1.checked_add(n).ok_or("truncated")?).ok_or("truncated")?;
        self.1 += n;
        String::from_utf8(b.to_vec()).map_err(|e| e.to_string())
    }
    fn tenth(&mut self) -> Result<f32, String> {
        Ok((self.u()? as f64 / 10.0) as f32)
    }
    fn f64(&mut self) -> Result<f64, String> {
        let b = self.0.get(self.1..self.1 + 8).ok_or("truncated")?;
        self.1 += 8;
        Ok(f64::from_le_bytes(b.try_into().unwrap()))
    }
}

/// The tracks of a piece as TWT7 writes them, from the left looking from a to b (01-model "slot"): per track its way
/// (`WAY_*`; 0 on single track is the way its run takes by itself, `TrackRec::way`'s 0; on more tracks always the
/// way it runs, `Tracks::ways`) and its partner's slot or none (single track's follows its way, as `compile_piece`
/// pairs it).
fn file_tracks(tracks: &Tracks, right_hand: bool) -> Vec<(u8, Option<u8>)> {
    use super::compile::{WAY_AB, WAY_BA};
    let recs = tracks.recs();
    if recs.len() == 1 {
        let oneway = recs[0].way;
        return vec![(oneway, (oneway == 0 || oneway == WAY_AB | WAY_BA).then_some(0))];
    }
    let slot = |k: u8| recs.iter().position(|q| q.key == k).map(|s| s as u8);
    tracks.ways(right_hand).into_iter().zip(recs).map(|(w, t)| (w, t.partner.and_then(slot))).collect()
}

/// T-4033: the records of a bundle of two or more tracks as TWT7 holds them (`file_tracks`): keys in slot order, ways
/// and partners as stored, then as the model holds them (`Tracks::repair`: ways that are all the running side's left
/// to it). A way of 0, a partner past the tracks, or partners the rule would change count as unread.
fn tracks_in(read: &[(u8, Option<u8>)], right_hand: bool, unknown: &mut usize) -> Vec<TrackRec> {
    let n = read.len();
    let recs: Vec<TrackRec> = read
        .iter()
        .enumerate()
        .map(|(s, &(way, partner))| {
            if way == 0 || partner.is_some_and(|p| p as usize >= n) {
                *unknown += 1;
            }
            TrackRec { key: s as u8, way, partner: partner.filter(|&p| (p as usize) < n), join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: false, ordinary: false, off: None }
        })
        .collect();
    let mut t = Tracks::from_recs(recs.clone());
    t.repair(right_hand);
    if t.recs().iter().zip(&recs).any(|(a, b)| a.partner != b.partner) {
        *unknown += 1;
    }
    t.recs().to_vec()
}

/// A track end's join from its file code (`Join::code`); a code this build has no join for is counted unread and taken
/// as `Auto`.
fn join_in(c: u64, unknown: &mut usize) -> Join {
    Join::of_code(c as u8).unwrap_or_else(|| {
        *unknown += 1;
        Join::Auto
    })
}

/// T-4771: the first live piece whose track keys stop node `n`'s platforms name (an anchor's), from its records alone,
/// since a load's network is not derived yet. Dead pieces are skipped so encode and decode agree (encode drops platforms
/// on dead pieces to axis platforms).
fn keyed_piece(net: &Network, n: u32) -> Option<u32> {
    net.node_platforms(n).find_map(|x| match x.1.at() {
        Some(PlatformAt::On { piece, .. }) if net.edge_ok(piece) => Some(piece),
        _ => None,
    })
}

/// Shared `LFC1` validity check: a saved face is non-zero and satisfies `face_valid`.
fn face_saveable(face: u16) -> bool {
    face != 0 && super::net::face_valid(face)
}

/// A line that is there and no bus or ferry line.
fn live_rail(net: &Network, l: u32) -> bool {
    let i = l as usize;
    net.line_ok(l)
        && net.line_bus[i].is_none()
        && net.line_ferry[i].is_none()
}

/// Shared `LSS1` validity check: finite values, `s0 <= s1`, `|d| <= 200`, and non-negative lengths/speeds.
fn push_valid(s: [f64; 2], d: f64, l: [f64; 2], v: [f64; 2]) -> bool {
    s[0].is_finite()
        && s[1].is_finite()
        && s[0] <= s[1]
        && d.is_finite()
        && d.abs() <= 200.0
        && l[0].is_finite()
        && l[0] >= 0.0
        && l[1].is_finite()
        && l[1] >= 0.0
        && v[0].is_finite()
        && v[0] >= 0.0
        && v[1].is_finite()
        && v[1] >= 0.0
}

/// Shared `LTE1` / `LTE2` validity check: bounded lateral amplitudes (`|d| <= 200 m`), non-negative ramp lengths,
/// at least one active end, and a window holding some chainage (`w0 < w1`).
const EASE_MAX_D: u32 = (200.0 * super::tracks::EASE_SCALE) as u32;
fn ease_valid(te: &super::tracks::TrackEase) -> bool {
    let (d, len) = (te.d_units(), te.len);
    d[0].unsigned_abs() <= EASE_MAX_D
        && d[1].unsigned_abs() <= EASE_MAX_D
        && len[0] >= 0
        && len[1] >= 0
        && ((d[0] != 0 && len[0] > 0) || (d[1] != 0 && len[1] > 0))
        && te.win[0] < te.win[1]
}

/// T-4771: a platform pick's place at stop node `n` as the save holds it (`LPF1`): a slot as it is, a key as its track's
/// slot on the anchor's piece; None for a key that piece no longer has.
fn plat_slot(net: &Network, n: u32, place: u8) -> Option<u8> {
    match keyed_piece(net, n) {
        Some(e) => net.edge_recs[e as usize].slot_of(place),
        None => Some(place),
    }
}

/// `plat_slot`'s read: a slot at a node station that has a saved slot there, else the key of the track at that slot on
/// the anchor's piece.
fn plat_place(net: &Network, n: u32, slot: u64) -> Option<u8> {
    match keyed_piece(net, n) {
        Some(e) => net.edge_recs[e as usize].recs().get(usize::try_from(slot).ok()?).map(|t| t.key),
        None => u8::try_from(slot).ok().filter(|s| net.load_table.stations.get(&n).is_some_and(|v| v.contains(s))),
    }
}

/// A saved bundle-0 slot written back as read (0, slot, 0), for `convert_frame`.
fn put_slot(w: &mut W, slot: u8) {
    w.u(0);
    w.u(slot as u64);
    w.u(0);
}

/// A platform's place as the save holds it (`PlatformAt`): the bundle + 1, the track's slot on that bundle
/// and its middle's chainage on the bundle in mm (0 at the end of its home piece, T-5861: `where_on` reads that end
/// from the station's node).
fn put_place(w: &mut W, net: &Network, edges: &[u32], at: PlatformAt) {
    let PlatformAt::On { piece, key, along, .. } = at;
    w.u(edges.iter().position(|&x| x == piece).map_or(0, |i| i as u64 + 1));
    w.u(net.edge_recs[piece as usize].slot_of(key).unwrap_or(0) as u64);
    w.u(along.mid().map_or(0, |s| (s * 1000.0).round().max(0.0) as u64));
}

/// T-5861: where along piece `piece` a platform of the station at `node` saved at `mm` stands: at the piece's end where
/// the piece ends at the node (a station on track has no other platforms on a piece ending there), else in it.
fn where_on(net: &Network, node: u32, piece: u32, mm: u64) -> Where {
    match (0..2u8).find(|&i| net.end_node(piece, u32::from(i)) == node) {
        Some(i) => Where::End(i),
        None => Where::Mid(mm as f64 / 1000.0),
    }
}

/// `put_place`'s read for a platform on a piece (`bundle > 0`) of the station at `node`, in a network whose edge ids are
/// the bundles' places in the file (as every load makes them). Callers handle bundle 0 into `load_table.stations`.
fn resolve_place(net: &Network, node: u32, bundle: u64, slot: u64, mm: u64) -> Option<PlatformAt> {
    let e = bundle.checked_sub(1).and_then(|b| u32::try_from(b).ok()).filter(|&e| net.edge_ok(e))?;
    net.edge_recs[e as usize].recs().get(slot as usize).map(|t| PlatformAt::On { piece: e, key: t.key, along: where_on(net, node, e, mm), face: 0 })
}

/// T-2981: the way a line's loop runs unless `LOW1` lists it: one way for a bus or ferry line.
fn one_way_default(net: &Network, l: usize) -> bool {
    net.line_bus[l].is_some() || net.line_ferry[l].is_some()
}

/// T-3953: the frame of network bytes written as TWT7, None for any other magic.
pub(crate) fn twt7_frame(bytes: &[u8]) -> Option<super::frame::FrameKind> {
    if bytes.len() < 20 || &bytes[..4] != MAGIC_TWT7 {
        return None;
    }
    let mut r = R(bytes, 20);
    r.u().ok()?;
    super::frame::FrameKind::from_u8(r.u().ok()? as u8)
}

/// True when `bytes` are already in the Mercator world frame (TWT6 or TWT7 with frame 2).
pub(crate) fn is_merc(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && (&bytes[..4] == MAGIC_TWT6 || twt7_frame(bytes) == Some(super::frame::FrameKind::Merc))
}

/// T-3949: where a network's bytes end before their `LBN1` (written last, whenever the bundles are known), for tests
/// that a block follows only what was there.
#[cfg(test)]
pub(crate) fn bare_end(bytes: &[u8]) -> usize {
    bytes.windows(4).rposition(|w| w == b"LBN1").unwrap_or(bytes.len())
}
