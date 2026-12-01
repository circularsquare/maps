//! The network part of a save (SPEC 11, notes/T-008.md 4.6): inputs only, ids renumbered densely,
//! varints, positions as millimetre deltas. Compression (deflate, `CompressionStream` in the
//! browser) is the caller's. Derived geometry is rebuilt on load and is bit-identical, because
//! positions and radii are already on the 1 mm grid.

use super::frame::FrameKind;
use super::geom::{Lv, Pi};
use super::net::{app_entry, path_dir, path_edge, EdgeData, GroupLook, Join, TrackRec, Tracks, LineData, OuterGroup, Network, PathEntry, MAX_PARTS, NodeData, PlatformAt, PlatformWay, StationData, Weekend, face_valid, ALIGHT_ONLY, BOARD_ONLY, DAY_UNKNOWN};
use super::params::*;
use super::twin::Twin;
use super::moves::{self, Move, MoveKind};
use super::bus::keep::{KeepLink, KeptStop};

/// TWT4 (T-104) is the oldest format read (TWT2 and TWT3 stopped loading, T-1146). A line carries
/// its whole-line train allocation; derived frequencies are not saved for allocated lines. A line
/// saved without one (a flag of 0, then its trains per hour) is given trains from them when the
/// network is derived (`TrackWorld::allocate_unallocated`). An edge may carry the points it was
/// drawn through (tracks | 8, then count and points like PIs, no radius; `EdgeData::thru`): kept
/// so such an edge reshapes from its clicks, and written back as long as it is unchanged.
/// Optional trailing blocks follow the lines: `LUI1` (line numbers and symbols) and, when the
/// player linked stations, `LNK1` (T-197: count, then node pairs in the dense ids). A save without
/// them loads with none. An edge's flags `| 32` marked a crossover's diagonal (T-338; never written now, and read as a plain piece limited to
/// `OLD_CROSSOVER_KMH`, T-3974), `| 64`
/// high-speed track (T-817); older saves have none; bits 11-12 give one-way single track (T-3094: 0 not set, 1 a to b, 2 b to a, 3 both ways, T-3137), bits 13-14 and 15-16 the joins of its ends a and b (T-3137, `TrackRec::join`, `Join::code`). A trailing `LHS1` block (T-817) lists the
/// lines running high-speed trains; without it all are ordinary. A trailing `LBS2` block (T-1465;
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
/// A trailing `LRW1` block (T-4929), after `LXS1`, gives the rail lines' waypoints (count, then per line its index, its count and
/// per waypoint its piece, its track's slot, its chainage in decimetres and its hop's place in the stops); without it
/// none has any.
/// A trailing `LFC1` block (T-3976), after `LRW1`, gives the platforms' faces (`PlatformAt::On`): count, then per stop node its index,
/// its count and per platform with a face its track's slot on the anchor's piece and the faces; without it none has any.
/// A trailing `LHO1` block (T-2895) lists the lines whose stop order the player set by hand (count,
/// then indices); without it none is.
/// A trailing `LMN1` block (T-3023, written until T-3109 dropped manual mode) lists lines that were in manual
/// mode (count, then indices); a plain out-and-back among them folds into its open line (`fold_manual`).
/// A trailing `LBH1` block (T-2891) gives the bus lines whose stops the player places those stops
/// (count, then per line its index, its stop count and the stops like PIs, no radius); without it
/// no line's are.
/// A trailing `LOW1` block (T-2981) lists the lines whose loop runs the other way from their mode's
/// default (count, then indices): a train line one way, a bus or ferry line both ways.
/// A trailing `LSL1` block (T-2987) gives the rail lines with a speed limit of their own (count, then
/// index and km/h); without it none has one.
/// A trailing `LPC1` block (T-3233), written with `LRT1` when any line is paced, gives the count
/// lines paced at a merge (count, then index and the three levels' headways as f32 bits); a load
/// keeps that pacing, and without the block it paces them again (T-2973).
/// A trailing `LTW1` block (T-3333) gives the lines run on both pairs of quad track and their hidden
/// twins (count, then index and kind: 1 a line on one pair for now, 2 on both, 3 a twin, then its
/// line's index); without it no line has one.
/// A trailing `LPS1` block (T-3405) gives the pieces of track with a speed limit of their own (count,
/// then edge index and km/h); without it none has one.
/// A trailing `LWE1` block (T-3521) gives the lines whose weekends are other than the default
/// (`LineData::weekend`): count, then per line its index, its percent, 1 and three counts where they
/// are set by hand (else 0); without it every line runs its weekday trains every day. Then 1 where
/// weekends were settled on their own (`Network::rest_solved`), and then their rates and kept lines
/// as `LRT1` gives the weekdays'.
/// A trailing `LOS1` block (T-3711) gives the lines with stops the player made one way
/// (`LineData::ones`): count, then per line its index, its count and per stop its place in the line's
/// stops and the side (2 not yet fixed); without it no line has one.
/// A trailing `LPD1` block (T-3542) is written when the game or some line sets other than three rows
/// (`Network::rows`): the game's rows, the lines with their own (count, index, rows), the lines of four
/// or five rows' midday and afternoon trains, headways, weekend counts and weekend headways (count,
/// index, eight numbers), then a mask of the midday and afternoon slots worked out and, if any, per
/// line their phase, split and pace bits, then per kind of day settled (weekdays, then weekends) the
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
/// `line_split_rest`) and their weekend pacing (`line_pace_rest`): a mask of the slots worked out (a
/// bit per slot), then the lines whose differ from their weekdays' (count, then index and per slot of
/// the mask its phase, split and pace as f32 bits); every other line's are its weekdays'. Without it a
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
/// (Ctrl+click, `BusRoute::exact`) that no station takes: count, then per line its index and those stops as
/// `LBH1` has them; without it every stop near a station is that station's.
/// A trailing `LBK1` block (T-4080, level 40, after `LBE1`) gives the kept bus stops (`bus::keep`): count, then per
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
/// A trailing `LBO1` block (T-4013, level 38) gives the lines with boarding-only or getting-off-only stops
/// (`LineData::only`): count, then per line its index, its count and per stop its place in the line's stops and
/// its kind (1 boarding only, 2 getting off only); without it every stop lets riders on and off.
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
/// A trailing `LPF1` block (T-4771, level 49, after `LPX1`) gives the lines' platform picks (`LineData::plats`): count,
/// then per line its index, its count and per pick its stop's place in the line's stops, the side and the platform's slot
/// (at an anchor its track's slot on the piece); without it no line has one.
/// A trailing `LFC1` block (T-3976, level 55, after `LXS1`) gives the platforms' faces (`PlatformAt::On`): count, then
/// per stop node with a platform that has one its node index, its count and per such platform its track's slot on the
/// anchor's piece and its faces; without it no platform has one (every platform from before takes no room). Level 57 (T-3977)
/// gives the byte's bits 2 to 5 a meaning, what each edge is for (`face_use`); the block's bytes are as before.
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
/// before its joins; purpose 0 is any line, as levels 1 to 8 hold every track.
/// Level 10 (T-4754): node and vertex levels are in fifths of a level (`Lv`); levels 1 to 9 hold whole levels.
/// Level 11 (T-4775): a track whose way is the player's (`TrackRec::set`) sets bit 10 of its joins (`SET_BIT`); below it
/// none is, and a load pins the ways of 3+ tracks as they ran then (`pin_old_bundle_ways`).
/// Level 12 (T-4727): a track with a base offset of its own (`TrackRec::off`, single track's) sets bit 4 of its varint, the
/// offset profile 07-saves reserved: after its joins, the offset in cm and its spread zones' count (0; a zone is counted
/// unread). Below it no track has one.
pub const BODY_LEVEL: u32 = OFFSET_BODY_LEVEL as u32;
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
/// The body level that holds track purposes (T-3973: the line-set table and purpose 1 in a track's varint), its own constant
/// like the one above: reading and writing key on it nowhere else, and another change taking body level 9 first moves this to
/// the next level by changing it (and `BODY_LEVEL`).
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

/// T-3953: the network bytes are in the model from before the track rework (TWT4, TWT5, TWT6), which a load converts.
pub fn is_old_model(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && (&bytes[..4] == MAGIC || &bytes[..4] == MAGIC_TWT5 || &bytes[..4] == MAGIC_TWT6)
}

/// T-1826: the trailing blocks this build reads, in the order they are written. A block it does not
/// know stops the decoder, which then reports the bytes left over (`decode_read`).
pub const BLOCKS: [&[u8; 4]; 54] = [b"LUI1", b"LNK1", b"LAU1", b"LHS1", b"LBS1", b"LBS2", b"LRT1", b"LGR1", b"LGL1", b"LOR1", b"LPH1", b"LSP1", b"LFR1", b"LFR2", b"LFR3", b"BLD1", b"LBD1", b"LBP1", b"LHO1", b"LMN1", b"LBH1", b"LOW1", b"LSL1", b"LPC1", b"LTW1", b"LPS1", b"LWE1", b"LOS1", b"LPD1", b"LHR1", b"LFZ1", b"LSN1", b"LFD1", b"LGN1", b"LRA1", b"LWP1", b"LFB1", b"LBR1", b"LBT1", b"LBQ1", b"LBO1", b"LBE1", b"LBK1", b"LAP1", b"LAF1", b"LOF1", b"LBN1", b"LMV1", b"LSJ1", b"LPX1", b"LPF1", b"LXS1", b"LRW1", b"LFC1"];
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

/// An edge's kind in the flag bits 8-10. Regular and high speed write nothing here (high speed keeps
/// bit 6), so their saves are byte for byte what earlier builds wrote and earlier builds read them.
fn edge_kind_bits(kind: TrackKind) -> u64 {
    if (kind as u8) < 2 { 0 } else { (kind as u64) << 8 }
}

struct W(Vec<u8>);
impl W {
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
}

struct R<'a>(&'a [u8], usize);
impl R<'_> {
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
            TrackRec { key: s as u8, way, partner: partner.filter(|&p| (p as usize) < n), join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, only: 0, set: false, off: None }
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

/// The step a part takes in an entry's slot varint: slot + 1 runs 0-16.
const PART_STEP: u64 = 17;

/// A line's path: its count, then per entry the piece as a delta from the last and its direction, and with `spans`
/// (TWT7 body level 2, T-3954) the slot + 1 of the track it runs on (`compile::TrackSpan`, 0 on a piece no longer
/// there), plus 17 times its part (T-4037, `net::path_part`: 0 on a piece no anchor cuts, so every older save's
/// bytes; an older reader takes a part as a slot past the piece and counts it unread).
fn path_out(w: &mut W, net: &Network, path: &[PathEntry], edge_id: &[u32], spans: bool) {
    w.u(path.len() as u64);
    let mut prev = 0i64;
    for &p in path {
        let s = spans.then(|| net.span_of(p));
        // T-2820: a broken line's deleted edge is written as none (`edge_id`'s u32::MAX); so is an entry whose track its
        // piece no longer has (a track deleted under a broken line), since a live piece with no slot reads as a newer
        // build's
        let gone = s.is_some_and(|s| s.slot.is_none());
        let v = if gone { u32::MAX } else { edge_id.get(path_edge(p) as usize).copied().unwrap_or(u32::MAX) } as i64;
        w.i(((v - prev) << 1) | path_dir(p) as i64);
        prev = v;
        if let Some(s) = s {
            w.u(s.slot.map_or(0, |s| s as u64 + 1) + PART_STEP * s.part as u64);
        }
    }
}

/// Encode the network's inputs, as TWT7.
pub fn encode(net: &Network) -> Vec<u8> {
    encode_as(net, false, BODY_LEVEL)
}

/// T-3953: the network as builds before the track rework wrote it (TWT4, TWT5 or TWT6 by its frame), for the tests of
/// how old saves convert.
#[cfg(test)]
pub(crate) fn encode_old(net: &Network) -> Vec<u8> {
    encode_as(net, true, 0)
}

/// T-4826: the network as body level 7 wrote it, links numbered by their node, for the tests of how a save with links loads.
#[cfg(test)]
pub(crate) fn encode_level7(net: &Network) -> Vec<u8> {
    encode_as(net, false, 7)
}

/// T-4775: the network as body level 9 wrote it (no track's way set by the player), for the tests of how such a save loads.
#[cfg(test)]
pub(crate) fn encode_level9(net: &Network) -> Vec<u8> {
    encode_as(net, false, 9)
}

fn encode_as(net: &Network, old: bool, level: u32) -> Vec<u8> {
    let nodes: Vec<u32> = (0..net.node_count() as u32).filter(|&n| net.node_ok(n)).collect();
    let edges: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).collect();
    let lines: Vec<u32> = (0..net.line_count() as u32).filter(|&l| net.line_ok(l)).collect();
    let mut node_id = vec![u32::MAX; net.node_count()];
    for (i, &n) in nodes.iter().enumerate() {
        node_id[n as usize] = i as u32;
    }
    let mut edge_id = vec![u32::MAX; net.edge_count()];
    for (i, &e) in edges.iter().enumerate() {
        edge_id[e as usize] = i as u32;
    }
    let mut w = W(vec![]);
    if old {
        old_body(&mut w, net, &nodes, &edges, &node_id);
    } else {
        body_at(&mut w, net, &nodes, &edges, &node_id, level);
    }
    w.u(lines.len() as u64);
    for &l in &lines {
        let d = net.line_data(l).unwrap();
        w.s(&d.name);
        w.u(d.colour as u64);
        for t in if d.trains.is_some() { [0.0; 3] } else { d.tph } {
            w.tenth(t);
        }
        w.u(d.trains.is_some() as u64);
        if let Some(trains) = d.trains { for count in trains { w.u(count as u64); } }
        w.tenth(d.dwell_s);
        w.tenth(d.turnaround_s);
        w.u(d.cars as u64);
        w.u(d.stops.len() as u64);
        let mut prev = 0i64;
        for &s in &d.stops {
            let v = node_id.get(s as usize).copied().unwrap_or(u32::MAX) as i64;
            w.i(v - prev);
            prev = v;
        }
        // T-3959, T-3960 (body level 3): per stop its stored picks, 1 + their count (none: its own platform both ways),
        // then each station a run its platform does not serve stops at (0, none stored, is only read)
        if !old {
            // a line whose save stored none, written again before a load gave it the old rule's (a frame converted)
            let due = net.picks_due.contains(&l);
            for &s in &d.stops {
                if due {
                    w.u(0);
                    continue;
                }
                let ms: Vec<u32> = d.picks.iter().filter(|x| x.0 == s).filter_map(|x| node_id.get(x.1 as usize).copied().filter(|&v| v != u32::MAX)).collect();
                w.u(1 + ms.len() as u64);
                for v in ms {
                    w.u(v as u64);
                }
            }
        }
        path_out(&mut w, net, &d.path, &edge_id, !old);
        // T-3954 (body level 2): the return run the line keeps, routed (`Network::line_back`): 0 none, else 1, its
        // stops as the line's, its path as spans
        if !old {
            match &net.line_back[l as usize] {
                None => w.u(0),
                Some(b) => {
                    w.u(1);
                    w.u(b.stops.len() as u64);
                    let mut prev = 0i64;
                    for &s in &b.stops {
                        let v = node_id.get(s as usize).copied().unwrap_or(u32::MAX) as i64;
                        w.i(v - prev);
                        prev = v;
                    }
                    path_out(&mut w, net, &b.path, &edge_id, true);
                }
            }
        }
    }
    // Optional trailing inputs: older TWT4 readers safely ignore this extension.
    w.0.extend_from_slice(b"LUI1");
    w.u(net.next_line_number as u64);
    w.u(lines.len() as u64);
    for &l in &lines { w.s(&net.line_symbol[l as usize]); }
    // T-197: the player's station links, after LUI1 and only when there are any, so a network
    // without links encodes exactly as before and older readers stop at LUI1.
    let links: Vec<[u32; 2]> = net.links_live().collect();
    if !links.is_empty() {
        w.0.extend_from_slice(b"LNK1");
        w.u(links.len() as u64);
        for [a, b] in links {
            w.u(node_id[a as usize] as u64);
            w.u(node_id[b as usize] as u64);
        }
    }
    // T-625: the lines whose train counts follow a headway, after LNK1 and only when there are any
    let autos: Vec<(usize, [u32; 3])> = lines.iter().enumerate().filter_map(|(i, &l)| net.line_auto[l as usize].map(|a| (i, a))).collect();
    if !autos.is_empty() {
        w.0.extend_from_slice(b"LAU1");
        w.u(autos.len() as u64);
        for (i, a) in autos {
            w.u(i as u64);
            for s in a { w.u(s as u64); }
        }
    }
    // T-817: the lines running high-speed trains, after LAU1 and only when there are any
    let fast: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_fast[l as usize]).map(|(i, _)| i).collect();
    if !fast.is_empty() {
        w.0.extend_from_slice(b"LHS1");
        w.u(fast.len() as u64);
        for i in fast { w.u(i as u64); }
    }
    // T-1464, T-1465: the bus lines' routes, after LHS1 and only when there are any: count, then per
    // line its index, constructed (1/0), point count and per point its mm deltas from the previous
    // and its `bus::K_*` bits
    let buses: Vec<(usize, &super::bus::BusRoute)> = lines.iter().enumerate().filter_map(|(i, &l)| net.line_bus[l as usize].as_ref().map(|r| (i, r))).collect();
    if !buses.is_empty() {
        w.0.extend_from_slice(b"LBS2");
        w.u(buses.len() as u64);
        for (i, r) in buses {
            w.u(i as u64);
            w.u(r.built as u64);
            w.u(r.points.len() as u64);
            let (mut px, mut py) = (0.0, 0.0);
            for (p, &k) in r.points.iter().zip(&r.kinds) {
                w.mm(p[0] - px);
                w.mm(p[1] - py);
                w.u(k as u64);
                (px, py) = (p[0], p[1]);
            }
        }
    }
    // T-1787: the settled rates of the lines with trains, to the bit (count, then index and three
    // f32 bits), then the circling lines the settle kept (count, then index, level, rate bits, round
    // trip bits, trains), after LBS2 and only once a settle has run
    let mut index = vec![u32::MAX; net.line_count()];
    for (i, &l) in lines.iter().enumerate() { index[l as usize] = i as u32; }
    let rated: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_trains[l as usize].is_some()).map(|(i, _)| i).collect();
    if net.rates_settled && !rated.is_empty() {
        w.0.extend_from_slice(b"LRT1");
        w.u(rated.len() as u64);
        for i in rated {
            w.u(i as u64);
            // T-3542: per row, each from its slot, as before slots: a line of three rows has no others
            for r in net.rows_of(net.line_tph[lines[i] as usize]) { w.u(r.to_bits() as u64); }
        }
        // T-3542: the rows' slots; the midday and afternoon slots' go in LPD1
        let kept: Vec<_> = net.settle_kept.iter().filter(|k| ROW_SLOT.contains(&k.1) && index.get(k.0 as usize).is_some_and(|&i| i != u32::MAX)).collect();
        w.u(kept.len() as u64);
        for &(l, lev, rate, trip, trains) in kept {
            w.u(index[l as usize] as u64);
            w.u(SLOT_ROW[lev] as u64);
            w.u(rate as u64);
            w.u(trip);
            w.u(trains as u64);
        }
    }
    // T-1791: the line groups, after LRT1 and only when there are any: count, then per
    // line its index and group; then count, then per named group its number and name
    let grouped: Vec<(usize, u32)> = lines.iter().enumerate().filter(|(_, &l)| net.line_group[l as usize] != 0).map(|(i, &l)| (i, net.line_group[l as usize])).collect();
    if !grouped.is_empty() {
        w.0.extend_from_slice(b"LGR1");
        w.u(grouped.len() as u64);
        for &(i, g) in &grouped {
            w.u(i as u64);
            w.u(g as u64);
        }
        let mut names: Vec<(u32, &str)> = vec![];
        for &l in &lines {
            let (g, s) = (net.line_group[l as usize], net.line_group_name[l as usize].as_str());
            if g != 0 && !s.is_empty() && !names.iter().any(|x| x.0 == g) { names.push((g, s)); }
        }
        w.u(names.len() as u64);
        for (g, s) in names {
            w.u(g as u64);
            w.s(s);
        }
    }
    // T-1813: the groups' bullets set by hand, after LGR1: count, then per group its number, text
    // and colour (0 for none, else the colour + 1)
    let mut looks: Vec<(u32, &GroupLook)> = vec![];
    for &l in &lines {
        let (g, k) = (net.line_group[l as usize], &net.line_group_look[l as usize]);
        if g != 0 && *k != GroupLook::default() && !looks.iter().any(|x| x.0 == g) { looks.push((g, k)); }
    }
    if !looks.is_empty() {
        w.0.extend_from_slice(b"LGL1");
        w.u(looks.len() as u64);
        for (g, k) in looks {
            w.u(g as u64);
            w.s(&k.symbol);
            w.u(k.colour.map_or(0, |c| c as u64 + 1));
        }
    }
    // T-1813: the Lines and Stations tabs' hand order: count, then the lines' indices first
    // first; then the same for nodes
    let rank_of = |rank: &[u32], id: u32| rank.get(id as usize).copied().unwrap_or(0);
    let mut lo: Vec<(u32, usize)> = lines.iter().enumerate().filter_map(|(i, &l)| Some((rank_of(&net.line_rank, l), i)).filter(|x| x.0 > 0)).collect();
    let mut no: Vec<(u32, usize)> = nodes.iter().enumerate().filter_map(|(i, &k)| Some((rank_of(&net.node_rank, k), i)).filter(|x| x.0 > 0)).collect();
    if !lo.is_empty() || !no.is_empty() {
        lo.sort_unstable();
        no.sort_unstable();
        w.0.extend_from_slice(b"LOR1");
        for v in [lo, no] {
            w.u(v.len() as u64);
            for (_, i) in v {
                w.u(i as u64);
            }
        }
    }
    // T-1925: the lines' departure phases, after LOR1 and only when some line has one: count, then
    // per line its index and three f32 bits
    let phased: Vec<(usize, [f32; ROWS])> = lines.iter().enumerate().map(|(i, &l)| (i, net.rows_of(net.line_phase_of(l)))).filter(|x| x.1 != [0.0; ROWS]).collect();
    if !phased.is_empty() {
        w.0.extend_from_slice(b"LPH1");
        w.u(phased.len() as u64);
        for (i, p) in phased {
            w.u(i as u64);
            for x in p { w.u(x.to_bits() as u64); }
        }
    }
    // T-2972: where the lines' spare time stands, after LPH1 and only when some line's is not half at
    // each end: count, then per line its index and three f32 bits
    let split: Vec<(usize, [f32; ROWS])> = lines.iter().enumerate().map(|(i, &l)| (i, net.rows_of(net.line_split_of(l)))).filter(|x| x.1 != [0.5; ROWS]).collect();
    if !split.is_empty() {
        w.0.extend_from_slice(b"LSP1");
        w.u(split.len() as u64);
        for (i, p) in split {
            w.u(i as u64);
            for x in p { w.u(x.to_bits() as u64); }
        }
    }
    // T-2193: the ports and the ferry lines, after LPH1 and only when there are any: count, then per
    // port its node index and its berth's mm deltas from the node; count, then per ferry line its
    // index, constructed (1/0), point count and per point its mm deltas from the previous, its
    // `ferry::K_*` kind and its speed in mm/s
    let ports: Vec<(usize, [f64; 2])> = nodes.iter().enumerate().filter_map(|(i, &n)| net.station_berth(n).filter(|_| net.is_station(n)).map(|b| (i, b))).collect();
    let ferries: Vec<(usize, &super::ferry::FerryRoute)> = lines.iter().enumerate().filter_map(|(i, &l)| net.line_ferry[l as usize].as_ref().map(|r| (i, r))).collect();
    if !ports.is_empty() || !ferries.is_empty() {
        w.0.extend_from_slice(b"LFR3");
        w.u(ports.len() as u64);
        for (i, b) in ports {
            let n = nodes[i] as usize;
            w.u(i as u64);
            w.mm(b[0] - net.node_x[n]);
            w.mm(b[1] - net.node_y[n]);
        }
        w.u(ferries.len() as u64);
        for (i, r) in ferries {
            w.u(i as u64);
            w.u(r.built as u64);
            w.u(r.points.len() as u64);
            let (mut px, mut py) = (0.0, 0.0);
            for ((p, &k), &v) in r.points.iter().zip(&r.kinds).zip(&r.v) {
                w.mm(p[0] - px);
                w.mm(p[1] - py);
                w.u(k as u64);
                w.u(super::ferry::v_mm(v));
                (px, py) = (p[0], p[1]);
            }
        }
    }
    // T-2217: the station buildings, after LFR3 and only when there are any: count, then per building
    // its name, corner count and corners as mm deltas from the previous (the first from 0, 0)
    let halls: Vec<&super::building::Building> = net.buildings.iter().flatten().collect();
    if !halls.is_empty() {
        w.0.extend_from_slice(b"BLD1");
        w.u(halls.len() as u64);
        for b in halls {
            w.s(&b.name);
            w.u(b.corners.len() as u64);
            let (mut px, mut py) = (0.0, 0.0);
            for p in &b.corners {
                w.mm(p[0] - px);
                w.mm(p[1] - py);
                (px, py) = (p[0], p[1]);
            }
        }
    }
    // T-2871: the build days, last, in the dense order of the constructed stations, edges and lines
    // (each list its count, then its days as deltas from the previous). A network with no known day
    // (an older save played on with no edit) writes nothing, so it saves back to the same bytes
    let stations: Vec<u32> = nodes.iter().filter(|&&n| net.is_station(n) && net.station_built(n)).map(|&n| net.station_day(n)).collect();
    let built_edges: Vec<u32> = edges.iter().filter(|&&e| net.edge_built[e as usize]).map(|&e| net.edge_day[e as usize]).collect();
    let built_lines: Vec<u32> = lines.iter().filter(|&&l| net.route_built(l)).map(|&l| net.line_day[l as usize]).collect();
    if stations.iter().chain(&built_edges).chain(&built_lines).any(|&d| d > DAY_UNKNOWN) {
        w.0.extend_from_slice(b"LBD1");
        for list in [&stations, &built_edges, &built_lines] {
            w.u(list.len() as u64);
            let mut prev = 0i64;
            for &d in list {
                w.i(d as i64 - prev);
                prev = d as i64;
            }
        }
    }
    let spaced: Vec<(usize, u32)> = lines.iter().enumerate().filter_map(|(i, &l)| net.line_bus[l as usize].as_ref().filter(|r| r.spacing > 0).map(|r| (i, r.spacing))).collect();
    if !spaced.is_empty() {
        w.0.extend_from_slice(b"LBP1");
        w.u(spaced.len() as u64);
        for (i, m) in spaced {
            w.u(i as u64);
            w.u(m as u64);
        }
    }
    let hand: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_hand[l as usize]).map(|(i, _)| i).collect();
    if !hand.is_empty() {
        w.0.extend_from_slice(b"LHO1");
        w.u(hand.len() as u64);
        for i in hand { w.u(i as u64); }
    }
    let by_hand: Vec<(usize, &[[f64; 2]])> = lines.iter().enumerate().filter_map(|(i, &l)| net.line_bus[l as usize].as_ref().and_then(|r| r.hand.as_deref()).map(|h| (i, h))).collect();
    if !by_hand.is_empty() {
        w.0.extend_from_slice(b"LBH1");
        w.u(by_hand.len() as u64);
        for (i, stops) in by_hand {
            w.u(i as u64);
            w.u(stops.len() as u64);
            let (mut px, mut py) = (0.0, 0.0);
            for p in stops {
                w.mm(p[0] - px);
                w.mm(p[1] - py);
                (px, py) = (p[0], p[1]);
            }
        }
    }
    let flipped: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_one_way[l as usize] != one_way_default(net, l as usize)).map(|(i, _)| i).collect();
    if !flipped.is_empty() {
        w.0.extend_from_slice(b"LOW1");
        w.u(flipped.len() as u64);
        for i in flipped { w.u(i as u64); }
    }
    let limited: Vec<(usize, u16)> = lines.iter().enumerate().filter(|(_, &l)| net.line_limit[l as usize] > 0).map(|(i, &l)| (i, net.line_limit[l as usize])).collect();
    if !limited.is_empty() {
        w.0.extend_from_slice(b"LSL1");
        w.u(limited.len() as u64);
        for (i, v) in limited {
            w.u(i as u64);
            w.u(v as u64);
        }
    }
    // T-3233: the pacing the settled rates were settled with, so a load starts settled
    let paced: Vec<(usize, [f32; ROWS])> = lines.iter().enumerate().map(|(i, &l)| (i, net.rows_of(net.line_pace_of(l)))).filter(|(_, p)| p.iter().any(|&x| x != 0.0)).collect();
    if net.rates_settled && lines.iter().any(|&l| net.line_trains[l as usize].is_some()) && !paced.is_empty() {
        w.0.extend_from_slice(b"LPC1");
        w.u(paced.len() as u64);
        for (i, p) in paced {
            w.u(i as u64);
            for x in p { w.u(x.to_bits() as u64); }
        }
    }
    // T-3333: lines run on both pairs and their twins
    let index_of = |l: u32| lines.iter().position(|&x| x == l);
    let twins: Vec<(usize, u64, usize)> = lines.iter().enumerate().filter_map(|(i, &l)| match net.line_twin_of(l) {
        Twin::None => None,
        Twin::Parent { split } => Some((i, 1 + split as u64, 0)),
        Twin::Of(p) => index_of(p).map(|j| (i, 3, j)),
    }).collect();
    if !twins.is_empty() {
        w.0.extend_from_slice(b"LTW1");
        w.u(twins.len() as u64);
        for (i, kind, j) in twins {
            w.u(i as u64);
            w.u(kind);
            if kind == 3 { w.u(j as u64); }
        }
    }
    let limited: Vec<(usize, u16)> = edges.iter().enumerate().filter(|(_, &e)| net.edge_limit[e as usize] > 0).map(|(i, &e)| (i, net.edge_limit[e as usize])).collect();
    if !limited.is_empty() {
        w.0.extend_from_slice(b"LPS1");
        w.u(limited.len() as u64);
        for (i, v) in limited {
            w.u(i as u64);
            w.u(v as u64);
        }
    }
    // T-3521: after LTW1, as the blocks are read in order; only lines whose weekends are other than
    // the default, so every other save is byte for byte as it was
    let weekend: Vec<(usize, Weekend)> = lines.iter().enumerate().map(|(i, &l)| (i, net.line_weekend[l as usize])).filter(|x| x.1 != Weekend::default()).collect();
    if !weekend.is_empty() {
        w.0.extend_from_slice(b"LWE1");
        w.u(weekend.len() as u64);
        for (i, x) in weekend {
            w.u(i as u64);
            w.u(x.share as u64);
            // 1: counts; 2: counts and the headways stepped to (T-3557)
            let hw = x.counts.is_some() && x.headways != [0; 3];
            w.u(if hw { 2 } else { x.counts.is_some() as u64 });
            if let Some(c) = x.counts { for v in c { w.u(v as u64); } }
            if hw { for v in x.headways { w.u(v as u64); } }
        }
        // the settled rates to the bit, so a load runs the same weekend trains
        let solved = net.rates_settled && net.rest_solved;
        w.u(solved as u64);
        if solved {
            let rated: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_trains[l as usize].is_some()).map(|(i, _)| i).collect();
            w.u(rated.len() as u64);
            for &i in &rated {
                w.u(i as u64);
                for r in net.rows_of(net.line_tph_rest[lines[i] as usize]) { w.u(r.to_bits() as u64); }
            }
            let kept: Vec<_> = net.settle_kept_rest.iter().filter(|x| ROW_SLOT.contains(&x.1) && index.get(x.0 as usize).is_some_and(|&i| i != u32::MAX)).collect();
            w.u(kept.len() as u64);
            for &(l, lev, rate, trip, trains) in kept {
                w.u(index[l as usize] as u64);
                w.u(SLOT_ROW[lev] as u64); w.u(rate as u64); w.u(trip); w.u(trains as u64);
            }
        }
    }
    // T-3711: after LWE1; each one-way stop as its place in the line's stops, so no node ids
    let ones: Vec<(usize, Vec<(usize, u8)>)> = lines.iter().enumerate().filter_map(|(i, &l)| {
        let st = net.line_stops(l);
        let v: Vec<(usize, u8)> = net.line_ones(l).iter().filter_map(|&(s, w)| st.iter().position(|&x| x == s).map(|j| (j, w))).collect();
        (!v.is_empty()).then_some((i, v))
    }).collect();
    if !ones.is_empty() {
        w.0.extend_from_slice(b"LOS1");
        w.u(ones.len() as u64);
        for (i, v) in ones {
            w.u(i as u64);
            w.u(v.len() as u64);
            for (j, side) in v {
                w.u(j as u64);
                w.u(side as u64);
            }
        }
    }
    // T-3542: after LOS1, only in a game where some line or the game's choice is other than three
    // rows, so every other save is byte for byte as it was
    let own: Vec<(usize, u8)> = lines.iter().enumerate().map(|(i, &l)| (i, net.line_rows[l as usize])).filter(|x| x.1 != 0).collect();
    if net.rows_default as usize != ROWS_MIN || !own.is_empty() || net.period_slot() != PERIOD_SLOT_3 {
        w.0.extend_from_slice(b"LPD1");
        w.u(net.rows_default as u64);
        w.u(own.len() as u64);
        for (i, r) in own {
            w.u(i as u64);
            w.u(r as u64);
        }
        // the midday and afternoon rows of the lines that set them
        let more: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.rows(l as usize) > ROWS_MIN).map(|(i, _)| i).collect();
        w.u(more.len() as u64);
        for &i in &more {
            let x = net.line_x[lines[i] as usize];
            w.u(i as u64);
            for v in x.trains.into_iter().chain(x.auto).chain(x.weekend_counts).chain(x.weekend_headways) { w.u(v as u64); }
        }
        // the midday and afternoon slots worked out (bit 0 midday, bit 1 afternoon), then per line
        // their phases, splits and pacing, and the settled rates and kept lines as LRT1 and LWE1 give
        // the three rows', each with its slot
        let extra: Vec<usize> = [1, 2].into_iter().filter(|&s| net.slot_worked(s)).collect();
        w.u(extra.iter().map(|&s| 1u64 << (s - 1)).sum());
        if !extra.is_empty() {
            w.u(lines.len() as u64);
            for &l in &lines {
                let (p, s, c) = (net.line_phase_of(l), net.line_split_of(l), net.line_pace_of(l));
                for &k in &extra { for v in [p[k], s[k], c[k]] { w.u(v.to_bits() as u64); } }
            }
            let rated: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_trains[l as usize].is_some()).map(|(i, _)| i).collect();
            let days: Vec<(&Vec<[f32; SLOTS]>, &Vec<(u32, usize, u32, u64, u32)>)> = [(net.rates_settled, &net.line_tph, &net.settle_kept), (net.rates_settled && net.rest_solved, &net.line_tph_rest, &net.settle_kept_rest)]
                .into_iter().filter(|x| x.0).map(|x| (x.1, x.2)).collect();
            w.u(days.len() as u64);
            for (rates, kept) in days {
                w.u(rated.len() as u64);
                for &i in &rated {
                    w.u(i as u64);
                    for &k in &extra { w.u(rates[lines[i] as usize][k].to_bits() as u64); }
                }
                let kept: Vec<_> = kept.iter().filter(|k| extra.contains(&k.1) && index.get(k.0 as usize).is_some_and(|&i| i != u32::MAX)).collect();
                w.u(kept.len() as u64);
                for &&(l, lev, rate, trip, trains) in &kept {
                    w.u(index[l as usize] as u64);
                    w.u(lev as u64);
                    w.u(rate as u64);
                    w.u(trip);
                    w.u(trains as u64);
                }
            }
        }
    }
    // T-3542: after LPD1, only where some hours are other than the default
    let own: Vec<(usize, Cuts)> = lines.iter().enumerate().map(|(i, &l)| (i, net.line_x[l as usize].hours)).filter(|x| x.1 != [0; 5]).collect();
    if net.hours_default != CUTS_DEFAULT || !own.is_empty() {
        w.0.extend_from_slice(b"LHR1");
        for c in net.hours_default { w.u(c as u64); }
        w.u(own.len() as u64);
        for (i, c) in own {
            w.u(i as u64);
            for h in c { w.u(h as u64); }
        }
    }
    // T-3740: after LHR1, only where some station has a fare zone: count, then node index and code
    let zoned: Vec<(usize, u32)> = nodes.iter().enumerate().filter(|(_, &n)| net.is_station(n)).map(|(i, &n)| (i, net.station_fare(n))).filter(|x| x.1 != 0).collect();
    if !zoned.is_empty() {
        w.0.extend_from_slice(b"LFZ1");
        w.u(zoned.len() as u64);
        for (i, c) in zoned {
            w.u(i as u64);
            w.u(c as u64);
        }
    }
    // T-3759: after LFZ1, only where some station is not bound to its complex's name: count, then
    // node index and the name it shows
    let apart: Vec<(usize, &str)> = nodes.iter().enumerate().filter(|(_, &n)| net.is_station(n) && !net.station_own(n).is_empty()).map(|(i, &n)| (i, net.station_own(n))).collect();
    if !apart.is_empty() {
        w.0.extend_from_slice(b"LSN1");
        w.u(apart.len() as u64);
        for (i, s) in apart {
            w.u(i as u64);
            w.s(s);
        }
    }
    // T-3758: after LSN1, only where some line pays the distance fare: count, then line indexes
    let dist: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_fare_dist[l as usize]).map(|(i, _)| i).collect();
    if !dist.is_empty() {
        w.0.extend_from_slice(b"LFD1");
        w.u(dist.len() as u64);
        for i in dist { w.u(i as u64); }
    }
    // T-3423: after LFD1, only where a group sits in another: count, then per such group its number,
    // the number of the group around it and that group's name, bullet text and colour (as LGL1's)
    let mut nested: Vec<(u32, &OuterGroup)> = vec![];
    for &l in &lines {
        let i = l as usize;
        let mut inner = net.line_group[i];
        for o in &net.line_group_outer[i] {
            if !nested.iter().any(|x| x.0 == inner) { nested.push((inner, o)); }
            inner = o.group;
        }
    }
    if !nested.is_empty() {
        w.0.extend_from_slice(b"LGN1");
        w.u(nested.len() as u64);
        for (g, o) in nested {
            w.u(g as u64);
            w.u(o.group as u64);
            w.s(&o.name);
            w.s(&o.look.symbol);
            w.u(o.look.colour.map_or(0, |c| c as u64 + 1));
        }
    }
    let ramped: Vec<(usize, u16)> = edges.iter().enumerate().filter(|(_, &e)| net.edge_ramp[e as usize] > 0).map(|(i, &e)| (i, net.edge_ramp[e as usize])).collect();
    if !ramped.is_empty() {
        w.0.extend_from_slice(b"LRA1");
        w.u(ramped.len() as u64);
        for (i, v) in ramped {
            w.u(i as u64);
            w.u(v as u64);
        }
    }
    // T-3735: after LRA1, only with LWE1's weekend rates
    if net.rates_settled && net.rest_solved && !net.line_phase_rest.is_empty() {
        w.0.extend_from_slice(b"LWP1");
        let slots: Vec<usize> = net.slots().collect();
        w.u(slots.iter().map(|&s| 1u64 << s).sum());
        let rest = |l: u32| [net.line_phase_rest_of(l), net.line_split_rest_of(l), net.line_pace_rest_of(l)];
        let week = |l: u32| [net.line_phase_of(l), net.line_split_of(l), net.line_pace_of(l)];
        let other: Vec<(usize, u32)> = lines.iter().enumerate().filter(|(_, &l)| {
            let (a, b) = (rest(l), week(l));
            slots.iter().any(|&k| (0..3).any(|j| a[j][k].to_bits() != b[j][k].to_bits()))
        }).map(|(i, &l)| (i, l)).collect();
        w.u(other.len() as u64);
        for (i, l) in other {
            w.u(i as u64);
            let a = rest(l);
            for &k in &slots { for x in &a { w.u(x[k].to_bits() as u64); } }
        }
    }
    // T-3892: after LWP1, only where some ferry line's boat is other than Medium: count, then line
    // index and `ferry::Boat::code`
    let boats: Vec<(usize, u8)> = lines.iter().enumerate().filter_map(|(i, &l)| net.line_ferry[l as usize].as_ref().filter(|r| r.boat != super::ferry::Boat::Medium).map(|r| (i, r.boat.code()))).collect();
    if !boats.is_empty() {
        w.0.extend_from_slice(b"LFB1");
        w.u(boats.len() as u64);
        for (i, b) in boats {
            w.u(i as u64);
            w.u(b as u64);
        }
    }
    // T-3907: after LFB1, only where some bus line is on BRT: count, then line indexes
    let brt: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.is_brt(l)).map(|(i, _)| i).collect();
    if !brt.is_empty() {
        w.0.extend_from_slice(b"LBR1");
        w.u(brt.len() as u64);
        for i in brt { w.u(i as u64); }
    }
    // T-3378: after LBR1, only where there are BRT stations: count, then per station its node index and its
    // road heading as f32 bits
    let roads: Vec<(usize, f64)> = nodes.iter().enumerate().filter_map(|(i, &n)| net.station_road(n).filter(|_| net.is_station(n)).map(|h| (i, h))).collect();
    if !roads.is_empty() {
        w.0.extend_from_slice(b"LBT1");
        w.u(roads.len() as u64);
        for (i, h) in roads {
            w.u(i as u64);
            w.u((h as f32).to_bits() as u64);
        }
    }
    // T-3944: after LBT1, only where some constructed bus line's BRT lanes are in the blueprint: count, then line indexes
    let bp: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.brt_bp(l)).map(|(i, _)| i).collect();
    if !bp.is_empty() {
        w.0.extend_from_slice(b"LBQ1");
        w.u(bp.len() as u64);
        for i in bp { w.u(i as u64); }
    }
    // T-4013: after LBQ1, only where some line has boarding-only or getting-off-only stops: count, then
    // per line its index, its count and per stop its place in the line's stops and its kind
    let only: Vec<(usize, Vec<(usize, u8)>)> = lines.iter().enumerate().filter_map(|(i, &l)| {
        let st = net.line_stops(l);
        let v: Vec<(usize, u8)> = net.line_only(l).iter().filter_map(|&(s, k)| st.iter().position(|&x| x == s).map(|j| (j, k))).collect();
        (!v.is_empty()).then_some((i, v))
    }).collect();
    if !only.is_empty() {
        w.0.extend_from_slice(b"LBO1");
        w.u(only.len() as u64);
        for (i, v) in only {
            w.u(i as u64);
            w.u(v.len() as u64);
            for (j, k) in v {
                w.u(j as u64);
                w.u(k as u64);
            }
        }
    }
    // T-4069: after LBO1, before LBN1, only where a by-hand bus line has stops placed exactly: the by-hand stops placed exactly (Ctrl+click), which no station takes
    let pinned: Vec<(usize, &[[f64; 2]])> = lines.iter().enumerate().filter_map(|(i, &l)| net.line_bus[l as usize].as_ref().filter(|r| r.hand.is_some() && !r.exact.is_empty()).map(|r| (i, r.exact.as_slice()))).collect();
    if !pinned.is_empty() {
        w.0.extend_from_slice(b"LBE1");
        w.u(pinned.len() as u64);
        for (i, stops) in pinned {
            w.u(i as u64);
            w.u(stops.len() as u64);
            let (mut px, mut py) = (0.0, 0.0);
            for p in stops {
                w.mm(p[0] - px);
                w.mm(p[1] - py);
                (px, py) = (p[0], p[1]);
            }
        }
    }
    // T-4080: after LBE1, only where there are kept bus stops; one with no name and no connection that holds (its
    // station removed) is not kept past the session
    let keeps: Vec<u32> = net.keep_ids().filter(|&k| net.keep(k).is_some_and(|p| !p.name.trim().is_empty()) || !net.keep_links(k).is_empty()).collect();
    if !keeps.is_empty() {
        w.0.extend_from_slice(b"LBK1");
        w.u(keeps.len() as u64);
        let (mut px, mut py) = (0.0, 0.0);
        for &k in &keeps {
            let p = net.keep(k).unwrap();
            w.mm(p.x - px);
            w.mm(p.y - py);
            (px, py) = (p.x, p.y);
            w.s(&p.name);
            let live: Vec<(u64, u64)> = p.links.iter().copied().filter(|&l| net.link_live(l)).filter_map(|l| match l {
                KeepLink::Station(n) => Some((0, node_id[n as usize] as u64)),
                KeepLink::Keep(o) => keeps.iter().position(|&x| x == o).filter(|_| o != k).map(|i| (1, i as u64)),
            }).collect();
            w.u(live.len() as u64);
            for (kind, i) in live {
                w.u(kind);
                w.u(i);
            }
        }
    }
    // T-4048: after LBK1, only where the player separated stations: the pairs, as LNK1's
    let apart: Vec<[u32; 2]> = net.apart_live().collect();
    if !apart.is_empty() {
        w.0.extend_from_slice(b"LAP1");
        w.u(apart.len() as u64);
        for [a, b] in apart {
            w.u(node_id[a as usize] as u64);
            w.u(node_id[b as usize] as u64);
        }
    }
    // T-4380: after LAP1, only where a by-hand bus line's start is no stop: count, then line indexes
    let off: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_bus[l as usize].as_ref().is_some_and(|r| r.hand.is_some() && r.first_off)).map(|(i, _)| i).collect();
    if !off.is_empty() {
        w.0.extend_from_slice(b"LAF1");
        w.u(off.len() as u64);
        for i in off { w.u(i as u64); }
    }
    // T-3742: after LAF1, only where some line's departures are held at an offset. T-4510: and a weekend slot's, as the
    // slot plus `SLOTS`, with its held phase's bits after the offset's
    let held: Vec<(usize, usize, f32, Option<f32>)> = lines.iter().enumerate().flat_map(|(i, &l)| (0..SLOTS).flat_map(move |s| {
        let day = net.offset_at(l, s).map(|o| (i, s, o, None));
        let rest = net.offset_rest_at(l, s).map(|o| (i, s + SLOTS, o, Some(net.line_hold_rest.get(l as usize).map_or(0.0, |h| h[s]))));
        [day, rest]
    })).flatten().collect();
    if !held.is_empty() {
        w.0.extend_from_slice(b"LOF1");
        w.u(held.len() as u64);
        for (i, s, o, p) in held {
            w.u(i as u64);
            w.u(s as u64);
            w.u(o.to_bits() as u64);
            if let Some(p) = p { w.u(p.to_bits() as u64); }
        }
    }
    // T-3949: after LOF1, whenever the bundles are known, even with none: count, then per bundle its pieces' count
    // and per piece its edge index and slot
    if net.bundles_known {
        let mut order: Vec<u32> = vec![];
        let mut pieces: std::collections::HashMap<u32, Vec<(usize, u8)>> = Default::default();
        for (i, &e) in edges.iter().enumerate() {
            let b = net.edge_bundle[e as usize];
            if b.is_some() {
                pieces.entry(b.id).or_insert_with(|| { order.push(b.id); vec![] }).push((i, b.slot));
            }
        }
        w.0.extend_from_slice(b"LBN1");
        w.u(order.len() as u64);
        for id in order {
            let p = &pieces[&id];
            w.u(p.len() as u64);
            for &(i, slot) in p {
                w.u(i as u64);
                w.u(slot as u64);
            }
        }
    }
    // T-4550: after LOF1 and LBN1, only where the player moved a train or turned auto-space on
    let mut moved: Vec<(usize, Move)> = vec![];
    for (i, &l) in lines.iter().enumerate() {
        moved.extend(net.stored_moves(l as usize).iter().filter(|m| moves::saveable(m)).map(|&m| (i, m)));
    }
    let spaced: Vec<usize> = lines.iter().enumerate().filter(|&(_, &l)| net.autospace(l as usize)).map(|(i, _)| i).collect();
    if !moved.is_empty() || !spaced.is_empty() {
        w.0.extend_from_slice(b"LMV1");
        w.u(moved.len() as u64);
        for (i, m) in moved {
            w.u(i as u64);
            w.u(m.run as u64);
            w.u((m.kind == MoveKind::With) as u64);
            w.u(m.row as u64);
            w.u(m.at.to_bits());
            w.u(m.secs.to_bits() as u64);
        }
        w.u(spaced.len() as u64);
        for i in spaced {
            w.u(i as u64);
        }
    }
    // T-4043: last, after LMV1, only where a station has more than one stop node: count, then per stop node after its
    // station's first its node index and the first's
    let joined: Vec<(u32, u32)> = nodes
        .iter()
        .filter(|&&n| net.is_station(n))
        .filter_map(|&n| {
            let first = *net.station_nodes(net.station_of(n)?).iter().find(|&&m| net.is_station(m))?;
            (first != n).then(|| (node_id[n as usize], node_id[first as usize]))
        })
        .collect();
    if !joined.is_empty() {
        w.0.extend_from_slice(b"LSJ1");
        w.u(joined.len() as u64);
        for (i, f) in joined {
            w.u(i as u64);
            w.u(f as u64);
        }
    }
    // T-4517: last, after LSJ1, only where a stop node has platforms past the two its axis names: count, then per such
    // stop node (in node order) its node index, its count and each one's place as the platforms' (`put_place`); their
    // length is the node's. One on a piece no longer there is left out.
    let more: Vec<(u32, Vec<PlatformAt>)> = nodes
        .iter()
        .filter_map(|&n| {
            let at: Vec<PlatformAt> = net.node_platforms(n).filter(|x| x.1.way == PlatformWay::Extra).filter_map(|x| x.1.at).filter(|a| !matches!(a, PlatformAt::On { piece, .. } if !net.edge_ok(*piece))).collect();
            (!at.is_empty()).then(|| (node_id[n as usize], at))
        })
        .collect();
    if !more.is_empty() {
        w.0.extend_from_slice(b"LPX1");
        w.u(more.len() as u64);
        for (i, at) in more {
            w.u(i as u64);
            w.u(at.len() as u64);
            for a in at {
                put_place(&mut w, net, &edges, a);
            }
        }
    }
    // T-4771: last, after LPX1, only where a line has a platform pick: count, then per such line its index, its count and
    // per pick its stop's place in the line's stops, the side and the platform's slot (at an anchor its track's slot on
    // the piece, as tracks are written); a pick on a track no longer there is left out
    let plats: Vec<(usize, Vec<(usize, u8, u8)>)> = lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| {
            let st = net.line_stops(l);
            let v: Vec<(usize, u8, u8)> = net.line_plats(l).iter().filter_map(|&(s, side, place)| Some((st.iter().position(|&x| x == s)?, side, plat_slot(net, s, place)?))).collect();
            (!v.is_empty()).then_some((i, v))
        })
        .collect();
    if !plats.is_empty() {
        w.0.extend_from_slice(b"LPF1");
        w.u(plats.len() as u64);
        for (i, v) in plats {
            w.u(i as u64);
            w.u(v.len() as u64);
            for (j, side, slot) in v {
                w.u(j as u64);
                w.u(side as u64);
                w.u(slot as u64);
            }
        }
    }
    // T-3980: last, after LPF1, only where a rail line is on exact stops: count, then the indices
    let exact: Vec<usize> = lines.iter().enumerate().filter(|(_, &l)| net.line_exact[l as usize]).map(|(i, _)| i).collect();
    if !exact.is_empty() {
        w.0.extend_from_slice(b"LXS1");
        w.u(exact.len() as u64);
        for i in exact { w.u(i as u64); }
    }
    // T-4929: last, after LXS1, only where a rail line has waypoints: count, then per such line its index, its count and per
    // waypoint its piece (as paths write it), its track's slot, its chainage in decimetres and its hop's place in the line's
    // stops; one on a piece or track no longer there, or whose hop is no two stops side by side, is left out
    let vias: Vec<(usize, Vec<[u64; 4]>)> = lines
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| {
            let st = net.line_stops(l);
            let v: Vec<[u64; 4]> = net
                .line_vias(l)
                .iter()
                .filter_map(|v| {
                    let e = edge_id.get(v.piece as usize).copied().filter(|&e| e != u32::MAX && net.edge_ok(v.piece))?;
                    let slot = net.edge_recs[v.piece as usize].slot_of(v.key)?;
                    let k = st.windows(2).position(|w| (w[0], w[1]) == v.hop)?;
                    Some([e as u64, slot as u64, (v.s.max(0.0) * 10.0).round() as u64, k as u64])
                })
                .collect();
            (!v.is_empty()).then_some((i, v))
        })
        .collect();
    if !vias.is_empty() {
        w.0.extend_from_slice(b"LRW1");
        w.u(vias.len() as u64);
        for (i, v) in vias {
            w.u(i as u64);
            w.u(v.len() as u64);
            for x in v {
                x.iter().for_each(|&n| w.u(n));
            }
        }
    }
    // T-3976: last, after LXS1, only where a platform has faces: count, then per such stop node (in node order) its node
    // index, its count and per platform with faces its track's slot on the anchor's piece and its faces (`FACE_LEFT`...)
    let faced: Vec<(u32, Vec<(u8, u8)>)> = nodes
        .iter()
        .filter_map(|&n| {
            let e = keyed_piece(net, n).filter(|&e| net.edge_ok(e))?;
            let v: Vec<(u8, u8)> = net
                .node_platforms(n)
                .filter_map(|x| match x.1.at {
                    Some(PlatformAt::On { piece, key, face, .. }) if piece == e && face != 0 => Some((net.edge_recs[e as usize].slot_of(key)?, face)),
                    _ => None,
                })
                .collect();
            (!v.is_empty()).then(|| (node_id[n as usize], v))
        })
        .collect();
    if !faced.is_empty() {
        w.0.extend_from_slice(b"LFC1");
        w.u(faced.len() as u64);
        for (i, v) in faced {
            w.u(i as u64);
            w.u(v.len() as u64);
            for (slot, f) in v {
                w.u(slot as u64);
                w.u(f as u64);
            }
        }
    }
    w.0
}

/// T-4771: the piece whose track keys stop node `n`'s platforms name (an anchor's), from its records alone, since a load's
/// network is not derived yet.
fn keyed_piece(net: &Network, n: u32) -> Option<u32> {
    net.node_platforms(n).find_map(|x| match x.1.at {
        Some(PlatformAt::On { piece, .. }) => Some(piece),
        _ => None,
    })
}

/// T-4771: a platform pick's place at stop node `n` as the save holds it (`LPF1`): a slot as it is, a key as its track's
/// slot on the anchor's piece; None for a key that piece no longer has.
fn plat_slot(net: &Network, n: u32, place: u8) -> Option<u8> {
    match keyed_piece(net, n) {
        Some(e) => net.edge_ok(e).then(|| net.edge_recs[e as usize].slot_of(place)).flatten(),
        None => Some(place),
    }
}

/// `plat_slot`'s read: a slot at a node station that has a platform there, else the key of the track at that slot on the
/// anchor's piece.
fn plat_place(net: &Network, n: u32, slot: u64) -> Option<u8> {
    match keyed_piece(net, n) {
        Some(e) => net.edge_ok(e).then(|| net.edge_recs[e as usize].recs().get(usize::try_from(slot).ok()?).map(|t| t.key)).flatten(),
        None => u8::try_from(slot).ok().filter(|&s| net.node_platforms(n).any(|x| matches!(x.1.at, Some(PlatformAt::Slot(p)) if p == s))),
    }
}

/// A platform's place as the save holds it (`PlatformAt`): the bundle + 1 (0 across its stop node), the track's slot
/// (across the node, looking along its axis, for 0) and its middle's chainage on the bundle in mm (0 across the node).
fn put_place(w: &mut W, net: &Network, edges: &[u32], at: PlatformAt) {
    match at {
        PlatformAt::Slot(s) => {
            w.u(0);
            w.u(s as u64);
            w.u(0);
        }
        PlatformAt::On { piece, key, mid, .. } => {
            w.u(edges.iter().position(|&x| x == piece).map_or(0, |i| i as u64 + 1));
            w.u(net.edge_recs[piece as usize].slot_of(key).unwrap_or(0) as u64);
            w.u((mid * 1000.0).round().max(0.0) as u64);
        }
    }
}

/// `put_place`'s read, in a network whose edge ids are the bundles' places in the file (as every load makes them).
fn resolve_place(net: &Network, bundle: u64, slot: u64, mm: u64) -> Option<PlatformAt> {
    if bundle == 0 {
        return Some(PlatformAt::Slot(slot.min(u8::MAX as u64) as u8));
    }
    let e = u32::try_from(bundle - 1).ok().filter(|&e| net.edge_ok(e))?;
    net.edge_recs[e as usize].recs().get(slot as usize).map(|t| PlatformAt::On { piece: e, key: t.key, mid: mm as f64 / 1000.0, face: 0 })
}

/// TWT4 to TWT6's nodes and edges (stations on their nodes, a piece's tracks as a count and a way).
fn old_body(w: &mut W, net: &Network, nodes: &[u32], edges: &[u32], node_id: &[u32]) {
    w.0.extend_from_slice(match net.frame_kind {
        FrameKind::Lcc => MAGIC_TWT5,
        FrameKind::Merc => MAGIC_TWT6,
        FrameKind::Equirect => MAGIC,
    });
    w.0.extend_from_slice(&net.origin_lon.to_le_bytes());
    w.0.extend_from_slice(&net.origin_lat.to_le_bytes());
    w.u(net.right_hand as u64);
    w.u(nodes.len() as u64);
    let (mut px, mut py) = (0.0, 0.0);
    for &n in nodes {
        let i = n as usize;
        w.mm(net.node_x[i] - px);
        w.mm(net.node_y[i] - py);
        (px, py) = (net.node_x[i], net.node_y[i]);
        w.i(net.node_level[i].whole() as i64);
        let plat = net.platform_len(i as u32);
        let ups = if plat > 0 { net.station_upgrades(i as u32) as u64 } else { 0 };
        let one = if plat > 0 { net.station_one(i as u32) as u64 } else { 0 };
        w.u(net.node_flying[i] as u64 | ((plat > 0) as u64) << 1 | ((plat > 0 && net.station_built(i as u32)) as u64) << 2 | ((plat > 0 && net.station_off(i as u32) && !net.station_built(i as u32)) as u64) << 3 | ups << 4 | ((plat > 0 && net.station_named(i as u32)) as u64) << 8 | one << 9);
        if plat > 0 {
            w.u(plat as u64);
            w.s(&net.station_name(i as u32));
        }
    }
    w.u(edges.len() as u64);
    let mut prev_a = 0i64;
    for &e in edges {
        let d = net.edge_data(e).unwrap();
        let a = node_id[d.a as usize] as i64;
        w.i(a - prev_a);
        w.i(node_id[d.b as usize] as i64 - a);
        prev_a = a;
        w.u(d.tracks.n() as u64 | (d.built as u64) << 2 | (!d.thru.is_empty() as u64) << 3 | ((d.off && !d.built) as u64) << 4 | (d.kind.is_hsr() as u64) << 6 | (d.sep as u64) << 7 | edge_kind_bits(d.kind) | (net.loaded_crossovers.contains(&e) as u64) << 5 | (if d.tracks.n() == 1 { d.tracks.single_way() as u64 | (d.tracks.single_join(0).code() as u64) << 2 | (d.tracks.single_join(1).code() as u64) << 4 } else { 0 }) << 11);
        pis_out(w, net, &d, false);
    }
}

/// A piece's PIs and drawn-through points, in every body: their levels in fifths from TWT7 body level 10 (`fifths`), whole before.
fn pis_out(w: &mut W, net: &Network, d: &EdgeData, fifths: bool) {
    let lv = |l: Lv| if fifths { l.fifths() as i64 } else { l.whole() as i64 };
    w.u(d.pis.len() as u64);
    let (mut px, mut py) = (net.node_x[d.a as usize], net.node_y[d.a as usize]);
    for p in &d.pis {
        w.mm(p.x - px);
        w.mm(p.y - py);
        (px, py) = (p.x, p.y);
        w.u((p.radius / QUANT).round() as u64);
        w.i(lv(p.level));
    }
    if !d.thru.is_empty() {
        w.u(d.thru.len() as u64);
        let (mut px, mut py) = (net.node_x[d.a as usize], net.node_y[d.a as usize]);
        for p in &d.thru {
            w.mm(p.x - px);
            w.mm(p.y - py);
            (px, py) = (p.x, p.y);
            w.i(lv(p.level));
        }
    }
}

/// TWT7's body up to its lines (T-3953, notes/T-3444-design/07-saves.md): the frame, then nodes without stations,
/// stations naming their node, the line sets, and one bundle per piece with its tracks. The fields the rework's later
/// stages use are written as absent: a node's joins, line sets, a track's purpose and offset profile.
fn body(w: &mut W, net: &Network, nodes: &[u32], edges: &[u32], node_id: &[u32]) {
    body_at(w, net, nodes, edges, node_id, BODY_LEVEL);
}

/// `body` as body level `level` writes it, which only a test asks for below `BODY_LEVEL` (`encode_level7`): then each
/// linked end's number follows its joins (the node's, one per node) and there are no ids or pairs.
fn body_at(w: &mut W, net: &Network, nodes: &[u32], edges: &[u32], node_id: &[u32], level: u32) {
    let ids = level >= CONNS_BODY_LEVEL;
    let fifths = level >= FIFTHS_BODY;
    w.0.extend_from_slice(MAGIC_TWT7);
    w.0.extend_from_slice(&net.origin_lon.to_le_bytes());
    w.0.extend_from_slice(&net.origin_lat.to_le_bytes());
    w.u(level as u64);
    w.u(net.frame_kind as u64);
    w.u(net.right_hand as u64);
    // nodes: position, level, flags (bit 0 flying; bit 1, joins of its own, not yet written)
    w.u(nodes.len() as u64);
    let (mut px, mut py) = (0.0, 0.0);
    for &n in nodes {
        let i = n as usize;
        w.mm(net.node_x[i] - px);
        w.mm(net.node_y[i] - py);
        (px, py) = (net.node_x[i], net.node_y[i]);
        w.i(if fifths { net.node_level[i].fifths() as i64 } else { net.node_level[i].whole() as i64 });
        w.u(net.node_flying[i] as u64);
    }
    // stations, in node order: the node as a delta from the last, flags (bit 0 constructed, 1 switched off, 2 a
    // name the player typed), upgrades, name
    let stations: Vec<u32> = nodes.iter().enumerate().filter(|(_, &n)| net.platform_len(n) > 0).map(|(i, _)| i as u32).collect();
    w.u(stations.len() as u64);
    let mut prev = 0u32;
    for &i in &stations {
        let n = nodes[i as usize];
        w.u((i - prev) as u64);
        prev = i;
        w.u(net.station_built(n) as u64 | ((net.station_off(n) && !net.station_built(n)) as u64) << 1 | (net.station_named(n) as u64) << 2);
        w.u(net.station_upgrades(n) as u64);
        w.s(net.station_name(n));
    }
    // T-3959 (body level 3): the stations' platforms, in station order: the station (its place among those above) as
    // a delta from the last platform's, flags (bit 0 beside the track against the node's axis, else along it; bits 1-3
    // 1 its track (T-4035, `PlatformAt`), 2-3 reserved for later stages, each a field after the flags: 1 its place as
    // the bundle + 1 (0 across its station's node), the track's slot (across the node, looking along its axis) and
    // its middle's chainage on the bundle in mm (0 across the node), 2 a width in cm, 3 its faces), its length in m.
    // Without bit 1 a platform lies across its station's node beside the track along or against its axis.
    let platforms: Vec<(u32, bool, u16, Option<PlatformAt>)> = stations
        .iter()
        .enumerate()
        .flat_map(|(k, &i)| net.station_platforms(nodes[i as usize]).into_iter().zip([false, true]).filter_map(move |(p, against)| p.map(|p| (k as u32, against, p.len, p.at))))
        .collect();
    w.u(platforms.len() as u64);
    let mut prev = 0u32;
    for (k, against, len, at) in platforms {
        w.u((k - prev) as u64);
        prev = k;
        // T-4520: a platform on a piece no longer there waits by its node's axis, as a removal leaves an anchor's (its
        // bundle written as 0 would read back as a slot across the node)
        let at = at.filter(|a| !matches!(a, PlatformAt::On { piece, .. } if !net.edge_ok(*piece)));
        w.u(against as u64 | (at.is_some() as u64) << 1);
        if let Some(at) = at {
            put_place(w, net, edges, at);
        }
        w.u(len as u64);
    }
    // line sets (T-3973, from `PURPOSE_BODY_LEVEL`): the purposes the tracks hold, each as the dense indexes of its live lines; a set
    // with none left reads as any line
    let lines: Vec<u32> = (0..net.line_count() as u32).filter(|&l| net.line_ok(l)).collect();
    let mut line_ix = vec![u32::MAX; net.line_count()];
    for (i, &l) in lines.iter().enumerate() {
        line_ix[l as usize] = i as u32;
    }
    let mut used: Vec<u16> = edges.iter().flat_map(|&e| net.edge_recs[e as usize].recs().iter().map(|t| t.only).filter(|&o| o != 0 && level as u64 >= PURPOSE_BODY_LEVEL)).collect();
    used.dedup();
    used.sort_unstable();
    used.dedup();
    let mut table: Vec<Vec<u32>> = vec![];
    let mut place: Vec<(u16, u64)> = vec![];
    for o in used {
        let mut set: Vec<u32> = net.only_lines(o).iter().filter_map(|&l| line_ix.get(l as usize).copied().filter(|&i| i != u32::MAX)).collect();
        set.sort_unstable();
        if set.is_empty() {
            place.push((o, 0));
        } else {
            // two ids that name the same live lines (a line since removed) share an entry
            let k = table.iter().position(|t| *t == set).unwrap_or_else(|| {
                table.push(set);
                table.len() - 1
            });
            place.push((o, k as u64 + 1));
        }
    }
    w.u(table.len() as u64);
    for set in &table {
        w.u(set.len() as u64);
        for &i in set {
            w.u(i as u64);
        }
    }
    // bundles, one per piece: its nodes as deltas, flags (bit 0 constructed, 1 switched off, 2 drawn-through
    // points, 3 a crossover's diagonal (read, never written, T-3974), 4 grade-separated, 5-7 `TrackKind`, 8 its tracks' joins follow; below body
    // level 4, 8-11 single track's joins), then its tracks from the left, each its way in bits 0-1, purpose 2-3 (0
    // any line), an offset profile in bit 4 (body level 12: single track's base offset, its cm and no spread zones after
    // the joins), and its partner's slot + 1 above (0 none), then with bit 8 its joins and (body level 5) in bit 4 whether
    // it is still in the blueprint on a constructed bundle; then PIs and drawn-through points as TWT6's
    w.u(edges.len() as u64);
    let mut prev_a = 0i64;
    for &e in edges {
        let d = net.edge_data(e).unwrap();
        let a = node_id[d.a as usize] as i64;
        w.i(a - prev_a);
        w.i(node_id[d.b as usize] as i64 - a);
        prev_a = a;
        let recs = d.tracks.recs();
        // (single track's way is its record's own, T-3094, and a double's is the running side's or its own: neither holds a set flag)
        let player = |t: &TrackRec| t.set && recs.len() >= 3 && level as u64 >= SET_BODY_LEVEL;
        // (T-4727, T-4865, T-5091: a track's base offset, its varint's bit 4; 0 is stored on 2+ tracks where a shifted track sits on the centre line)
        let offset = |t: &TrackRec| t.off.filter(|&c| (c != 0 || recs.len() >= 2) && level as u64 >= OFFSET_BODY_LEVEL);
        let joined = recs.iter().any(|t| t.join != [Join::Auto; 2] || t.planned || ids && t.end != [0; 2] || player(t));
        let held = |s: usize| d.tracks.holds(s);
        w.u(d.built as u64 | ((d.off && !d.built) as u64) << 1 | (!d.thru.is_empty() as u64) << 2 | (d.sep as u64) << 4 | (d.kind as u64) << 5 | (joined as u64) << 8);
        let ways = file_tracks(&d.tracks, net.right_hand);
        w.u(recs.len() as u64);
        for (s, (t, (way, partner))) in recs.iter().zip(ways).enumerate() {
            let set = place.iter().find(|p| p.0 == t.only).map_or(0, |p| p.1);
            w.u(way as u64 | ((set != 0) as u64) << 2 | (offset(t).is_some() as u64) << 4 | partner.map_or(0, |p| p as u64 + 1) << 5);
            if set != 0 {
                w.u(set - 1);
            }
            if joined {
                let linked = |end: usize| t.join[end].is_link() as u64;
                let id = |end: usize| (ids && t.end[end] != 0) as u64;
                w.u(t.join[0].code() as u64 | (t.join[1].code() as u64) << 2 | (t.planned as u64) << 4 | (held(s) as u64) << 5 | linked(0) << 6 | linked(1) << 7 | id(0) << CONNS_ID_BIT | id(1) << (CONNS_ID_BIT + 1) | (player(t) as u64) << SET_BIT);
                for &i in t.end.iter().filter(|&&i| ids && i != 0) {
                    w.u(i as u64);
                }
                if !ids {
                    for end in (0..2).filter(|&end| t.join[end].is_link()) {
                        w.u(node_id[net.end_node(e, end as u32) as usize] as u64 + 1);
                    }
                }
            }
            if let Some(c) = offset(t) {
                w.i(c as i64);
                w.u(0);
            }
        }
        pis_out(w, net, &d, fifths);
    }
    // each node's pairs of track end ids (body level 8), those whose ends are still there
    let at = net.end_nodes();
    let sets: Vec<(u32, Vec<(u32, u32)>)> = nodes.iter().map(|&n| (node_id[n as usize], net.live_conns(n, &at))).filter(|s| ids && !s.1.is_empty()).collect();
    if !ids {
        return;
    }
    w.u(sets.len() as u64);
    for (n, pairs) in sets {
        w.u(n as u64);
        w.u(pairs.len() as u64);
        for (a, b) in pairs {
            w.u(a as u64);
            w.u(b as u64);
        }
    }
}

/// T-2981: the way a line's loop runs unless `LOW1` lists it: one way for a bus or ferry line.
fn one_way_default(net: &Network, l: usize) -> bool {
    net.line_bus[l].is_some() || net.line_ferry[l].is_some()
}

/// T-2871: the days of an `LBD1` block, one list per kind; None if a list is not the length this
/// network has, or a day is outside what a build could have written.
fn read_days(r: &mut R, n: [usize; 3]) -> Option<[Vec<u32>; 3]> {
    let mut out: [Vec<u32>; 3] = [vec![], vec![], vec![]];
    for (list, &n) in out.iter_mut().zip(&n) {
        if r.u().ok()? as usize != n {
            return None;
        }
        let mut prev = 0i64;
        for _ in 0..n {
            prev = prev.checked_add(r.i().ok()?)?;
            if !(DAY_UNKNOWN as i64..u32::MAX as i64).contains(&prev) {
                return None;
            }
            list.push(prev as u32);
        }
    }
    Some(out)
}

/// Re-express a save's network in another frame (T-125). Every node, PI and drawn-through point
/// keeps its place on the ground (it goes through longitude and latitude and is put back on the
/// 1 mm grid); ids, levels, radii, stations, lines and flags are copied as they are. The geometry
/// is re-derived on load, so lengths and costs follow the new frame (a legacy network gets about
/// 1.2% longer around Philadelphia); money, schedules and fares are not touched. Not applied to
/// any save unasked: a legacy save stays in its frame unless a player converts it.
pub fn convert_frame(bytes: &[u8], to: FrameKind) -> Result<Vec<u8>, String> {
    let mut net = decode(bytes)?;
    // T-3974: a save from before bundles has them found by the load's rule, which leaves out its old crossover diagonals
    // (`loaded_crossovers`); the bytes written below keep neither, so the bundles are found here and written (`LBN1`)
    if !net.bundles_known {
        net.touch_all();
        let t = net.take_touch();
        net.derive(&t);
        super::legacy::find_bundles(&mut net);
    }
    if net.frame_kind == to {
        return Ok(encode(&net));
    }
    // The target frame at the save's home origin (a Mercator frame keeps it but does not use it).
    let (from, into) = (net.frame(), super::frame::Frame::new(to, net.origin_lon, net.origin_lat));
    let at = |x: f64, y: f64| {
        let (lon, lat) = from.to_lonlat(x, y);
        let (x, y) = into.from_lonlat(lon, lat);
        (quant(x), quant(y))
    };
    let mut out = Network::new_in(to, net.origin_lon, net.origin_lat, net.right_hand);
    out.bundles_known = net.bundles_known;
    for n in 0..net.node_count() as u32 {
        let id = out.alloc_node();
        if !net.node_ok(n) {
            continue;
        }
        let i = n as usize;
        let (x, y) = at(net.node_x[i], net.node_y[i]);
        out.set_node(id, Some(NodeData { x, y, level: net.node_level[i], flying: net.node_flying[i] })).map_err(|e| format!("{e:?}"))?;
        if net.platform_len(i as u32) > 0 {
            // T-4043: a stop node after its station's first joins the first's station (ids are the same, allocated in order)
            let joins = net.station_of(n).and_then(|s| net.station_nodes(s).first().copied()).filter(|&f| f != n).and_then(|f| out.station_of(f));
            let d = net.station_data(n).map(|d| StationData { berth: d.berth.map(|b| { let (x, y) = at(b[0], b[1]); [x, y] }), id: joins, ..d });
            out.set_station(id, d).map_err(|e| format!("{e:?}"))?;
        }
    }
    let moved = |p: &Pi| {
        let (x, y) = at(p.x, p.y);
        Pi { x, y, ..*p }
    };
    for e in 0..net.edge_count() as u32 {
        let id = out.alloc_edge();
        if let Some(d) = net.edge_data(e) {
            let d = EdgeData { pis: d.pis.iter().map(&moved).collect(), thru: d.thru.iter().map(&moved).collect(), ..d };
            out.set_edge(id, Some(d)).map_err(|e| format!("{e:?}"))?;
        }
    }
    // T-4826: the nodes' pairs of track end ids (the ends came with the pieces, and the nodes keep their ids)
    for n in 0..net.node_count() as u32 {
        if net.node_ok(n) && !net.conns_at(n).is_empty() {
            out.set_conns(n, net.conns_at(n).to_vec());
        }
    }
    // T-4520: an anchor's platforms keep their place along their piece, whose length the new frame changes (its ids are
    // the same, allocated in order); measured on the shapes, since neither network is derived
    for n in 0..net.node_count() as u32 {
        let Some(mut d) = out.station_data(n) else { continue };
        let mut moved = false;
        for a in d.at.all_mut() {
            if let PlatformAt::On { piece, mid, .. } = a {
                if !net.edge_ok(*piece) || !out.edge_ok(*piece) {
                    continue;
                }
                let len = |m: &Network| m.fit_edge(*piece, &m.edge_vertices(*piece)).len;
                let (was, now) = (len(&net), len(&out));
                if was > 0.0 {
                    *mid = (*mid * now / was).clamp(0.0, now);
                    moved = true;
                }
            }
        }
        if moved {
            out.set_station(n, Some(d)).map_err(|e| format!("{e:?}"))?;
        }
    }
    for l in 0..net.line_count() as u32 {
        let id = out.alloc_line();
        if let Some(mut d) = net.line_data(l) {
            if let Some(r) = d.bus.as_mut() {
                r.points = r.points.iter().map(|p| { let (x, y) = at(p[0], p[1]); [x, y] }).collect();
            }
            if let Some(r) = d.ferry.as_mut() {
                r.points = r.points.iter().map(|p| { let (x, y) = at(p[0], p[1]); [x, y] }).collect();
            }
            out.set_line(id, Some(d)).map_err(|e| format!("{e:?}"))?;
            out.line_symbol[id as usize] = net.line_symbol[l as usize].clone();
        }
    }
    // T-3954: kept returns name the same ids
    out.line_back = net.line_back.clone();
    out.only_sets = net.only_sets.clone();
    out.next_line_number = net.next_line_number;
    out.links = net.links.clone();
    out.keeps = net.keeps.iter().map(|k| k.as_ref().map(|k| { let (x, y) = at(k.x, k.y); KeptStop { x, y, ..k.clone() } })).collect();
    out.apart = net.apart.clone();
    out.buildings = net.buildings.iter().map(|b| b.as_ref().map(|b| super::building::Building { name: b.name.clone(), corners: b.corners.iter().map(|p| { let (x, y) = at(p[0], p[1]); [x, y] }).collect() })).collect();
    Ok(encode(&out))
}

/// Decode into a fresh network (dense ids). Derive with `TrackWorld::new`.
pub fn decode(bytes: &[u8]) -> Result<Network, String> {
    decode_read(bytes).map(|(net, _)| net)
}

/// T-3948: the error `decode` gives for a network in a format newer than this build reads.
pub const NEWER_FORMAT: &str = "a track save from a newer version";

/// T-3948: whether a network's magic is one this build cannot read because a newer build wrote it: `TWT8` and
/// later (builds before the track rework refuse `TWT7` the same way). The app makes the same test
/// (`isNewerTrackFormat`, workers/saveFile.ts).
pub fn is_newer_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[..3] == b"TWT" && bytes[3] > b'7' && bytes[3].is_ascii_alphanumeric()
}

/// `decode` of a save written at save level `level` (the game header's).
pub fn decode_at(bytes: &[u8], level: u32) -> Result<Network, String> {
    decode_read_at(bytes, level).map(|(net, _)| net)
}

/// `decode`, and how much of the save this build did not read (T-1826): the bytes after the last
/// block it knows, plus one per node or edge with flag bits it does not know. Not 0 means a newer
/// build wrote it, and writing the network back would lose that part.
pub fn decode_read(bytes: &[u8]) -> Result<(Network, usize), String> {
    decode_read_at(bytes, LEVEL)
}

fn decode_read_at(bytes: &[u8], level: u32) -> Result<(Network, usize), String> {
    let mut unknown = 0usize;
    if is_newer_magic(bytes) {
        return Err(NEWER_FORMAT.into());
    }
    let twt7 = bytes.len() >= 4 && &bytes[..4] == MAGIC_TWT7;
    if bytes.len() < 20 || !(twt7 || is_old_model(bytes)) {
        return Err("not a trainworld track save".into());
    }
    let mut r = R(bytes, 20);
    // TWT7's body level (0 for the old model)
    let mut body = 0;
    let (mut net, n_nodes, n_edges, old_links) = if twt7 { read_body(bytes, &mut r, &mut unknown, &mut body)? } else { let (n, a, b) = read_old_body(bytes, &mut r, &mut unknown)?; (n, a, b, vec![]) };
    let spans = body >= 2;
    let picks = body >= 3;
    // T-3949: until `LBN1` says otherwise, a save from before bundles
    net.bundles_known = false;
    let n_lines = r.ux()?;
    let (mut dead_node, mut dead_edge) = (None, None);
    for _ in 0..n_lines {
        let id = net.alloc_line();
        let name = r.s()?;
        let colour = r.u32()?;
        let tph = [r.tenth()?, r.tenth()?, r.tenth()?];
        let trains = if r.u()? != 0 { Some([r.u32()?, r.u32()?, r.u32()?]) } else { None };
        let (dwell_s, turnaround_s) = (r.tenth()?, r.tenth()?);
        let cars = r.u()? as u8;
        // T-2820: a broken line keeps what was deleted under it, written as an id past the dense
        // ones. Those point at one dead slot, in range and never reused, as in the game that saved it
        let mut stops = vec![];
        let mut prev = 0i64;
        for _ in 0..r.u()? {
            prev += r.i()?;
            let s = prev as u32;
            stops.push(if (s as usize) < n_nodes { s } else { *dead_node.get_or_insert_with(|| net.alloc_node()) });
        }
        // T-3959, T-3960 (body level 3): per stop its stored picks: 0 none stored (a save from 4a1, read by the old
        // rule, `keep_old_picks`), else 1 + their count (one each way at most) and those stations; more is a later
        // build's
        let mut line_picks: Vec<(u32, u32)> = vec![];
        let mut stored = false;
        if picks {
            for k in 0..stops.len() {
                match r.u()? {
                    0 => {}
                    c @ 1..=3 => {
                        stored = true;
                        for _ in 1..c {
                            let m = r.u()? as u32;
                            line_picks.push((stops[k], if (m as usize) < n_nodes { m } else { *dead_node.get_or_insert_with(|| net.alloc_node()) }));
                        }
                    }
                    _ => unknown += 1,
                }
            }
        }
        if !stored && stops.len() > 2 {
            net.picks_due.push(id);
        }
        let path = path_in(&mut r, &mut net, n_edges, &mut dead_edge, spans, &mut unknown)?;
        // T-3954: the return run the line keeps (body level 2)
        let back = if spans && r.u()? == 1 {
            let mut stops = vec![];
            let mut prev = 0i64;
            for _ in 0..r.u()? {
                prev += r.i()?;
                let s = prev as u32;
                stops.push(if (s as usize) < n_nodes { s } else { *dead_node.get_or_insert_with(|| net.alloc_node()) });
            }
            let path = path_in(&mut r, &mut net, n_edges, &mut dead_edge, true, &mut unknown)?;
            Some(super::net::RoutedBack { stops, path })
        } else {
            None
        };
        net.set_line(id, Some(LineData { rows: 0, x: Default::default(), symbol: String::new(), trains, auto: None, name, colour, stops, path, tph, dwell_s, turnaround_s, cars, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, hand: false, one_way: false, limit: 0, twin: Default::default(), weekend: Default::default(), ones: vec![], picks: line_picks, plats: vec![], only: vec![], fare_dist: false, exact: false, vias: vec![] })).map_err(|e| format!("{e:?}"))?;
        net.line_back[id as usize] = back;
    }
    net.next_line_number = n_lines as u32 + 1;
    net.trim_only_sets(n_lines as u32).map_err(|e| format!("{e:?}"))?;
    if r.0.get(r.1..r.1 + 4) == Some(b"LUI1") {
        r.1 += 4;
        net.next_line_number = (r.u32()?).max(1);
        if r.ux()? != n_lines { return Err("bad line UI extension".into()); }
        for i in 0..n_lines { net.line_symbol[i] = r.s()?; }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LNK1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (a, b) = (r.u32()?, r.u32()?);
            // a pair naming no station is dropped rather than refusing the whole save
            net.link(a, b);
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LAU1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let auto = [r.u32()?, r.u32()?, r.u32()?];
            if i < n_lines && net.line_trains[i].is_some() { net.line_auto[i] = Some(auto); }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LHS1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if i < n_lines { net.line_fast[i] = true; }
        }
    }
    // LBS1 (T-1464) has no kinds: every point a plain corner, so every stretch straight
    let bus_block = match r.0.get(r.1..r.1 + 4) {
        Some(b"LBS1") => Some(false),
        Some(b"LBS2") => Some(true),
        _ => None,
    };
    if let Some(with_kinds) = bus_block {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let built = r.u()? != 0;
            let (mut px, mut py) = (0.0, 0.0);
            let (mut points, mut kinds) = (vec![], vec![]);
            for _ in 0..r.u()? {
                let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
                (px, py) = (x, y);
                points.push([x, y]);
                kinds.push(if with_kinds { r.u()? as u8 } else { super::bus::K_CORNER });
            }
            if i < n_lines { net.line_bus[i] = Some(super::bus::BusRoute::new(points, kinds, built)); }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LRT1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let rates = [r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
            if i < n_lines && net.line_trains[i].is_some() { net.line_tph[i] = net.rows_in(rates, 0.0); }
        }
        for _ in 0..r.u()? {
            let (l, row, rate, trip, trains) = (r.u32()?, r.ux()?, r.u32()?, r.u()?, r.u32()?);
            if (l as usize) < n_lines && row < ROWS { net.settle_kept.push((l, net.row_slot(l as usize, row), rate, trip, trains)); }
        }
        net.rates_settled = true;
        net.rates_from_save = true;
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LGR1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (i, g) = (r.ux()?, r.u32()?);
            if i < n_lines { net.line_group[i] = g; }
        }
        for _ in 0..r.u()? {
            let (g, s) = (r.u32()?, r.s()?);
            for i in 0..n_lines {
                if g != 0 && net.line_group[i] == g { net.line_group_name[i] = s.clone(); }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LGL1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (g, symbol, c) = (r.u32()?, r.s()?, r.u()?);
            let look = GroupLook { symbol, colour: c.checked_sub(1).map(|c| (c as u32) & 0xff_ffff) };
            for i in 0..n_lines {
                if g != 0 && net.line_group[i] == g { net.line_group_look[i] = look.clone(); }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LOR1") {
        r.1 += 4;
        for kind in 0..2 {
            let len = if kind == 0 { n_lines } else { net.node_count() };
            let mut rank = vec![0u32; len];
            for k in 0..r.u()? {
                let i = r.ux()?;
                if i < len && rank[i] == 0 { rank[i] = k as u32 + 1; }
            }
            if kind == 0 { net.line_rank = rank } else { net.node_rank = rank }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LPH1") {
        r.1 += 4;
        let mut phase = vec![[0.0f32; SLOTS]; n_lines];
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let p = [r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
            if i < n_lines { phase[i] = net.rows_in(p, 0.0); }
        }
        net.line_phase = phase;
        net.phases_placed = true;
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LSP1") {
        r.1 += 4;
        let mut split = vec![[0.5f32; SLOTS]; n_lines];
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let p = [r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
            if i < n_lines { split[i] = net.rows_in(p, 0.5); }
        }
        net.line_split = split;
    }
    let fr = r.0.get(r.1..r.1 + 4);
    if fr == Some(b"LFR1") || fr == Some(b"LFR2") || fr == Some(b"LFR3") {
        let from = fr.map(|f| f[3]);
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let (dx, dy) = (r.mm()?, r.mm()?);
            if i < net.node_count() && net.is_station(i as u32) {
                let b = [quant(net.node_x[i] + dx), quant(net.node_y[i] + dy)];
                let d = super::net::StationData { berth: Some(b), ..net.station_data(i as u32).unwrap() };
                net.set_station(i as u32, Some(d)).map_err(|e| format!("{e:?}"))?;
            }
        }
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let built = r.u()? != 0;
            let (mut px, mut py) = (0.0, 0.0);
            let (mut points, mut kinds, mut v) = (vec![], vec![], vec![]);
            for _ in 0..r.u()? {
                let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
                (px, py) = (x, y);
                points.push([x, y]);
                kinds.push(r.u()? as u8);
                let mps = r.u()? as f64 / 1000.0;
                v.push(match from { Some(b'1') => super::ferry::v_from_lfr1(mps), Some(b'2') => super::ferry::v_from_lfr2(mps), _ => mps });
            }
            if i < n_lines { net.line_ferry[i] = Some(super::ferry::FerryRoute::new(points, kinds, v, built)); }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"BLD1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let name = r.s()?;
            let (mut px, mut py) = (0.0, 0.0);
            let mut corners = vec![];
            for _ in 0..r.u()? {
                let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
                (px, py) = (x, y);
                corners.push([x, y]);
            }
            net.buildings.push(Some(super::building::Building { name, corners }));
        }
    }
    // a line is dated when decoded, before the blocks that make it a bus or ferry line: a planned
    // route has no day yet
    for l in 0..n_lines as u32 {
        if !net.route_built(l) { net.line_day[l as usize] = 0; }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBD1") {
        r.1 += 4;
        let stations: Vec<usize> = (0..n_nodes).filter(|&n| net.is_station(n as u32) && net.station_built(n as u32)).collect();
        let built_edges: Vec<usize> = (0..n_edges).filter(|&e| net.edge_built[e]).collect();
        let built_lines: Vec<usize> = (0..n_lines).filter(|&l| net.route_built(l as u32)).collect();
        // a damaged block costs only the days, never the game: it is dropped with the bytes after it
        match read_days(&mut r, [stations.len(), built_edges.len(), built_lines.len()]) {
            Some([st, ed, li]) => {
                for (n, d) in stations.into_iter().zip(st) { net.station_mut(n as u32).unwrap().day = d; }
                for (e, d) in built_edges.into_iter().zip(ed) { net.edge_day[e] = d; }
                for (l, d) in built_lines.into_iter().zip(li) { net.line_day[l] = d; }
            }
            None => r.1 = bytes.len(),
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBP1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (i, m) = (r.ux()?, r.u()?);
            if let Some(Some(b)) = net.line_bus.get_mut(i) { b.spacing = super::bus::spacing_from(m as f64); }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LHO1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if i < n_lines && net.line_bus[i].is_none() && net.line_ferry[i].is_none() { net.line_hand[i] = true; }
        }
    }
    let mut manual = vec![];
    if r.0.get(r.1..r.1 + 4) == Some(b"LMN1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if i < n_lines && net.line_bus[i].is_none() && net.line_ferry[i].is_none() { manual.push(i as u32); }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBH1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let mut stops = vec![];
            let (mut px, mut py) = (0.0, 0.0);
            for _ in 0..r.u()? {
                let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
                (px, py) = (x, y);
                stops.push([x, y]);
            }
            if let Some(Some(b)) = net.line_bus.get_mut(i) { b.hand = Some(stops); }
        }
    }
    // T-2981: each line its mode's way round, then the ones the block lists the other way
    for i in 0..n_lines {
        net.line_one_way[i] = one_way_default(&net, i);
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LOW1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if i < n_lines { net.line_one_way[i] = !net.line_one_way[i]; }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LSL1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let v = r.u()?;
            if i < n_lines { net.line_limit[i] = v.min(u16::MAX as u64) as u16; }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LPC1") {
        r.1 += 4;
        let mut pace = vec![[0.0f32; SLOTS]; n_lines];
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let p = [r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
            if i < n_lines { pace[i] = net.rows_in(p, 0.0); }
        }
        net.line_pace = pace;
        net.pace_from_save = net.rates_from_save;
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LTW1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let kind = r.u()?;
            let t = match kind {
                1 | 2 => Twin::Parent { split: kind == 2 },
                3 => Twin::Of(r.u32()?),
                _ => return Err(format!("LTW1: kind {kind}")),
            };
            if i < n_lines { net.line_twin[i] = t; }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LPS1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let v = r.u()?;
            if i < n_edges {
                if let Some(d) = net.edge_data(i as u32) {
                    net.set_edge(i as u32, Some(EdgeData { limit: v.min(u16::MAX as u64) as u16, ..d })).map_err(|e| format!("{e:?}"))?;
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LWE1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let share = r.u()?.min(u16::MAX as u64) as u16;
            let flag = r.u()?;
            let counts = if flag == 1 || flag == 2 {
                let mut c = [0u32; 3];
                for v in c.iter_mut() { *v = r.u()?.min(u32::MAX as u64) as u32; }
                Some(c)
            } else {
                None
            };
            let mut headways = [0u32; 3];
            if flag == 2 { for v in headways.iter_mut() { *v = r.u()?.min(u32::MAX as u64) as u32; } }
            if i < n_lines { net.line_weekend[i] = Weekend { share, counts, headways }; }
        }
        if r.u()? == 1 {
            // only lines with trains have rates written; one without runs its weekday rates
            for i in 0..n_lines { net.line_tph_rest[i] = net.line_tph[i]; }
            for _ in 0..r.u()? {
                let i = r.ux()?;
                let rates = [r.u32()?, r.u32()?, r.u32()?].map(f32::from_bits);
                if i < n_lines { net.line_tph_rest[i] = net.rows_in(rates, 0.0); }
            }
            for _ in 0..r.u()? {
                let (l, row, rate, trip, trains) = (r.u32()?, r.ux()?, r.u32()?, r.u()?, r.u32()?);
                if (l as usize) < n_lines && row < ROWS { net.settle_kept_rest.push((l, net.row_slot(l as usize, row), rate, trip, trains)); }
            }
            net.rest_solved = true;
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LOS1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            for _ in 0..r.u()? {
                let (j, side) = (r.ux()?, r.u()?.min(2) as u8);
                if i < n_lines && net.line_bus[i].is_none() && net.line_ferry[i].is_none() {
                    if let Some(&s) = net.line_stops(i as u32).get(j) {
                        if !net.line_ones[i].iter().any(|x| x.0 == s) {
                            net.line_ones[i].push((s, side));
                        }
                    }
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LPD1") {
        r.1 += 4;
        read_lpd1(&mut r, &mut net, n_lines, level)?;
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LHR1") {
        r.1 += 4;
        let mut cuts = || -> Result<Cuts, String> { let mut c = [0u8; 5]; for x in c.iter_mut() { *x = r.u()?.min(255) as u8; } Ok(c) };
        let game = cuts()?;
        if cuts_ok(game) { net.hours_default = game; }
        let n = r.u()?;
        for _ in 0..n {
            let i = r.ux()?;
            let mut c = [0u8; 5];
            for x in c.iter_mut() { *x = r.u()?.min(255) as u8; }
            if i < n_lines && cuts_ok(c) { net.line_x[i].hours = c; }
        }
        if level <= OLD_BUS_ROWS && net.hours_default != CUTS_DEFAULT { pin_old_buses(&mut net, n_lines); }
        net.refresh_mix();
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LFZ1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (i, c) = (r.ux()?, r.u()?);
            if i < net.node_count() && net.is_station(i as u32) && c <= u32::MAX as u64 {
                net.station_mut(i as u32).unwrap().fare = c as u32;
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LSN1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (i, s) = (r.ux()?, r.s()?);
            if i < net.node_count() && net.is_station(i as u32) && !s.is_empty() {
                net.station_mut(i as u32).unwrap().own = s;
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LFD1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if i < n_lines { net.line_fare_dist[i] = true; }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LGN1") {
        r.1 += 4;
        let mut up: Vec<(u32, OuterGroup)> = vec![];
        for _ in 0..r.u()? {
            let (g, group, name, symbol, c) = (r.u32()?, r.u32()?, r.s()?, r.s()?, r.u()?);
            let look = GroupLook { symbol, colour: c.checked_sub(1).map(|c| (c as u32) & 0xff_ffff) };
            if g != 0 && group != 0 && !up.iter().any(|x| x.0 == g) { up.push((g, OuterGroup { group, name, look })); }
        }
        for i in 0..n_lines {
            let mut at = net.line_group[i];
            let mut chain: Vec<OuterGroup> = vec![];
            // a parent missing or met twice ends the chain
            while let Some((_, o)) = up.iter().find(|x| x.0 == at && at != 0) {
                if o.group == net.line_group[i] || chain.iter().any(|c| c.group == o.group) { break; }
                chain.push(o.clone());
                at = o.group;
            }
            net.line_group_outer[i] = chain;
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LRA1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let v = r.u()?.min(u16::MAX as u64) as u16;
            if i < n_edges {
                if let Some(d) = net.edge_data(i as u32) {
                    net.set_edge(i as u32, Some(EdgeData { ramp: v, ..d })).map_err(|e| format!("{e:?}"))?;
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LWP1") {
        r.1 += 4;
        let mask = r.u()?;
        let slots: Vec<usize> = (0..64).filter(|&k| mask >> k & 1 == 1).collect();
        // every line's as on weekdays bar those listed
        net.line_phase_rest = (0..n_lines as u32).map(|l| net.line_phase_of(l)).collect();
        net.line_split_rest = (0..n_lines as u32).map(|l| net.line_split_of(l)).collect();
        net.line_pace_rest = (0..n_lines as u32).map(|l| net.line_pace_of(l)).collect();
        for _ in 0..r.u()? {
            let i = r.ux()?;
            for &k in &slots {
                let (p, s, c) = (f32::from_bits(r.u32()?), f32::from_bits(r.u32()?), f32::from_bits(r.u32()?));
                if i < n_lines && k < SLOTS && net.slot_worked(k) {
                    (net.line_phase_rest[i][k], net.line_split_rest[i][k], net.line_pace_rest[i][k]) = (p, s, c);
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LFB1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (i, b) = (r.ux()?, super::ferry::Boat::from_code(r.u()?));
            if let (Some(Some(route)), Some(b)) = (net.line_ferry.get_mut(i).filter(|_| i < n_lines), b) {
                route.boat = b;
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBR1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if let Some(Some(route)) = net.line_bus.get_mut(i).filter(|_| i < n_lines) { route.brt = true; }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBT1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let h = f32::from_bits(r.u32()?) as f64;
            if i < net.node_count() && net.is_station(i as u32) && h.is_finite() {
                let d = super::net::StationData { road: Some(h), ..net.station_data(i as u32).unwrap() };
                net.set_station(i as u32, Some(d)).map_err(|e| format!("{e:?}"))?;
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBQ1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if let Some(Some(route)) = net.line_bus.get_mut(i).filter(|_| i < n_lines) {
                // on a constructed route only; a planned one's BRT is its own
                if route.built { route.brt_bp = !route.brt } else { route.brt = true }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBO1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            for _ in 0..r.u()? {
                let (j, k) = (r.ux()?, r.u()?);
                if i >= n_lines || net.line_bus[i].is_some() || net.line_ferry[i].is_some() || (k != BOARD_ONLY as u64 && k != ALIGHT_ONLY as u64) {
                    continue;
                }
                if let Some(&s) = net.line_stops(i as u32).get(j) {
                    if !net.line_only[i].iter().any(|x| x.0 == s) {
                        net.line_only[i].push((s, k as u8));
                    }
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBE1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            let mut stops = vec![];
            let (mut px, mut py) = (0.0, 0.0);
            for _ in 0..r.u()? {
                let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
                (px, py) = (x, y);
                stops.push([x, y]);
            }
            if let Some(Some(b)) = net.line_bus.get_mut(i) { b.exact = stops; }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBK1") {
        r.1 += 4;
        let n = r.ux()?;
        let (mut px, mut py) = (0.0, 0.0);
        let mut keeps = Vec::with_capacity(n.min(1 << 16));
        for j in 0..n as u64 {
            let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
            (px, py) = (x, y);
            let name = r.s()?;
            let mut links = vec![];
            for _ in 0..r.u()? {
                let (kind, i) = (r.u()?, r.u()?);
                let l = match kind {
                    0 if i < net.node_count() as u64 && net.is_station(i as u32) => KeepLink::Station(i as u32),
                    1 if i < n as u64 && i != j => KeepLink::Keep(i as u32),
                    _ => continue,
                };
                if !links.contains(&l) { links.push(l); }
            }
            keeps.push(KeptStop { x, y, name, links });
        }
        for (k, p) in keeps.into_iter().enumerate() {
            // outside the world (a frame conversion can do it): skipped, as other blocks skip a bad entry
            let _ = net.set_keep(k as u32, Some(p));
        }
        // a skipped entry's slot is free for a later kept stop, so no link may point at it
        let live: Vec<bool> = net.keeps.iter().map(|k| k.is_some()).collect();
        for p in net.keeps.iter_mut().flatten() {
            p.links.retain(|l| !matches!(l, KeepLink::Keep(k) if !live.get(*k as usize).copied().unwrap_or(false)));
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LAP1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (a, b) = (r.u32()?, r.u32()?);
            // a pair naming no station is dropped rather than refusing the whole save
            if net.is_station(a) && net.is_station(b) {
                net.set_pair(true, [a, b], true);
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LAF1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            if let Some(Some(route)) = net.line_bus.get_mut(i).filter(|_| i < n_lines) {
                route.first_off = true;
            }
            if net.line_bus.get(i).and_then(|b| b.as_ref()).is_some_and(|r| !super::bus::first_off_ok(&net, i as u32, r)) {
                net.line_bus[i].as_mut().unwrap().first_off = false;
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LOF1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (i, s, o) = (r.ux()?, r.ux()?, f32::from_bits(r.u32()?));
            // T-4510: a weekend slot has its held phase after the offset
            let rest = s >= SLOTS;
            let (s, p) = if rest { (s - SLOTS, f32::from_bits(r.u32()?)) } else { (s, 0.0) };
            // a slot this build does not work out is left to the spacing, as is a line not there
            if i < n_lines && s < SLOTS && net.slot_worked(s) && o.is_finite() && p.is_finite() {
                if rest {
                    net.line_offset_rest.resize(net.line_offset_rest.len().max(i + 1), [None; SLOTS]);
                    net.line_hold_rest.resize(net.line_hold_rest.len().max(i + 1), [0.0; SLOTS]);
                    net.line_offset_rest[i][s] = Some(o);
                    net.line_hold_rest[i][s] = p;
                } else {
                    net.line_offset.resize(net.line_offset.len().max(i + 1), [None; SLOTS]);
                    net.line_offset[i][s] = Some(o);
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LBN1") {
        r.1 += 4;
        // a damaged block costs only the bundles, found again on load as for a save from before them
        let mut read = || -> Result<Vec<(u32, super::net::Bundle)>, String> {
            let mut out = vec![];
            for id in 1..=r.u()?.min(u32::MAX as u64 - 1) as u32 {
                for _ in 0..r.u()? {
                    let (i, slot) = (r.ux()?, r.u()?.min(u8::MAX as u64) as u8);
                    if i < n_edges && net.edge_ok(i as u32) {
                        out.push((i as u32, super::net::Bundle { id, slot }));
                    }
                }
            }
            Ok(out)
        };
        match read() {
            Ok(got) => {
                for (e, b) in got {
                    net.set_bundle_of(e, b);
                }
                net.bundles_known = true;
            }
            Err(_) => r.1 = bytes.len(),
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LMV1") {
        r.1 += 4;
        read_lmv1(&mut r, &mut net, n_lines)?;
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LSJ1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let (i, f) = (r.u()? as u32, r.u()? as u32);
            // each stop node loaded as a station of its own, with the fields it shares (every block writes them per
            // node): it joins its first's
            match (net.station_of(f).filter(|_| i != f && net.is_station(f)), net.station_data(i)) {
                (Some(s), Some(d)) => {
                    net.set_station(i, Some(StationData { id: Some(s), ..d })).map_err(|e| format!("{e:?}"))?;
                }
                _ => unknown += 1,
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LPX1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let node = u32::try_from(r.u()?).ok();
            let mut extra = vec![];
            for _ in 0..r.u()? {
                let (bundle, slot, mm) = (r.u()?, r.u()?, r.u()?);
                match resolve_place(&net, bundle, slot, mm) {
                    Some(at) => extra.push(at),
                    None => unknown += 1,
                }
            }
            match node.and_then(|n| net.station_data(n).map(|d| (n, d))) {
                Some((node, mut d)) if d.one == 0 && !extra.is_empty() => {
                    d.at.extra = extra;
                    net.set_station(node, Some(d)).map_err(|e| format!("{e:?}"))?;
                }
                _ => unknown += 1,
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LPF1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            for _ in 0..r.u()? {
                let (j, side, slot) = (r.ux()?, r.u()?, r.u()?);
                // a rail line's stop, on a side 0 or 1, its place on a track there, the first for that station and side
                let s = (i < n_lines && net.line_ok(i as u32) && net.line_bus[i].is_none() && net.line_ferry[i].is_none()).then(|| net.line_stops(i as u32).get(j).copied()).flatten();
                match s.filter(|_| side < 2).and_then(|s| Some((s, plat_place(&net, s, slot)?))) {
                    Some((s, place)) if !net.line_plats[i].iter().any(|x| (x.0, x.1) == (s, side as u8)) => net.line_plats[i].push((s, side as u8, place)),
                    _ => unknown += 1,
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LXS1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            // a rail line that is there and no hidden twin; any other index is data this build cannot place
            if i < n_lines && net.line_ok(i as u32) && net.line_bus[i].is_none() && net.line_ferry[i].is_none() && !net.is_twin(i as u32) {
                net.line_exact[i] = true;
            } else {
                unknown += 1;
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LRW1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let i = r.ux()?;
            for _ in 0..r.u()? {
                let (e, slot, dm, k) = (r.ux()?, r.ux()?, r.u()?, r.ux()?);
                // a rail line that is there and no hidden twin, a live piece's track and two stops side by side
                let rail = i < n_lines && net.line_ok(i as u32) && net.line_bus[i].is_none() && net.line_ferry[i].is_none() && !net.is_twin(i as u32);
                let hop = rail.then(|| k.checked_add(2).and_then(|end| net.line_stops(i as u32).get(k..end)).map(|w| (w[0], w[1]))).flatten();
                let e = u32::try_from(e).ok().filter(|&e| net.edge_ok(e));
                let key = e.and_then(|e| net.edge_recs[e as usize].recs().get(slot).map(|t| t.key));
                match (hop, e.zip(key)) {
                    (Some(hop), Some((piece, key))) => net.line_vias[i].push(super::vias::Via { piece, key, s: dm as f32 / 10.0, hop }),
                    _ => unknown += 1,
                }
            }
        }
    }
    if r.0.get(r.1..r.1 + 4) == Some(b"LFC1") {
        r.1 += 4;
        for _ in 0..r.u()? {
            let node = u32::try_from(r.u()?).ok();
            let mut faces = vec![];
            for _ in 0..r.u()? {
                faces.push((r.u()?, r.u()?));
            }
            let Some((n, mut d)) = node.and_then(|n| net.station_data(n).map(|d| (n, d))) else {
                unknown += 1;
                continue;
            };
            // each on the platforms of the anchor's piece on the track at that slot (both, where two share one track)
            let e = keyed_piece(&net, n);
            for (slot, f) in faces {
                let key = e.and_then(|e| net.edge_recs[e as usize].recs().get(usize::try_from(slot).ok()?).map(|t| t.key));
                let mut hit = false;
                for p in d.at.all_mut() {
                    if let PlatformAt::On { piece, key: k, face, .. } = p {
                        if Some(*piece) == e && Some(*k) == key && u8::try_from(f).is_ok_and(face_valid) {
                            *face = f as u8;
                            hit = true;
                        }
                    }
                }
                unknown += !hit as usize;
            }
            net.set_station(n, Some(d)).map_err(|e| format!("{e:?}"))?;
        }
    }
    for l in manual {
        fold_manual(&mut net, l);
    }
    bump_tram_dwell(&mut net);
    net.take_touch();
    if !old_links.is_empty() {
        // body level 7's links (T-4826): which side of a node each end lies on comes from the derive, which a decode
        // leaves to `TrackWorld` (only a save with such links pays for it here)
        net.touch_all();
        let t = net.take_touch();
        net.derive(&t);
        fold_links(&mut net, &old_links);
        net.take_touch();
    }
    // T-4775: below body level 11 no 3+ track took its way from its connections; those that would now are pinned
    if (body as u64) < SET_BODY_LEVEL {
        net.pin_old_bundle_ways();
        net.take_touch();
    }
    Ok((net, bytes.len() - r.1 + unknown))
}

/// A piece's PIs and drawn-through points (`pis_out`); `thru` from its flags.
fn pis_in(r: &mut R, net: &Network, a: usize, thru: bool, cap: usize, fifths: bool) -> Result<(Vec<Pi>, Vec<Pi>), String> {
    let n = r.ux()?;
    let (mut px, mut py) = (net.node_x[a], net.node_y[a]);
    let mut pis = Vec::with_capacity(n.min(cap));
    for _ in 0..n {
        let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
        (px, py) = (x, y);
        let radius = r.u()? as f64 * QUANT;
        let level = lv_in(r, fifths)?;
        pis.push(Pi { x, y, radius, level });
    }
    let mut points = vec![];
    if thru {
        let (mut px, mut py) = (net.node_x[a], net.node_y[a]);
        for _ in 0..r.u()? {
            let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
            (px, py) = (x, y);
            points.push(Pi { x, y, radius: 0.0, level: lv_in(r, fifths)? });
        }
    }
    Ok((pis, points))
}

/// A node's or vertex's level: in fifths (`fifths`, TWT7 body level 10 up), else whole.
fn lv_in(r: &mut R, fifths: bool) -> Result<Lv, String> {
    let v = r.i()?;
    let l = if fifths { i16::try_from(v).ok().map(Lv::of_fifths) } else { i8::try_from(v).ok().map(Lv::of) };
    l.ok_or_else(|| format!("level {v}"))
}

/// TWT4 to TWT6's nodes and edges (`old_body`): the network as the converter reads it (07-saves "How old saves
/// load"). Each edge loads as one piece with its tracks, ways and joins as they were, so it runs as before.
fn read_old_body(bytes: &[u8], r: &mut R, unknown: &mut usize) -> Result<(Network, usize, usize), String> {
    let f = |o: usize| f64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
    let kind = match &bytes[..4] {
        b"TWT5" => FrameKind::Lcc,
        b"TWT6" => FrameKind::Merc,
        _ => FrameKind::Equirect,
    };
    let mut net = Network::new_in(kind, f(4), f(12), false);
    net.right_hand = r.u()? == 1;
    let n_nodes = r.ux()?;
    let (mut px, mut py) = (0.0, 0.0);
    for _ in 0..n_nodes {
        let id = net.alloc_node();
        let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
        (px, py) = (x, y);
        let level = lv_in(r, false)?;
        let flags = r.u()?;
        *unknown += (flags >> 12 != 0) as usize;
        net.set_node(id, Some(NodeData { x, y, level, flying: flags & 1 == 1 })).map_err(|e| format!("{e:?}"))?;
        if flags & 2 != 0 {
            let platform = r.u()? as u16;
            let name = r.s()?;
            net.set_station(id, Some(StationData { platform, name, named: flags >> 8 & 1 != 0, built: flags & 4 != 0, off: flags & 8 != 0, upgrades: (flags >> 4) as u8, berth: None, day: 0, one: (flags >> 9 & 3) as u8, fare: 0, own: String::new(), road: None, at: Default::default(), id: None })).map_err(|e| format!("{e:?}"))?;
        }
    }
    let n_edges = r.ux()?;
    let mut prev_a = 0i64;
    for _ in 0..n_edges {
        let id = net.alloc_edge();
        let a = prev_a + r.i()?;
        let b = a + r.i()?;
        prev_a = a;
        let tb = r.u()?;
        *unknown += (tb >> 17 != 0) as usize;
        let oneway = (tb >> 11 & 3) as u8;
        let (tracks, built, off, crossover, sep) = ((tb & 3) as u8, tb & 4 != 0, tb & 16 != 0, tb & 32 != 0, tb & 128 != 0);
        let kind = match (tb >> 8 & 7) as u8 {
            0 => TrackKind::from_hsr(tb & 64 != 0),
            k => TrackKind::from_u8(k).unwrap_or_else(|| {
                *unknown += 1;
                TrackKind::Regular
            }),
        };
        // T-2820: ends and sizes that cannot be are a damaged save, not a panic
        if a < 0 || b < 0 || a as usize >= n_nodes || b as usize >= n_nodes {
            return Err("bad edge".into());
        }
        let (pis, thru) = pis_in(r, &net, a as usize, tb & 8 != 0, bytes.len(), false)?;
        // the old model wrote 0 to 2 (left and right of a double); nothing was ever loose
        let mut join = |c: u64| if c == 3 { join_in(4, unknown) } else { join_in(c, unknown) };
        let tracks = if tracks == 1 { Tracks::single(oneway, [join(tb >> 13 & 3), join(tb >> 15 & 3)]) } else { Tracks::new(tracks) };
        net.set_edge(id, Some(EdgeData { a: a as u32, b: b as u32, tracks, pis, built, off, thru, kind, sep, day: 0, limit: if crossover { OLD_CROSSOVER_KMH } else { 0 }, ramp: 0, bundle: Default::default() })).map_err(|e| format!("{e:?}"))?;
        if crossover {
            net.loaded_crossovers.push(id);
        }
    }
    Ok((net, n_nodes, n_edges))
}

/// TWT7's body up to its lines (`body`). A field this build has no record for yet (a node's joins, a line set, a
/// track's purpose or offset profile, ways or partners other than its piece's own, more than two tracks) is counted
/// as unread, so the game refuses the save as newer rather than lose it.
/// `path_out`'s path. A slot the piece has no track in counts as unread. Without slots (body level 1, TWT4-6) an
/// entry runs on the first track of its piece that runs its way (`Network::entry_for`).
fn path_in(r: &mut R, net: &mut Network, n_edges: usize, dead_edge: &mut Option<u32>, spans: bool, unknown: &mut usize) -> Result<Vec<PathEntry>, String> {
    let mut path = vec![];
    let mut prev = 0i64;
    for _ in 0..r.u()? {
        let v = r.i()?;
        prev += v >> 1;
        let e = prev as u32;
        let live = (e as usize) < n_edges;
        let e = if live { e } else { *dead_edge.get_or_insert_with(|| net.alloc_edge()) };
        let dir = (v & 1) as u32;
        let p = if spans {
            let x = r.u()?;
            let (slot, part) = ((x % PART_STEP).checked_sub(1), x / PART_STEP);
            let n = if live { net.edge_recs[e as usize].n() as u64 } else { 0 };
            if slot.map_or(live, |s| s >= n) || part >= MAX_PARTS as u64 {
                *unknown += 1;
            }
            let part = if part < MAX_PARTS as u64 { part as u32 } else { 0 };
            net.span_entry(super::compile::TrackSpan { piece: e, slot: slot.filter(|&s| s < n).map(|s| s as u8), part, dir: dir as u8 })
        } else {
            net.entry_for(e, dir)
        };
        path.push(p);
    }
    Ok(path)
}

type OldLinks = Vec<(u32, usize, usize, u16)>;

fn read_body(bytes: &[u8], r: &mut R, unknown: &mut usize, body: &mut u32) -> Result<(Network, usize, usize, OldLinks), String> {
    let f = |o: usize| f64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
    let level = r.u()?;
    if level > BODY_LEVEL as u64 {
        return Err(NEWER_FORMAT.into());
    }
    *body = level as u32;
    let fifths = level >= FIFTHS_BODY as u64;
    let kind = FrameKind::from_u8(r.u()? as u8).ok_or("bad frame")?;
    let mut net = Network::new_in(kind, f(4), f(12), false);
    net.right_hand = r.u()? == 1;
    let n_nodes = r.ux()?;
    let (mut px, mut py) = (0.0, 0.0);
    for _ in 0..n_nodes {
        let id = net.alloc_node();
        let (x, y) = (quant(px + r.mm()?), quant(py + r.mm()?));
        (px, py) = (x, y);
        let level = lv_in(r, fifths)?;
        let flags = r.u()?;
        *unknown += (flags >> 1 != 0) as usize;
        net.set_node(id, Some(NodeData { x, y, level, flying: flags & 1 == 1 })).map_err(|e| format!("{e:?}"))?;
    }
    // stations; before body level 3 each with its platform length and one-track way, from 3 their platforms after them
    let records = level >= 3;
    // T-4035: platforms placed by track: (station's place, which platform, bundle + 1, slot, mid mm)
    let mut places: Vec<(usize, usize, u64, u64, u64)> = vec![];
    let mut stations: Vec<(usize, StationData)> = vec![];
    let mut node = 0usize;
    for _ in 0..r.u()? {
        node += r.ux()?;
        if node >= n_nodes {
            return Err("bad station".into());
        }
        let flags = r.u()?;
        *unknown += (flags >> if records { 3 } else { 5 } != 0) as usize;
        let upgrades = r.u()? as u8;
        let platform = if records { 0 } else { r.u()? as u16 };
        let name = r.s()?;
        let one = if records { 0 } else { (flags >> 3 & 3) as u8 };
        stations.push((node, StationData { platform, name, named: flags & 4 != 0, built: flags & 1 != 0, off: flags & 2 != 0, upgrades, berth: None, day: 0, one, fare: 0, own: String::new(), road: None, at: Default::default(), id: None }));
    }
    if records {
        // per station its platform beside the track along its node's axis and against it, their lengths
        let mut sides: Vec<[Option<u16>; 2]> = vec![[None; 2]; stations.len()];
        let mut k = 0usize;
        for _ in 0..r.u()? {
            k += r.ux()?;
            let flags = r.u()?;
            if flags >> 2 != 0 {
                *unknown += 1;
            }
            if flags & 2 != 0 {
                // T-4035: its track, resolved once the bundles are read
                let (bundle, slot, mm) = (r.u()?, r.u()?, r.u()?);
                places.push((k, (flags & 1) as usize, bundle, slot, mm));
            }
            if flags & 4 != 0 {
                r.u()?;
            }
            if flags & 8 != 0 {
                r.u()?;
            }
            let len = r.u()? as u16;
            let side = sides.get_mut(k).ok_or("bad platform")?.get_mut((flags & 1) as usize).unwrap();
            // a second platform beside one track is a layout this build cannot hold
            *unknown += side.is_some() as usize;
            *side = Some(len);
        }
        for ((_, d), s) in stations.iter_mut().zip(&sides) {
            (d.platform, d.one) = match *s {
                [Some(a), Some(b)] => {
                    *unknown += (a != b) as usize;
                    (a, 0)
                }
                [Some(a), None] => (a, 1),
                [None, Some(b)] => (b, 2),
                [None, None] => {
                    *unknown += 1;
                    (0, 0)
                }
            };
        }
    }
    let station_nodes: Vec<usize> = stations.iter().map(|s| s.0).collect();
    for (node, d) in stations {
        net.set_station(node as u32, Some(d)).map_err(|e| format!("{e:?}"))?;
    }
    // T-3973 (from `PURPOSE_BODY_LEVEL`): the line sets, each a purpose a track may hold; before it none are written
    let mut purposes: Vec<u16> = vec![];
    for _ in 0..r.u()? {
        let mut set = vec![];
        for _ in 0..r.u()? {
            set.push(r.u32()?);
        }
        if level >= PURPOSE_BODY_LEVEL {
            purposes.push(net.only_id(&set));
        } else {
            *unknown += 1;
        }
    }
    let n_edges = r.ux()?;
    let mut edge_ids: Vec<u32> = Vec::with_capacity(n_edges);
    // body level 7's links: (piece, slot, its end, the link's number)
    let mut old_links: OldLinks = vec![];
    let mut prev_a = 0i64;
    for _ in 0..n_edges {
        let id = net.alloc_edge();
        edge_ids.push(id);
        let a = prev_a + r.i()?;
        let b = a + r.i()?;
        prev_a = a;
        let fl = r.u()?;
        *unknown += (fl >> 12 != 0) as usize;
        let kind = TrackKind::from_u8((fl >> 5 & 7) as u8).unwrap_or_else(|| {
            *unknown += 1;
            TrackKind::Regular
        });
        let (mut read, mut joins, mut planned, mut held, mut ids, mut onlys, mut sets, mut offs) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        // body level 4 (T-4031): with the bundle's flag bit 8, each track's joins follow its varint; before, single
        // track's two were in the flags' bits 8-11. Body level 5 (T-4085): their bit 4, the track still in the blueprint;
        // body level 6 (T-4520): their bit 5, a constructed track held running both ways; body level 7 (T-4067): bits 6
        // and 7, an end linked by hand, its link after (body level 7 only; from level 8 a link is its pairs, and bits 8
        // and 9 say an end has an id, written after the joins, T-4826)
        let joined = level >= 4 && fl >> 8 & 1 != 0;
        let built = fl & 1 != 0;
        for _ in 0..r.u()? {
            let v = r.u()?;
            let purpose = level >= PURPOSE_BODY_LEVEL && v >> 2 & 3 == 1;
            let only = if purpose { r.ux()? } else { 0 };
            onlys.push(purposes.get(only).copied().filter(|_| purpose).unwrap_or_else(|| {
                *unknown += purpose as usize;
                0
            }));
            let j = if joined { r.u()? } else { 0 };
            let mut ends = [join_in(j & 3, unknown), join_in(j >> 2 & 3, unknown)];
            let mut end_ids = [0u32; 2];
            for (end, at) in ends.iter_mut().enumerate() {
                if level >= 7 && j >> (6 + end) & 1 != 0 {
                    let k = if level < CONNS_BODY_LEVEL as u64 { Some(r.u()?) } else { None };
                    if *at != Join::Auto || k.is_some_and(|k| k > u16::MAX as u64) {
                        *unknown += 1;
                    } else {
                        *at = Join::Link;
                        if let Some(k) = k {
                            old_links.push((id, joins.len(), end, k as u16));
                        }
                    }
                }
            }
            for (end, i) in end_ids.iter_mut().enumerate() {
                if level >= CONNS_BODY_LEVEL as u64 && j >> (CONNS_ID_BIT as usize + end) & 1 != 0 {
                    *i = u32::try_from(r.u()?).unwrap_or_else(|_| {
                        *unknown += 1;
                        0
                    });
                }
            }
            ids.push(end_ids);
            joins.push(ends);
            // a planned track on a blueprint bundle is no state the model holds: blueprint as the bundle is, counted unread
            let p = level >= 5 && j >> 4 & 1 != 0;
            planned.push(p && built);
            held.push(level >= 6 && j >> 5 & 1 != 0);
            sets.push(level >= SET_BODY_LEVEL && j >> SET_BIT & 1 != 0);
            if j >> match level { 0..=4 => 4, 5 => 5, 6 => 6, l if l < CONNS_BODY_LEVEL as u64 => CONNS_ID_BIT, l if l < SET_BODY_LEVEL => CONNS_ID_BIT + 2, _ => SET_BIT + 1 } != 0 || p && !built {
                *unknown += 1;
            }
            if v >> 2 & 3 != 0 && !purpose {
                *unknown += 1;
            }
            // the offset profile (body level 12, T-4727): a base offset alone; spread zones are counted unread
            let mut base = None;
            if v >> 4 & 1 != 0 {
                let c = r.i()?;
                let zones = r.u()?;
                for _ in 0..zones {
                    (r.u()?, r.u()?, r.i()?, r.u()?);
                }
                // (i16::MIN has no opposite for the other way along; 0 is kept on 2+ tracks below)
                match i16::try_from(c) {
                    Ok(c) if level >= OFFSET_BODY_LEVEL && zones == 0 && c != i16::MIN => base = Some(c),
                    _ => *unknown += 1,
                }
            }
            offs.push(base);
            read.push(((v & 3) as u8, (v >> 5).checked_sub(1).map(|p| p.min(u8::MAX as u64) as u8)));
        }
        if !(1..=super::tracks::MAX_TRACKS).contains(&read.len()) {
            *unknown += 1;
            read = file_tracks(&Tracks::new(2), net.right_hand);
        }
        let n = read.len() as u8;
        let oneway = if n == 1 { read[0].0 } else { 0 };
        let mut tracks = if n == 1 { Tracks::single(oneway, [Join::Auto; 2]) } else { Tracks::from_recs(tracks_in(&read, net.right_hand, unknown)) };
        // (a bundle's ways and partners are checked as they are read, `tracks_in`)
        if n == 1 && read != file_tracks(&tracks, net.right_hand) {
            *unknown += 1;
        }
        if level < 4 && n == 1 {
            joins = vec![[join_in(fl >> 8 & 3, unknown), join_in(fl >> 10 & 3, unknown)]];
        } else if level >= 4 && fl >> 9 & 7 != 0 {
            *unknown += 1;
        }
        for ((((((t, j), &p), &h), i), &o), &st) in tracks.recs_mut().iter_mut().zip(&joins).zip(&planned).zip(&held).zip(&ids).zip(&onlys).zip(&sets) {
            t.only = o;
            // (the set flag is read on 3+ tracks alone, `TrackRec::set`)
            t.set = st && n >= 3;
            t.join = *j;
            t.end = *i;
            t.planned = p;
            t.held = h;
        }
        // a held track with no planned track beside it (or itself planned) is no state the model holds
        for s in 0..tracks.n() as usize {
            if tracks.recs()[s].held && !tracks.holds(s) {
                *unknown += 1;
                tracks.recs_mut()[s].held = false;
            }
        }
        // T-4727, T-4865, T-5091: each track's base offset (`TrackRec::off`), if stored
        for (t, &o) in tracks.recs_mut().iter_mut().zip(&offs) {
            t.off = o.filter(|&c| c != 0 || n >= 2);
        }
        if !tracks.valid() {
            // a join this build cannot hold (left or right on a bundle): kept as the old rule's
            *unknown += 1;
            tracks = if n == 1 { Tracks::single(oneway, [Join::Auto; 2]) } else { Tracks::new(n) };
        }
        if a < 0 || b < 0 || a as usize >= n_nodes || b as usize >= n_nodes {
            return Err("bad edge".into());
        }
        let (pis, thru) = pis_in(r, &net, a as usize, fl & 4 != 0, bytes.len(), fifths)?;
        net.set_edge(id, Some(EdgeData { a: a as u32, b: b as u32, tracks, pis, built: fl & 1 != 0, off: fl & 2 != 0, thru, kind, sep: fl & 16 != 0, day: 0, limit: if fl & 8 != 0 { OLD_CROSSOVER_KMH } else { 0 }, ramp: 0, bundle: Default::default() })).map_err(|e| format!("{e:?}"))?;
        if fl & 8 != 0 {
            net.loaded_crossovers.push(id);
        }
    }
    if level >= CONNS_BODY_LEVEL as u64 {
        // each node's pairs of track end ids
        for _ in 0..r.u()? {
            let node = r.ux()?;
            let mut pairs = vec![];
            for _ in 0..r.u()? {
                pairs.push((u32::try_from(r.u()?).unwrap_or(0), u32::try_from(r.u()?).unwrap_or(0)));
            }
            if node >= n_nodes || !net.node_ok(node as u32) {
                *unknown += 1;
            } else {
                net.set_conns(node as u32, pairs);
            }
        }
    }
    for (k, which, bundle, slot, mm) in places {
        let node = station_nodes[k] as u32;
        let at = if bundle == 0 {
            Some(PlatformAt::Slot(slot.min(u8::MAX as u64) as u8))
        } else {
            edge_ids.get(bundle as usize - 1).and_then(|&e| net.edge_recs[e as usize].recs().get(slot as usize).map(|t| PlatformAt::On { piece: e, key: t.key, mid: mm as f64 / 1000.0, face: 0 }))
        };
        match (at, net.station_data(node)) {
            (Some(at), Some(mut d)) if d.one == 0 || d.one as usize == which + 1 => {
                d.at.axis[which] = Some(at);
                net.set_station(node, Some(d)).map_err(|e| format!("{e:?}"))?;
            }
            _ => *unknown += 1,
        }
    }
    Ok((net, n_nodes, n_edges, old_links))
}
/// T-4826: body level 7's links (piece, slot, end, link number) as ids and pairs: each node holding one is converted
/// (`Network::convert_node`, so every end there has an id and `Auto`'s connections are pairs), then the linked ends
/// holding one number across the node are paired, which is what the link meant.
pub(crate) fn fold_links(net: &mut Network, links: &[(u32, usize, usize, u16)]) {    let mut nodes: Vec<u32> = links.iter().filter(|l| net.edge_ok(l.0)).map(|l| net.end_node(l.0, l.2 as u32)).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let mut next = net.next_end;
    for n in nodes {
        let mut pairs = net.conns_at(n).to_vec();
        if let Some(cv) = net.convert_node(n, &mut next) {
            for (e, t) in cv.edges {
                net.edge_recs[e as usize] = t;
            }
            pairs = cv.conns;
        }
        let side = |e: u32, w: usize| {
            let p = &net.node_ports[n as usize];
            p.find(e, w as u32).map(|j| p.side[j])
        };
        let here: Vec<&(u32, usize, usize, u16)> = links.iter().filter(|l| net.edge_ok(l.0) && net.end_node(l.0, l.2 as u32) == n).collect();
        let id = |l: &(u32, usize, usize, u16)| net.edge_recs[l.0 as usize].recs().get(l.1).map_or(0, |t| t.end[l.2]);
        for (i, x) in here.iter().enumerate() {
            for y in &here[i + 1..] {
                if x.3 == y.3 && side(x.0, x.2) != side(y.0, y.2) && id(x) != 0 && id(y) != 0 {
                    pairs.push((id(x), id(y)));
                }
            }
        }
        net.next_end = net.next_end.max(next);
        net.set_conns(n, pairs);
    }
}

/// T-4550: an `LMV1` block (`encode`): the moved trains and the lines with auto-space on, refused as damaged where a move is
/// none a build writes or a line is past the save's.
fn read_lmv1(r: &mut R, net: &mut Network, n_lines: usize) -> Result<(), String> {
    let mut by_line: Vec<Vec<Move>> = vec![vec![]; n_lines];
    for _ in 0..r.u()? {
        let (i, run, with, row) = (r.ux()?, r.u()?, r.u()?, r.u()?);
        let at = f64::from_bits(r.u()?);
        let secs = u32::try_from(r.u()?).map_err(|_| "LMV1: seconds past f32 bits")?;
        let m = Move { run: run.min(2) as u8, at, secs: f32::from_bits(secs), kind: if with == 1 { MoveKind::With } else { MoveKind::Own }, row: row.min(DAY_ROWS as u64) as u8 };
        if i >= n_lines || with > 1 || !moves::saveable(&m) {
            return Err(format!("LMV1: a moved train no build writes ({i} {run} {with} {row} {at} {})", m.secs));
        }
        by_line[i].push(m);
    }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        if i >= n_lines {
            return Err(format!("LMV1: auto-space on line {i} of {n_lines}"));
        }
        if net.line_autospace.len() <= i {
            net.line_autospace.resize(i + 1, false);
        }
        net.line_autospace[i] = true;
    }
    for (i, v) in by_line.into_iter().enumerate().filter(|(_, v)| !v.is_empty()) {
        net.set_stored_moves(i, v);
    }
    Ok(())
}

/// T-3921: a tram line standing the old tram default (15 s dwell, 120 s turnaround) stands the
/// new one; players cannot set dwell, so only lines made before stand 15 s. Any other value stays.
fn bump_tram_dwell(net: &mut Network) {
    let now = TrackKind::Tram.spec();
    for l in 0..net.line_count() {
        let i = l as u32;
        if net.line_ok(i) && net.line_bus[l].is_none() && net.line_ferry[l].is_none() && (net.line_dwell[l], net.line_turn[l]) == (15.0, now.turnaround_s) && net.line_tram(i) {
            net.line_dwell[l] = now.dwell_s;
        }
    }
}

/// T-3542: an `LPD1` block (`encode`): the rows, the midday and afternoon rows, then the slots they
/// split off seeded from the high row's (`Network::seed_slots`) and set to what was saved.
fn read_lpd1(r: &mut R, net: &mut Network, n_lines: usize, level: u32) -> Result<(), String> {
    let rows = |v: u64| (v as usize).clamp(ROWS_MIN, ROWS_MAX) as u8;
    net.rows_default = rows(r.u()?);
    for _ in 0..r.u()? {
        let (i, v) = (r.ux()?, r.u()?);
        if i < n_lines { net.line_rows[i] = if v == 0 { 0 } else { rows(v) }; }
    }
    if level <= OLD_BUS_ROWS && net.rows_default as usize != ROWS_MIN { pin_old_buses(net, n_lines); }
    for _ in 0..r.u()? {
        let i = r.ux()?;
        let mut v = [0u32; 8];
        for x in v.iter_mut() { *x = r.u()?.min(u32::MAX as u64) as u32; }
        if i < n_lines {
            let x = &mut net.line_x[i];
            (x.trains, x.auto, x.weekend_counts, x.weekend_headways) = ([v[0], v[1]], [v[2], v[3]], [v[4], v[5]], [v[6], v[7]]);
        }
    }
    let old = net.period_slot();
    if net.refresh_slots() { net.seed_slots(old); }
    let mask = r.u()?;
    let extra: Vec<usize> = [1, 2].into_iter().filter(|&s| mask >> (s - 1) & 1 == 1).collect();
    if extra.is_empty() { return Ok(()); }
    let bits = |r: &mut R| -> Result<f32, String> { Ok(f32::from_bits(r.u32()?)) };
    let n = r.ux()?;
    for i in 0..n {
        for &k in &extra {
            let (p, s, c) = (bits(r)?, bits(r)?, bits(r)?);
            // a slot this build does not work out (it reads the lines' rows otherwise) is left as made
            if i < n_lines && net.slot_worked(k) {
                net.line_phase.resize(net.line_phase.len().max(i + 1), [0.0; SLOTS]);
                net.line_split.resize(net.line_split.len().max(i + 1), [0.5; SLOTS]);
                net.line_pace.resize(net.line_pace.len().max(i + 1), [0.0; SLOTS]);
                (net.line_phase[i][k], net.line_split[i][k], net.line_pace[i][k]) = (p, s, c);
            }
        }
    }
    for day in 0..r.u()? {
        for _ in 0..r.u()? {
            let i = r.ux()?;
            for &k in &extra {
                let v = bits(r)?;
                if i < n_lines && net.slot_worked(k) {
                    if day == 0 { net.line_tph[i][k] = v } else { net.line_tph_rest[i][k] = v }
                }
            }
        }
        // the kept lines seeded into these slots give way to the saved ones
        (if day == 0 { &mut net.settle_kept } else { &mut net.settle_kept_rest }).retain(|x| !extra.contains(&x.1));
        for _ in 0..r.u()? {
            let (l, lev, rate, trip, trains) = (r.u32()?, r.ux()?, r.u32()?, r.u()?, r.u32()?);
            if (l as usize) < n_lines && extra.contains(&lev) && net.slot_worked(lev) {
                (if day == 0 { &mut net.settle_kept } else { &mut net.settle_kept_rest }).push((l, lev, rate, trip, trains));
            }
        }
    }
    Ok(())
}

/// T-3767: a save from before bus and ferry lines followed the game's rows and hours (`OLD_BUS_ROWS`): each
/// following the game's, in a game of other rows or hours, takes three rows and the default hours as its own.
fn pin_old_buses(net: &mut Network, n_lines: usize) {
    for i in 0..n_lines {
        if (net.line_bus[i].is_none() && net.line_ferry[i].is_none()) || net.line_rows[i] != 0 { continue; }
        net.line_rows[i] = ROWS_MIN as u8;
        net.line_x[i].hours = CUTS_DEFAULT;
    }
}

/// A line saved in manual mode (T-3023) whose stops and path read the same both ways, `[A, B, C, B, A]`,
/// becomes the open line `[A, B, C]` run both ways; any other list stays as it is (T-3109).
fn fold_manual(net: &mut Network, l: u32) {
    let Some(mut d) = net.line_data(l) else { return };
    let (n, m) = (d.stops.len(), d.path.len());
    if n < 3 || n % 2 == 0 || (0..n).any(|i| d.stops[i] != d.stops[n - 1 - i]) || (0..m).any(|i| app_entry(d.path[i]) != app_entry(d.path[m - 1 - i]) ^ 1) {
        return;
    }
    d.stops.truncate(n / 2 + 1);
    d.path.truncate(m / 2);
    d.hand = false;
    d.one_way = false;
    let _ = net.set_line(l, Some(d));
}

/// T-3949: where a network's bytes end before their `LBN1` (written last, whenever the bundles are known), for tests
/// that a block follows only what was there.
/// T-3953: the frame of network bytes written as TWT7, None for any other magic (for tests of what was written).
#[cfg(test)]
pub(crate) fn twt7_frame(bytes: &[u8]) -> Option<FrameKind> {
    if bytes.len() < 20 || &bytes[..4] != MAGIC_TWT7 {
        return None;
    }
    let mut r = R(bytes, 20);
    r.u().ok()?;
    FrameKind::from_u8(r.u().ok()? as u8)
}

#[cfg(test)]
pub(crate) fn bare_end(bytes: &[u8]) -> usize {
    bytes.windows(4).rposition(|w| w == b"LBN1").unwrap_or(bytes.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small network with a station, an edge and a line, in the world frame.
    fn sample() -> Vec<u8> {
        let mut net = Network::new_in(FrameKind::Merc, -73.985, 40.758, true);
        for x in [0.0f64, 1000.0] {
            let n = net.alloc_node();
            net.set_node(n, Some(NodeData { x, y: 0.0, level: Lv::of(0), flying: false })).unwrap();
            net.set_station(n, Some(StationData { platform: 2, name: format!("S{x}"), named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None })).unwrap();
        }
        let e = net.alloc_edge();
        net.set_edge(e, Some(EdgeData { a: 0, b: 1, tracks: Tracks::new(2), pis: vec![], built: true, off: false, thru: vec![], kind: TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() })).unwrap();
        let l = net.alloc_line();
        let path = vec![net.entry_for(e, 0)];
        net.set_line(l, Some(LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: Some([2, 2, 1]), auto: None, name: "A".into(), colour: 0xff0000, stops: vec![0, 1], path, tph: [0.0; 3], dwell_s: 30.0, turnaround_s: 120.0, cars: 4, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, hand: false, one_way: false, limit: 0, twin: Default::default(), weekend: Default::default(), ones: vec![], picks: vec![], plats: vec![], only: vec![], fare_dist: false, exact: false, vias: vec![] })).unwrap();
        encode(&net)
    }

    /// T-2820: a line whose track was deleted with no way round keeps its path on the dead edge (a
    /// broken line). The save writes that edge as "none", which reads back as an id past the edges.
    #[test]
    fn a_broken_line_saves_and_loads_again_and_again() {
        let mut net = decode(&sample()).unwrap();
        net.set_edge(0, None).unwrap();
        let first = encode(&net);
        let w = crate::track::world::TrackWorld::new(decode(&first).unwrap());
        assert!(w.net.line_ok(0), "the line is kept");
        assert!(w.net.check_line(0).is_err(), "and is broken");
        assert!(w.net.line_path(0).iter().all(|&p| (path_edge(p) as usize) < w.net.edge_count()), "its path stays in range");
        let second = encode(&w.net);
        let w2 = crate::track::world::TrackWorld::new(decode(&second).unwrap());
        assert!(w2.net.line_ok(0) && w2.net.check_line(0).is_err(), "still there and still broken on the next load");
        encode(&w2.net);
    }

    /// T-4520 (Gemini's branch review, 11-27): a broken line whose track its piece no longer has (a track deleted under
    /// it) saves as one on a deleted edge, and the save reads whole.
    #[test]
    fn a_line_on_a_track_its_piece_lost_saves_readably() {
        let mut stale = 0;
        for dir in 0..2 {
            let mut net = decode(&sample()).unwrap();
            let mut d = net.line_data(0).unwrap();
            d.path = vec![net.entry_for(0, dir)];
            net.set_line(0, Some(d)).unwrap();
            let e = net.edge_data(0).unwrap();
            net.set_edge(0, Some(EdgeData { tracks: Tracks::new(1), ..e })).unwrap();
            if net.span_of(net.line_path(0)[0]).slot.is_some() {
                continue;
            }
            stale += 1;
            let (back, unread) = decode_read(&encode(&net)).unwrap();
            assert_eq!(unread, 0, "read whole");
            let w = crate::track::world::TrackWorld::new(back);
            assert!(w.net.line_ok(0) && w.net.check_line(0).is_err(), "the line is kept, broken");
        }
        assert!(stale > 0, "one way's track went with the second track");
    }

    /// T-3109: a line saved in manual mode as a plain out-and-back loads as its open line.
    #[test]
    fn a_manual_out_and_back_folds_on_load() {
        let mut net = decode(&sample()).unwrap();
        let mut d = net.line_data(0).unwrap();
        d.stops = vec![0, 1, 0];
        d.path = vec![net.entry_for(0, 0), net.entry_for(0, 1)];
        d.hand = true;
        d.one_way = true;
        net.set_line(0, Some(d)).unwrap();
        fold_manual(&mut net, 0);
        let d = net.line_data(0).unwrap();
        assert_eq!((d.stops, d.path, d.hand, d.one_way), (vec![0, 1], vec![net.entry_for(0, 0)], false, false));
    }

    /// A network with every kind of piece and station field the bodies hold: double and single track of each way,
    /// joins, drawn-through points, quad's bundle, and stations constructed, switched off, named, with
    /// upgrades and a one-track way, in the frame `kind`.
    fn varied(kind: FrameKind, right_hand: bool) -> Network {
        let mut net = Network::new_in(kind, 4.9, 52.37, right_hand);
        for k in 0..8 {
            let n = net.alloc_node();
            net.set_node(n, Some(NodeData { x: k as f64 * 1000.0, y: (k % 3) as f64 * 7.0, level: Lv::of((k % 2) as i8), flying: k == 3 })).unwrap();
        }
        let st = |name: &str, built, off, named, upgrades, one| StationData { platform: 160, name: name.into(), named, built, off, upgrades, berth: None, day: 0, one, fare: 0, own: String::new(), road: None, at: Default::default(), id: None };
        net.set_station(0, Some(st("A", true, false, true, super::super::upgrades::TERMINAL, 0))).unwrap();
        net.set_station(2, Some(st("B", false, true, false, 0, 2))).unwrap();
        net.set_station(7, Some(st("C", true, false, false, super::super::upgrades::ALL, 1))).unwrap();
        let piece = |a: u32, b: u32, tracks: u8, oneway: u8, join: [u8; 2]| EdgeData { a, b, tracks: if tracks == 1 { Tracks::single(oneway, join.map(|c| Join::of_code(c).unwrap())) } else { Tracks::new(tracks) }, pis: vec![Pi { x: (a + b) as f64 * 500.0, y: 40.0, radius: 800.0, level: Lv::of(0) }], built: a % 2 == 0, off: a == 3, thru: vec![], kind: TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() };
        let mut ds = vec![piece(0, 1, 2, 0, [0; 2]), piece(1, 2, 1, 0, [1, 2]), piece(2, 3, 1, 1, [0, 1]), piece(3, 4, 1, 2, [2, 0]), piece(4, 5, 1, 3, [0; 2]), piece(5, 6, 2, 0, [0; 2]), piece(5, 6, 2, 0, [0; 2]), piece(6, 7, 2, 0, [0; 2])];
        ds[4].thru = vec![Pi { x: 4500.0, y: 30.0, radius: 0.0, level: Lv::of(0) }];
        ds[5].kind = TrackKind::Tram;
        ds[6].kind = TrackKind::HighSpeed;
        ds[7].sep = true;
        for d in ds {
            let e = net.alloc_edge();
            net.set_edge(e, Some(d)).unwrap();
        }
        let q = net.new_bundle();
        net.set_bundle_of(5, super::super::net::Bundle { id: q, slot: 0 });
        net.set_bundle_of(6, super::super::net::Bundle { id: q, slot: 1 });
        net.bundles_known = true;
        net
    }

    /// T-4754: from body level 10 a node's and a vertex's level are in fifths. A body level 9 save, its levels whole, loads
    /// to the same network and writes again in fifths; a 0.4 and a 0.6 come back as they were.
    #[test]
    fn levels_in_fifths_from_body_level_10() {
        let net = varied(FrameKind::Merc, true);
        assert!(net.node_level.iter().any(|&l| l == 1), "a node a level up");
        let b8 = encode(&net);
        assert_eq!(b8[20] as u32, BODY_LEVEL);
        // the same network at the body level before (T-3973's, 9): its node levels whole (its vertices are at 0, written alike in both)
        let mut b7 = b8.clone();
        b7[20] = (FIFTHS_BODY - 1) as u8;
        let mut r = R(&b8, 20);
        for _ in 0..3 { r.u().unwrap(); }
        for _ in 0..r.u().unwrap() {
            r.mm().unwrap();
            r.mm().unwrap();
            let at = r.1;
            let v = r.i().unwrap();
            let mut whole = W(vec![]);
            whole.i(v / 5);
            assert!(v % 5 == 0 && r.1 == at + 1 && whole.0.len() == 1);
            b7[at] = whole.0[0];
            r.u().unwrap();
        }
        assert_ne!(b7, b8);
        let (back, unread) = decode_read(&b7).unwrap();
        assert_eq!(unread, 0);
        assert_eq!(back.node_level, net.node_level);
        assert_eq!(encode(&back), b8);
        // fifths: nodes at 0.4 and 0.6, a vertex at 0.6
        let mut frac = varied(FrameKind::Merc, true);
        for (n, f) in [(1u32, 2i16), (2, 3)] {
            let d = frac.node_data(n).unwrap();
            frac.set_node(n, Some(NodeData { level: Lv::of_fifths(f), ..d })).unwrap();
        }
        let mut d = frac.edge_data(1).unwrap();
        d.pis[0].level = Lv::of_fifths(3);
        frac.set_edge(1, Some(d)).unwrap();
        let bytes = encode(&frac);
        let (back, unread) = decode_read(&bytes).unwrap();
        assert_eq!(unread, 0);
        assert_eq!((back.node_level[1], back.node_level[2], back.edge_data(1).unwrap().pis[0].level), (Lv::of_fifths(2), Lv::of_fifths(3), Lv::of_fifths(3)));
        assert_eq!(encode(&back), bytes);
    }

    /// T-3953: an old save (TWT4 to TWT6) converts to TWT7 holding everything it held, and a TWT7 save reads whole
    /// and writes back to the same bytes, in every frame and on either running side.
    #[test]
    fn old_saves_convert_to_twt7_and_twt7_round_trips() {
        for kind in [FrameKind::Equirect, FrameKind::Lcc, FrameKind::Merc] {
            for right_hand in [true, false] {
                let net = varied(kind, right_hand);
                let (old, seven) = (encode_old(&net), encode(&net));
                assert!(is_old_model(&old) && !is_old_model(&seven));
                assert_eq!(twt7_frame(&seven), Some(kind));
                let (from_old, unread) = decode_read(&old).unwrap();
                assert_eq!(unread, 0);
                assert_eq!(encode(&from_old), seven, "{kind:?} {right_hand}: the old save holds what TWT7 writes");
                assert_eq!(encode_old(&from_old), old, "and nothing was lost on the way");
                let (back, unread) = decode_read(&seven).unwrap();
                assert_eq!(unread, 0);
                assert_eq!(encode(&back), seven);
                for e in 0..net.edge_count() as u32 {
                    assert_eq!(back.edge_data(e), net.edge_data(e), "piece {e}");
                }
                for n in 0..net.node_count() as u32 {
                    assert_eq!(back.station_data(n), net.station_data(n), "station {n}");
                }
            }
        }
    }

    /// T-3974: an old save's crossover diagonals stay out of the bundle search when the save is converted to another
    /// frame first (as the app does): two side by side would otherwise be found as one bundle, the flag having gone.
    #[test]
    fn old_crossovers_stay_out_of_bundles_through_a_frame_conversion() {
        let mut net = Network::new_in(FrameKind::Equirect, 4.9, 52.37, true);
        for (x, y) in [(0.0, 0.0), (60.0, 6.0), (0.0, 8.0), (60.0, 14.0)] {
            let n = net.alloc_node();
            net.set_node(n, Some(NodeData { x, y, level: Lv::of(0), flying: false })).unwrap();
        }
        for (a, b) in [(0, 1), (2, 3)] {
            let e = net.alloc_edge();
            net.set_edge(e, Some(EdgeData { a, b, tracks: Tracks::new(2), pis: vec![], built: true, off: false, thru: vec![], kind: TrackKind::Regular, sep: false, day: 0, limit: OLD_CROSSOVER_KMH, ramp: 0, bundle: Default::default() })).unwrap();
            net.loaded_crossovers.push(e);
        }
        net.bundles_known = false;
        let old = encode_old(&net);
        let bundled = |bytes: &[u8]| {
            let (net, unread) = decode_read(bytes).unwrap();
            assert_eq!(unread, 0);
            let w = crate::track::world::TrackWorld::new(net);
            (0..2).map(|e| (w.net.edge_bundle[e].is_some(), w.net.edge_limit[e])).collect::<Vec<_>>()
        };
        let direct = bundled(&old);
        assert_eq!(direct, [(false, OLD_CROSSOVER_KMH); 2]);
        for to in [FrameKind::Lcc, FrameKind::Merc] {
            assert_eq!(bundled(&convert_frame(&old, to).unwrap()), direct, "{to:?}");
        }
    }

    /// T-3960: a line's stored picks read back as written, a stop written with none stored (a 4a1 save) leaves the
    /// line to the old rule, and a later build's code is counted as unread.
    #[test]
    fn stored_picks_read_back_and_a_later_code_is_unread() {
        let mut net = varied(FrameKind::Merc, true);
        let l = net.alloc_line();
        let path = vec![net.entry_for(0, 0), net.entry_for(1, 0)];
        let d = LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: Some([2, 2, 1]), auto: None, name: "A".into(), colour: 0xff0000, stops: vec![0, 2], path, tph: [0.0; 3], dwell_s: 30.0, turnaround_s: 120.0, cars: 4, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, hand: false, one_way: false, limit: 0, twin: Default::default(), weekend: Default::default(), ones: vec![], picks: vec![], plats: vec![], only: vec![], fare_dist: false, exact: false, vias: vec![] };
        net.set_line(l, Some(d)).unwrap();
        let none = encode(&net);
        net.line_picks[l as usize] = vec![(2, 7)];
        let one = encode(&net);
        let (back, unread) = decode_read(&one).unwrap();
        assert_eq!((back.line_picks(l), unread), (&[(2, 7)][..], 0));
        assert!(back.picks_due.is_empty());
        // the first byte the two differ at is stop 2's count: 1 (none) against 2 (one)
        let at = (0..none.len()).find(|&i| none[i] != one[i]).unwrap();
        assert_eq!((none[at], one[at]), (1, 2));
        let mut zero = none.clone();
        zero[at - 1] = 0;
        zero[at] = 0;
        let (back, unread) = decode_read(&zero).unwrap();
        assert_eq!((back.line_picks(l), unread), (&[][..], 0));
        let mut later = none;
        later[at] = 4;
        assert_eq!(decode_read(&later).unwrap().1, 1, "a code past this build's");
    }

    /// T-3953: what the body has room for and this build has no record of (a node's joins, a line set, a track's
    /// purpose or offset profile, a way or partner other than its piece's, a third track) is counted as unread, so the
    /// game refuses the save as a newer one.
    #[test]
    fn fields_for_later_stages_count_as_unread() {
        let net = varied(FrameKind::Merc, true);
        let edit = |f: &dyn Fn(&mut W, &Network, &[u32], &[u32], &[u32])| {
            let (nodes, edges): (Vec<u32>, Vec<u32>) = ((0..8).collect(), (0..8).collect());
            let mut w = W(vec![]);
            f(&mut w, &net, &nodes, &edges, &nodes);
            let whole = encode(&net);
            let mut sane = W(vec![]);
            body(&mut sane, &net, &nodes, &edges, &nodes);
            // the edited body, then the lines and blocks as written
            let mut out = w.0;
            out.extend_from_slice(&whole[sane.0.len()..]);
            decode_read(&out).map(|x| x.1)
        };
        assert_eq!(edit(&|w, n, a, b, c| body(w, n, a, b, c)), Ok(0));
        // a track's purpose of a later stage: the first double's left track
        let tweak = |at: fn(&[u8]) -> usize, set: u8| {
            move |w: &mut W, n: &Network, a: &[u32], b: &[u32], c: &[u32]| {
                body(w, n, a, b, c);
                let i = at(&w.0);
                w.0[i] |= set;
            }
        };
        // the first platform's flags: after the nodes and stations, and its station
        fn stations_end(r: &mut R) {
            for _ in 0..3 { r.u().unwrap(); }
            for _ in 0..r.u().unwrap() { r.mm().unwrap(); r.mm().unwrap(); r.i().unwrap(); r.u().unwrap(); }
            for _ in 0..r.u().unwrap() { r.u().unwrap(); r.u().unwrap(); r.u().unwrap(); r.s().unwrap(); }
        }
        fn first_platform_flags(b: &[u8]) -> usize {
            let mut r = R(b, 20);
            stations_end(&mut r);
            r.u().unwrap();
            r.u().unwrap();
            r.1
        }
        assert_eq!(edit(&tweak(first_platform_flags, 1 << 4)), Ok(1), "a platform's field of a later stage");
        // the first bundle's first track byte: after the nodes, stations, platforms and the empty line sets
        fn first_track(b: &[u8]) -> usize {
            let mut r = R(b, 20);
            stations_end(&mut r);
            for _ in 0..r.u().unwrap() { r.u().unwrap(); r.u().unwrap(); r.u().unwrap(); }
            r.u().unwrap();
            r.u().unwrap();
            r.i().unwrap();
            r.i().unwrap();
            r.u().unwrap();
            r.u().unwrap();
            r.1
        }
        assert_eq!(edit(&tweak(first_track, 2 << 2)), Ok(1), "a purpose no build writes");
        assert_eq!(edit(&tweak(first_track, 3)), Ok(1), "a double's track made two-way, still paired: partners the rule would change");
        // T-4031: joins of its own after the first track's varint (bit 5): loose is held, left or right on a double
        // is not yet
        fn first_flags(b: &[u8]) -> usize {
            let mut r = R(b, 20);
            stations_end(&mut r);
            for _ in 0..r.u().unwrap() { r.u().unwrap(); r.u().unwrap(); r.u().unwrap(); }
            r.u().unwrap();
            r.u().unwrap();
            r.i().unwrap();
            r.i().unwrap();
            r.1
        }
        // the first bundle (a double) with its flag bit 8 and these joins after each track's varint
        let joined = |codes: [u64; 2]| {
            move |w: &mut W, n: &Network, a: &[u32], b: &[u32], c: &[u32]| {
                body(w, n, a, b, c);
                let i = first_flags(&w.0);
                let mut r = R(&w.0, i);
                let mut tail = W(vec![]);
                tail.u(r.u().unwrap() | 1 << 8);
                let count = r.u().unwrap();
                tail.u(count);
                for k in 0..count as usize {
                    tail.u(r.u().unwrap());
                    tail.u(codes[k]);
                }
                let end = r.1;
                let mut out = w.0[..i].to_vec();
                out.extend(tail.0);
                out.extend_from_slice(&w.0[end..]);
                w.0 = out;
            }
        };
        assert_eq!(edit(&joined([0, 3 << 2])), Ok(0), "a double's track loose at its end b");
        assert_eq!(edit(&joined([1, 0])), Ok(1), "a double's track joined left");
        assert_eq!(edit(&joined([1 << (SET_BIT + 1), 0])), Ok(1), "a join code past this build's");
        // T-4520 (body level 6): bit 5, held both ways, only beside a planned track
        assert_eq!(edit(&joined([1 << 5, 0])), Ok(1), "held with nothing planned beside it");
        assert_eq!(edit(&joined([1 << 5, 1 << 4])), Ok(0), "held beside a planned track");
        // T-4085 (body level 5): bit 4, a track still in the blueprint, on this constructed bundle
        assert_eq!(edit(&joined([1 << 4, 0])), Ok(0), "a track of a built double still planned");
        // a node with joins of its own: node 0's flags, after its position and level
        fn first_node_flags(b: &[u8]) -> usize {
            let mut r = R(b, 20);
            for _ in 0..4 { r.u().unwrap(); }
            r.mm().unwrap();
            r.mm().unwrap();
            r.i().unwrap();
            r.1
        }
        assert_eq!(edit(&tweak(first_node_flags, 2)), Ok(1), "a node's joins");
    }

    #[test]
    fn a_save_this_build_wrote_is_read_whole() {
        let bytes = sample();
        let (net, unread) = decode_read(&bytes).unwrap();
        assert_eq!(unread, 0);
        assert_eq!(encode(&net), bytes);
    }

    #[test]
    fn an_unknown_trailing_block_is_reported() {
        let mut bytes = sample();
        let known = decode(&bytes).unwrap();
        bytes.extend_from_slice(b"ZZZ1");
        bytes.extend_from_slice(&[3, 1, 2, 3]);
        let (net, unread) = decode_read(&bytes).unwrap();
        assert_eq!(unread, 8, "the unknown block's tag and body are left over");
        // what it does know loads as before
        assert_eq!(encode(&net), encode(&known));
    }

    #[test]
    fn an_unknown_block_before_known_ones_leaves_them_unread_too() {
        let bytes = sample();
        let at = bytes.windows(4).position(|w| w == b"LUI1").unwrap();
        let mut newer = bytes[..at].to_vec();
        newer.extend_from_slice(b"ZZZ1\x00");
        newer.extend_from_slice(&bytes[at..]);
        assert_eq!(decode_read(&newer).unwrap().1, bytes.len() - at + 5);
    }

    #[test]
    fn edge_kind_bits_round_trip_and_old_flags_still_read() {
        for k in TrackKind::ALL {
            let mut net = decode(&sample()).unwrap();
            let mut d = net.edge_data(0).unwrap();
            d.kind = k;
            d.tracks = crate::track::tracks::Tracks::new(2);
            net.set_edge(0, Some(d)).unwrap();
            let (back, unread) = decode_read(&encode(&net)).unwrap();
            assert_eq!(unread, 0);
            assert_eq!(back.edge_kind[0], k);
        }
        assert_eq!(edge_kind_bits(TrackKind::Regular), 0);
        assert_eq!(edge_kind_bits(TrackKind::HighSpeed), 0, "high speed keeps bit 6, as old builds wrote it");
        assert_eq!(edge_kind_bits(TrackKind::StreetTram), 2 << 8);
    }

    /// An old save has high speed in bit 6 and nothing in bits 8-10.
    #[test]
    fn bit_six_alone_still_means_high_speed() {
        let mut net = decode(&sample()).unwrap();
        let mut d = net.edge_data(0).unwrap();
        d.kind = TrackKind::HighSpeed;
        net.set_edge(0, Some(d)).unwrap();
        let bytes = encode(&net);
        assert_eq!(decode(&bytes).unwrap().edge_kind[0], TrackKind::HighSpeed);
    }

    #[test]
    fn unknown_flag_bits_are_reported() {
        // two plain nodes and a single-track edge, written by hand with the flags given
        let raw = |node: u64, edge: u64| {
            let mut w = W(MAGIC_TWT6.to_vec());
            w.0.extend_from_slice(&0f64.to_le_bytes());
            w.0.extend_from_slice(&0f64.to_le_bytes());
            w.u(1);
            w.u(2);
            for dx in [0.0, 100.0] {
                w.mm(dx);
                w.mm(0.0);
                w.i(0);
                w.u(node);
            }
            w.u(1);
            w.i(0);
            w.i(1);
            w.u(edge);
            w.u(0);
            w.u(0);
            w.0
        };
        assert_eq!(decode_read(&raw(0, 1)).unwrap().1, 0);
        assert_eq!(decode_read(&raw(1 << 12, 1)).unwrap().1, 2, "both nodes");
        assert_eq!(decode_read(&raw(0, 1 | 1 << 11)).unwrap().1, 0, "one way, a to b");
        assert_eq!(decode_read(&raw(0, 1 | 1 << 13 | 2 << 15)).unwrap().1, 0, "joins (T-3137)");
        assert_eq!(decode_read(&raw(0, 1 | 1 << 17)).unwrap().1, 1);
        assert_eq!(decode_read(&raw(0, 1 | 7 << 8)).unwrap().1, 1, "a kind this build lacks");
        assert_eq!(decode_read(&raw(0, 2 | 3 << 8)).unwrap().1, 0, "a known kind");
    }

    /// Adding a block means listing it in BLOCKS and raising LEVEL; this pin fails until both are done.
    #[test]
    fn every_written_block_is_listed_and_counted_in_the_level() {
        let src = include_str!("save.rs");
        let mut written: Vec<&str> = vec![];
        for part in src.split("w.0.extend_from_slice(b\"").skip(1) {
            let tag = &part[..4];
            if !written.contains(&tag) { written.push(tag); }
        }
        for tag in &written {
            assert!(BLOCKS.iter().any(|b| &b[..] == tag.as_bytes()), "block {tag} is written but not in BLOCKS");
        }
        // T-5044: a new block comes with a save-levels/<task>.level file that names it
        let mut named: Vec<String> = vec![];
        for (file, text) in level_files() {
            assert!(text.lines().next().is_some_and(|l| !l.trim().is_empty()), "{file}: the first line says what the level adds");
            for l in text.lines().filter_map(|l| l.strip_prefix("blocks:")) {
                named.extend(l.split_whitespace().map(String::from));
            }
        }
        for tag in &named {
            assert!(BLOCKS.iter().any(|b| &b[..] == tag.as_bytes()), "a save-levels file names block {tag}, which is not in BLOCKS");
        }
        assert_eq!(BLOCKS.len(), BLOCKS_AT_BASE + named.len(), "a new block raises the save level: add save-levels/<task id>.level (first line what it adds, then a `blocks:` line naming it)");
    }

    /// T-4550 (level 44): the moved trains' block follows the held rows' (T-3742, level 43). A level 43 save loads whole at
    /// its level and at this one, with no train moved; moves of both kinds and kinds of day and an auto-space flag come back
    /// and write the same bytes; a block no build writes refuses the save as damaged.
    #[test]
    fn moved_trains_follow_held_rows_and_a_damaged_block_is_refused() {
        let mut net = decode(&sample()).unwrap();
        net.line_offset = vec![[None; SLOTS]];
        net.line_offset[0][HIGH] = Some(30.0);
        let held = encode(&net);
        assert!(held.windows(4).any(|w| w == b"LOF1") && !held.windows(4).any(|w| w == b"LMV1"), "nothing moved: no block");
        for level in [43, LEVEL] {
            let (back, unread) = decode_read_at(&held, level).unwrap();
            assert_eq!(unread, 0, "level {level}");
            assert!(back.stored_moves(0).is_empty() && !back.autospace(0));
            assert_eq!(encode(&back), held, "level {level}");
        }
        let moved = vec![
            Move { run: 0, at: 7.5 * 3600.0, secs: 90.0, kind: MoveKind::Own, row: WEEKDAYS as u8 },
            Move { run: 1, at: 3.25 * 3600.0, secs: -45.5, kind: MoveKind::With, row: WEEKEND as u8 },
        ];
        net.set_stored_moves(0, moved.clone());
        net.line_autospace = vec![true];
        let both = encode(&net);
        assert_eq!(&both[..held.len()], &held[..], "LMV1 after LOF1");
        let (back, unread) = decode_read(&both).unwrap();
        assert_eq!(unread, 0);
        assert_eq!(&*back.stored_moves(0), &*moves::sorted(moved));
        assert!(back.autospace(0));
        assert_eq!(encode(&back), both, "to the bit");

        // one move and the flagged lines, after the held rows
        let block = |i: u64, run: u64, with: u64, row: u64, at: f64, secs: u64, spaced: &[u64]| {
            let mut w = W(held.clone());
            w.0.extend_from_slice(b"LMV1");
            for v in [1, i, run, with, row, at.to_bits(), secs, spaced.len() as u64] {
                w.u(v);
            }
            spaced.iter().for_each(|&s| w.u(s));
            w.0
        };
        let s = 90f32.to_bits() as u64;
        assert!(decode(&block(0, 1, 1, 1, 3600.0, s, &[0])).is_ok());
        assert!(decode(&block(0, 0, 0, 0, 86400.0, s, &[])).is_ok(), "a key a whole day round, as rem_euclid can give it");
        for (what, bytes) in [
            ("a line past the save's", block(1, 0, 0, 0, 3600.0, s, &[])),
            ("a third run", block(0, 2, 0, 0, 3600.0, s, &[])),
            ("a kind neither the player's nor moved with a train", block(0, 0, 2, 0, 3600.0, s, &[])),
            ("a kind of day this build lacks", block(0, 0, 0, DAY_ROWS as u64, 3600.0, s, &[])),
            ("a key past a day", block(0, 0, 0, 0, 86400.5, s, &[])),
            ("a key before the day", block(0, 0, 0, 0, -1.0, s, &[])),
            ("a key that is no number", block(0, 0, 0, 0, f64::NAN, s, &[])),
            ("seconds that are no number", block(0, 0, 0, 0, 3600.0, f32::NAN.to_bits() as u64, &[])),
            ("seconds past f32 bits", block(0, 0, 0, 0, 3600.0, 1 << 33, &[])),
            ("auto-space on a line past the save's", block(0, 0, 0, 0, 3600.0, s, &[1])),
            ("cut inside a move", block(0, 0, 0, 0, 3600.0, s, &[])[..held.len() + 8].to_vec()),
        ] {
            assert!(decode(&bytes).is_err(), "{what}");
        }
    }

    /// T-4048 (level 41): the separated pairs' block follows the kept stops' (T-4080, level 40). A level 40 save
    /// (kept stops, no pairs) loads whole at its level and at this one; one with both reads both and writes them again.
    #[test]
    fn separated_pairs_follow_kept_stops() {
        let mut net = decode(&sample()).unwrap();
        net.set_keep(0, Some(KeptStop { x: 10.0, y: 20.0, name: "Elm St".into(), links: vec![KeepLink::Station(0)] })).unwrap();
        let forty = encode(&net);
        assert!(forty.windows(4).any(|w| w == b"LBK1") && !forty.windows(4).any(|w| w == b"LAP1"));
        for level in [40, LEVEL] {
            let (back, unread) = decode_read_at(&forty, level).unwrap();
            assert_eq!(unread, 0, "level {level}");
            assert_eq!(encode(&back), forty, "level {level}");
        }
        net.set_pair(true, [1, 0], true);
        let both = encode(&net);
        // (LBN1 is written last: the blocks before it)
        let f = bare_end(&forty);
        assert_eq!(&both[..f], &forty[..f], "LAP1 after LBK1");
        let (back, unread) = decode_read(&both).unwrap();
        assert_eq!(unread, 0);
        assert!(back.is_apart(0, 1) && back.keep(0).is_some_and(|k| k.name == "Elm St"));
        assert_eq!(encode(&back), both);
    }

    /// The track rework's builds before the 11-28 sync wrote level 42 with `LBN1` straight after `LBE1` (her saves on
    /// 8800 from f382ee54); with none of master's `LBK1`, `LAP1`, `LAF1` or `LOF1` those are this build's bytes, and
    /// they read whole at that level.
    #[test]
    fn a_rework_save_at_level_42_opens() {
        let net = varied(FrameKind::Merc, true);
        let bytes = encode(&net);
        let has = |t: &[u8]| bytes.windows(4).any(|w| w == t);
        assert!(has(b"LBN1"));
        assert!(![&b"LBK1"[..], b"LAP1", b"LAF1", b"LOF1"].iter().any(|t| has(t)), "the old branch's layout");
        let (back, unread) = decode_read_at(&bytes, 42).unwrap();
        assert_eq!(unread, 0);
        assert_eq!(encode(&back), bytes);
    }

    /// T-5044: the level files of save-levels/ (name, text), as build.rs counts them.
    fn level_files() -> Vec<(String, String)> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("save-levels");
        let mut v: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().map_or(false, |x| x == "level")).collect();
        v.sort();
        v.into_iter().map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), std::fs::read_to_string(&p).unwrap())).collect()
    }

    /// T-5044: the level is the base plus the level files, and the app's copy (vite.config.ts) counts the same way.
    #[test]
    fn the_level_is_the_base_plus_the_level_files() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("save-levels");
        let base: u32 = std::fs::read_to_string(dir.join("BASE")).unwrap().trim().parse().unwrap();
        assert_eq!(LEVEL, base + level_files().len() as u32);
        let vite = include_str!("../../../app/vite.config.ts");
        assert!(vite.contains("save-levels") && vite.contains("__TW_SAVE_LEVEL__"), "vite.config.ts defines the app's SAVE_LEVEL from save-levels/");
        let ts = include_str!("../../../app/src/workers/saveFile.ts");
        assert!(ts.contains("export const SAVE_LEVEL = __TW_SAVE_LEVEL__;"), "saveFile.ts takes SAVE_LEVEL from the define, not a number");
    }

    /// T-2217: buildings come back as they were, in their order; a network without them encodes as
    /// it did before the block existed (it ends where `sample` always ended).
    #[test]
    fn buildings_round_trip_and_leave_a_network_without_them_as_it_was() {
        let bytes = sample();
        let mut net = decode(&bytes).unwrap();
        assert!(net.buildings.is_empty());
        assert_eq!(encode(&net), bytes, "no buildings: not a byte more");
        let hall = |name: &str, x: f64| super::super::building::Building { name: name.into(), corners: vec![[x, -40.0], [x + 300.0, -40.0], [x + 300.0, 40.5], [quant(x + 0.001), 40.0]] };
        net.buildings = vec![Some(hall("West", -150.0)), None, Some(hall("East ✓", 850.0))];
        let with = encode(&net);
        assert_eq!(&with[..bare_end(&bytes)], &bytes[..bare_end(&bytes)], "the block only follows what was there");
        assert_eq!(&with[bare_end(&bytes)..bare_end(&bytes) + 4], b"BLD1");
        let (back, unread) = decode_read(&with).unwrap();
        assert_eq!(unread, 0);
        assert_eq!(back.buildings, vec![Some(hall("West", -150.0)), Some(hall("East ✓", 850.0))], "renumbered densely");
        assert_eq!(encode(&back), with);
    }

    /// T-3740: stations' fare zones come back as they were, after a network that has none ends as it
    /// did; painting one is an edit that undoes, and a deleted station takes its zone with it.
    #[test]
    fn fare_zones_round_trip_and_undo() {
        let mut w = crate::track::world::TrackWorld::new(decode(&sample()).unwrap());
        // (the world settles its rates: LRT1)
        let bytes = encode(&w.net);
        assert!(!bytes.windows(4).any(|x| x == b"LFZ1"), "no zones: no block");
        let d = w.net.station_data(1).unwrap();
        w.apply(crate::track::world::Op::Station { node: 1, data: Some(StationData { fare: 3 << 8 | 2, ..d }) }).unwrap();
        let with = encode(&w.net);
        assert_eq!(&with[..bare_end(&bytes)], &bytes[..bare_end(&bytes)]);
        assert_eq!(&with[bare_end(&bytes)..bare_end(&bytes) + 4], b"LFZ1");
        let (back, unread) = decode_read(&with).unwrap();
        assert_eq!(unread, 0);
        assert_eq!((back.station_fare(0), back.station_fare(1)), (0, 3 << 8 | 2));
        assert_eq!(encode(&back), with);
        w.undo().unwrap().unwrap();
        assert_eq!(w.net.station_fare(1), 0);
        assert_eq!(encode(&w.net), bytes);
    }

    /// T-3759: a station's own name (unbound from its complex's) comes back as it was, after a network
    /// where every station is bound ends as it did; unbinding is an edit that undoes.
    #[test]
    fn unbound_station_names_round_trip_and_undo() {
        let mut w = crate::track::world::TrackWorld::new(decode(&sample()).unwrap());
        let bytes = encode(&w.net);
        assert!(!bytes.windows(4).any(|x| x == b"LSN1"), "all bound: no block");
        let d = w.net.station_data(1).unwrap();
        w.apply(crate::track::world::Op::Station { node: 1, data: Some(StationData { own: "Own ✓".into(), ..d }) }).unwrap();
        let with = encode(&w.net);
        assert_eq!(&with[..bare_end(&bytes)], &bytes[..bare_end(&bytes)]);
        assert_eq!(&with[bare_end(&bytes)..bare_end(&bytes) + 4], b"LSN1");
        let (back, unread) = decode_read(&with).unwrap();
        assert_eq!(unread, 0);
        assert_eq!((back.station_own(0), back.station_own(1)), ("", "Own ✓"));
        assert_eq!(back.station_name(1), w.net.station_name(1), "its part in the complex's name stays");
        assert_eq!(encode(&back), with);
        w.undo().unwrap().unwrap();
        assert!(w.net.station_own(1).is_empty());
        assert_eq!(encode(&w.net), bytes);
    }

    /// T-3758: a line set to the distance fare comes back so after a network with none ends as it
    /// did; the switch undoes.
    #[test]
    fn distance_lines_round_trip_and_undo() {
        let mut w = crate::track::world::TrackWorld::new(decode(&sample()).unwrap());
        let bytes = encode(&w.net);
        assert!(!bytes.windows(4).any(|x| x == b"LFD1"), "none: no block");
        let l = (0..w.net.line_count() as u32).find(|&l| w.net.line_ok(l)).unwrap();
        let d = w.net.line_data(l).unwrap();
        w.apply(crate::track::world::Op::Line { id: l, data: Some(LineData { fare_dist: true, ..d }) }).unwrap();
        let with = encode(&w.net);
        assert_eq!(&with[..bare_end(&bytes)], &bytes[..bare_end(&bytes)]);
        assert_eq!(&with[bare_end(&bytes)..bare_end(&bytes) + 4], b"LFD1");
        let (back, unread) = decode_read(&with).unwrap();
        assert_eq!(unread, 0);
        assert!(back.line_data(l).unwrap().fare_dist);
        assert_eq!(encode(&back), with);
        w.undo().unwrap().unwrap();
        assert!(!w.net.line_fare_dist[l as usize]);
        assert_eq!(encode(&w.net), bytes);
        // with an unbound station too: LSN1 comes first, and both read back
        let s = w.net.station_data(1).unwrap();
        w.apply(crate::track::world::Op::Station { node: 1, data: Some(StationData { own: "Own".into(), ..s }) }).unwrap();
        w.apply(crate::track::world::Op::Line { id: l, data: Some(LineData { fare_dist: true, ..w.net.line_data(l).unwrap() }) }).unwrap();
        let both = encode(&w.net);
        let at = |t: &[u8]| both.windows(4).position(|x| x == t).unwrap();
        assert!(at(b"LSN1") < at(b"LFD1"));
        let (back, unread) = decode_read(&both).unwrap();
        assert_eq!(unread, 0);
        assert!(back.line_data(l).unwrap().fare_dist && back.station_own(1) == "Own");
    }

    /// T-4013: a line's boarding-only and getting-off-only stops come back so after a network with
    /// none ends as it did; setting them wakes demand and marks the line's span on both runs (riders
    /// on and not off at the first stop, off and not on at the last), and undo takes them away again.
    #[test]
    fn boarding_only_stops_round_trip_and_undo() {
        use crate::track::span::{line_span, stop_span};
        use crate::track::world::{Op, TrackWorld};
        let mut w = TrackWorld::new(decode(&sample()).unwrap());
        let bytes = encode(&w.net);
        assert!(!bytes.windows(4).any(|x| x == b"LBO1"), "none: no block");
        let l = (0..w.net.line_count() as u32).find(|&l| w.net.line_ok(l)).unwrap();
        let d = w.net.line_data(l).unwrap();
        let (a, b) = (d.stops[0], d.stops[1]);
        let r = w.apply(Op::Line { id: l, data: Some(LineData { only: vec![(a, BOARD_ONLY), (b, ALIGHT_ONLY), (a + b + 7, BOARD_ONLY)], ..d }) }).unwrap();
        assert!(r.dirty.service.demand.contains(&l), "demand is told");
        assert_eq!(w.net.line_only(l), &[(a, BOARD_ONLY), (b, ALIGHT_ONLY)], "a station no stop of the line is dropped");
        let ls = &w.svc.lines[l as usize];
        assert_eq!(ls.only, vec![BOARD_ONLY, ALIGHT_ONLY]);
        let span = line_span(ls, &w.svc.lattice(&w.net, l as usize).unwrap(), &w.svc.moves_of(l as usize));
        // run 0 lists stop a then b, run 1 b then a
        for q in 0..PERIOD_HOURS.len() {
            let at = |run: usize, k: usize| stop_span(span[(q * 2 + run) * 2 + k]);
            assert!([at(0, 0), at(1, 1)].iter().all(|x| x.1 && !x.2), "a: on, not off ({q})");
            assert!([at(0, 1), at(1, 0)].iter().all(|x| !x.1 && x.2), "b: off, not on ({q})");
        }
        let with = encode(&w.net);
        let cut = bare_end(&bytes);
        assert_eq!(&with[..cut], &bytes[..cut]);
        assert_eq!(&with[cut..cut + 4], b"LBO1");
        let (back, unread) = decode_read(&with).unwrap();
        assert_eq!(unread, 0);
        assert_eq!(back.line_only(l), w.net.line_only(l));
        assert_eq!(encode(&back), with);
        let r = w.undo().unwrap().unwrap();
        assert!(r.dirty.service.demand.contains(&l), "demand is told of the undo");
        assert!(w.net.line_only(l).is_empty() && w.svc.lines[l as usize].only.is_empty());
        assert_eq!(encode(&w.net), bytes);
    }

    /// T-4013 (level 38): saves written at levels 36 and 37 (ending in `LBT1`, as master's BRT and busway
    /// builds write them, with no `LBO1`) and old ones still load whole, with no stop kept to boarding or
    /// getting off; a level 38 save with both blocks reads them in order at any level.
    #[test]
    fn saves_from_before_the_boarding_only_block_load() {
        use crate::track::world::{Op, TrackWorld};
        let old = sample();
        for level in [0, 20, 35, 36, 37, LEVEL] {
            let (net, unread) = decode_read_at(&old, level).unwrap();
            assert_eq!(unread, 0, "level {level}");
            assert!((0..net.line_count() as u32).all(|l| net.line_only(l).is_empty()), "level {level}");
        }
        let mut w = TrackWorld::new(decode(&old).unwrap());
        let st = (0..w.net.node_count() as u32).find(|&n| w.net.is_station(n)).unwrap();
        let d = super::super::net::StationData { road: Some(0.5), ..w.net.station_data(st).unwrap() };
        w.net.set_station(st, Some(d)).unwrap();
        let brt = encode(&w.net);
        assert!(brt.windows(4).any(|x| x == b"LBT1") && !brt.windows(4).any(|x| x == b"LBO1"));
        for level in [35, 36, 37, LEVEL] {
            let (net, unread) = decode_read_at(&brt, level).unwrap();
            assert_eq!(unread, 0, "level {level}");
            assert_eq!(net.station_data(st).unwrap().road, Some(0.5f32 as f64));
            assert_eq!(encode(&net), brt);
        }
        let l = (0..w.net.line_count() as u32).find(|&l| w.net.line_ok(l)).unwrap();
        let d = w.net.line_data(l).unwrap();
        let a = d.stops[0];
        w.apply(Op::Line { id: l, data: Some(LineData { only: vec![(a, BOARD_ONLY)], ..d }) }).unwrap();
        let both = encode(&w.net);
        let cut = bare_end(&brt);
        assert_eq!(&both[..cut], &brt[..cut], "LBO1 follows LBT1");
        let (net, unread) = decode_read(&both).unwrap();
        assert_eq!(unread, 0);
        assert_eq!(net.line_only(l), &[(a, BOARD_ONLY)]);
        assert_eq!(net.station_data(st).unwrap().road, Some(0.5f32 as f64));
    }
}
