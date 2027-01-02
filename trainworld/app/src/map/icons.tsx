// The panels' icons (inline SVG). Here rather than in ui/widgets.tsx so the map's own DOM (bus names, join
// buttons, tool marks) draws them without importing the panels.

/** the snap switches' magnet, its two pole tips apart from its body (T-3069) */
const SNAP_MAGNET = "M1.75 1.5v1.2M6.75 1.5v1.2M1.75 4.2v1.3a2.5 2.5 0 005 0V4.2";

/** T-4135: the station tool's Auto, the A of Nunito (700) outlined, its ink centred in the 16 box */
const AUTO_A = "M3.58 13.5Q3.22 13.5 3 13.33Q2.77 13.16 2.73 12.88Q2.68 12.6 2.84 12.25L6.86 3.32Q7.06 2.88 7.34 2.69Q7.63 2.5 7.99 2.5Q8.34 2.5 8.63 2.69Q8.91 2.88 9.11 3.32L13.15 12.25Q13.32 12.6 13.27 12.89Q13.23 13.18 13.01 13.34Q12.8 13.5 12.45 13.5Q12.02 13.5 11.78 13.29Q11.55 13.09 11.36 12.66L10.37 10.36L11.2 10.89H4.76L5.58 10.36L4.61 12.66Q4.41 13.1 4.19 13.3Q3.98 13.5 3.58 13.5ZM7.96 4.74 5.83 9.82 5.43 9.33H10.53L10.14 9.82L7.99 4.74Z";

export const Icon = {
  travel: () => <svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="6.5" /><path d="M8 4v4l3 1.5" /></svg>,
  eyedropper: () => <svg viewBox="0 0 16 16"><path d="M6.5 4.5l5 5M8 6l4-4a1.5 1.5 0 0 1 2 2l-4 4M7.5 5.5l-5 6-1 3 3-1 6-5" /></svg>,
  auto: () => <svg viewBox="0 0 16 16"><path class="solid" stroke="none" d={AUTO_A} /></svg>,
  minus: () => <svg viewBox="0 0 16 16"><path d="M4 8h8" /></svg>,
  plus: () => <svg viewBox="0 0 16 16"><path d="M4 8h8M8 4v8" /></svg>,
  pencil: () => <svg viewBox="0 0 16 16"><path d="M10.5 3l2.5 2.5L6 12.5H3.5V10z" /></svg>,
  /** T-3740: the Fare zones tool's paint brush */
  brush: () => <svg viewBox="0 0 16 16"><path d="M13.5 2.5L7.6 8.4M7.6 8.4c-1.7-.5-3.4.7-3.4 2.6 0 1.1-.6 1.8-1.7 2.2 2.6 1 6 .3 6.3-2.6z" /></svg>,
  /** T-3740: set fare zones by distance, rings around a center */
  rings: () => <svg class="rings-icon" viewBox="0 0 16 16"><circle cx="8" cy="8" r="1.2" /><circle cx="8" cy="8" r="3.8" /><circle cx="8" cy="8" r="6.3" /></svg>,
  check: () => <svg viewBox="0 0 16 16"><path d="M3.5 8.5l3 3 6-7" /></svg>,
  // the station name's suggestions, round and round
  cycle: () => <svg viewBox="0 0 16 16"><path d="M12.8 6.5A5 5 0 004 5M3.2 9.5A5 5 0 0012 11M4 2v3h3M12 14v-3H9" /></svg>,
  // take the map to a station or line (a sight with its cross hairs)
  locate: () => <svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="3.5" /><path d="M8 1.5v3M8 11.5v3M1.5 8h3M11.5 8h3" /></svg>,
  // keep the map on a train: the sight with a filled middle
  follow: () => <svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="3.5" /><circle class="solid" cx="8" cy="8" r="1.4" /><path d="M8 1.5v3M8 11.5v3M1.5 8h3M11.5 8h3" /></svg>,
  pause: () => <svg viewBox="0 0 16 16"><path class="stroke2" d="M5.5 3.5v9M10.5 3.5v9" /></svg>,
  play1: () => <svg viewBox="0 0 16 16"><path class="solid" d="M5 3.5l7 4.5-7 4.5z" /></svg>,
  slower: () => <svg viewBox="0 0 16 16"><path class="solid" d="M13.5 4L8 8l5.5 4zM8 4L2.5 8 8 12z" /></svg>,
  play2: () => <svg viewBox="0 0 16 16"><path class="solid" d="M2.5 4l5.5 4-5.5 4zM8 4l5.5 4L8 12z" /></svg>,
  play3: () => <svg viewBox="0 0 16 16"><path class="solid" d="M1.5 5l4 3-4 3zM6 5l4 3-4 3zM10.5 5l4 3-4 3z" /></svg>,
  track: () => <svg viewBox="0 0 16 16"><path d="M2.5 10.5l8-8M5.5 13.5l8-8M3 9l4 4M6 6l4 4M9 3l4 4" /></svg>,
  station: () => <svg viewBox="0 0 16 16"><path d="M1.5 8h3.5M11 8h3.5" /><circle cx="8" cy="8" r="3" /></svg>,
  // an interchange (T-1448): two station boxes crossing, one shape with one outline
  interchange: () => <svg viewBox="0 0 16 16"><path d="M4.5 1.5h3v7h7v3h-7v3h-3v-3h-3v-3h3z" /></svg>,
  // T-1851: the map's track display row and station ridership row icons: the track with a yellow line
  // along its lower right, the interchange under a big blue station circle centred on its crossing (colors in style.css)
  trackDisplay: () => <svg viewBox="0 0 16 16"><path d="M2.5 10.5l8-8M5.5 13.5l8-8M3 9l4 4M6 6l4 4M9 3l4 4" /><path class="yline" d="M8 15l7-7" /></svg>,
  stationDisplay: () => <svg viewBox="0 0 16 16"><path d="M4.5 1.5h3v7h7v3h-7v3h-3v-3h-3v-3h3z" /><circle class="udot" cx="6" cy="10" r="4.6" /></svg>,
  // a selected demand bubble (T-1137): the ramp's middle purple in the map ink's outline (style.css)
  bubble: () => <svg viewBox="0 0 16 16"><circle class="bubble" cx="8" cy="8" r="5.5" /></svg>,
  // a run of segments, each starting where the last ended
  keepPlacing: () => <svg viewBox="0 0 16 16"><path d="M2 12.5l4-6 3 3 5-6.5" /><circle class="solid" cx="6" cy="6.5" r="1.4" /><circle class="solid" cx="9" cy="9.5" r="1.4" /><circle class="solid" cx="14" cy="3" r="1.4" /></svg>,
  // T-3069: the snaps are one family, the same magnet top left over what it snaps to, drawn on one sweep.
  // The real network: one line
  snapReal: () => <svg viewBox="0 0 16 16"><path d={SNAP_MAGNET} /><path d="M1.5 14.5c5 0 10-4 13-12" /></svg>,
  // roads (T-3129): the sweep as a road, two edges and a centre line
  snapRoads: () => <svg viewBox="0 0 16 16"><path d={SNAP_MAGNET} /><path d="M1.4 12.2L2.4 12.1L3.4 11.9L4.3 11.6L5.3 11.2L6.3 10.6L7.2 9.8L8.2 8.8L9.1 7.8L10 6.5L10.8 5.1L11.6 3.5L12.4 1.7M7.5 15.2L8.9 14.3L10.3 13.2L11.5 12L12.7 10.6L13.8 9L14.9 7.3" /><path d="M1.5 14.5c5 0 10-4 13-12" stroke-width="1" stroke-dasharray="1.6 1.4" /></svg>,
  // streets for tram track (T-2927, T-3536): a straight street, two edges and a dashed centre line
  snapStreets: () => <svg viewBox="0 0 16 16"><path d={SNAP_MAGNET} /><path d="M1.5 12L12 1.5M4.5 15L15 4.5" /><path d="M3 13.5L13.5 3" stroke-width="1" stroke-dasharray="1.6 1.4" /></svg>,
  // beside track: two tracks along the sweep, the new one dashed
  snapBeside: () => <svg viewBox="0 0 16 16"><path d={SNAP_MAGNET} /><path d="M1.4 12.9L2.5 12.8L3.6 12.6L4.6 12.3L5.7 11.8L6.7 11.1L7.7 10.3L8.7 9.3L9.6 8.2L10.6 6.9L11.4 5.4L12.2 3.8L13 1.9" /><path d="M6.5 14.9L7.9 14.2L9.2 13.2L10.4 12.1L11.6 10.8L12.7 9.4L13.8 7.8L14.7 6L15.2 5.1" stroke-dasharray="2 1.6" /></svg>,
  // two peaks, the track tag's terrain mark (T-1394)
  terrain: () => <svg viewBox="0 0 16 16"><path d="M1.5 13.5L6 6l2.4 3.4L10.6 6.5l3.9 7z" /></svg>,
  // track carried on at its own height: a raised piece, then an arrow along the same level (T-1161)
  autoLevel: () => <svg viewBox="0 0 16 16"><path d="M1.5 13.5h3M4.5 13.5l3-6h7M12 5l2.5 2.5L12 10" /><path d="M7.5 10.5v3M11 10.5v3" /></svg>,
  // track ramping up over another line, seen side on (T-1615)
  autoRamp: () => <svg viewBox="0 0 16 16"><path d="M1.5 12.5h2.5l3-6h2l3 6h2.5" /><circle class="solid" cx="8" cy="12.5" r="1.6" /></svg>,
  // the track tool's one and two tracks, side on to their direction (T-2931); More's is TracksMore
  tracks1: () => <svg class="tracks" viewBox="0 0 20 20"><path d="M10 3v14" /></svg>,
  tracks2: () => <svg class="tracks" viewBox="0 0 20 20"><path d="M6 3v14M14 3v14" /></svg>,
  // T-5250: the Delete tool's All tracks button, four tracks side by side
  tracksAll: () => <svg class="tracks" viewBox="0 0 20 20"><path d="M4 3v14M8 3v14M12 3v14M16 3v14" /></svg>,
  // T-3963: the station templates, tracks with the platforms as blocks
  sidePlatforms: () => <svg class="tracks" viewBox="0 0 20 20"><path d="M8 3v14M12 3v14" /><rect x="2.5" y="5" width="3" height="10" fill="currentColor" stroke="none" /><rect x="14.5" y="5" width="3" height="10" fill="currentColor" stroke="none" /></svg>,
  islandPlatform: () => <svg class="tracks" viewBox="0 0 20 20"><path d="M5 3v14M15 3v14" /><rect x="8.5" y="5" width="3" height="10" fill="currentColor" stroke="none" /></svg>,
  singlePlatform: () => <svg class="tracks" viewBox="0 0 20 20"><path d="M8 3v14" /><rect x="11.5" y="5" width="3" height="10" fill="currentColor" stroke="none" /></svg>,
  outerPlatforms: () => <svg class="tracks" viewBox="0 0 20 20"><path d="M5.5 3v14M8.5 3v14M11.5 3v14M14.5 3v14" /><rect x="1.5" y="5" width="2.5" height="10" fill="currentColor" stroke="none" /><rect x="16" y="5" width="2.5" height="10" fill="currentColor" stroke="none" /></svg>,
  undo: () => <svg class="rtl-flip" viewBox="0 0 16 16"><path d="M5.5 4L2.5 7l3 3M3 7h6.5a3.5 3.5 0 010 7H7" /></svg>,
  // T-2679: make a country the reference for fares
  anchor: () => <svg viewBox="0 0 16 16"><circle cx="8" cy="3.2" r="1.6" /><path d="M8 4.8v9.7M5.2 7.2h5.6M2.7 9.6c.4 2.9 2.6 4.9 5.3 4.9s4.9-2 5.3-4.9" /></svg>,
  redo: () => <svg class="rtl-flip" viewBox="0 0 16 16"><path d="M10.5 4l3 3-3 3M13 7H6.5a3.5 3.5 0 000 7H9" /></svg>,
  cross: () => <svg viewBox="0 0 16 16"><path d="M4.5 4.5l7 7M11.5 4.5l-7 7" /></svg>,
  // T-3420: the Lines tab's hide mode
  eye: () => <svg viewBox="0 0 16 16"><path d="M1.5 8c1.6-2.9 3.8-4.4 6.5-4.4s4.9 1.5 6.5 4.4c-1.6 2.9-3.8 4.4-6.5 4.4S3.1 10.9 1.5 8z" /><circle cx="8" cy="8" r="2" /></svg>,
  // T-3527: the help panel's button, a plain "?" (Anita)
  question: () => <svg viewBox="0 0 16 16"><path d="M5.3 5.6a2.7 2.7 0 1 1 3.8 2.5c-.7.3-1.1.9-1.1 1.6v.8" /><circle class="solid" cx="8" cy="13" r=".7" /></svg>,
  // an achievement's hint
  help: () => <svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="6.2" /><path d="M6.2 6.3a1.9 1.9 0 1 1 2.6 1.8c-.5.2-.8.6-.8 1.1v.6" /><circle class="solid" cx="8" cy="11.6" r=".5" /></svg>,
  // T-2855: Discord's logo (filled, so no outline), for Settings' link to the server
  discord: () => <svg viewBox="0 0 24 24"><path class="solid" style="stroke:none" d="M20.317 4.3698a19.7913 19.7913 0 00-4.8851-1.5152.0741.0741 0 00-.0785.0371c-.211.3753-.4447.8648-.6083 1.2495-1.8447-.2762-3.68-.2762-5.4868 0-.1636-.3933-.4058-.8742-.6177-1.2495a.077.077 0 00-.0785-.037 19.7363 19.7363 0 00-4.8852 1.515.0699.0699 0 00-.0321.0277C.5334 9.0458-.319 13.5799.0992 18.0578a.0824.0824 0 00.0312.0561c2.0528 1.5076 4.0413 2.4228 5.9929 3.0294a.0777.0777 0 00.0842-.0276c.4616-.6304.8731-1.2952 1.226-1.9942a.076.076 0 00-.0416-.1057c-.6528-.2476-1.2743-.5495-1.8722-.8923a.077.077 0 01-.0076-.1277c.1258-.0943.2517-.1923.3718-.2914a.0743.0743 0 01.0776-.0105c3.9278 1.7933 8.18 1.7933 12.0614 0a.0739.0739 0 01.0785.0095c.1202.099.246.1981.3728.2924a.077.077 0 01-.0066.1276 12.2986 12.2986 0 01-1.873.8914.0766.0766 0 00-.0407.1067c.3604.698.7719 1.3628 1.225 1.9932a.076.076 0 00.0842.0286c1.961-.6067 3.9495-1.5219 6.0023-3.0294a.077.077 0 00.0313-.0552c.5004-5.177-.8382-9.6739-3.5485-13.6604a.061.061 0 00-.0312-.0286zM8.02 15.3312c-1.1825 0-2.1569-1.0857-2.1569-2.419 0-1.3332.9555-2.4189 2.157-2.4189 1.2108 0 2.1757 1.0952 2.1568 2.419 0 1.3332-.9555 2.4189-2.1569 2.4189zm7.9748 0c-1.1825 0-2.1569-1.0857-2.1569-2.419 0-1.3332.9554-2.4189 2.1569-2.4189 1.2108 0 2.1757 1.0952 2.1568 2.419 0 1.3332-.946 2.4189-2.1568 2.4189Z" /></svg>,
  // Ko-fi's cup mark (Simple Icons, CC0 artwork; the mark itself is Ko-fi's), for Settings' donation link, its heart in Ko-fi's red
  kofi: () => <svg viewBox="0 0 24 24"><path class="solid" style="stroke:none" d="M23.881 8.948c-.773-4.085-4.859-4.593-4.859-4.593H.723c-.604 0-.679.798-.679.798s-.082 7.324-.022 11.822c.164 2.424 2.586 2.672 2.586 2.672s8.267-.023 11.966-.049c2.438-.426 2.683-2.566 2.658-3.734 4.352.24 7.422-2.831 6.649-6.916zm-11.062 3.511c-1.246 1.453-4.011 3.976-4.011 3.976s-.121.119-.31.023c-.076-.057-.108-.09-.108-.09-.443-.441-3.368-3.049-4.034-3.954-.709-.965-1.041-2.7-.091-3.71.951-1.01 3.005-1.086 4.363.407 0 0 1.565-1.782 3.468-.963 1.904.82 1.832 3.011.723 4.311zm6.173.478c-.928.116-1.682.028-1.682.028V7.284h1.77s1.971.551 1.971 2.638c0 1.913-.985 2.667-2.059 3.015z" /><path style="fill:#ff5e5b;stroke:none" d="M12.819 12.459c-1.246 1.453-4.011 3.976-4.011 3.976s-.121.119-.31.023c-.076-.057-.108-.09-.108-.09-.443-.441-3.368-3.049-4.034-3.954-.709-.965-1.041-2.7-.091-3.71.951-1.01 3.005-1.086 4.363.407 0 0 1.565-1.782 3.468-.963 1.904.82 1.832 3.011.723 4.311z" /></svg>,
  // trains reverse at this stop
  crossover: () => <svg viewBox="0 0 16 16"><path d="M1.5 4h13M1.5 12h13M4 12l8-8" /></svg>,
  uturn: () => <svg viewBox="0 0 16 16"><path d="M5 13.5V7a3.25 3.25 0 0 1 6.5 0v4.5M8.8 9.2l2.7 2.8 2.7-2.8" /></svg>,
  // T-4013: riders at a stop, the train's side on the right: on and off, on only, off only
  boardBoth: () => <svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="5.5" /></svg>,
  boardOnly: () => <svg class="rtl-flip" viewBox="0 0 16 16"><rect x="11" y="2.5" width="3.5" height="11" rx="1" /><path d="M1.5 8H9M6.5 5.5L9 8l-2.5 2.5" /></svg>,
  alightOnly: () => <svg class="rtl-flip" viewBox="0 0 16 16"><rect x="11" y="2.5" width="3.5" height="11" rx="1" /><path d="M9 8H1.5M4 5.5L1.5 8 4 10.5" /></svg>,
  // the line panel's related lines (T-1168), as its diagram looks (T-1860, Anita's sketch): two lines side by side, a station pill across both, the right one curving away at the bottom
  allStops: () => <svg viewBox="0 0 16 16"><path d="M8 1.5v13M5 3.5h6M5 6.5h6M5 9.5h6M5 12.5h6" /></svg>,
  related: () => <svg viewBox="0 0 16 16"><path d="M6 1.5v13M10 1.5v8c0 1.8 1 3 3 5" /><rect x="3.5" y="4.5" width="9" height="3.5" rx="1.75" /></svg>,
  // the stops diagram's flat junction marks: a line through a diamond
  routeMarks: () => <svg viewBox="0 0 16 16"><path d="M8 1.5v3.3M8 11.2v3.3M8 4.8L11.2 8 8 11.2 4.8 8z" /></svg>,
  // T-4510: two arrows pointing opposite ways, one set off the other: the schedule's offset column
  shift: () => <svg viewBox="0 0 16 16"><path d="M1.5 5.5h10M9 3l2.5 2.5L9 8M14.5 10.5h-10M7 8l-2.5 2.5L7 13" /></svg>,
  // T-5224: the station timetable split by line, three boards side by side
  byLine: () => <svg viewBox="0 0 16 16"><rect x="1.5" y="2.5" width="3.5" height="11" rx=".5" /><rect x="6.25" y="2.5" width="3.5" height="11" rx=".5" /><rect x="11" y="2.5" width="3.5" height="11" rx=".5" /><path d="M1.5 5.5h3.5M6.25 5.5h3.5M11 5.5h3.5" /></svg>,
  // T-4259: names in a list, with the text cursor
  rename: () => <svg viewBox="0 0 16 16"><path d="M1.5 4.5h6M1.5 8h6M1.5 11.5h6M12 2.5v11M10.5 2.5h3M10.5 13.5h3" /></svg>,
  // two parallel tracks with an express pair added beside them
  arrowUp: () => <svg viewBox="0 0 16 16"><path d="M8 14V2.5M3.5 7 8 2.5 12.5 7" /></svg>,
  arrowDown: () => <svg viewBox="0 0 16 16"><path d="M8 2v11.5M3.5 9 8 13.5 12.5 9" /></svg>,
  // speedometer: 240-degree dial open at the bottom, three ticks, needle upper-right and solid hub
  speedLimit: () => <svg viewBox="0 0 16 16"><path d="M2.8 12a6 6 0 1110.4 0M2 9h1.6M8 3v1.6M14 9h-1.6M8 9l3.3-3.3" /><circle class="solid" cx="8" cy="9" r="1.2" /></svg>,
  // T-2951: track with a square point on it, and a plus
  addPoint: () => <svg viewBox="0 0 16 16"><path d="M1.5 13.5l4.5-3M10 10.5l4.5 3M12 1.5v5M9.5 4h5" /><rect x="6" y="8.5" width="4" height="4" /></svg>,
  // T-5143: a waypoint dot on a track with a plus
  waypoint: () => <svg viewBox="0 0 16 16"><path d="M1.5 11.5h4M10.5 11.5h4M8 2v5M5.5 4.5h5" /><circle class="solid" cx="8" cy="11.5" r="2.2" /></svg>,
  tram: () => <svg class="mode" viewBox="0 0 20 20">
    <rect x="4.75" y="5.25" width="10.5" height="10" rx="2.5" />
    <path d="M4.75 9.75h10.5M7.25 5.25v-3h5.5v3M7.5 15.5L6.25 17.25M12.5 15.5L13.75 17.25" />
    <circle class="solid" stroke="none" cx="7.5" cy="12.5" r="1.6" />
    <circle class="solid" stroke="none" cx="12.5" cy="12.5" r="1.6" />
  </svg>,
  train: () => <svg class="mode" viewBox="0 0 20 20">
    <rect x="3.75" y="2.75" width="12.5" height="11" rx="3" />
    <path d="M3.75 8.25h12.5M7.25 14L5 17.25M12.75 14L15 17.25" />
    <circle class="solid" stroke="none" cx="7" cy="11" r="1.4" />
    <circle class="solid" stroke="none" cx="13" cy="11" r="1.4" />
  </svg>,
  metro: () => <svg class="mode" viewBox="0 0 20 20">
    <path d="M2.25 17.25V10a7.75 7.75 0 0 1 15.5 0v7.25" />
    <rect x="6.25" y="6.75" width="7.5" height="7" rx="1.75" />
    <path d="M6.25 10.25h7.5M8 14l-1 3.25M12 14l1 3.25" />
  </svg>,
  intercity: () => <svg class="mode" viewBox="0 0 20 20">
    <rect x="1.75" y="4.75" width="16.5" height="7" rx="1.75" />
    <path d="M1.75 14.75h16.5" />
    <path class="solid" stroke="none" d="M4 6.5h3V9H4zM8 6.5h4V9H8zM13 6.5h3V9h-3zM3 12.25h2v.8a1 1 0 0 1-2 0zM6 12.25h2v.8a1 1 0 0 1-2 0zM12 12.25h2v.8a1 1 0 0 1-2 0zM15 12.25h2v.8a1 1 0 0 1-2 0z" />
  </svg>,
  rubberTyred: () => <svg class="mode" viewBox="0 0 20 20">
    <circle cx="10" cy="10" r="6.75" stroke-width="2.5" />
    <circle class="solid" stroke="none" cx="10" cy="10" r="2.1" />
    <path d="M10 10V4M10 10l5.7-1.85M10 10l3.5 4.85M10 10l-3.5 4.85M10 10L4.3 8.15" />
  </svg>,
  monorail: () => <svg class="mode" viewBox="0 0 20 20">
    <rect x="4.75" y="2.25" width="10.5" height="9.5" rx="2.75" />
    <path d="M4.75 5.75h10.5M8.25 12v6M11.75 12v6M6 18.25h8" />
    <circle class="solid" stroke="none" cx="7.5" cy="8.5" r="1.65" />
    <circle class="solid" stroke="none" cx="12.5" cy="8.5" r="1.65" />
  </svg>,
  highSpeed: () => <svg class="mode" viewBox="0 0 20 20">
    <path d="M1.75 13.75h10.9c3.1 0 5.1-.8 5.1-2 0-1.65-3.8-4.6-8.35-5H1.75zM1.75 16.75h16.5" />
    <path class="solid" d="M11.25 7.15l1.9 3.1h3.35c-1.3-1.3-3-2.4-5.25-3.1z" />
  </svg>,
  maglev: () => <svg class="mode" viewBox="0 0 20 20">
    <path d="M1.75 10.75h10.9c3.1 0 5.1-.8 5.1-2 0-1.65-3.8-4.6-8.35-5H1.75zM2.75 13.25h2.5M8.75 13.25h2.5M14.75 13.25h2.5M1.75 15.75h16.5" />
    <path class="solid" d="M11.25 4.15l1.9 3.1h3.35c-1.3-1.3-3-2.4-5.25-3.1z" />
  </svg>,
  bus: () => <svg class="mode" viewBox="0 0 20 20">
    <rect x="3.75" y="2.75" width="12.5" height="11.5" rx="2.5" />
    <path d="M3.75 8.25h12.5M6.75 14.5v1.75M13.25 14.5v1.75" />
    <circle class="solid" stroke="none" cx="7" cy="11.5" r="1.5" />
    <circle class="solid" stroke="none" cx="13" cy="11.5" r="1.5" />
  </svg>,
  // from the side, the bending middle between its two sections
  articulatedBus: () => <svg class="mode" viewBox="0 0 20 20">
    <rect x="1.25" y="5.25" width="7.25" height="8.5" rx="1.5" />
    <rect x="11.5" y="5.25" width="7.25" height="8.5" rx="1.5" />
    <path d="M1.25 9.25h7.25M11.5 9.25h7.25M8.5 7.25h3M8.5 9.25h3M8.5 11.5h3" />
    <circle class="solid" stroke="none" cx="5" cy="14.5" r="1.7" />
    <circle class="solid" stroke="none" cx="15" cy="14.5" r="1.7" />
  </svg>,
  doubleDeckerBus: () => <svg class="mode" viewBox="0 0 20 20">
    <rect x="4.25" y="1.25" width="11.5" height="15" rx="2.25" />
    <path d="M4.25 5.75h11.5M4.25 8h11.5M4.25 11.5h11.5M6.75 16.5v1.75M13.25 16.5v1.75" />
    <circle class="solid" stroke="none" cx="7.25" cy="13.9" r="1.2" />
    <circle class="solid" stroke="none" cx="12.75" cy="13.9" r="1.2" />
  </svg>,
  brt: () => <svg class="mode" viewBox="0 0 20 20">
    <path d="M3.75 2.75v14.5M16.25 2.75v14.5M10 2.75v2.5M10 8.75v2.5M10 14.75v2.5" />
  </svg>,
  cable: () => <svg class="mode" viewBox="0 0 20 20">
    <path d="M1.75 6.4l16.5-4.7M10 4.1v4.65M5.9 8.75h8.2l1.65 4v1.75a2 2 0 0 1-2 2h-7.5a2 2 0 0 1-2-2v-1.75zM4.25 12.75h11.5M10 8.75v4" />
  </svg>,
  ferry: () => <svg class="mode" viewBox="0 0 20 20">
    <path d="M3.25 10.25h13.5l-2.25 3.5h-9zM6.25 10.25v-3h6.5l1.25 3M8.75 7.25v-2.5" />
    <path d="M2 16.75c1.3-.9 2.6-.9 4 0s2.6.9 4 0 2.6-.9 4 0 2.6.9 4 0" />
  </svg>,
  // T-2565: three rows of waves, the diagram's water switch
  waves: () => <svg viewBox="0 0 16 16"><path d="M1.5 4.8c1.1-.7 2.1-.7 3.2 0s2.1.7 3.3 0 2.1-.7 3.2 0 2.1.7 3.3 0M1.5 8.5c1.1-.7 2.1-.7 3.2 0s2.1.7 3.3 0 2.1-.7 3.2 0 2.1.7 3.3 0M1.5 12.2c1.1-.7 2.1-.7 3.2 0s2.1.7 3.3 0 2.1-.7 3.2 0 2.1.7 3.3 0" /></svg>,
  bin: () => <svg viewBox="0 0 16 16"><path d="M2.5 4.5h11M6.5 4.5V2.5h3v2M4 4.5l.8 9h6.4l.8-9M6.8 7v4M9.2 7v4" /></svg>,
  // the blueprint selection tool (a dashed box), and switching the selection off or on
  marquee: () => <svg viewBox="0 0 16 16"><path d="M2.5 5.5v-3h3M10.5 2.5h3v3M13.5 10.5v3h-3M5.5 13.5h-3v-3M7 7l5 2-2 .8L9 12z" /></svg>,
  switchOff: () => <svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="5.5" /><path d="M4.1 11.9l7.8-7.8" /></svg>,
  switchOn: () => <svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="5.5" /><path d="M5.3 8.3l1.8 1.8 3.6-3.9" /></svg>,
  // the dock's tabs and the save button
  // Build's wrench (T-2415: a claw hammer is not a train-building tool)
  wrench: () => <svg viewBox="0 0 16 16"><path d="M13.2 4.6a3.3 3.3 0 01-4.4 3.6L3.9 13.1a1.3 1.3 0 01-1.9-1.9l4.9-4.9a3.3 3.3 0 013.6-4.4L8.6 4l.5 2.4 2.4.5z" /></svg>,
  route: () => <svg viewBox="0 0 16 16"><path d="M2.5 12.5l4-6 4 3 3-6.5" /><circle class="solid" cx="2.5" cy="12.5" r="1.5" /><circle class="solid" cx="6.5" cy="6.5" r="1.5" /><circle class="solid" cx="10.5" cy="9.5" r="1.5" /><circle class="solid" cx="13.5" cy="3" r="1.5" /></svg>,
  shop: () => <svg viewBox="0 0 16 16"><path d="M3.5 2.5h9l1 4h-11zM2.5 6.5a1.83 1.83 0 003.67 0 1.83 1.83 0 003.66 0 1.83 1.83 0 003.67 0M3.5 9v4.5h9V9M6.5 13.5v-3h3v3" /></svg>,
  // a platform under its canopy, the track beside it
  building: () => <svg viewBox="0 0 16 16"><path d="M1.5 5.5h13l-2-3h-9zM4 5.5v5M12 5.5v5M1.5 10.5h13M1.5 13.5h13" /></svg>,
  money: () => <svg viewBox="0 0 16 16"><rect x="1.5" y="3.5" width="10" height="6.5" /><circle cx="6.5" cy="6.75" r="1.4" /><circle class="bg" cx="11.5" cy="11.5" r="3" /><circle cx="11.5" cy="11.5" r="1.2" /></svg>,
  save: () => <svg viewBox="0 0 16 16"><path d="M2.5 2.5h9l2 2v9h-11zM5 2.5v3.5h5v-3.5M4.5 13.5v-4.5h7v4.5" /></svg>,
  // copying a line's schedule and pasting it on another (T-1293)
  copy: () => <svg viewBox="0 0 16 16"><rect x="5.5" y="5.5" width="8" height="8" rx="1" /><path d="M10.5 3.5v-1h-8v8h1" /></svg>,
  // copying picked track into another save: smaller save disk bottom-right with an arrow entering from top-left
  copyToSave: () => <svg viewBox="0 0 16 16"><path d="M8 5.5h4.7l1.8 1.8v7.2h-9V8M8.5 5.5v2.8h3.5V5.5M7.5 14.5v-3.5h5v3.5M1.5 1.5L7 7M4 7h3V4" /></svg>,
  // T-2603: the timetable chart, three train runs crossing between two stations
  marey: () => <svg viewBox="0 0 16 16"><path d="M1.5 2.5h13M1.5 13.5h13M2 13.5l4-11M7.5 2.5l4 11M10 13.5l4-11" /></svg>,
  // T-3346: the schedule panel, a station timetable's hour column and rows
  timetable: () => <svg viewBox="0 0 16 16"><rect x="2.5" y="2.5" width="11" height="11" rx="1" /><path d="M2.5 5.5h11M5.5 5.5v8M7.5 8h4M7.5 10.5h3" /></svg>,
  // T-3456: line crowding and upgrades panel, three segment load bars on a baseline
  crowding: () => <svg viewBox="0 0 16 16"><path d="M1.5 13.5h13" /><rect x="2.5" y="7.5" width="2.5" height="6" rx=".5" /><rect x="6.75" y="3.5" width="2.5" height="10" rx=".5" /><rect x="11" y="5.5" width="2.5" height="8" rx=".5" /></svg>,
  // T-5144, T-5221: period-of-day icons (sun over hill, sun, sun over flat water, evening crescent, night crescent)
  periodMorning: () => <svg viewBox="0 0 16 16"><path d="M1.5 14Q8 9.2 14.5 14M4.2 12.4a4.4 4.4 0 117.6 0M8 1.8v1.6M2.5 4.8l1.1 1.1M13.5 4.8l-1.1 1.1" /></svg>,
  periodMidday: () => <svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="3" /><path d="M8 1.6v1.4M8 13v1.4M1.6 8H3M13 8h1.4M3.5 3.5l1 1M12.5 3.5l-1 1M3.5 12.5l1-1M12.5 12.5l-1-1" /></svg>,
  periodEveningPeak: () => <svg viewBox="0 0 16 16"><path d="M1.5 11h13M4.5 13.6h7M3.6 11a4.4 4.4 0 018.8 0M8 2.4v1.6M2.6 5.6l1.1 1.1M13.4 5.6l-1.1 1.1" /></svg>,
  periodEvening: () => <svg viewBox="0 0 16 16"><path d="M9.6 3a3.6 3.6 0 103.1 5.5A3 3 0 019.6 3zM2 12.8h12" /></svg>,
  periodNight: () => <svg viewBox="0 0 16 16"><path d="M8.4 2.7a5.1 5.1 0 104.3 7.8A4.3 4.3 0 018.4 2.7z" /></svg>,
  // the Lines and Stations tabs' scope toggle (the viewed place, the whole world)
  calendar: () => <svg viewBox="0 0 16 16"><rect x="2.5" y="3.5" width="11" height="11.5" rx="1" /><path d="M2.5 6.5h11M5.5 2v3M10.5 2v3" /></svg>,
  // a long holiday's going-out and coming-back days (T-1373), the sky's arrows: out to the right
  goOut: () => <svg class="rtl-flip" viewBox="0 0 16 16"><path d="M2.5 8h10M9 4.5L12.5 8 9 11.5" /></svg>,
  chevron: () => <svg class="rtl-chevron" viewBox="0 0 16 16"><path d="M6 3.5L10.5 8 6 12.5" /></svg>,
  leaveGroup: () => <svg class="rtl-flip" viewBox="0 0 16 16"><rect x="1.5" y="2.5" width="8" height="11" rx="1" /><path d="M6.5 8h8M12 5.5L14.5 8 12 10.5" /></svg>,
  // T-4411: collapse a station's line groups into one pill per group
  collapseGroups: () => <svg viewBox="0 0 16 16"><rect x="1.5" y="4.5" width="13" height="7" rx="3.5" /><circle class="solid" cx="5.5" cy="8" r="1.1" /><circle class="solid" cx="10.5" cy="8" r="1.1" /></svg>,
  goBack: () => <svg class="rtl-flip" viewBox="0 0 16 16"><path d="M13.5 8h-10M7 4.5L3.5 8 7 11.5" /></svg>,
  pin: () =><svg viewBox="0 0 16 16"><path d="M8 14.5s4.5-4.2 4.5-7.6a4.5 4.5 0 00-9 0c0 3.4 4.5 7.6 4.5 7.6z" /><circle cx="8" cy="6.8" r="1.6" /></svg>,
  globe: () => <svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="6" /><path d="M2 8h12M8 2c-2.2 2-2.2 10 0 12M8 2c2.2 2 2.2 10 0 12" /></svg>,
  // how commuters reach a station: on foot, or by a ride (car, bus, bike or lift)
  walk: () => <svg viewBox="0 0 16 16"><circle cx="9.5" cy="2.8" r="1.3" /><path d="M9.5 5.2l-1.8 3 2.3 2.3v3.7M7.7 8.2L5.3 9.4M9.6 6.4l2.4 1.8M7.7 8.2L6.2 14" /></svg>,
  ride: () => <svg viewBox="0 0 16 16"><path d="M1.8 11.2V8.4l1.6-3.4h9.2l1.6 3.4v2.8zM1.8 8.4h12.4" /><circle cx="4.8" cy="11.4" r="1.3" class="bg" /><circle cx="11.2" cy="11.4" r="1.3" class="bg" /></svg>,
  // an alert's mark, a circled exclamation point, coloured by its severity
  alert: () => <svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="6.2" /><path d="M8 4.6v3.2" /><circle class="solid" stroke="none" cx="8" cy="11.1" r="1.4" /></svg>,
  // the Cities tab, a skyline
  cities: () => <svg viewBox="0 0 16 16"><path d="M1.5 14h13M3 14V7h3.5v7M6.5 14V2.5h3.5V14M10 14V8h3v6" /></svg>,
  citiesOff: () => <svg viewBox="0 0 16 16"><path d="M1.5 14h13M3 14V7h3.5v7M6.5 14V2.5h3.5V14M10 14V8h3v6M1.5 1.5l13 13" /></svg>,
  // T-2395: the game's home, filled where it is this place
  home: () => <svg viewBox="0 0 16 16"><path d="M2 7.5L8 2l6 5.5M3.8 6v7.8h3V9.8h2.4v4h3V6" /></svg>,
  homeOn: () => <svg viewBox="0 0 16 16"><path class="solid" d="M8 2L2 7.5h1.8v6.3h3V9.8h2.4v4h3V7.5H14z" /></svg>,
  // a city's star in the Cities list
  star: () => <svg viewBox="0 0 16 16"><path class="solid" d="M8 1.5l1.9 4.1 4.5.5-3.4 3 1 4.4L8 11.3l-4 2.2 1-4.4-3.4-3 4.5-.5z" /></svg>,
  // the account (head and shoulders) and the leaderboards
  // T-988: a game on the account, and one only in this browser
  cloud: () => <svg viewBox="0 0 16 16"><path d="M4.6 12.5h7a2.6 2.6 0 00.3-5.2 3.9 3.9 0 00-7.5-.9 2.9 2.9 0 00.2 6.1z" /></svg>,
  cloudOff: () => <svg viewBox="0 0 16 16"><path d="M4.6 12.5h7a2.6 2.6 0 00.3-5.2 3.9 3.9 0 00-7.5-.9 2.9 2.9 0 00.2 6.1zM2.5 2.5l11 11" /></svg>,
  download: () => <svg viewBox="0 0 16 16"><path d="M8 2.5v7.5M4.8 7l3.2 3.2L11.2 7M2.5 11v2.5h11V11" /></svg>,
  history: () => <svg viewBox="0 0 16 16"><path d="M2.9 9.2a5.2 5.2 0 1 0 .9-4.6M3 2.5v2.6h2.6M8 5.2V8.3l2.1 1.4" /></svg>,
  person: () => <svg viewBox="0 0 16 16"><circle cx="8" cy="5.2" r="2.9" /><path d="M2.4 14.2c.6-3 2.9-4.6 5.6-4.6s5 1.6 5.6 4.6" /></svg>,
  /** what else can be done with a friend */
  dots: () => <svg viewBox="0 0 16 16"><circle class="solid" stroke="none" cx="8" cy="3" r="1.5" /><circle class="solid" stroke="none" cx="8" cy="8" r="1.5" /><circle class="solid" stroke="none" cx="8" cy="13" r="1.5" /></svg>,
  // T-2124: the achievements, a medal on its ribbon
  medal: () => <svg viewBox="0 0 16 16"><path d="M4.5 1.5h7L9.3 6.6M4.5 1.5l2.2 5.1" /><circle cx="8" cy="10.3" r="3.9" /><circle class="solid" cx="8" cy="10.3" r="1.4" /></svg>,
  trophy: () => <svg viewBox="0 0 16 16"><path d="M4.5 2.5h7v3.5a3.5 3.5 0 01-7 0zM4.5 3.8H2.5c0 2 .8 3.2 2.3 3.4M11.5 3.8h2c0 2-.8 3.2-2.3 3.4M8 9.5v2.5M5.5 13.5h5" /></svg>,
  /** T-5138: share a game with friends */
  personPlus: () => <svg viewBox="0 0 16 16"><circle cx="6" cy="5.4" r="2.4" /><path d="M1.5 13.5c.4-2.7 2.2-4.2 4.5-4.2s4.1 1.5 4.5 4.2M12.5 4v4M10.5 6h4" /></svg>,
  people: () => <svg viewBox="0 0 16 16"><circle cx="5.8" cy="5.4" r="2.4" /><path d="M1.5 13.5c.4-2.7 2.1-4.2 4.3-4.2s3.9 1.5 4.3 4.2M10.4 3.2a2.4 2.4 0 010 4.4M11.9 9.6c1.4.6 2.3 1.9 2.6 3.9" /></svg>,
  share: () => <svg viewBox="0 0 16 16"><path d="M8 10V2.5M4.8 5.5L8 2.3l3.2 3.2M3 8.5v5h10v-5" /></svg>,
  // T-3115: a share's link, two links of a chain
  link: () => <svg viewBox="0 0 16 16"><path d="M6.4 9.6l3.2-3.2M7.2 4.8l1.3-1.3a2.6 2.6 0 013.7 3.7l-1.3 1.3M8.8 11.2l-1.3 1.3a2.6 2.6 0 01-3.7-3.7l1.3-1.3" /></svg>,
  heart: () => <svg viewBox="0 0 16 16"><path d="M8 13.8S2 10.3 2 6.1A3.1 3.1 0 018 5a3.1 3.1 0 016 1.1c0 4.2-6 7.7-6 7.7z" /></svg>,
  // T-4005: a bookmark; filled by `.cm-bm.on` in community.css
  bookmark: () => <svg viewBox="0 0 16 16"><path d="M4 2.5h8v11L8 10.5l-4 3z" /></svg>,
  flag: () => <svg viewBox="0 0 16 16"><path d="M3.5 14.5v-12M3.5 2.5h9l-2 3 2 3h-9" /></svg>,
  // T-3466: the changelog's areas without an icon of their own: a folded map (map and schematic), a bug (a fix that
  // fits no area), a computer (performance)
  foldMap: () => <svg viewBox="0 0 16 16"><path d="M1.5 4l4-1.5 5 2 4-1.5v9.5l-4 1.5-5-2-4 1.5zM5.5 2.5V12M10.5 4.5V14" /></svg>,
  /** T-5139: line bullets toggle on the network diagram (a circled 1) */
  bullets: () => <svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="6.2" /><path d="M8 5v6M6.7 6.3L8 5" /></svg>,
  /** T-3947: bus-layout toggle on the network diagram (a compact bus with a redraw arrow) */
  busLayout: () => <svg viewBox="0 0 16 16"><rect x="1.5" y="4.5" width="7.5" height="7.5" rx="1.6" /><path d="M1.5 8h7.5M3.3 12v1.6M7.2 12v1.6" /><circle class="solid" cx="3.3" cy="10" r=".6" /><circle class="solid" cx="7.2" cy="10" r=".6" /><path d="M11 3.2a4.6 4.6 0 0 1 2.4 8.2M12 11.4h2v-2" /></svg>,
  bug: () => <svg viewBox="0 0 16 16"><path d="M6.2 4.8a1.8 1.8 0 013.6 0" /><rect x="4.8" y="4.8" width="6.4" height="9.2" rx="3.2" /><path d="M8 7.6V14M4.8 8.6H2.4M4.8 11.6l-2.2 1.5M11.2 8.6h2.4M11.2 11.6l2.2 1.5M5.3 6.3L3.4 4.6M10.7 6.3l1.9-1.7" /></svg>,
  computer: () => <svg viewBox="0 0 16 16"><rect class="screen" x="1.5" y="2.5" width="13" height="8.5" rx="1" /><path d="M8 11v2.5M5 13.8h6" /></svg>,
  puzzle: () => <svg viewBox="0 0 16 16"><path d="M2.5 4H5a2 2 0 1 1 3.5 0H11q1 0 1 1v2.5a2 2 0 1 1 0 3.5v2.5q0 1-1 1H8.5a2 2 0 1 0-3.5 0H2.5q-1 0-1-1V11a2 2 0 1 0 0-3.5V5q0-1 1-1Z" /></svg>,
  gear: () => (
    <svg viewBox="0 0 16 16">
      <path d="M6.83 3.14L7.09 1.26L8.91 1.26L9.17 3.14L10.61 3.74L12.13 2.59L13.41 3.87L12.26 5.39L12.86 6.83L14.74 7.09L14.74 8.91L12.86 9.17L12.26 10.61L13.41 12.13L12.13 13.41L10.61 12.26L9.17 12.86L8.91 14.74L7.09 14.74L6.83 12.86L5.39 12.26L3.87 13.41L2.59 12.13L3.74 10.61L3.14 9.17L1.26 8.91L1.26 7.09L3.14 6.83L3.74 5.39L2.59 3.87L3.87 2.59L5.39 3.74z" />
      <circle cx="8" cy="8" r="2.2" />
    </svg>
  ),
};
