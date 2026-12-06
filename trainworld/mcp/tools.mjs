// T-5152: MCP tool schemas and dispatcher for outside agent play.
// Every tool maps strictly to safe player-level actions (`act.*`), player-visible reads (`see.*`),
// TopBar clock controls, or screenshots. Internal `g.state`, raw page evaluation, sign-in,
// server writes, and arbitrary filesystem reads are never exposed.

import { SAFE_NAME_RE } from './guards.mjs';

const LNG_LAT_SCHEMA = {
  type: 'array',
  items: { type: 'number' },
  minItems: 2,
  maxItems: 2,
  description: '[longitude, latitude] coordinate pair in WGS84 degrees.',
};

const SAFE_NAME_SCHEMA = { type: 'string', pattern: SAFE_NAME_RE.source, minLength: 1, maxLength: 64 };

export const TOOLS = [
  // ---- Game & session ----
  {
    name: 'list_cities',
    needsGame: false,
    description: 'List playable cities and zones with their id, name, country, realm, and starting [lng, lat] center/zoom.',
    inputSchema: {
      type: 'object',
      properties: {
        search: { type: 'string', description: 'Case-insensitive substring filter on city id or name.' },
        country: { type: 'string', description: 'ISO 3166 alpha-2 country code filter (e.g. "US", "JP", "GB").' },
        kind: { type: 'string', enum: ['city', 'zone'], description: 'Filter by city or non-city zone.' },
        limit: { type: 'integer', minimum: 1, maximum: 200, description: 'Max results to return (default 50).' },
      },
      additionalProperties: false,
    },
    run: (s, a) => s.listCities(a),
  },
  {
    name: 'new_game',
    needsGame: false,
    description: 'Open a fresh headless trainsworld game in a city (?new=1, throwaway profile, no autosave slot or account).',
    inputSchema: {
      type: 'object',
      properties: {
        city: { type: 'string', description: 'City id from list_cities (default "nyc").' },
        mode: { type: 'string', enum: ['normal', 'sandbox'], description: 'Game mode (default "normal").' },
        paused: { type: 'boolean', description: 'Start paused (default true).' },
        size: {
          type: 'array',
          items: { type: 'integer' },
          minItems: 2,
          maxItems: 2,
          description: 'Viewport [width, height] in pixels (default [1400, 900]).',
        },
        touch: { type: 'boolean', description: 'Use touch input mode instead of mouse (default false).' },
        save: { type: 'string', description: 'Optional .save file path (only allowed if operator passed --allow-save).' },
      },
      additionalProperties: false,
    },
    run: (s, a) => s.newGame(a),
  },
  {
    name: 'close_game',
    needsGame: false,
    description: 'Close the active game tab and release its CPU core claim.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    run: (s) => s.closeGame(),
  },

  // ---- Camera & navigation ----
  {
    name: 'camera',
    description: 'Move the map camera to [lng, lat] and zoom level, then wait for the map to settle.',
    inputSchema: {
      type: 'object',
      properties: {
        lngLat: LNG_LAT_SCHEMA,
        zoom: { type: 'number', minimum: 1, maximum: 20, description: 'Map zoom level (e.g. 13-17 for building).' },
        bearing: { type: 'number', description: 'Optional map bearing in degrees.' },
        pitch: { type: 'number', minimum: 0, maximum: 60, description: 'Optional map pitch in degrees.' },
      },
      required: ['lngLat'],
      additionalProperties: false,
    },
    run: (s, a) => s.camera(a),
  },
  {
    name: 'open_tab',
    description: 'Switch the left dock tab (build, lines, stations, money, cities, settings).',
    inputSchema: {
      type: 'object',
      properties: {
        tab: { type: 'string', enum: ['build', 'lines', 'stations', 'money', 'cities', 'settings'] },
      },
      required: ['tab'],
      additionalProperties: false,
    },
    run: (s, a) => s.openTab(a),
  },

  // ---- Building & 0.5 track-rework tools ----
  {
    name: 'pick_tool',
    description: 'Select a build tool (track, station, delete, select) and configure its toolbar switches and steppers.',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', enum: ['track', 'station', 'delete', 'select'] },
        type: { type: 'string', enum: ['regular', 'hsr', 'tram', 'busway'], description: 'Track type (track tool).' },
        tracks: { type: 'integer', minimum: 1, maximum: 16, description: 'Number of tracks (1-16 for track tool, 2-16 for station tool).' },
        level: { type: 'integer', minimum: -5, maximum: 5, description: 'Elevation level (track tool).' },
        spacing: { type: 'number', description: 'Track spacing in meters (track tool, opens Advanced).' },
        targetSpeed: { type: 'number', description: 'Target max speed (track tool, opens Advanced).' },
        flyoverSpeed: { type: 'number', description: 'Flyover target max speed (track tool, opens Advanced).' },
        advanced: { type: 'boolean', description: 'Open or close Advanced track options.' },
        snap: {
          type: 'object',
          properties: {
            streets: { type: 'boolean' },
            real: { type: 'boolean' },
            roads: { type: 'boolean' },
            beside: { type: 'boolean' },
          },
          additionalProperties: false,
          description: 'Track snap toggles.',
        },
        keepPlacing: { type: 'boolean', description: 'Keep placing track toggle.' },
        ramp: { type: 'boolean', description: 'Ramp over crossed track toggle.' },
        kind: { type: 'string', enum: ['auto', 'rail', 'tram', 'bus', 'port'], description: 'Station kind (station tool).' },
        template: { type: 'string', enum: ['side', 'island', 'single', 'draw'], description: 'Station platform template (station tool).' },
        lengthSteps: { type: 'integer', minimum: -10, maximum: 10, description: 'Step station length up (+) or down (-).' },
        mode: { type: 'string', enum: ['blueprint', 'track', 'demand', 'all', 'one'], description: 'Select mode (blueprint|track|demand) or delete mode (all|one).' },
      },
      required: ['name'],
      additionalProperties: false,
    },
    run: (s, a) => s.pickTool(a),
  },
  {
    name: 'draw_track',
    description: 'Draw track through a sequence of [lng, lat] points using the currently selected track tool.',
    inputSchema: {
      type: 'object',
      properties: {
        points: {
          type: 'array',
          items: LNG_LAT_SCHEMA,
          minItems: 2,
          maxItems: 25,
          description: 'Ordered [lng, lat] points to draw track through.',
        },
        settleMs: { type: 'integer', minimum: 0, maximum: 2000, description: 'Rest ms after each preview settles (default 400).' },
      },
      required: ['points'],
      additionalProperties: false,
    },
    run: (s, a) => s.drawTrack(a),
  },
  {
    name: 'draw_crossover',
    description: 'Draw a 2-click single-track crossover between two [lng, lat] points on parallel tracks.',
    inputSchema: {
      type: 'object',
      properties: {
        from: LNG_LAT_SCHEMA,
        to: LNG_LAT_SCHEMA,
      },
      required: ['from', 'to'],
      additionalProperties: false,
    },
    run: (s, a) => s.drawCrossover(a),
  },
  {
    name: 'place_station',
    description: 'Place a station at [lng, lat] using the station tool.',
    inputSchema: {
      type: 'object',
      properties: {
        point: LNG_LAT_SCHEMA,
      },
      required: ['point'],
      additionalProperties: false,
    },
    run: (s, a) => s.placeStation(a),
  },
  {
    name: 'construct',
    description: 'Click "Construct blueprints" in the Build tab and wait until construction finishes.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    run: (s) => s.construct(),
  },
  {
    name: 'pick_track',
    description: 'Click track at [lng, lat] to open the blueprint/track selection bar. Keeps the Select tool in hand and its mode (Track only picks track under a line); any other tool is dropped first.',
    inputSchema: {
      type: 'object',
      properties: {
        point: LNG_LAT_SCHEMA,
        shift: { type: 'boolean', description: 'Hold Shift to extend selection.' },
        double: { type: 'boolean', description: 'Double-click.' },
        mode: { type: 'string', enum: ['blueprint', 'track', 'demand'], description: 'Optional Select tool mode.' },
        zoom: { type: 'number', minimum: 1, maximum: 20, description: 'Optional zoom level to move camera to first.' },
      },
      required: ['point'],
      additionalProperties: false,
    },
    run: (s, a) => s.pickTrack(a),
  },
  {
    name: 'pick_slot',
    description: 'Pick one track stroke (0-based from top) in the open selection bar TrackPicture.',
    inputSchema: {
      type: 'object',
      properties: {
        index: { type: 'integer', minimum: 0, maximum: 15 },
      },
      required: ['index'],
      additionalProperties: false,
    },
    run: (s, a) => s.pickSlot(a),
  },
  {
    name: 'add_track',
    description: 'Add a parallel track to the currently selected track piece via the selection bar.',
    inputSchema: {
      type: 'object',
      properties: {
        side: { type: 'string', enum: ['top', 'bottom'], description: 'Optional TrackPicture side (+) instead of default Add a track button.' },
      },
      additionalProperties: false,
    },
    run: (s, a) => s.addTrack(a),
  },
  {
    name: 'set_direction',
    description: 'Set or flip train direction on the currently selected track in the selection bar.',
    inputSchema: {
      type: 'object',
      properties: {
        mode: { type: 'string', enum: ['oneWay', 'twoWay', 'toggle', 'flip', 'reverse', 'auto'] },
      },
      required: ['mode'],
      additionalProperties: false,
    },
    run: (s, a) => s.setDirection(a),
  },
  {
    name: 'set_only_for',
    description: 'Restrict selected track to chosen line names ("Only for chosen lines"), or pass [] to allow all lines.',
    inputSchema: {
      type: 'object',
      properties: {
        lines: { type: 'array', items: { type: 'string' }, description: 'Line names to allow, or [] to clear.' },
      },
      required: ['lines'],
      additionalProperties: false,
    },
    run: (s, a) => s.setOnlyFor(a),
  },
  {
    name: 'make_tracks',
    description: 'Convert selected track to single (1) or double (2) track in the selection bar.',
    inputSchema: {
      type: 'object',
      properties: {
        tracks: { type: 'integer', enum: [1, 2] },
        rebuild: { type: 'boolean', description: 'Click Rebuild automatically on built track (default true).' },
      },
      required: ['tracks'],
      additionalProperties: false,
    },
    run: (s, a) => s.makeTracks(a),
  },
  {
    name: 'split_track',
    description: 'Split a track piece by double-clicking at [lng, lat] or clicking "Add point" in the selection bar.',
    inputSchema: {
      type: 'object',
      properties: {
        point: LNG_LAT_SCHEMA,
        viaButton: { type: 'boolean', description: 'Use the selection bar Add point button instead of double-clicking.' },
      },
      additionalProperties: false,
    },
    run: (s, a) => s.splitTrack(a),
  },
  {
    name: 'move_node',
    description: 'Drag a blueprint or selected built node/station from `from` to `to`, optionally confirming or discarding the move.',
    inputSchema: {
      type: 'object',
      properties: {
        from: LNG_LAT_SCHEMA,
        to: LNG_LAT_SCHEMA,
        selectFirst: { type: 'boolean', description: 'Click `from` to select before dragging.' },
        confirm: { type: 'string', enum: ['construct', 'discard'], description: 'Optional action after dragging.' },
      },
      required: ['from', 'to'],
      additionalProperties: false,
    },
    run: (s, a) => s.moveNode(a),
  },
  {
    name: 'platform_edge',
    description: 'Click or drag a platform edge in the open station inspector platform picture.',
    inputSchema: {
      type: 'object',
      properties: {
        slotIndex: { type: 'integer', minimum: 0, maximum: 32, description: '0-based slot index from read_station_details.' },
        dragToGap: { oneOf: [{ type: 'integer', minimum: 0 }, { type: 'string' }], description: 'Optional target gap index or data-gap name to drag across.' },
      },
      required: ['slotIndex'],
      additionalProperties: false,
    },
    run: (s, a) => s.platformEdge(a),
  },
  {
    name: 'station_upgrade',
    description: 'Toggle a station upgrade button in the open station panel (e.g. "Terminal", "Passing tracks", "Park and ride").',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', description: 'Visible aria-label of the upgrade.' },
        on: { type: 'boolean', description: 'Desired state (omit to toggle).' },
      },
      required: ['name'],
      additionalProperties: false,
    },
    run: (s, a) => s.stationUpgrade(a),
  },

  // ---- Lines & service ----
  {
    name: 'new_line',
    description: 'Create a new transit line by clicking stations at the given [lng, lat] stops.',
    inputSchema: {
      type: 'object',
      properties: {
        stops: {
          type: 'array',
          items: LNG_LAT_SCHEMA,
          minItems: 2,
          maxItems: 40,
          description: 'Ordered [lng, lat] points near each station stop.',
        },
        name: { type: 'string', description: 'Optional line name.' },
        zoom: { type: 'number', minimum: 12, maximum: 20, description: 'Camera zoom when clicking each stop (default 15).' },
      },
      required: ['stops'],
      additionalProperties: false,
    },
    run: (s, a) => s.newLine(a),
  },
  {
    name: 'open_line',
    description: 'Open a line inspector panel by its visible name from the Lines tab.',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string' },
      },
      required: ['name'],
      additionalProperties: false,
    },
    run: (s, a) => s.openLine(a),
  },
  {
    name: 'set_trains',
    description: 'Set train counts [high, medium, low] on the open line panel (or open `line` by name first).',
    inputSchema: {
      type: 'object',
      properties: {
        line: { type: 'string', description: 'Optional line name to open before setting trains.' },
        levels: {
          type: 'array',
          items: { oneOf: [{ type: 'integer', minimum: 0, maximum: 200 }, { type: 'null' }] },
          minItems: 1,
          maxItems: 5,
          description: 'Train counts by demand row, e.g. [4, 2, 2] (null leaves a row unchanged).',
        },
      },
      required: ['levels'],
      additionalProperties: false,
    },
    run: (s, a) => s.setTrains(a),
  },
  {
    name: 'edit_stops',
    description: 'Enter or exit stop-editing mode on the open line panel, and optionally toggle "Use exact stops".',
    inputSchema: {
      type: 'object',
      properties: {
        on: { type: 'boolean', description: 'True to enter Edit stops, false to Stop editing (default true).' },
        exact: { type: 'boolean', description: 'Optional: toggle "Use exact stops" on or off.' },
      },
      additionalProperties: false,
    },
    run: (s, a) => s.editStops(a),
  },
  {
    name: 'add_waypoint',
    description: 'Add a rail waypoint at [lng, lat] while editing stops on the open line panel.',
    inputSchema: {
      type: 'object',
      properties: {
        point: LNG_LAT_SCHEMA,
        afterStop: { type: 'string', description: 'Station name in exact-stops mode (optional).' },
        zoom: { type: 'number', minimum: 12, maximum: 20 },
      },
      required: ['point'],
      additionalProperties: false,
    },
    run: (s, a) => s.addWaypoint(a),
  },
  {
    name: 'remove_waypoint',
    description: 'Remove a rail waypoint by 0-based index in the open line panel.',
    inputSchema: {
      type: 'object',
      properties: {
        index: { type: 'integer', minimum: 0, description: '0-based waypoint index (default 0).' },
      },
      additionalProperties: false,
    },
    run: (s, a) => s.removeWaypoint(a),
  },
  {
    name: 'add_exact_stop',
    description: 'In exact-stops mode, add a stop at `stationAt` after `afterStop`.',
    inputSchema: {
      type: 'object',
      properties: {
        afterStop: { type: 'string', description: 'Name of the stop to insert after.' },
        stationAt: LNG_LAT_SCHEMA,
        zoom: { type: 'number', minimum: 12, maximum: 20 },
      },
      required: ['afterStop', 'stationAt'],
      additionalProperties: false,
    },
    run: (s, a) => s.addExactStop(a),
  },

  // ---- Direct player input (guarded) ----
  {
    name: 'select_at',
    description: 'Select whatever is on the map at [lng, lat] (station, line, train, track) and return the open panel. Drops the tool in hand first (plain selecting: a line drawn over track is picked before the track); to click with the Delete or Select tool, use press.',
    inputSchema: {
      type: 'object',
      properties: {
        point: LNG_LAT_SCHEMA,
      },
      required: ['point'],
      additionalProperties: false,
    },
    run: (s, a) => s.selectAt(a),
  },
  {
    name: 'hover',
    description: 'Move the pointer to [lng, lat] and return visible hover/snap feedback.',
    inputSchema: {
      type: 'object',
      properties: {
        point: LNG_LAT_SCHEMA,
      },
      required: ['point'],
      additionalProperties: false,
    },
    run: (s, a) => s.hover(a),
  },
  {
    name: 'press',
    description: 'Click or tap the map at [lng, lat] with the tool in hand (the Delete tool removes what its hover names).',
    inputSchema: {
      type: 'object',
      properties: {
        point: LNG_LAT_SCHEMA,
        shift: { type: 'boolean' },
        ctrl: { type: 'boolean' },
        double: { type: 'boolean' },
        button: { type: 'string', enum: ['left', 'right'] },
      },
      required: ['point'],
      additionalProperties: false,
    },
    run: (s, a) => s.press(a),
  },
  {
    name: 'click',
    description: 'Press a visible UI button or control by its label (account, save, share, leaderboard, and feedback controls are blocked).',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', description: 'Visible button text or aria-label.' },
        within: { type: 'string', description: 'Optional UI container (#dock, #inspector, #topbar, #tool-notes, .tool-bar, .blueprint-bar).' },
        role: { type: 'string', description: 'ARIA role (default "button").' },
        exact: { type: 'boolean', description: 'Exact name match (default true).' },
        nth: { type: 'integer', minimum: 0 },
        shift: { type: 'boolean' },
        ctrl: { type: 'boolean' },
      },
      required: ['name'],
      additionalProperties: false,
    },
    run: (s, a) => s.click(a),
  },
  {
    name: 'type_text',
    description: 'Type text into a visible input field by label and press Enter.',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string' },
        text: { type: 'string' },
        within: { type: 'string' },
        exact: { type: 'boolean' },
        nth: { type: 'integer', minimum: 0 },
      },
      required: ['name', 'text'],
      additionalProperties: false,
    },
    run: (s, a) => s.typeText(a),
  },
  {
    name: 'key',
    description: 'Press a keyboard key or shortcut (e.g. "Escape", "Enter", "Control+Z").',
    inputSchema: {
      type: 'object',
      properties: {
        combo: { type: 'string' },
      },
      required: ['combo'],
      additionalProperties: false,
    },
    run: (s, a) => s.key(a),
  },

  // ---- Clock & waiting ----
  {
    name: 'clock',
    description: 'Play, pause, or change game clock speed via the top bar controls, or read the current visible clock.',
    inputSchema: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: ['play', 'pause', 'status'], description: 'Start, pause, or just read the clock.' },
        speed: {
          oneOf: [
            { type: 'string', enum: ['slower', 'faster'] },
            { type: 'number', minimum: 0.01, maximum: 100 },
          ],
          description: 'Step speed slower/faster or step to a target multiple (e.g. 1, 4, 16, 64, 100).',
        },
      },
      additionalProperties: false,
    },
    run: (s, a) => s.setClock(a),
  },
  {
    name: 'wait_days',
    description: 'Wait for N in-game days to pass while the clock is running, then return visible clock, money, and status.',
    inputSchema: {
      type: 'object',
      properties: {
        days: { type: 'number', exclusiveMinimum: 0, maximum: 30, description: 'Number of in-game days to wait (e.g. 0.5, 1, 3).' },
        timeout_s: { type: 'number', minimum: 1, maximum: 170, description: 'Max real seconds to wait (default 120).' },
      },
      required: ['days'],
      additionalProperties: false,
    },
    run: (s, a) => s.waitDays(a),
  },
  {
    name: 'wait_demand',
    description: 'Wait until trip calculation finishes, then return visible status, money, and clock.',
    inputSchema: {
      type: 'object',
      properties: {
        timeout_s: { type: 'number', minimum: 1, maximum: 170, description: 'Max real seconds to wait (default 90).' },
      },
      additionalProperties: false,
    },
    run: (s, a) => s.waitDemand(a),
  },

  // ---- Player-visible reads (`see.*`) & screenshot ----
  {
    name: 'read_panel',
    description: 'Read the currently open inspector panel (title, subtitle, rows, tables, alerts, buttons, text).',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    run: (s) => s.readPanel(),
  },
  {
    name: 'read_line',
    description: 'Read the open line panel schedule table, stops with boardings, and red alerts.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    run: (s) => s.readLine(),
  },
  {
    name: 'read_money',
    description: 'Read the top bar cash figure and hover breakdown.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    run: (s) => s.readMoney(),
  },
  {
    name: 'read_status',
    description: 'Read visible demand/busy status, clock, money, tool notes/tags/modals, and session rate-limit counters.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    run: (s) => s.readStatus(),
  },
  {
    name: 'read_toolbar',
    description: 'Read the active build tool, switches, price estimate, and steppers.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    run: (s) => s.readToolbar(),
  },
  {
    name: 'read_selection_bar',
    description: 'Read the open blueprint/track selection bar (buttons, track picture slots, direction, purpose lines, rebuild).',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    run: (s) => s.readSelectionBar(),
  },
  {
    name: 'read_station_details',
    description: 'Read the open station panel, platform picture slots, and station upgrades.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    run: (s) => s.readStationDetails(),
  },
  {
    name: 'read_exact_stops',
    description: 'Read exact-stops toggle, stops list, and rail waypoints in the open line panel.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    run: (s) => s.readExactStops(),
  },
  {
    name: 'screenshot',
    description: 'Capture a PNG screenshot of the full viewport, a lon/lat box [[west, south], [east, north]], or a UI region. '
      + 'It is also kept as artifacts/trainworld/claude-play/shots/<name>.png for review (auto-named when name is omitted).',
    inputSchema: {
      type: 'object',
      properties: {
        name: { ...SAFE_NAME_SCHEMA, description: 'Optional file name for the kept PNG (no extension), e.g. "t5425-shot-03". Must be new.' },
        region: { type: 'string', enum: ['map', 'panel', 'dock', 'topbar', 'toolbar', 'blueprintBar'], description: 'Optional UI region to crop.' },
        box: {
          type: 'array',
          items: LNG_LAT_SCHEMA,
          minItems: 2,
          maxItems: 2,
          description: 'Optional [[west, south], [east, north]] lon/lat bounding box to crop.',
        },
        pad: { type: 'integer', minimum: 0, maximum: 200, description: 'Padding in pixels around box (default 20).' },
      },
      additionalProperties: false,
    },
    isImage: true,
    run: (s, a) => s.screenshot(a),
  },
  {
    name: 'export_save',
    description: 'Export the open game as a .save file through the game\'s own Download, kept as '
      + 'artifacts/trainworld/claude-play/saves/<name>.save. Returns { path, bytes }.',
    inputSchema: {
      type: 'object',
      properties: {
        name: { ...SAFE_NAME_SCHEMA, description: 'File name for the .save (no extension), e.g. "t5425-final". Must be new.' },
      },
      required: ['name'],
      additionalProperties: false,
    },
    run: (s, a) => s.exportSave(a),
  },
];

export const TOOL_MAP = new Map(TOOLS.map((t) => [t.name, t]));

/** Public MCP `tools/list` payload. */
export function listToolsPayload() {
  return {
    tools: TOOLS.map(({ name, description, inputSchema }) => ({ name, description, inputSchema })),
  };
}

/** Execute a named MCP tool on `session` with guard checks and structured MCP content output. */
export async function executeTool(session, name, args) {
  const tool = TOOL_MAP.get(name);
  if (!tool) {
    return {
      isError: true,
      content: [{ type: 'text', text: JSON.stringify({ error: `Unknown tool: ${name}` }) }],
    };
  }
  try {
    const data = await session.withGuard(
      () => tool.run(session, args ?? {}),
      { needsGame: tool.needsGame !== false },
    );
    if (tool.isImage && data?.base64) {
      return {
        content: [
          { type: 'image', data: data.base64, mimeType: data.mimeType || 'image/png' },
          { type: 'text', text: JSON.stringify({ ok: true, bytes: data.bytes, mimeType: data.mimeType || 'image/png', path: data.path }) },
        ],
      };
    }
    return {
      content: [{ type: 'text', text: JSON.stringify(data ?? null) }],
    };
  } catch (e) {
    return {
      isError: true,
      content: [{ type: 'text', text: JSON.stringify({ ok: false, error: String(e?.message ?? e) }) }],
    };
  }
}
