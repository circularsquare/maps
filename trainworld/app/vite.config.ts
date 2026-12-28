import { pageColours, UI_SCALE } from "./src/game/pageAppearance.ts";
import { bunnyTrain } from "./src/ui/bunnyTrain.ts";
import { copyFileSync, createReadStream, existsSync, linkSync, mkdirSync, readdirSync, readFileSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { execSync } from "node:child_process";
import type { IncomingMessage, ServerResponse } from "node:http";
import { pipeline } from "node:stream";
import { createHash } from "node:crypto";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";
import { safePath } from "../checks/static-serve.mjs";
import { maps } from "../checks/twpaths.mjs";
import { oneNear } from "./src/game/oneNear";
import { isRtl, LANGS } from "./src/i18n/intl";

const here = dirname(fileURLToPath(import.meta.url));
// TW_PACKS: a frozen copy instead (pipeline/freeze.py build, T-928)
const PACKS = process.env.TW_PACKS ? resolve(process.env.TW_PACKS) : resolve(here, "../data/packs");
/** The packs the game opens: the registry's cities (T-125), and its regional market. Pipeline output, gitignored. */
const registryFile = resolve(here, "src/game/registry.json");
const aliasesFile = resolve(here, "src/game/zone-aliases.json");
const REGISTRY = JSON.parse(readFileSync(registryFile, "utf8")) as { cities: { id: string }[] };
const CITIES = REGISTRY.cities.map((c) => c.id);
/** T-2901: the terrain classes of the world's land, one file per degree block (pipeline/world_terrain.py), at
 * `packs/terrain-world/`; TW_TERRAIN_WORLD: another copy. A build holds them as hard links (0.7 GB, 19k files), and
 * tools/deploy.py publishes them on their own, not with each release. */
const TERRAIN_WORLD = process.env.TW_TERRAIN_WORLD ? resolve(process.env.TW_TERRAIN_WORLD) : resolve(here, "../data/terrain-world-v2");
/** T-1285: the world's coarse water (pipeline/world_water.py), served at `packs/world.water`; TW_WORLD_WATER: another copy. */
const WORLD_WATER = process.env.TW_WORLD_WATER ? resolve(process.env.TW_WORLD_WATER) : resolve(here, "../data/terrain/world.water");
/** T-279: the market's routed drives (pipeline/market_drives.py), served at `packs/market-drives.bin`; TW_MARKET_DRIVES: another copy. */
const MARKET_DRIVES = process.env.TW_MARKET_DRIVES ? resolve(process.env.TW_MARKET_DRIVES) : join(PACKS, "market-drives.bin");
/** T-7520: the zones' detours the drives table indexes, a gzip block per zone, always from the table's own folder;
 * none while the table holds them itself. */
const MARKET_ZONES = join(dirname(MARKET_DRIVES), "market-zones.bin");
/** T-3958: TW_PACKS_REAL, the real network starts (`packs/real/<id>.save`) from another folder, served and built: a release's,
 * converted to its own format (pipeline/freeze.py build), or rebuilt ones tried before they replace data/packs/real. */
const PACKS_REAL = process.env.TW_PACKS_REAL ? resolve(process.env.TW_PACKS_REAL) : null;
/** TW_CHECK_BUILD, set only by `pipeline/freeze.py build --check`, names its out folder: that build compares figures
 * with an older freeze, so data lacking only what the map draws doesn't stop it. A build into any other folder still
 * stops, whatever its environment holds. */
const CHECK_OUT = process.env.TW_CHECK_BUILD ? resolve(process.env.TW_CHECK_BUILD) : null;

/** TW_LINK_PACKS=1 (snapbuild.cmd): a build holds the packs as hard links to the data files instead of copies, 6 GB in
 * 5 s instead of 35. Safe because every pipeline writer replaces a pack (a .part renamed over it), never rewrites it in
 * place (pipeline/freeze.py relies on the same rule); a copy where a link is refused (another volume). Never over an
 * existing file: it could be a link to the source, and copying onto that would truncate the data file. */
const LINK_PACKS = process.env.TW_LINK_PACKS === "1";
function put(src: string, dst: string): void {
  if (!LINK_PACKS) return copyFileSync(src, dst);
  try {
    if (existsSync(dst)) unlinkSync(dst);
    linkSync(src, dst);
  } catch (e) {
    if (existsSync(dst)) throw e;
    copyFileSync(src, dst);
  }
}

/** Every served data file goes through here: a bare `.pipe(res)` leaves the file open when the browser aborts, which
 * blocks the pipeline's rename over it (T-6190); pipeline() closes it on any end. The error is the abort itself. */
function sendFile(res: ServerResponse, file: string, range?: { start: number; end: number }): void {
  pipeline(createReadStream(file, range), res, () => {});
}
/** `file`, or the part of it a Range request asks for */
function sendRanged(req: IncomingMessage, res: ServerResponse, file: string): void {
  const size = statSync(file).size;
  // one range, `a-b`, `a-` or the last `-n` bytes; anything else gets the whole file, as serve.py answers it
  const range = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range?.trim() ?? "");
  res.setHeader("Accept-Ranges", "bytes");
  res.setHeader("Content-Type", file.endsWith(".geojson") ? "application/geo+json" : file.endsWith(".json") ? "application/json" : "application/octet-stream");
  if (range && (range[1] || range[2])) {
    const a = range[1] ? Number(range[1]) : Math.max(0, size - Number(range[2]));
    const b = range[1] && range[2] ? Math.min(Number(range[2]), size - 1) : size - 1;
    if (a > b) {
      res.statusCode = 416;
      res.setHeader("Content-Range", `bytes */${size}`);
      res.end();
      return;
    }
    res.statusCode = 206;
    res.setHeader("Content-Range", `bytes ${a}-${b}/${size}`);
    res.setHeader("Content-Length", b - a + 1);
    sendFile(res, file, { start: a, end: b });
  } else {
    res.setHeader("Content-Length", size);
    sendFile(res, file);
  }
}

/**
 * City packs at `packs/<city>.json`, `.bin`, `.boundary.geojson`, `.market.json` (T-377) and `.places.json` (the OSM place
 * list, pipeline/places.py, fetched only when search or station naming needs it) beside the page: served from
 * data/packs/ by the dev server and copied into dist/packs/ by a build. The clock worker reads the
 * water mask from it with a Range request, the demand workers the cells. `packs/outlines.json` (T-800) is the one file
 * shared by every zone.
 */
function packs(): Plugin {
  return {
    name: "trainworld-packs",
    configureServer(server) {
      server.middlewares.use("/packs/market-drives.bin", (_req, res) => {
        // missing, a 404: every drive in the market is then the rule's
        if (!existsSync(MARKET_DRIVES)) {
          res.statusCode = 404;
          res.end();
          return;
        }
        res.setHeader("Content-Type", "application/octet-stream");
        res.setHeader("Content-Length", statSync(MARKET_DRIVES).size);
        sendFile(res, MARKET_DRIVES);
      });
      server.middlewares.use("/packs/market-zones.bin", (req, res) => {
        if (existsSync(MARKET_ZONES)) return sendRanged(req, res, MARKET_ZONES);
        res.statusCode = 404;
        res.end();
      });
      if (PACKS_REAL) {
        server.middlewares.use("/packs/real", (req, res, next) => {
          const file = join(PACKS_REAL, (req.url ?? "").split("?")[0].replace(/^\/+/, ""));
          if (!file.startsWith(PACKS_REAL) || !existsSync(file)) return next();
          res.setHeader("Content-Type", "application/octet-stream");
          res.setHeader("Content-Length", statSync(file).size);
          sendFile(res, file);
        });
      }
      server.middlewares.use("/packs/terrain-world", (req, res) => {
        const file = join(TERRAIN_WORLD, (req.url ?? "").split("?")[0].replace(/^\/+/, ""));
        // never a 200 with the page for a file that is not there: the clock worker reads a failure as a failure
        if (!file.startsWith(TERRAIN_WORLD) || !existsSync(file) || !statSync(file).isFile()) {
          res.statusCode = 404;
          res.end();
          return;
        }
        res.setHeader("Content-Type", "application/octet-stream");
        res.setHeader("Content-Length", statSync(file).size);
        sendFile(res, file);
      });
      server.middlewares.use("/packs", (req, res, next) => {
        const file = join(PACKS, (req.url ?? "").split("?")[0].replace(/^\/+/, ""));
        if (!file.startsWith(PACKS) || !existsSync(file)) return next();
        sendRanged(req, res, file);
      });
      server.middlewares.use("/packs/world.water", (_req, res) => {
        // missing, a 404: the clock worker then leaves the sea outside the zones as land
        if (!existsSync(WORLD_WATER)) {
          res.statusCode = 404;
          res.end();
          return;
        }
        res.setHeader("Content-Type", "application/octet-stream");
        res.setHeader("Content-Length", statSync(WORLD_WATER).size);
        sendFile(res, WORLD_WATER);
      });
    },
    writeBundle(opts) {
      const dist = resolve(opts.dir ?? join(here, "dist"));
      const out = join(dist, "packs");
      mkdirSync(out, { recursive: true });
      for (const c of CITIES)
        for (const ext of [".json", ".bin", ".boundary.geojson", ".places.json", ".market.json"]) {
          const src = join(PACKS, c + ext);
          if (existsSync(src)) put(src, join(out, c + ext));
          else if (ext === ".places.json") this.warn(`place list missing: ${src} (build it with pipeline/places.py ${c})`);
          else if (ext === ".market.json") this.warn(`market pack missing: ${src} (build it with pipeline/market_zones.py ${c})`);
          else this.warn(`city pack missing: ${src} (build it with pipeline/build_city.py ${c})`);
        }
      if (existsSync(join(TERRAIN_WORLD, "index.bin"))) {
        const world = join(out, "terrain-world");
        mkdirSync(world, { recursive: true });
        for (const f of readdirSync(TERRAIN_WORLD)) {
          const dst = join(world, f);
          if (existsSync(dst)) continue;
          try { linkSync(join(TERRAIN_WORLD, f), dst); } catch { copyFileSync(join(TERRAIN_WORLD, f), dst); }
        }
      } else this.warn("terrain blocks missing: run pipeline/world_terrain.py build");
      if (existsSync(WORLD_WATER)) put(WORLD_WATER, join(out, "world.water"));
      else this.warn("world water mask missing: run pipeline/world_water.py build");
      if (existsSync(MARKET_DRIVES)) put(MARKET_DRIVES, join(out, "market-drives.bin"));
      else this.warn("market drives missing: run pipeline/market_drives.py build");
      if (existsSync(MARKET_ZONES)) put(MARKET_ZONES, join(out, "market-zones.bin"));
      // T-800, T-984: coarse zone outlines, whole (fallback / release tools) and per-realm (packs/outlines/<realm>.json)
      const outlines = join(PACKS, "outlines.json");
      if (!existsSync(outlines)) this.warn("coarse zone outlines missing: run pipeline/zone_outlines.py");
      // T-5907: without its clear shapes the map would shade the whole world
      else if (!readFileSync(outlines, "utf8").includes('"shapes":{"')) {
        const why = `${outlines} has no clear shapes: run pipeline/zone_outlines.py (a release: then a new freeze)`;
        if (dist !== CHECK_OUT) this.error(why);
        this.warn(why);
        // the app takes nothing from a file without the key, and riders depend on its zones (never written
        // through a link to the source: emptyOutDir has removed any earlier copy)
        writeFileSync(join(out, "outlines.json"), JSON.stringify({ ...JSON.parse(readFileSync(outlines, "utf8")), shapes: {} }), { flag: "wx" });
      } else put(outlines, join(out, "outlines.json"));
      const outlinesDir = join(PACKS, "outlines");
      const outRealms = join(out, "outlines");
      if (existsSync(outlinesDir)) {
        const files = readdirSync(outlinesDir).filter((f) => f.endsWith(".json"));
        if (files.length) {
          mkdirSync(outRealms, { recursive: true });
          for (const f of files) put(join(outlinesDir, f), join(outRealms, f));
        }
      } else this.warn("per-realm outlines missing: run pipeline/zone_outlines.py");
      // T-731: the real networks a sandbox can start from (pipeline/realnet.py ship)
      const real = PACKS_REAL ?? join(PACKS, "real");
      if (existsSync(real)) {
        mkdirSync(join(out, "real"), { recursive: true });
        for (const f of readdirSync(real)) if (f.endsWith(".save")) put(join(real, f), join(out, "real", f));
      } else this.warn("real networks missing: run pipeline/realnet.py ship");
      // T-727: the real network's routing graphs the track tool snaps along (pipeline/realgraph.py)
      const graphs = join(PACKS, "realgraph");
      if (existsSync(graphs)) {
        mkdirSync(join(out, "realgraph"), { recursive: true });
        for (const f of readdirSync(graphs)) if (f.endsWith(".rgr") || f === "index.json") put(join(graphs, f), join(out, "realgraph", f));
      } else this.warn("real-network graphs missing: run pipeline/realgraph.py <regions>");
      // T-4004: the world name index the search box finds far towns with (pipeline/place_index.py); without it only near ones
      const index = join(PACKS, "place-index");
      if (existsSync(join(index, "index.json"))) {
        mkdirSync(join(out, "place-index"), { recursive: true });
        put(join(index, "index.json"), join(out, "place-index", "index.json"));
        for (const tier of readdirSync(index, { withFileTypes: true })) {
          if (!tier.isDirectory()) continue;
          mkdirSync(join(out, "place-index", tier.name), { recursive: true });
          for (const f of readdirSync(join(index, tier.name))) put(join(index, tier.name, f), join(out, "place-index", tier.name, f));
        }
      } else this.warn("place name index missing: run pipeline/place_index.py");
    },
  };
}

/** noritetsu's data beside the game (map/realNetwork.ts), from its own folder: 8800 has it too, but a dev server that
 * passed the path on to 8800 failed a gate whenever 8800 restarted (T-5885). */
function noritetsu(): Plugin {
  const dir = join(maps(), "noritetsu/dist");
  return {
    name: "tw-noritetsu",
    configureServer(server) {
      server.middlewares.use("/noritetsu", (req, res) => {
        const file = safePath(dir, decodeURIComponent((req.url ?? "").split("?")[0]));
        // never the page for a file that is not there
        if (!file) {
          res.statusCode = 404;
          res.end();
          return;
        }
        sendRanged(req, res, file);
      });
    },
  };
}

/** The start menu's version: the commit count, so 8800 and the published page can be told apart at a glance
 * (the orchestrator names it in its reports); "dev" on the dev server, whose tree may not match a commit. */
function version(): string {
  if (process.argv.includes("build") === false) return "dev";
  try {
    return execSync("git rev-list --count HEAD", { cwd: dirname(fileURLToPath(import.meta.url)) }).toString().trim();
  } catch {
    return "dev";
  }
}

// T-328: the app build, part of the demand cache's key: new at each build and dev-server start. T-3707: also the stamp
// a score is sent with; tools/deploy.py reads it from dist/build.json into the site's list of published builds.
const BUILD = Date.now().toString(36);
const VERSION = version();
/** T-3707: a build from the public repo (tools/opensource adds this file there) marks its games modded. */
const UNOFFICIAL = existsSync(resolve(here, "unofficial-build.txt"));
/** T-5044: the save level (sim/src/track/save.rs `LEVEL`): sim/save-levels/BASE plus one for each `*.level` file there, so a change
 * that raises it adds a file and no two trees edit the same number. The sim's build.rs counts the same way. */
function saveLevel(): number {
  const dir = resolve(here, "../sim/save-levels");
  return Number(readFileSync(join(dir, "BASE"), "utf8").trim()) + readdirSync(dir).filter((f) => f.endsWith(".level")).length;
}

function buildStamp(): Plugin {
  return {
    name: "tw-build-stamp",
    apply: "build",
    generateBundle() {
      this.emitFile({ type: "asset", fileName: "build.json", source: JSON.stringify({ build: BUILD, version: VERSION }) + "\n" });
    },
  };
}

/** T-3926: the demand cache's key in a build (`__TW_DEMAND__`, workers/demandCache.ts): a SHA-256 of the source of
 * every module the demand side runs and of every file those modules load by URL (the demand WASM, workers, data),
 * so a release that changes none of them keeps every cached result and one that changes any of them keeps none.
 * The modules come from the bundler's own graph: from `DEMAND_ROOTS`, every import, static or dynamic, and every
 * `new URL(..., import.meta.url)` (a worker's whole graph, from its own build). The key is written over a placeholder
 * once the chunk holding it renders, when every worker's graph is known. The dev server keeps a key per start.
 * Left out, by name only (anything not named is in): `DEMAND_SKIP`, the translations, and the clock worker with the
 * track WASM, whose output reaches a solve only as the network, whose demand-read form the key holds already
 * (`canonical`). */
const DEMAND_ROOTS = ["src/workers/demandClient.ts"].map((f) => resolve(here, f).replace(/\\/g, "/"));
const DEMAND_SKIP = ["src/i18n/messages/", "src/workers/clock.worker.ts"].map((f) => resolve(here, f).replace(/\\/g, "/") + (f.endsWith("/") ? "/" : ""));
const skipped = (f: string) => DEMAND_SKIP.some((s) => (s.endsWith("/") ? f.startsWith(s) : f === s));
const DEMAND_SLOT = "tw-demand-key-" + "0".repeat(50);
const URL_REF = /new URL\(\s*["'`]([^"'`]+)["'`]\s*,\s*import\.meta\.url\s*\)/g;
/** each worker build's entry -> every module in that build */
const workerGraphs = new Map<string, string[]>();
const fileOf = (id: string) => id.split("?")[0].replace(/\\/g, "/");

function demandWorkerGraph(): Plugin {
  return {
    name: "tw-demand-key-worker",
    apply: "build",
    buildEnd() {
      const ids = [...this.getModuleIds()];
      for (const id of ids) if (this.getModuleInfo(id)?.isEntry) workerGraphs.set(fileOf(id), ids);
    },
  };
}

function demandKey(): Plugin {
  return {
    name: "tw-demand-key",
    config: (_c, { command }) => ({ define: { __TW_DEMAND__: JSON.stringify(command === "build" ? DEMAND_SLOT : "dev-" + BUILD) } }),
    renderChunk(code) {
      if (!code.includes(DEMAND_SLOT)) return null;
      // The shared module is external to both graphs.
      const files = new Set([fileOf(registryFile), fileOf(aliasesFile)]);
      const queue = [...DEMAND_ROOTS];
      const take = (id: string) => {
        if (id.startsWith("\0") || id === registryImport) return;
        const f = fileOf(id);
        if (!files.has(f) && !skipped(f)) { files.add(f); queue.push(id); }
      };
      // a graph that may be missing part of the demand code gets the build stamp: a cold load, never a stale one
      let short = DEMAND_ROOTS.some((r) => !this.getModuleInfo(r)) ? "a root is not in the graph" : "";
      for (const r of DEMAND_ROOTS) files.add(r);
      while (queue.length) {
        const id = queue.pop()!;
        const info = this.getModuleInfo(id);
        for (const d of [...(info?.importedIds ?? []), ...(info?.dynamicallyImportedIds ?? [])]) take(d);
        const f = fileOf(id);
        if (!/\.(ts|tsx|js|mjs)$/.test(f) || !existsSync(f)) continue;
        for (const m of readFileSync(f, "utf8").matchAll(URL_REF)) {
          const ref = resolve(dirname(f), m[1]).replace(/\\/g, "/");
          if (skipped(ref)) continue;
          const graph = workerGraphs.get(ref);
          if (graph) for (const w of graph) take(w);
          else if (/\.(ts|tsx|js|mjs)$/.test(ref)) short ||= `no worker build's graph for ${m[1]} (${f})`;
          else if (!files.has(ref)) {
            if (!existsSync(ref)) short ||= `${f} loads ${m[1]}, which is not there`;
            else { files.add(ref); queue.push(ref); }
          }
        }
      }
      for (const need of ["src/workers/demand.worker.ts", "src/wasm/demand/sim_bg.wasm"])
        if (!files.has(resolve(here, need).replace(/\\/g, "/"))) short ||= `${need} is not in the graph`;
      if (short) {
        this.warn(`demand cache key: ${short}; this build's key is its build stamp`);
        return { code: code.split(DEMAND_SLOT).join(("build-" + BUILD).padEnd(DEMAND_SLOT.length, "-")), map: null };
      }
      const parts = [...files].map((f) => {
        // the same file in another checkout: its path from app/ (or from node_modules/), text without CRs
        const name = f.includes("/node_modules/") ? f.slice(f.lastIndexOf("/node_modules/") + 1) : relative(here, f).replace(/\\/g, "/");
        const bytes = readFileSync(f);
        const body = /\.(wasm|bin|png|jpg|webp)$/.test(f) ? bytes : Buffer.from(bytes.toString("utf8").replace(/\r\n/g, "\n"));
        return name + " " + createHash("sha256").update(body).digest("hex");
      }).sort();
      if (process.env.TW_DEMAND_KEY_FILES) writeFileSync(process.env.TW_DEMAND_KEY_FILES, parts.join("\n") + "\n");
      const key = createHash("sha256").update(parts.join("\n")).digest("hex");
      return { code: code.split(DEMAND_SLOT).join(key), map: null };
    },
  };
}

/** T-3160: V8 keeps every script's source text for the life of its context, one byte a character when every character
 * is Latin-1 and two when even one is not. Place names, translations and a few typographic marks put a character above
 * U+00FF into most chunks, so each of them (and the same data bundled into every worker) was held at twice its size:
 * 4.7 MB for the 2.4 MB page chunk, 5.7 MB for the clock worker, 4.9 MB for each demand worker. Written as \uXXXX
 * escapes, a chunk with few such characters is held at one byte each. Chunks that are mostly such text (a language's
 * translations) grow by about a third where escaped, a few hundred KB for one language the player picked. */
const ASCII_JS = { compress: true, mangle: true, codegen: { asciiOnly: true } };

function ascii(text: string): string {
  return text.replace(/[^\0-\xff]/g, (c) => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"));
}
const registrySource = ascii("export const registry=" + JSON.stringify(REGISTRY) +
  ",aliases=" + JSON.stringify(JSON.parse(readFileSync(aliasesFile, "utf8"))) + ";\n");
const registryName = "registry-" + createHash("sha256").update(registrySource).digest("hex").slice(0, 16) + ".js";
const registryImport = "./" + registryName;

// Workers are separate builds. All entries live in assets/ and import the same sibling module.
function sharedRegistry(): Plugin {
  return {
    name: "tw-shared-registry",
    apply: "build",
    enforce: "pre",
    resolveId(id) {
      if (id.endsWith("/registryData")) return { id: registryImport, external: true };
    },
  };
}

function marketAssets(): Plugin {
  return {
    name: "tw-market-assets",
    apply: "build",
    generateBundle(_opts, bundle) {
      this.emitFile({ type: "asset", fileName: "assets/" + registryName, source: registrySource });
      for (const asset of Object.values(bundle)) {
        if (asset.type !== "asset" || !asset.names.includes("market-rows.json")) continue;
        asset.source = JSON.stringify(oneNear(Buffer.from(asset.source).toString("utf8"), REGISTRY.cities));
      }
    },
  };
}

/** T-3160: MapLibre's worker file is copied as an asset, so the minifier's `asciiOnly` never sees it: its 141 characters above
 * U+00FF (the vertical-writing forms and a few Arabic ligatures) kept 0.5 MB of source held at two bytes a character in
 * each of the map's three workers. The same escape, over string, template and regular expression literals and object keys. */
function asciiWorkerAssets(): Plugin {
  return {
    name: "tw-ascii-worker-assets",
    apply: "build",
    generateBundle(_o, bundle) {
      for (const f of Object.values(bundle)) {
        if (f.type !== "asset" || !/maplibre-gl-worker.*\.mjs$/.test(f.fileName)) continue;
        const text = typeof f.source === "string" ? f.source : Buffer.from(f.source).toString("utf8");
        f.source = ascii(text);
      }
    },
  };
}

/** page-start.js inline at index.html's marker, with the same train and text as the game. */
function pageStart(): Plugin {
  const marker = "<!--page-start-->";
  return {
    name: "tw-page-start",
    transformIndexHtml: {
      order: "pre",
      handler(html) {
        const texts = Object.fromEntries(LANGS.map((lang) => {
          const m = JSON.parse(readFileSync(resolve(here, `src/i18n/messages/${lang}.json`), "utf8")) as Record<string, string | undefined>;
          const said = m["clockClient.startTimeout"], button = m["demandStopped.reload"], loading = m["loadBar.game"];
          if (!said || !button || !loading) throw new Error(`page-start.js: ${lang}.json lacks a start text`);
          return [lang, [said, button, isRtl(lang) ? "rtl" : "ltr", loading]];
        }));
        const script = readFileSync(resolve(here, "page-start.js"), "utf8").replace(/^\s*\/\/.*\r?\n/gm, "")
          .replace("__PAGE_COLOURS__", () => pageColours.toString())
          .replace("__UI_SCALE__", JSON.stringify(UI_SCALE))
          .replace("__TEXTS__", () => JSON.stringify(texts).replace(/</g, "\\u003c"));
        if (!html.includes(marker)) throw new Error(`page-start.js: index.html has no ${marker}`);
        // the website's Jekyll reads these as its own
        if (/\{\{|\{%/.test(script)) throw new Error("page-start.js: the inline script holds {{ or {%");
        const css = readFileSync(resolve(here, "src/ui/loading-card.css"), "utf8");
        return html.replace(marker, () => `<script>\n${script}</script>`)
          .replace("<!--loading-card-css-->", () => `<style>${css}</style>`)
          .replace("<!--bunny-train-->", () => bunnyTrain);
      },
    },
  };
}

export default defineConfig({
  // Served under /trainworld/ by maps/serve.py, so every URL in the build must be relative.
  base: "./",
  worker: { format: "es", plugins: () => [sharedRegistry(), demandWorkerGraph()], rolldownOptions: { output: { minify: ASCII_JS } } },
  // TW_CHANNEL=beta: the beta channel (/trainsworld/beta/, T-5215, deploy.py --channel beta)
  define: { __TW_SAVE_LEVEL__: JSON.stringify(saveLevel()), __TW_BUILD__: JSON.stringify(BUILD), __TW_VERSION__: JSON.stringify(VERSION), __TW_UNOFFICIAL__: JSON.stringify(UNOFFICIAL), __TW_BETA__: JSON.stringify(process.env.TW_CHANNEL === "beta") },
  build: { outDir: "dist", target: "es2022", rolldownOptions: { output: { minify: ASCII_JS } } },
  plugins: [packs(), noritetsu(), pageStart(), buildStamp(), demandKey(), sharedRegistry(), marketAssets(), asciiWorkerAssets()],
});
