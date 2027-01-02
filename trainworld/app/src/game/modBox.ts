// A mod's page running in its locked frame (public/mod-box.html, docs/modding.md "Mods that are a web page"). The frame
// has no address of its own, so it can't reach this page, its storage or the sign-in: it can only post messages, and
// everything it gets or changes goes through `answer`.

import { effect } from "@preact/signals";
import { t } from "../i18n";
import { gameStamp } from "../workers/clockClient";
import { accountOpen } from "./account";
import { worldSinceLoad } from "./achievements";
import { bridge, METHODS } from "./bridge";
import { clock } from "./clock";
import { dayOf } from "./format";
import { MAX_NAME, oneLine, stopLoops } from "./modPage";
import { can, noteStart, refusal, type Mod } from "./mods";

const MAX_LETTER = 12;
const MAX_WAITING = 100;
const GAP_MS = 100;
const MAX_ERROR = 500;
const MAX_ARG = 1024 * 1024;

export interface BoxHost {
  /** the element the frame goes in */
  root: HTMLElement;
  /** something in the mod went wrong, with its line in the page where known */
  error(text: string, line?: number): void;
}

interface Box {
  host: BoxHost;
  abilities: ReturnType<typeof can>;
  open: boolean;
  waiting: number;
  /** ends when the last call so far has been answered and the gap after it is over */
  last: Promise<void>;
  post(message: object): void;
}

const errorText = (e: unknown) => oneLine(e instanceof Error ? e.message : String(e), MAX_ERROR);

/** A call's argument with its names cut, and one rename for each thing. */
function tidy(call: string, arg: unknown): unknown {
  if (arg === undefined || arg === null) return undefined;
  const { renames } = arg as { renames?: unknown };
  if (!Array.isArray(renames)) return arg;
  const byId = new Map<string, object>();
  for (const r of renames as (Record<string, unknown> | null)[]) {
    const cut = { ...r };
    if (typeof cut.name === "string") cut.name = oneLine(cut.name, MAX_NAME);
    if (typeof cut.letter === "string") cut.letter = oneLine(cut.letter, MAX_LETTER);
    byId.set(String(call === "renameGroups" ? cut.group : cut.id), cut);
  }
  return { renames: [...byId.values()] };
}

/** One message from a mod: an error to show, or a call to answer once those before it are. An argument is JSON text, so
 * it is plain data: a message can hold objects that are small to send and endless to read. */
function answer(box: Box, message: unknown) {
  const { id, call, arg, error, line } = Object(message) as Record<string, unknown>;
  if (typeof error === "string") return box.host.error(oneLine(error, MAX_ERROR), typeof line === "number" && line > 0 ? line : undefined);
  if (typeof id !== "number" || typeof call !== "string") return;
  if (arg !== undefined && (typeof arg !== "string" || arg.length > MAX_ARG)) return box.post({ id, error: "a call takes JSON text of at most 1 MB" });
  if (box.waiting >= MAX_WAITING) return box.post({ id, error: `${MAX_WAITING} calls are waiting already` });
  box.waiting++;
  // after a load, the last game's network is on the page until the new one comes
  const game = gameStamp.peek(), live = () => box.open && gameStamp.peek() === game && worldSinceLoad.peek();
  box.last = box.last.then(async () => {
    if (!box.open) return;
    try {
      const known = METHODS.find((m) => m === call);
      if (!known) throw new Error(`there is no ${call} call`);
      const denied = refusal(box.abilities, known);
      if (denied) throw new Error(denied);
      if (!live()) throw new Error("the game this call was for isn't open");
      const run = bridge[known] as (arg: unknown, live: () => boolean) => unknown;
      box.post({ id, value: await run(tidy(known, arg && JSON.parse(arg)), live) });
    } catch (e) {
      box.post({ id, error: errorText(e) });
    }
    box.waiting--;
    await new Promise((r) => setTimeout(r, GAP_MS));
  });
}

/** Tells the box when a day of the open game begins; another game's later clock is no new day. */
function dayPassed(box: Box): () => void {
  let day = Infinity;
  return effect(() => {
    const today = dayOf(clock.hour.value * 60);
    if (worldSinceLoad.value && today > day) box.post({ event: "day", day: today });
    day = today;
  });
}

/** The page's colours and font now, as the declarations mod-box.html puts under a mod's own style. */
function look(): string {
  const page = getComputedStyle(document.documentElement), body = getComputedStyle(document.body);
  return ["--bg", "--text", "--accent"].map((k) => `${k}:${page.getPropertyValue(k)};`).join("")
    + `--font:${body.getPropertyValue("--font")};color-scheme:${page.colorScheme}`;
}

const BOX = new URL("mod-box.html", document.baseURI).href;

/** From the first mod on, the frames in this page hold the box or Google's sign-in button, so a mod that moves its own
 * frame gets nowhere: not to another site, nor to the game itself without the box's rules. */
function onlyBoxes() {
  if (document.getElementById("mod-frames")) return;
  const policy = Object.assign(document.createElement("meta"), { id: "mod-frames", httpEquiv: "Content-Security-Policy", content: `frame-src ${BOX} https://accounts.google.com/gsi/` });
  document.head.append(policy);
}

/** Puts a page, its loops already checked, in a new frame and runs it until the function it returns is called. */
function start(mod: Mod, page: string, abilities: Box["abilities"], host: BoxHost) {
  const started = noteStart(mod);
  if (!started) return;
  let timer: number | undefined;
  const frame = document.createElement("iframe");
  frame.setAttribute("aria-label", t("mods.frame", { name: mod.name }));
  frame.sandbox.add("allow-scripts");
  frame.src = BOX;
  // "*": the frame has no address to name
  const box: Box = { host, abilities, open: true, waiting: 0, last: Promise.resolve(), post: (m) => frame.contentWindow?.postMessage(m, "*") };
  const hear = (e: MessageEvent) => { if (e.source && e.source === frame.contentWindow) answer(box, e.data); };
  let stopDays = () => {};
  frame.addEventListener("load", () => {
    if (!box.open) return;
    box.post({ page, calls: METHODS, look: look() });
    timer = window.setTimeout(started, 10_000);
    stopDays = dayPassed(box);
  }, { once: true });
  addEventListener("message", hear);
  host.root.append(frame);
  return () => {
    box.open = false;
    clearTimeout(timer);
    stopDays();
    removeEventListener("message", hear);
    frame.remove();
  };
}

/** Runs a mod's page (`readPage`) until the function it returns is called. A frame can take the keyboard at any time, even an
 * inert or hidden one, so no mod is there while the player is at their account: it starts afresh when they are done. */
export function openBox(mod: Mod, host: BoxHost): () => void {
  onlyBoxes();
  const abilities = can(mod.page);
  let closed = false, stop = () => {};
  void stopLoops(mod.page).then((page) => {
    if (!closed) stop = effect(() => (accountOpen.value ? undefined : start(mod, page, abilities, host)));
  }).catch((e) => { if (!closed) host.error(errorText(e), e.line); });
  return () => {
    closed = true;
    stop();
  };
}
