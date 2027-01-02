import { computed, signal } from "@preact/signals";
import { mobileDevice } from "../workers/deviceMemory";
import type { METHODS } from "./bridge";

const MODS_SHOWN = false;
export const showMods = typeof window !== "undefined" && (MODS_SHOWN || new URLSearchParams(location.search).get("mods") === "1")
  && "trustedTypes" in window && !!window.trustedTypes && !mobileDevice();

export interface Mod {
  id: string;
  name: string;
  page: string;
  on: boolean;
}

type Call = typeof METHODS[number];
const changes: Record<Call, boolean> = {
  capabilities: false, status: false, listStations: false, listLines: false, getCrowding: false, getTimetable: false,
  renameStations: true, renameLines: true, renameGroups: true,
};

export function can(page: string) {
  return (Object.keys(changes) as Call[]).filter(call => changes[call] && page.includes(call));
}

export function refusal(abilities: Call[], call: Call) {
  return changes[call] && !abilities.includes(call) ? `this mod's file never mentions ${call}, so it can't use it` : null;
}

// A note against an off switch explains why it went off. A new start owns its own timer, even across tabs.
interface Store {
  list: Mod[];
  starting: Record<string, string>;
}

const KEY = "trainworld.mods.v1";
const read = (): Store => JSON.parse(localStorage.getItem(KEY) ?? "null") ?? { list: [], starting: {} };
export const mods = signal<Store>({ list: [], starting: {} });
export const runningMods = computed(() => mods.value.list.filter(m => m.on));
export const writeFailed = signal("");

function change(name: string, edit: (s: Store) => boolean) {
  try {
    const state = read();
    if (edit(state)) localStorage.setItem(KEY, JSON.stringify(state));
    mods.value = state;
    writeFailed.value = "";
    return true;
  } catch {
    writeFailed.value = name;
    return false;
  }
}

export function startMods() {
  try {
    const state = read();
    const interrupted = state.list.find(m => m.on && state.starting[m.id]);
    if (interrupted) {
      change(interrupted.name, s => {
        for (const m of s.list) if (s.starting[m.id]) m.on = false;
        return true;
      });
    } else mods.value = state;
    addEventListener("storage", e => {
      if (e.key === KEY || e.key === null) mods.value = read();
    });
  } catch {
    writeFailed.value = KEY;
  }
}

export function install(file: Pick<Mod, "name" | "page">, replace = false) {
  let ask = false;
  change(file.name, s => {
    const old = s.list.find(m => m.name === file.name);
    if (old && !replace) { ask = true; return false; }
    if (old) {
      old.page = file.page;
      old.on = false;
      delete s.starting[old.id];
    } else s.list.push({ ...file, id: crypto.randomUUID(), on: false });
    return true;
  });
  return ask;
}

export function setMod(mod: Mod, on: boolean | "remove") {
  change(mod.name, s => {
    const m = s.list.find(item => item.id === mod.id);
    if (!m || m.page !== mod.page || m.on === on) return false;
    if (on === "remove") s.list.splice(s.list.indexOf(m), 1);
    else m.on = on;
    delete s.starting[m.id];
    return true;
  });
}

export function noteStart(mod: Mod) {
  const token = crypto.randomUUID();
  if (!change(mod.name, s => {
    if (!s.list.some(m => m.id === mod.id && m.on && m.page === mod.page)) return false;
    s.starting[mod.id] = token;
    return true;
  }) || mods.peek().starting[mod.id] !== token) return null;
  return () => change(mod.name, s => {
    if (s.starting[mod.id] !== token) return false;
    delete s.starting[mod.id];
    return true;
  });
}
