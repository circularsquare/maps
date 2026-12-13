// T-2810: what each published update brought, newest first, for the start menu's row and its changelog.
// Adding an update is one entry here, with its strings in i18n/messages/en.json and context.json. The row's line is
// at most 80 characters in English (checks/i18n.mjs).
// The row shows the newest entry this channel sees (visibleUpdates) for two days from its `at`, a beta entry for as
// long as it is in the build, unless this browser has dismissed that version.

import type { MessageKey } from "../i18n";
import { BETA_BUILD, PREVIEW_OPTIN, TRACK_BUILD, isBetaChannel } from "../game/trackBuild";

/** What a change is about, shown as its icon (Changelog.tsx); the list is sorted in this order (T-3466). "other"
 * fits none of Anita's areas and gets a plain dot; "bug" is a fix that fits no area. */
export const AREAS = ["track", "demand", "scheduling", "fares", "schematic", "community", "performance", "other", "bug"] as const;
export type Area = typeof AREAS[number];
/** one item: its text, its area, and "fix" for a bug fix (drawn a little lighter, after the area's other items) */
export type Change = [key: MessageKey, area: Area, fix?: "fix"];

export interface Update {
  version: string;
  /** ISO time it went out */
  at: string;
  /** the row's one line */
  line: MessageKey;
  /** the changelog's list, shown sorted by area */
  changes: Change[];
  /** T-3591: those of `changes` listed first, above the rest, in this order (a big update's 1-8 biggest changes);
   * left out, the list is as before */
  highlights?: MessageKey[];
  /** those of `changes` that make something harder, each with the key of its new figure, which is filled into the
   * line's `{figure}` and shown red (T-3133; only the figure is red, Anita 2026-11-11) */
  nerfs?: Partial<Record<MessageKey, MessageKey>>;
  /** sub-items, shown indented under their parent item of `changes` (a group, like "track bug fixes"), with its area and
   * fix; a sub key is not also in `changes` */
  sub?: Partial<Record<MessageKey, MessageKey[]>>;
  /** parent keys in `sub` whose group starts collapsed in the changelog (v0.5+) */
  collapsed?: MessageKey[];
  /** group changes under collapsible area headings when the update is long enough (v0.5+) */
  sections?: true;
  /** T-6310: published to the beta channel only; the live build never sees it (visibleUpdates). Set by hand after
   * `changelog.py publish`, and dropped when the release itself is published. */
  channel?: "beta";
}

/** When v0.1 went out: set at publish. */
const V0_1_AT = "2026-11-09T15:00:00Z";

/** When v0.2 went out: set at publish. */
const V0_2_AT = "2026-11-10T17:30:00Z";

/** When v0.2.1 went out: set at publish. */
const V0_2_1_AT = "2026-11-10T20:50:00Z";

/** When v0.3 went out: set at publish. */
const V0_3_AT = "2026-11-11T17:15:00Z";

/** When v0.3.1 went out: set at publish. */
const V0_3_1_AT = "2026-11-12T03:30:00Z";

/** When v0.3.2 went out: set at publish. */
const V0_3_2_AT = "2026-11-12T18:00:00Z";

/** When v0.3.3 went out: set at publish. */
const V0_3_3_AT = "2026-11-13T14:30:00Z";

export const UPDATES: Update[] = [
  {
    version: "v0.5.0.1",
    channel: "beta",
    at: "2026-12-13T04:05:52Z",
    line: "updates.v0501Line",
    changes: [
      ["updates.v0501Change1", "track"],
      ["updates.v0501Change2", "track"],
      ["updates.v0501Change3", "track"],
      ["updates.v0501Change4", "track"],
      ["updates.v0501Change5", "track"],
      ["updates.v0501Change6", "track"],
      ["updates.v0501Change7", "track", "fix"],
      ["updates.v0501Change13", "track", "fix"],
      ["updates.v0501Change14", "track", "fix"],
      ["updates.v0501Change15", "track", "fix"],
      ["updates.v0501Change16", "track", "fix"],
      ["updates.v0501Change17", "demand"],
      ["updates.v0501Change18", "demand", "fix"],
      ["updates.v0501Change19", "scheduling"],
      ["updates.v0501Change20", "scheduling", "fix"],
      ["updates.v0501Change21", "scheduling", "fix"],
      ["updates.v0501Change22", "schematic", "fix"],
      ["updates.v0501Change23", "performance"],
      ["updates.v0501Change24", "other"],
    ],
    highlights: ["updates.v0501Change15", "updates.v0501Change16", "updates.v0501Change17", "updates.v0501Change23", "updates.v0501Change24"],
    sub: {
      "updates.v0501Change7": ["updates.v0501Change8", "updates.v0501Change9", "updates.v0501Change10", "updates.v0501Change11", "updates.v0501Change12"],
    },
    collapsed: ["updates.v0501Change7"],
  },
  {
    version: "v0.5",
    channel: "beta",
    at: "2026-12-13T04:04:24Z",
    line: "updates.v05Line",
    changes: [
      ["updates.v05Change1", "track"],
      ["updates.v05Change2", "track"],
      ["updates.v05Change3", "track"],
      ["updates.v05Change4", "track"],
      ["updates.v05Change5", "track"],
      ["updates.v05Change6", "track"],
      ["updates.v05Change34", "track"],
      ["updates.v05Change35", "track"],
      ["updates.v05Change36", "track"],
      ["updates.v05Change37", "track"],
      ["updates.v05Change38", "track"],
      ["updates.v05Change39", "track"],
      ["updates.v05Change40", "track"],
      ["updates.v05Change41", "track"],
      ["updates.v05Change42", "track"],
      ["updates.v05Change43", "track"],
      ["updates.v05Change44", "track"],
      ["updates.v05Change45", "track"],
      ["updates.v05Change46", "track"],
      ["updates.v05Change47", "track"],
      ["updates.v05Change48", "track"],
      ["updates.v05Change49", "track"],
      ["updates.v05Change50", "track", "fix"],
      ["updates.v05Change51", "track", "fix"],
      ["updates.v05Change52", "track", "fix"],
      ["updates.v05Change53", "track", "fix"],
      ["updates.v05Change54", "track", "fix"],
      ["updates.v05Change55", "track", "fix"],
      ["updates.v05Change56", "track", "fix"],
      ["updates.v05Change81", "demand"],
      ["updates.v05Change82", "demand"],
      ["updates.v05Change83", "demand"],
      ["updates.v05Change84", "demand"],
      ["updates.v05Change85", "demand"],
      ["updates.v05Change86", "demand"],
      ["updates.v05Change87", "demand"],
      ["updates.v05Change88", "demand"],
      ["updates.v05Change89", "demand"],
      ["updates.v05Change90", "demand"],
      ["updates.v05Change91", "demand"],
      ["updates.v05Change92", "demand"],
      ["updates.v05Change93", "demand"],
      ["updates.v05Change94", "demand"],
      ["updates.v05Change95", "demand"],
      ["updates.v05Change96", "demand"],
      ["updates.v05Change97", "demand"],
      ["updates.v05Change98", "demand"],
      ["updates.v05Change99", "demand", "fix"],
      ["updates.v05Change100", "demand", "fix"],
      ["updates.v05Change101", "demand", "fix"],
      ["updates.v05Change102", "demand", "fix"],
      ["updates.v05Change103", "demand", "fix"],
      ["updates.v05Change104", "demand", "fix"],
      ["updates.v05Change118", "scheduling"],
      ["updates.v05Change119", "scheduling"],
      ["updates.v05Change120", "scheduling"],
      ["updates.v05Change121", "scheduling"],
      ["updates.v05Change122", "scheduling"],
      ["updates.v05Change123", "scheduling"],
      ["updates.v05Change124", "scheduling"],
      ["updates.v05Change125", "scheduling"],
      ["updates.v05Change126", "scheduling"],
      ["updates.v05Change127", "scheduling"],
      ["updates.v05Change128", "scheduling"],
      ["updates.v05Change129", "scheduling"],
      ["updates.v05Change130", "scheduling"],
      ["updates.v05Change131", "scheduling", "fix"],
      ["updates.v05Change132", "scheduling", "fix"],
      ["updates.v05Change133", "scheduling", "fix"],
      ["updates.v05Change142", "fares"],
      ["updates.v05Change143", "schematic"],
      ["updates.v05Change144", "schematic"],
      ["updates.v05Change145", "schematic"],
      ["updates.v05Change146", "schematic"],
      ["updates.v05Change147", "schematic"],
      ["updates.v05Change148", "schematic"],
      ["updates.v05Change149", "schematic"],
      ["updates.v05Change150", "schematic"],
      ["updates.v05Change151", "schematic"],
      ["updates.v05Change152", "schematic"],
      ["updates.v05Change153", "schematic"],
      ["updates.v05Change154", "schematic"],
      ["updates.v05Change155", "schematic"],
      ["updates.v05Change156", "schematic", "fix"],
      ["updates.v05Change157", "schematic", "fix"],
      ["updates.v05Change158", "schematic", "fix"],
      ["updates.v05Change159", "schematic", "fix"],
      ["updates.v05Change174", "community"],
      ["updates.v05Change175", "performance"],
      ["updates.v05Change176", "performance"],
      ["updates.v05Change177", "performance"],
      ["updates.v05Change178", "performance"],
      ["updates.v05Change179", "performance"],
      ["updates.v05Change180", "performance"],
      ["updates.v05Change181", "performance"],
      ["updates.v05Change182", "performance", "fix"],
      ["updates.v05Change183", "performance", "fix"],
      ["updates.v05Change184", "performance", "fix"],
      ["updates.v05Change185", "other"],
      ["updates.v05Change186", "other"],
      ["updates.v05Change187", "other"],
      ["updates.v05Change188", "other"],
      ["updates.v05Change189", "other"],
      ["updates.v05Change190", "other"],
      ["updates.v05Change191", "other"],
      ["updates.v05Change192", "other"],
      ["updates.v05Change193", "other"],
      ["updates.v05Change194", "other"],
      ["updates.v05Change195", "other"],
      ["updates.v05Change196", "other"],
      ["updates.v05Change197", "other"],
      ["updates.v05Change198", "other"],
      ["updates.v05Change199", "other"],
      ["updates.v05Change200", "other"],
      ["updates.v05Change201", "other"],
      ["updates.v05Change202", "other"],
      ["updates.v05Change203", "other"],
      ["updates.v05Change204", "other", "fix"],
    ],
    highlights: ["updates.v05Change6", "updates.v05Change36", "updates.v05Change121", "updates.v05Change122", "updates.v05Change123", "updates.v05Change177", "updates.v05Change191", "updates.v05Change192"],
    sub: {
      "updates.v05Change6": ["updates.v05Change7", "updates.v05Change8", "updates.v05Change9", "updates.v05Change10", "updates.v05Change11", "updates.v05Change12", "updates.v05Change13", "updates.v05Change14", "updates.v05Change15", "updates.v05Change16", "updates.v05Change17", "updates.v05Change18", "updates.v05Change19", "updates.v05Change20", "updates.v05Change21", "updates.v05Change22", "updates.v05Change23", "updates.v05Change24", "updates.v05Change25", "updates.v05Change26", "updates.v05Change27", "updates.v05Change28", "updates.v05Change29", "updates.v05Change30", "updates.v05Change31", "updates.v05Change32", "updates.v05Change33"],
      "updates.v05Change56": ["updates.v05Change57", "updates.v05Change58", "updates.v05Change59", "updates.v05Change60", "updates.v05Change61", "updates.v05Change62", "updates.v05Change63", "updates.v05Change64", "updates.v05Change65", "updates.v05Change66", "updates.v05Change67", "updates.v05Change68", "updates.v05Change69", "updates.v05Change70", "updates.v05Change71", "updates.v05Change72", "updates.v05Change73", "updates.v05Change74", "updates.v05Change75", "updates.v05Change76", "updates.v05Change77", "updates.v05Change78", "updates.v05Change79", "updates.v05Change80"],
      "updates.v05Change104": ["updates.v05Change105", "updates.v05Change106", "updates.v05Change107", "updates.v05Change108", "updates.v05Change109", "updates.v05Change110", "updates.v05Change111", "updates.v05Change112", "updates.v05Change113", "updates.v05Change114", "updates.v05Change115", "updates.v05Change116", "updates.v05Change117"],
      "updates.v05Change133": ["updates.v05Change134", "updates.v05Change135", "updates.v05Change136", "updates.v05Change137", "updates.v05Change138", "updates.v05Change139", "updates.v05Change140", "updates.v05Change141"],
      "updates.v05Change159": ["updates.v05Change160", "updates.v05Change161", "updates.v05Change162", "updates.v05Change163", "updates.v05Change164", "updates.v05Change165", "updates.v05Change166", "updates.v05Change167", "updates.v05Change168", "updates.v05Change169", "updates.v05Change170", "updates.v05Change171", "updates.v05Change172", "updates.v05Change173"],
      "updates.v05Change204": ["updates.v05Change205", "updates.v05Change206", "updates.v05Change207", "updates.v05Change208", "updates.v05Change209", "updates.v05Change210", "updates.v05Change211", "updates.v05Change212", "updates.v05Change213"],
    },
    collapsed: ["updates.v05Change56", "updates.v05Change104", "updates.v05Change133", "updates.v05Change159", "updates.v05Change204"],
    sections: true,
  },
  {
    version: "v0.4.7.2",
    at: "2026-12-05T22:32:32Z",
    line: "updates.v0472Line",
    changes: [
      ["updates.v0472Change1", "track"],
      ["updates.v0472Change2", "track"],
      ["updates.v0472Change3", "track", "fix"],
      ["updates.v0472Change4", "demand", "fix"],
      ["updates.v0472Change5", "demand", "fix"],
      ["updates.v0472Change6", "demand", "fix"],
      ["updates.v0472Change7", "scheduling"],
      ["updates.v0472Change8", "scheduling", "fix"],
      ["updates.v0472Change12", "community", "fix"],
      ["updates.v0472Change13", "performance"],
      ["updates.v0472Change14", "performance"],
      ["updates.v0472Change15", "performance", "fix"],
      ["updates.v0472Change16", "performance", "fix"],
      ["updates.v0472Change20", "other", "fix"],
      ["updates.v0472Change21", "other", "fix"],
      ["updates.v0472Change22", "other", "fix"],
      ["updates.v0472Change23", "other", "fix"],
    ],
    sub: {
      "updates.v0472Change8": ["updates.v0472Change9", "updates.v0472Change10", "updates.v0472Change11"],
      "updates.v0472Change16": ["updates.v0472Change17", "updates.v0472Change18", "updates.v0472Change19"],
    },
  },
  {
    version: "v0.4.7.1",
    at: "2026-11-26T16:23:08Z",
    line: "updates.v0471Line",
    changes: [
      ["updates.v0471Change1", "demand", "fix"],
    ],
  },
  {
    version: "v0.4.7",
    at: "2026-11-25T17:51:35Z",
    line: "updates.v047Line",
    changes: [
      ["updates.v047Change1", "track"],
      ["updates.v047Change2", "track"],
      ["updates.v047Change3", "track"],
      ["updates.v047Change4", "track"],
      ["updates.v047Change5", "track"],
      ["updates.v047Change6", "track"],
      ["updates.v047Change7", "track", "fix"],
      ["updates.v047Change8", "track", "fix"],
      ["updates.v047Change9", "track", "fix"],
      ["updates.v047Change10", "demand"],
      ["updates.v047Change11", "scheduling"],
      ["updates.v047Change12", "scheduling", "fix"],
      ["updates.v047Change13", "scheduling", "fix"],
      ["updates.v047Change14", "fares"],
      ["updates.v047Change15", "performance"],
      ["updates.v047Change16", "performance"],
      ["updates.v047Change17", "performance"],
      ["updates.v047Change18", "performance"],
      ["updates.v047Change19", "performance", "fix"],
      ["updates.v047Change20", "other"],
      ["updates.v047Change21", "other"],
      ["updates.v047Change22", "other"],
      ["updates.v047Change23", "other", "fix"],
    ],
    highlights: ["updates.v047Change16", "updates.v047Change17"],
  },
  {
    version: "v0.4.6.1",
    at: "2026-11-25T14:59:27Z",
    line: "updates.v0461Line",
    changes: [
      ["updates.v0461Change1", "schematic", "fix"],
    ],
  },
  {
    version: "v0.4.6",
    at: "2026-11-24T19:10:38Z",
    line: "updates.v046Line",
    changes: [
      ["updates.v046Change1", "track"],
      ["updates.v046Change2", "track"],
      ["updates.v046Change3", "track"],
      ["updates.v046Change4", "track"],
      ["updates.v046Change5", "track"],
      ["updates.v046Change6", "track", "fix"],
      ["updates.v046Change9", "track", "fix"],
      ["updates.v046Change10", "track", "fix"],
      ["updates.v046Change11", "track", "fix"],
      ["updates.v046Change12", "demand"],
      ["updates.v046Change13", "demand"],
      ["updates.v046Change15", "demand"],
      ["updates.v046Change16", "demand"],
      ["updates.v046Change17", "demand"],
      ["updates.v046Change18", "scheduling"],
      ["updates.v046Change20", "scheduling"],
      ["updates.v046Change21", "scheduling"],
      ["updates.v046Change22", "scheduling", "fix"],
      ["updates.v046Change24", "fares"],
      ["updates.v046Change25", "schematic"],
      ["updates.v046Change26", "schematic"],
      ["updates.v046Change27", "schematic", "fix"],
      ["updates.v046Change28", "community"],
      ["updates.v046Change29", "community"],
      ["updates.v046Change30", "community"],
      ["updates.v046Change31", "performance"],
      ["updates.v046Change32", "performance"],
      ["updates.v046Change33", "performance"],
      ["updates.v046Change34", "performance"],
      ["updates.v046Change35", "performance"],
      ["updates.v046Change36", "performance"],
      ["updates.v046Change37", "performance"],
      ["updates.v046Change40", "performance"],
      ["updates.v046Change41", "performance", "fix"],
      ["updates.v046Change42", "other"],
      ["updates.v046Change43", "other"],
      ["updates.v046Change44", "other"],
      ["updates.v046Change46", "other"],
      ["updates.v046Change47", "other"],
      ["updates.v046Change48", "other"],
      ["updates.v046Change49", "other", "fix"],
    ],
    highlights: ["updates.v046Change12", "updates.v046Change18", "updates.v046Change1", "updates.v046Change2", "updates.v046Change40", "updates.v046Change42", "updates.v046Change43"],
  },
  {
    version: "v0.4.5",
    at: "2026-11-21T03:36:39Z",
    line: "updates.v045Line",
    changes: [
      ["updates.v045Change1", "track"],
      ["updates.v045Change2", "track"],
      ["updates.v045Change3", "track"],
      ["updates.v045Change4", "track"],
      ["updates.v045Change5", "track", "fix"],
      ["updates.v045Change6", "track", "fix"],
      ["updates.v045Change7", "demand"],
      ["updates.v045Change8", "demand"],
      ["updates.v045Change9", "demand"],
      ["updates.v045Change10", "demand", "fix"],
      ["updates.v045Change11", "scheduling"],
      ["updates.v045Change12", "scheduling", "fix"],
      ["updates.v045Change13", "scheduling", "fix"],
      ["updates.v045Change14", "fares"],
      ["updates.v045Change15", "fares"],
      ["updates.v045Change16", "schematic"],
      ["updates.v045Change17", "schematic"],
      ["updates.v045Change18", "schematic"],
      ["updates.v045Change19", "schematic"],
      ["updates.v045Change20", "schematic", "fix"],
      ["updates.v045Change21", "community"],
      ["updates.v045Change22", "other"],
      ["updates.v045Change23", "other"],
      ["updates.v045Change24", "other"],
      ["updates.v045Change25", "other"],
      ["updates.v045Change26", "other"],
      ["updates.v045Change27", "other"],
      ["updates.v045Change28", "other"],
      ["updates.v045Change29", "other"],
      ["updates.v045Change30", "other"],
      ["updates.v045Change31", "other"],
      ["updates.v045Change32", "other"],
      ["updates.v045Change33", "other"],
      ["updates.v045Change34", "other"],
      ["updates.v045Change35", "other", "fix"],
      ["updates.v045Change36", "other", "fix"],
    ],
    highlights: ["updates.v045Change22", "updates.v045Change1", "updates.v045Change7", "updates.v045Change11", "updates.v045Change28"],
  },
  {
    version: "v0.4.4",
    at: "2026-11-19T22:52:58Z",
    line: "updates.v044Line",
    changes: [
      ["updates.v044Change1", "track"],
      ["updates.v044Change2", "track", "fix"],
      ["updates.v044Change3", "community"],
    ],
  },
  {
    version: "v0.4.3",
    at: "2026-11-19T19:55:21Z",
    line: "updates.v043Line",
    changes: [
      ["updates.v043Change1", "track"],
      ["updates.v043Change2", "track"],
      ["updates.v043Change3", "track"],
      ["updates.v043Change4", "track"],
      ["updates.v043Change5", "track", "fix"],
      ["updates.v043Change6", "demand", "fix"],
      ["updates.v043Change7", "scheduling"],
      ["updates.v043Change8", "scheduling", "fix"],
      ["updates.v043Change9", "fares"],
      ["updates.v043Change10", "fares"],
      ["updates.v043Change11", "schematic"],
      ["updates.v043Change12", "community"],
      ["updates.v043Change13", "community", "fix"],
      ["updates.v043Change14", "performance", "fix"],
      ["updates.v043Change15", "performance", "fix"],
      ["updates.v043Change16", "other"],
      ["updates.v043Change17", "other"],
      ["updates.v043Change18", "other"],
    ],
    highlights: ["updates.v043Change7", "updates.v043Change9", "updates.v043Change10", "updates.v043Change16", "updates.v043Change17"],
  },
  {
    version: "v0.4.2",
    at: "2026-11-18T21:30:43Z",
    line: "updates.v042Line",
    changes: [
      ["updates.v042Change1", "track"],
      ["updates.v042Change2", "track"],
      ["updates.v042Change3", "track"],
      ["updates.v042Change4", "track", "fix"],
      ["updates.v042Change5", "track", "fix"],
      ["updates.v042Change6", "track", "fix"],
      ["updates.v042Change7", "track", "fix"],
      ["updates.v042Change8", "track", "fix"],
      ["updates.v042Change9", "demand"],
      ["updates.v042Change10", "demand"],
      ["updates.v042Change11", "demand"],
      ["updates.v042Change12", "demand", "fix"],
      ["updates.v042Change13", "demand", "fix"],
      ["updates.v042Change14", "scheduling"],
      ["updates.v042Change15", "scheduling"],
      ["updates.v042Change16", "scheduling", "fix"],
      ["updates.v042Change17", "scheduling", "fix"],
      ["updates.v042Change18", "scheduling", "fix"],
      ["updates.v042Change19", "fares"],
      ["updates.v042Change20", "fares"],
      ["updates.v042Change21", "schematic", "fix"],
      ["updates.v042Change22", "schematic", "fix"],
      ["updates.v042Change23", "community"],
      ["updates.v042Change24", "community", "fix"],
      ["updates.v042Change25", "community", "fix"],
      ["updates.v042Change26", "community", "fix"],
      ["updates.v042Change27", "performance"],
      ["updates.v042Change28", "performance"],
      ["updates.v042Change29", "performance"],
      ["updates.v042Change30", "performance", "fix"],
      ["updates.v042Change31", "other"],
      ["updates.v042Change32", "other"],
      ["updates.v042Change33", "other"],
      ["updates.v042Change34", "other"],
      ["updates.v042Change35", "other"],
      ["updates.v042Change36", "other", "fix"],
      ["updates.v042Change37", "other", "fix"],
      ["updates.v042Change38", "other", "fix"],
      ["updates.v042Change39", "other", "fix"],
      ["updates.v042Change40", "other", "fix"],
    ],
    highlights: ["updates.v042Change14", "updates.v042Change16", "updates.v042Change31"],
  },
  {
    version: "v0.4.1",
    at: "2026-11-18T04:53:47Z",
    line: "updates.v041Line",
    changes: [
      ["updates.v041Change1", "track"],
      ["updates.v041Change2", "track"],
      ["updates.v041Change3", "track", "fix"],
      ["updates.v041Change4", "track", "fix"],
      ["updates.v041Change5", "demand", "fix"],
      ["updates.v041Change6", "fares", "fix"],
      ["updates.v041Change7", "schematic"],
      ["updates.v041Change9", "schematic", "fix"],
      ["updates.v041Change10", "schematic", "fix"],
      ["updates.v041Change12", "community", "fix"],
      ["updates.v041Change13", "performance"],
      ["updates.v041Change14", "performance"],
      ["updates.v041Change15", "performance", "fix"],
    ],
  },
  {
    version: "v0.4.0",
    at: "2026-11-18T00:50:09Z",
    line: "updates.v040Line",
    changes: [
      ["updates.v040Change1", "track"],
      ["updates.v040Change5", "track"],
      ["updates.v040Change8", "track"],
      ["updates.v040Change9", "track"],
      ["updates.v040Change10", "track"],
      ["updates.v040Change11", "track"],
      ["updates.v040Change12", "track"],
      ["updates.v040Change13", "track"],
      ["updates.v040Change14", "track"],
      ["updates.v040Change15", "track", "fix"],
      ["updates.v040Change16", "track", "fix"],
      ["updates.v040Change23", "demand"],
      ["updates.v040Change24", "demand"],
      ["updates.v040Change25", "demand"],
      ["updates.v040Change26", "demand"],
      ["updates.v040Change27", "demand", "fix"],
      ["updates.v040Change28", "scheduling"],
      ["updates.v040Change32", "scheduling"],
      ["updates.v040Change33", "scheduling"],
      ["updates.v040Change34", "scheduling"],
      ["updates.v040Change35", "scheduling", "fix"],
      ["updates.v040Change39", "fares"],
      ["updates.v040Change40", "fares"],
      ["updates.v040Change41", "fares", "fix"],
      ["updates.v040Change45", "schematic"],
      ["updates.v040Change46", "schematic"],
      ["updates.v040Change47", "schematic"],
      ["updates.v040Change48", "schematic"],
      ["updates.v040Change49", "schematic"],
      ["updates.v040Change50", "schematic"],
      ["updates.v040Change51", "schematic", "fix"],
      ["updates.v040Change55", "schematic", "fix"],
      ["updates.v040Change61", "community"],
      ["updates.v040Change62", "community"],
      ["updates.v040Change63", "community", "fix"],
      ["updates.v040Change64", "performance"],
      ["updates.v040Change69", "performance"],
      ["updates.v040Change73", "performance"],
      ["updates.v040Change74", "other"],
      ["updates.v040Change75", "other"],
      ["updates.v040Change76", "other"],
      ["updates.v040Change77", "other"],
      ["updates.v040Change78", "bug", "fix"],
    ],
    highlights: ["updates.v040Change74", "updates.v040Change27", "updates.v040Change28"],
    sub: {
      "updates.v040Change1": ["updates.v040Change2", "updates.v040Change3", "updates.v040Change4"],
      "updates.v040Change5": ["updates.v040Change6", "updates.v040Change7"],
      "updates.v040Change16": ["updates.v040Change17", "updates.v040Change18", "updates.v040Change19", "updates.v040Change20", "updates.v040Change21", "updates.v040Change22"],
      "updates.v040Change28": ["updates.v040Change29", "updates.v040Change30", "updates.v040Change31"],
      "updates.v040Change35": ["updates.v040Change36", "updates.v040Change37", "updates.v040Change38"],
      "updates.v040Change41": ["updates.v040Change42", "updates.v040Change43", "updates.v040Change44"],
      "updates.v040Change51": ["updates.v040Change52", "updates.v040Change53", "updates.v040Change54"],
      "updates.v040Change55": ["updates.v040Change56", "updates.v040Change57", "updates.v040Change58", "updates.v040Change59", "updates.v040Change60"],
      "updates.v040Change64": ["updates.v040Change65", "updates.v040Change66", "updates.v040Change67", "updates.v040Change68"],
      "updates.v040Change69": ["updates.v040Change70", "updates.v040Change71", "updates.v040Change72"],
    },
  },
  {
    version: "v0.3.5",
    at: "2026-11-15T22:45:00Z",
    line: "updates.v035Line",
    changes: [["updates.v035Fixes", "bug", "fix"]],
  },
  {
    version: "v0.3.4",
    at: "2026-11-15T14:15:00Z",
    line: "updates.v034Line",
    changes: [["updates.v034Fixes", "performance", "fix"]],
  },
  {
    version: "v0.3.3",
    at: V0_3_3_AT,
    line: "updates.v033Line",
    changes: [
      ["updates.v033Satellite", "schematic"],
      ["updates.v033OpenSource", "community"],
      ["updates.v033OneWay", "track"],
      ["updates.v033SingleTrack", "track"],
      ["updates.v033Follow", "other"],
      ["updates.v033Bullets", "schematic"],
      ["updates.v033LeftHand", "track"],
      ["updates.v033SBahn", "track"],
      ["updates.v033BusReroute", "track"],
      ["updates.v033RealTime", "other"],
      ["updates.v033Memory", "performance"],
      ["updates.v033Screenshots", "community"],
      ["updates.v033Zones", "demand"],
      ["updates.v033LongTrips", "demand"],
      ["updates.v033Resorts", "demand"],
      ["updates.v033Schematic", "schematic"],
      ["updates.v033Terrain", "schematic"],
      ["updates.v033StationNames", "track"],
      ["updates.v033Networks", "track"],
      ["updates.v033Tunnels", "track"],
      ["updates.v033ZoomButtons", "other"],
      ["updates.v033ZoneNames", "schematic"],
      ["updates.v033HsrFare", "fares"],
      ["updates.v033Fixes", "bug", "fix"],
    ],
    sub: {
      "updates.v033Zones": ["updates.v033NorthKorea"],
      "updates.v033LongTrips": ["updates.v033Airports"],
    },
  },
  {
    version: "v0.3.2",
    at: V0_3_2_AT,
    line: "updates.v032Line",
    changes: [
      ["updates.v032FareWait", "fares", "fix"],
      ["updates.v032FareCap", "fares"],
      ["updates.v032Downloads", "bug", "fix"],
    ],
  },
  {
    version: "v0.3.1",
    at: V0_3_1_AT,
    line: "updates.v031Line",
    changes: [
      ["updates.v031Hsr", "fares", "fix"],
      ["updates.v031Saves", "demand", "fix"],
      ["updates.v031Search", "community"],
      ["updates.v031Played", "community"],
      ["updates.v031Button", "community"],
    ],
  },
  {
    version: "v0.3",
    at: V0_3_AT,
    line: "updates.v03Line",
    changes: [
      ["updates.v03Flyovers", "track"],
      ["updates.v03Single", "track"],
      ["updates.v03Share", "community"],
      ["updates.v03Rebuild", "track"],
      ["updates.v03Boards", "community"],
      ["updates.v03Roads", "track"],
      ["updates.v03Quad", "track"],
      ["updates.v03Complexes", "track"],
      ["updates.v03Loops", "track"],
      ["updates.v03Ferries", "track"],
      ["updates.v03Curves", "track"],
      ["updates.v03Catalan", "other"],
      ["updates.v03NerfTerminals", "scheduling"],
      ["updates.v03NerfTrams", "scheduling"],
      ["updates.v03NerfJunctions", "scheduling"],
      ["updates.v03Fixes", "bug", "fix"],
    ],
    nerfs: {
      "updates.v03NerfTerminals": "updates.v03NerfTerminalsFigure",
      "updates.v03NerfTrams": "updates.v03NerfTramsFigure",
      "updates.v03NerfJunctions": "updates.v03NerfJunctionsFigure",
    },
  },
  {
    version: "v0.2.1",
    at: V0_2_1_AT,
    line: "updates.v021Line",
    changes: [
      ["updates.v021Hsr", "track", "fix"],
      ["updates.v021Terminals", "track", "fix"],
      ["updates.v021VehicleNames", "bug", "fix"],
      ["updates.v021Transit", "demand"],
      ["updates.v021TramCrossing", "track"],
      ["updates.v021Memory", "performance"],
      ["updates.v021Fixes", "bug", "fix"],
    ],
  },
  {
    version: "v0.2",
    at: V0_2_AT,
    line: "updates.v02Line",
    changes: [
      ["updates.v02Trams", "track"],
      ["updates.v02TramCrossing", "track"],
      ["updates.v02Loops", "track"],
      ["updates.v02BusLoops", "track"],
      ["updates.v02Colors", "schematic"],
      ["updates.v02Limit", "scheduling"],
      ["updates.v02BusFare", "fares"],
      ["updates.v02Places", "demand"],
      ["updates.v02Languages", "other"],
      ["updates.v02Hidden", "other"],
      ["updates.v02ColorBlind", "demand"],
      ["updates.v02BusManual", "track"],
      ["updates.v02Crowding", "demand"],
      ["updates.v02Purpose", "demand"],
      ["updates.v02StopOrder", "track"],
      ["updates.v02Terrain", "schematic"],
      ["updates.v02Fixes", "bug", "fix"],
    ],
  },
  {
    version: "v0.1.1",
    at: "2026-11-09T16:40:00Z",
    line: "updates.v011Line",
    changes: [
      ["updates.v011Feedback", "community"],
      ["updates.v011Buses", "track"],
      ["updates.v011Currencies", "fares"],
      ["updates.v011Discord", "community"],
      ["updates.v011Memory", "performance"],
      ["updates.v011Fixes", "bug", "fix"],
    ],
  },
  {
    version: "v0.1",
    at: V0_1_AT,
    line: "updates.v01Line",
    changes: [
      ["updates.v01Currency", "fares"],
      ["updates.v01Spanish", "other"],
      ["updates.v01Curves", "track"],
      ["updates.v01DeleteKeys", "track"],
      ["updates.v01StationsApart", "track"],
      ["updates.v01Rename", "other"],
      ["updates.v01DeleteBig", "other"],
      ["updates.v01Cars", "track"],
      ["updates.v01MainMenu", "other"],
      ["updates.v01MapDetail", "performance"],
      ["updates.v01Phones", "performance"],
      ["updates.v01Fixes", "bug", "fix"],
    ],
  },
];

const SHOW_MS = 2 * 24 * 3600_000;
const STORE = "trainworld-update-dismissed";
const BETA_BANNER_STORE = "trainworld-beta-banner-dismissed";

/** The updates this build's channel shows, newest first: every reader of UPDATES goes through this, so a beta entry
 * never reaches the live build. A function, since a worker learns its channel at init (setBetaChannel). */
export function visibleUpdates(): Update[] {
  return isBetaChannel() ? UPDATES : UPDATES.filter((u) => u.channel !== "beta");
}

/** The update the start menu's row should show, or null. A beta entry has no time limit: it stays up for the whole
 * beta (Anita 12-12). */
export function updateToShow(now = Date.now()): Update | null {
  const u = visibleUpdates()[0];
  if (!u || (u.channel !== "beta" && now > Date.parse(u.at) + SHOW_MS)) return null;
  try { if (localStorage.getItem(STORE) === u.version) return null; } catch { /* storage unavailable */ }
  return u;
}

/** Remember that this browser has dismissed `version`. */
export function dismissUpdate(version: string) {
  try { localStorage.setItem(STORE, version); } catch { /* this page only */ }
}

/** T-5217: remember that this browser has dismissed the 0.5 beta opt-in banner. */
export function dismissBetaBanner() {
  try { localStorage.setItem(BETA_BANNER_STORE, "1"); } catch { /* this page only */ }
}

/** T-5217: true on the live 0.4 channel when beta/beta.json marks the 0.5 beta active and the banner has not been dismissed, or
 * previewed (T-5340). */
export async function checkBetaActive(signal?: AbortSignal): Promise<boolean> {
  if (BETA_BUILD || TRACK_BUILD) return false;
  if (PREVIEW_OPTIN) return true;
  try { if (localStorage.getItem(BETA_BANNER_STORE) === "1") return false; } catch { /* storage unavailable */ }
  try {
    const res = await fetch(new URL("beta/beta.json", document.baseURI).href, { cache: "no-store", signal });
    if (!res.ok) return false;
    const data = await res.json() as { active?: unknown };
    return data?.active === true;
  } catch {
    return false;
  }
}
