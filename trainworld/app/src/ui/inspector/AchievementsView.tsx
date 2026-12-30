// T-2124, T-2179: the achievements view, opened from the medal at the top of the Cities tab
// (ui/Achievements.tsx). Each tiered achievement is its name, a medal or an empty place for each tier
// under it, and at the right a ring in the achievement's colour filling from zero toward the next tier
// with the figure in the middle. Then the firsts, a gold medal or an empty place each, the day at the right.

import { earned, STEPS, shownDemandFigures, FIRSTS, short, TIERED, tierKey, tierText, when, type Tiered } from "../../game/achievements";
import { awards, hats, points, type Hat } from "../../game/shop";
import { earnedElsewhere, requestMissingAwards } from "../../game/otherGames";
import { postShop } from "../../workers/clockClient";
import { sprite, type Hair } from "../../map/faces";
import { tipPoints } from "../tip";
import { dayOf } from "../../game/format";
import { t as tr, tNumber } from "../../i18n";
import { moneyState } from "../../game/money";
import type { Achieved } from "../../workers/saveFile";
import { Medal, METALS } from "../Achievements";
import { RegionGoals } from "../RegionGoals";
import { loadAchievementCounts, shareOfPlayers } from "../../game/achievementCounts";
import { useCallback, useEffect, useState } from "preact/hooks";
import { Icon } from "../widgets";
import "../achievements.css";

/** A tiered achievement's figure now and what has it; null while unknown. */
function figureOf(id: Tiered["id"]): { v: number; of?: string } | null {
  const d = shownDemandFigures.value;
  if (!d) return null;
  if (id === "cities") return { v: d.cities };
  if (id === "trips") return { v: d.trips };
  const x = id === "station" ? d.station : d.line;
  return x ? { v: x.v ?? 0, of: x.of } : { v: 0 };
}

/** A hover with how many players have the step, once the server has said (T-3038). */
function withShare(tip: string, key: string, name?: string): string {
  const s = shareOfPlayers(key);
  return [tip, name && tr("achievementsView.elsewhere", { name }), tipPoints(awards.get(key)!), s && tr("achievementsView.players", { share: s })].filter(Boolean).join("\n");
}

function medalSlot(here: Achieved | undefined, elsewhere: string | undefined, medal: Parameters<typeof Medal>[0], tip?: string) {
  return <span class={"ach-slot" + (here ? "" : elsewhere ? " pale" : " empty")} data-tip={tip}>
    {(here || elsewhere) && <Medal {...medal} />}
  </span>;
}

/** The ring: `p` of the way round from the top, clockwise. */
function Ring({ p }: { p: number }) {
  return (
    <svg class="ach-ring" viewBox="0 0 64 64" aria-hidden="true">
      <circle class="track" cx="32" cy="32" r="28" />
      {p > 0 && <circle class="fill" cx="32" cy="32" r="28" pathLength={100} stroke-dasharray={`${Math.min(1, p) * 100} 100`} transform="rotate(-90 32 32)" />}
    </svg>
  );
}

function TierRow({ t, got }: { t: Tiered; got: Record<string, Achieved> }) {
  const f = figureOf(t.id);
  const label = (x: number) => (t.id === "cities" ? String(x) : short(x));
  const next = f ? t.tiers.find((x) => f.v < x) : undefined;
  const p = !f ? 0 : next === undefined ? 1 : f.v / next;
  return (
    <li class={"ach-tier r-" + t.id}>
      <div class="ach-left">
        <span class="ach-name">{t.name}</span>
        <span class="ach-medals">
          {t.tiers.map((x, k) => {
            const key = tierKey(t.id, x), a = got[key], name = a ? undefined : earnedElsewhere.value.get(key);
            const tip = a ? tr("achievementsView.tierReached", { text: tierText(t.id, x, a), when: when(a.at) }) : tierText(t.id, x);
            return medalSlot(a, name, { metal: METALS[k], of: t.id }, withShare(tip, key, name));
          })}
        </span>
      </div>
      <div class="ach-dial" data-tip={f?.of}>
        <Ring p={p} />
        <span class="ach-fig">
          <b class="num">{f ? label(f.v) : "–"}</b>
          {f && next !== undefined && <span class="muted num">/{label(next)}</span>}
        </span>
      </div>
    </li>
  );
}

const hatNames = {
  cat: () => tr("shop.cat"), flower: () => tr("shop.flower"), bunny: () => tr("shop.bunny"),
  conductor: () => tr("shop.conductor"), cowboy: () => tr("shop.cowboy"), frog: () => tr("shop.frog"),
  wizard: () => tr("shop.wizard"), crown: () => tr("shop.crown"),
};

function Points({ n }: { n: number }) {
  return <span class="num ach-points" role="img" aria-label={tr("shop.points", { n })}>{tNumber(n)} <Icon.star /></span>;
}

function Picture({ id, hair = "", tint = 0, skin = -1 }: { id: Hat; hair?: Hair; tint?: number; skin?: number }) {
  // Privacy browsers can add noise when a canvas is read back as an image.
  const draw = useCallback((canvas: HTMLCanvasElement | null) => {
    if (canvas) sprite({ mood: "happy", expr: "", acc: id, child: false, hair, tint, skin }, canvas);
  }, [id, hair, tint, skin]);
  return <canvas ref={draw} aria-hidden="true" />;
}

function Shop({ bought, unspent }: { bought: Set<string>; unspent: number }) {
  const [preview, setPreview] = useState<Hat>("cat");
  return (
    <>
      <div class="shop-preview" data-tip={tr("shop.preview")}>
        <Picture id={preview} hair="long" tint={1} skin={4} />
        <Picture id={preview} />
        <Picture id={preview} hair="short" skin={1} />
      </div>
      <div class="shop-balance" data-tip={tr("shop.unspentTip")}>{tr("shop.unspent")} <b><Points n={unspent} /></b></div>
      {hats.map(({ id, price }) => {
        const owned = bought.has(id), short = !owned && unspent < price;
        return (
          <div class="shop-item" key={id}>
            <button class="btn text shop-pic" aria-pressed={preview === id} data-tip={tr("shop.preview")} onClick={() => setPreview(id)}>
              <Picture id={id} />{hatNames[id]()}
            </button>
            <span class="muted"><Points n={price} /></span>
            <span data-tip={owned ? tr("shop.returnTip") : short ? tr("shop.short") : undefined}>
              <button class="btn mini" disabled={short} onClick={(e) => {
                // The worker can flip Buy to Return between the clicks of a double click.
                if (e.detail > 1) return;
                postShop(owned ? "return" : "buy", id);
              }}>
                {tr(owned ? "shop.return" : "shop.buy")}
              </button>
            </span>
          </div>
        );
      })}
    </>
  );
}

export function AchievementsView() {
  useEffect(loadAchievementCounts, []);
  useEffect(requestMissingAwards, []);
  const [open, setOpen] = useState(false);
  const [map, setMap] = useState(false);
  const m = moneyState.value, got = m?.achievements ?? {};
  const bought = new Set(m?.bought);
  const { total, unspent } = points(m, bought);
  const [all, setAll] = useState(false);
  const elsewhere = earnedElsewhere.value;
  const unearned = FIRSTS.filter((f) => !got[f.id] && (all || !f.hidden || elsewhere.has(f.id)));
  const label = tr(all ? "achievementsView.showFewer" : "achievementsView.showAll");
  return (
    <>
      <div class="title ach-title">
        <span class="ach-mark"><Icon.medal /></span>
        <span class="name">{tr("achievementsView.title")}</span>
        <button class="btn icon" data-tip={tr("regionGoals.title")} aria-label={tr("regionGoals.title")}
          onClick={() => setMap(true)}><Icon.world /></button>
      </div>
      {map && <RegionGoals onClose={() => setMap(false)} />}
      {m && (m.mode === "sandbox" ? <p class="muted">{tr("achievementsView.sandbox")}</p> : <section class="ach-shop">
        <div class="shop-totals">
          <span class="num" data-tip={tr("achievements.title")}><Icon.medal />{earned.value}/{STEPS.value}</span>
          <div class="shop-actions">
            <span data-tip={tr("shop.totalTip")}>{tr("shop.total")} <b><Points n={total} /></b></span>
            <button class={"btn icon" + (open ? " on" : "")} aria-label={tr("shop.title")} data-tip={tr("shop.title")}
              aria-expanded={open} onClick={() => setOpen(!open)}><Icon.shop /></button>
          </div>
        </div>
        {open && <Shop bought={bought} unspent={unspent} />}
      </section>)}
      <ul class="rows ach-tiers">
        {TIERED.map((t) => <TierRow t={t} got={got} />)}
      </ul>
      <ul class="rows ach-firsts">
        {[...FIRSTS.filter((f) => got[f.id]), ...unearned].map((f) => {
          const a = got[f.id], name = a ? undefined : elsewhere.get(f.id);
          const tip = a ? tr("achievementsView.firstReached", { text: f.text(a), when: when(a.at) }) : [f.rule?.(), f.now?.()].filter(Boolean).join("\n");
          return (
            <li class={a ? "" : "muted"} data-tip={withShare(tip, f.id, name)}>
              {medalSlot(a, name, { metal: "gold", of: "first" })}
              <span class="grow">{f.name}</span>
              {a && <span class="val">{tr("achievementsView.day", { day: dayOf(Math.floor(a.at / 60)) })}</span>}
            </li>
          );
        })}
      </ul>
      <button type="button" class={"btn text mini ach-all" + (all ? " open" : "")} aria-expanded={all} onClick={() => setAll(!all)}><Icon.chevron />{label}</button>
    </>
  );
}
