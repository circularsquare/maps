// T-2124, T-2179: the achievements view, opened from the medal at the top of the Cities tab
// (ui/Achievements.tsx). Each tiered achievement is its name, a medal or an empty place for each tier
// under it, and at the right a ring in the achievement's colour filling from zero toward the next tier
// with the figure in the middle. Then the firsts, a gold medal or an empty place each, the day at the right.

import { earned, STEPS, shownDemandFigures, FIRSTS, short, TIERED, tierKey, tierText, when, type Tiered } from "../../game/achievements";
import { awards, hats, points, type Hat } from "../../game/shop";
import { postShop } from "../../workers/clockClient";
import { sprite, type Mood } from "../../map/faces";
import { dayOf } from "../../game/format";
import { t as tr, tNumber } from "../../i18n";
import { moneyState } from "../../game/money";
import type { Achieved } from "../../workers/saveFile";
import { Medal, METALS } from "../Achievements";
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
function withShare(tip: string, key: string): string {
  const s = shareOfPlayers(key);
  return [tip, tr("shop.points", { n: awards.get(key)! }), s && tr("achievementsView.players", { share: s })].filter(Boolean).join("\n");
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
            const a = got[tierKey(t.id, x)];
            return a
              ? <span class="ach-slot" data-tip={withShare(tr("achievementsView.tierReached", { text: tierText(t.id, x, a), when: when(a.at) }), tierKey(t.id, x))}><Medal metal={METALS[k]} of={t.id} /></span>
              : <span class="ach-slot empty" data-tip={withShare(tierText(t.id, x), tierKey(t.id, x))} />;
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

function Picture({ id, mood }: { id: Hat; mood: Mood }) {
  // Privacy browsers can add noise when a canvas is read back as an image.
  const draw = useCallback((canvas: HTMLCanvasElement | null) => {
    if (canvas) sprite({ mood, expr: "", acc: id, child: false, hair: "", tint: 0, skin: -1 }, canvas);
  }, [id, mood]);
  return <canvas ref={draw} aria-hidden="true" />;
}

function Shop({ bought, unspent }: { bought: Set<string>; unspent: number }) {
  const [open, setOpen] = useState(false);
  const [preview, setPreview] = useState<Hat>("cat");
  return (
    <section class="ach-shop">
      <button class={"btn text ach-all" + (open ? " open" : "")} aria-expanded={open} onClick={() => setOpen(!open)}>
        <Icon.chevron />{tr("shop.title")}
      </button>
      {open && <>
        <div class="shop-preview" data-tip={tr("shop.preview")}>
          <Picture id={preview} mood="happy" /><Picture id={preview} mood="tired" /><Picture id={preview} mood="sad" />
        </div>
        <div class="shop-balance" data-tip={tr("shop.unspentTip")}>{tr("shop.unspent")} <b class="num">{tNumber(unspent)}</b></div>
        {hats.map(({ id, price }) => {
          const owned = bought.has(id), short = !owned && unspent < price;
          const name = hatNames[id](), cost = tr("shop.points", { n: price });
          return (
            <div class="shop-item" key={id}>
              <button class="btn text shop-pic" aria-pressed={preview === id} data-tip={tr("shop.preview")} onClick={() => setPreview(id)}>
                <Picture id={id} mood="happy" />{name}
              </button>
              <span class="num muted" data-tip={cost}>{cost}</span>
              <span data-tip={owned ? tr("shop.returnTip") : short ? tr("shop.short") : cost}>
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
      </>}
    </section>
  );
}

export function AchievementsView() {
  useEffect(loadAchievementCounts, []);
  const m = moneyState.value, got = m?.achievements ?? {};
  const bought = new Set(m?.bought);
  const { total, unspent } = points(m, bought);
  // T-4705: the hidden firsts not yet earned are listed only on request
  const [all, setAll] = useState(false);
  const unearned = FIRSTS.filter((f) => !got[f.id] && (all || !f.hidden));
  const label = tr(all ? "achievementsView.showFewer" : "achievementsView.showAll");
  return (
    <>
      <div class="title">
        <span class="ach-mark"><Icon.medal /></span>
        <span class="name">{tr("achievementsView.title")}</span>
      </div>
      {m && (m.mode === "sandbox" ? <p class="muted">{tr("achievementsView.sandbox")}</p> : <>
        <div class="shop-totals">
          <span class="num" data-tip={tr("achievements.title")}><Icon.medal />{earned.value}/{STEPS.value}</span>
          <span data-tip={tr("shop.totalTip")}>{tr("shop.total")} <b class="num">{tNumber(total)}</b></span>
        </div>
        <Shop bought={bought} unspent={unspent} />
      </>)}
      <ul class="rows ach-tiers">
        {TIERED.map((t) => <TierRow t={t} got={got} />)}
      </ul>
      <ul class="rows ach-firsts">
        {[...FIRSTS.filter((f) => got[f.id]), ...unearned].map((f) => {
          const a = got[f.id];
          return (
            <li class={a ? "" : "muted"} data-tip={withShare(a ? tr("achievementsView.firstReached", { text: f.text(a), when: when(a.at) }) : [f.rule?.(), f.now?.()].filter(Boolean).join("\n"), f.id)}>
              <span class={"ach-slot" + (a ? "" : " empty")}>{a && <Medal metal="gold" of="first" />}</span>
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
