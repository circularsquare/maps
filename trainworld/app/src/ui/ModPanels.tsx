import { h, render } from "preact";
import { useLayoutEffect, useRef, useState } from "preact/hooks";
import { worldSinceLoad } from "../game/achievements";
import { choosing } from "../game/loading";
import { openBox } from "../game/modBox";
import { runningMods, setMod, showMods, startMods, writeFailed, type Mod } from "../game/mods";
import { t, tRich } from "../i18n";
import { gameStamp, leavingGame } from "../workers/clockClient";
import { Icon } from "./widgets";

function ModTag() {
  return <strong class="mod-tag">{t("mods.tag")}</strong>;
}

export function ModIssue({ name, text }: { name: string; text: string }) {
  return <div class="mod-issue" role="alert"><ModTag /> {tRich("mods.issue", {
    name: <bdi>{name}</bdi>, message: <bdi class="mod-message">{text}</bdi>,
  })}</div>;
}

function CopyError({ text }: { text: string }) {
  const [state, setState] = useState<"" | "done" | "show">("");
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setState("done");
      setTimeout(() => setState(""), 2000);
    } catch { setState("show"); }
  };
  return <>
    <button class="btn text" onClick={copy}>{state === "done" ? t("copyPanel.copied") : t("mods.copyError")}</button>
    {state === "show" && <input readOnly value={text} aria-label={t("mods.copyError")} ref={el => el?.select()} />}
  </>;
}

function Panel({ mod }: { mod: Mod }) {
  const root = useRef<HTMLDivElement>(null);
  const [error, setError] = useState("");
  useLayoutEffect(() => {
    let next = 0, timer: number | undefined, last = "";
    const show = () => {
      timer = undefined;
      next = performance.now() + 1000;
      setError(last);
    };
    const close = openBox(mod, {
      root: root.current!,
      error(text, line) {
        last = line ? t("mods.syntax", { line: String(line), error: text }) : text;
        if (timer === undefined) timer = window.setTimeout(show, Math.max(0, next - performance.now()));
      },
    });
    return () => { clearTimeout(timer); close(); };
  }, [mod.id, mod.page]);
  const label = t("mods.close", { name: mod.name });
  const issue = writeFailed.value === mod.name ? t("mods.full") : error;
  return <div class="mod-panel">
    <div class="guide-head">
      <ModTag /> <bdi>{mod.name}</bdi>
      <button class="btn icon guide-x" aria-label={label} data-tip={label} onClick={() => setMod(mod, false)}><Icon.cross /></button>
    </div>
    <div class="mod-frame" ref={root} />
    {issue && <div class="mod-error">
      <ModIssue name={mod.name} text={issue} />
      <CopyError key={issue} text={`${t("mods.tag")} ${t("mods.issue", { name: mod.name, message: issue })}`} />
    </div>}
  </div>;
}

function ModPanels() {
  if (choosing.value || leavingGame.value || !worldSinceLoad.value) return null;
  return <div class="mod-panels" key={gameStamp.value}>
    {runningMods.value.map(mod => <Panel key={mod.id} mod={mod} />)}
  </div>;
}

export function mountModPanels(container: HTMLElement) {
  if (!showMods) return;
  startMods();
  const root = document.createElement("div");
  container.append(root);
  render(h(ModPanels, null), root);
}
