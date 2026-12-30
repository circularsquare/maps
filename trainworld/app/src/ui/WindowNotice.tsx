import { signal } from "@preact/signals";
import { useEffect, useLayoutEffect, useRef } from "preact/hooks";
import { notice } from "../game/world";
import { t } from "../i18n";
import { locateNodes } from "./locate";
import { Icon } from "./widgets";

const windows = signal<symbol[]>([]);
const NOTICE_MS = 7000;

export function useNoticeText(owner?: symbol, ghostBad?: string | null) {
  const n = windows.value.at(-1) === owner ? notice.value : null;
  useEffect(() => {
    if (!n) return;
    // Changing windows must not restart the seven seconds.
    const timer = setTimeout(() => {
      if (notice.peek() === n) notice.value = null;
    }, Math.ceil(n.at + NOTICE_MS - performance.now()));
    return () => clearTimeout(timer);
  }, [n]);
  const current = n && performance.now() - n.at < NOTICE_MS ? n : null;
  if (ghostBad && !current?.bad) return <p class="bad">{ghostBad}</p>;
  if (!current) return null;
  const nodes = !owner && current.bad && current.issueNodes;
  return <p class={current.bad ? "bad" : undefined} data-tip={owner ? current.text : undefined}>
    {nodes && !!nodes.length && <button class="btn icon mini fault-locate" data-tip={t("lineTitle.show")} aria-label={t("lineTitle.show")} onClick={() => locateNodes(nodes)}><Icon.locate /></button>}
    {current.text}
  </p>;
}

export function WindowNotice() {
  const owner = useRef(Symbol()).current;
  useLayoutEffect(() => {
    windows.value = [...windows.peek(), owner];
    return () => { windows.value = windows.peek().filter((id) => id !== owner); };
  }, [owner]);
  return <div class="window-notice" role="status">{useNoticeText(owner)}</div>;
}
