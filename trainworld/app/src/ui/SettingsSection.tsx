// T-7145: a Settings section; folds from its heading and right-end chevron iff it holds more than two rows.

import type { ComponentChildren } from "preact";
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { display, setDisplay } from "../game/ui";
import { t, type MessageKey } from "../i18n";
import { settingRows } from "./SettingsSearch";
import { Icon } from "./widgets";

export function SettingsSection({ title, children }: { title: MessageKey; children: ComponentChildren }) {
  const ref = useRef<HTMLElement>(null);
  const [foldable, setFoldable] = useState(false);
  const sync = () => {
    const el = ref.current;
    if (!el) return;
    const next = settingRows(el).length > 2;
    setFoldable((was) => (was === next ? was : next));
  };
  useLayoutEffect(sync);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const watch = new MutationObserver(sync);
    watch.observe(el, { childList: true, subtree: true });
    return () => watch.disconnect();
  }, []);
  const folded = foldable && display.value.foldedSettings.includes(title);
  const toggle = () => {
    const cur = display.peek().foldedSettings;
    setDisplay("foldedSettings", cur.includes(title) ? cur.filter((k) => k !== title) : [...cur, title]);
  };
  return (
    <section class="settings-sec" ref={ref} data-folded={folded ? "" : undefined}>
      {foldable
        ? <button type="button" class={"h settings-sec-h" + (folded ? "" : " open")} aria-expanded={!folded} onClick={toggle}>
            <span>{t(title)}</span>
            <Icon.chevron />
          </button>
        : <div class="h">{t(title)}</div>}
      {children}
    </section>
  );
}
