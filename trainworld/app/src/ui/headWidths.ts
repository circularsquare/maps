/** `.sort-arrow` and the button's gap beside it, in px */
const ARROW = 11;
/** what the header's name cell keeps before a heading may take room from it, in px: about 90 of name and a row's bullet */
const NAME_ROOM = 120;

/** Forget the widths `fitHeads` gave a list's columns. */
export function clearHeads(list: HTMLElement) {
  for (const p of [...list.style]) if (p.startsWith("--head-")) list.style.removeProperty(p);
}

/** T-8596: a list's columns for its headings. What gives way: first the room the names have past NAME_ROOM, then the
 * heading, cut. No column goes under the width it has without its heading, so a list whose headings fit is untouched.
 * A grid list (Cities) is widened on its head cell, whose own text sizes no column (style.css); the others through
 * `--head-<class>`, which the column's cells take as their least width. `drop` hides columns, on the plain widths. */
export function fitHeads(head: HTMLElement, drop?: () => void) {
  const list = head.parentElement!;
  const grid = getComputedStyle(list).display === "grid";
  const cols = [...head.querySelectorAll<HTMLElement>(":scope > .sort-btn.val")];
  clearHeads(list);
  for (const b of cols) {
    b.style.minWidth = "";
    b.removeAttribute("data-cut");
  }
  drop?.();
  const ctx = document.createElement("canvas").getContext("2d");
  if (!ctx) return;
  const wants: { b: HTMLElement; have: number; more: number; cut: boolean }[] = [];
  for (const b of cols) {
    const have = b.offsetWidth, label = b.querySelector<HTMLElement>(".sort-label")!;
    if (!have) continue;
    const style = getComputedStyle(b);
    ctx.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
    const text = label.textContent!, lines = label.classList.contains("wrap") ? text.split(/[ \u200b]/) : [text];
    const words = Math.ceil(Math.max(...lines.map((s) => ctx.measureText(s).width)));
    const more = words + (b.classList.contains("on") ? ARROW : 0) - have;
    // words that fit are never cut for their arrow's sake
    if (more > 0) wants.push({ b, have, more, cut: words > have });
  }
  if (!wants.length) return;
  // a grid column has always made room for its arrow
  const owed = (w: (typeof wants)[number]) => grid && !w.cut;
  const spare = Math.max(0, (head.firstElementChild as HTMLElement).offsetWidth - NAME_ROOM);
  const share = Math.min(1, spare / wants.reduce((sum, w) => sum + (owed(w) ? 0 : w.more), 0));
  for (const w of wants) {
    const { b, have, more, cut } = w;
    const got = owed(w) ? more : Math.floor(more * share);
    if (got > 0) {
      if (grid) b.style.minWidth = `${have + got}px`;
      // a column's own class is the third: "sort-btn val w-riders"
      else list.style.setProperty(`--head-${b.classList[2]}`, `${have + got}px`);
    }
    if (got < more && cut) b.setAttribute("data-cut", "");
  }
}
