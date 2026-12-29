// T-4206: each kind of event has its own share of the log, so a busy one (queries, trips arriving) cannot push out the
// demand side or the edits, and the whole stays bounded: about 10 minutes of a busy session, 30 minutes of an editing one
const CAPS = { demand: 4000, edit: 2000, other: 600, frame: 3000, gap: 3000 };
const EDIT_EVENTS = /^(edit-click|clock-post|clock-answer|clock-error|handle-|apply-|build-state|edited|error|settle|slow-)/;
function category(event: string) {
  if (event === "frame-gap") return "gap";
  if (event.startsWith("frame-")) return "frame";
  return event.startsWith("dm-") ? "demand" : EDIT_EVENTS.test(event) ? "edit" : "other";
}

export function eventLog<T extends { event: string }>(events: T[]) {
  const kept: Record<string, number> = {};
  return (entry: T) => {
    const cat = category(entry.event);
    if (kept[cat] === CAPS[cat]) events.splice(events.findIndex((x) => category(x.event) === cat), 1);
    else kept[cat] = (kept[cat] ?? 0) + 1;
    events.push(entry);
  };
}

export function previousEvents<T extends { event: string }>(events: T[]) {
  const remaining = { frame: 1500, gap: 1500, other: 800 };
  const kept: T[] = [];
  for (let i = events.length - 1; i >= 0; i--) {
    const cat = category(events[i].event);
    if (remaining[cat === "frame" || cat === "gap" ? cat : "other"]-- > 0) kept.push(events[i]);
  }
  return kept.reverse();
}
