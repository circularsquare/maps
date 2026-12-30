import { signal } from "@preact/signals";

export const perfText = signal("");

export function Debug() {
  return <pre id="debug">{perfText.value}</pre>;
}
