// The clock worker's URL lacks the page query, so it gets the same choice at init.
export let published = new URLSearchParams(globalThis.location?.search).get("published") === "1";

export function setPublished(value: boolean) {
  published = value;
}

const devOr8800 = Boolean(import.meta.env?.DEV) || globalThis.location?.port === "8800";
export const localExtras = () => !published && devOr8800;
