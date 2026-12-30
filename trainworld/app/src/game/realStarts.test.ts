// docs/ui-windows.md "A new game" — The new game sheet
(globalThis as { location?: unknown }).location ??= { search: "", hash: "", href: "http://localhost/" };
const { clickRegion, networkOf, pickNames, REAL_STARTS, widerNetwork } = await import("./realStarts");

function check(ok: boolean, claim: string) {
  if (!ok) throw new Error(claim);
}

const taiwan = clickRegion([], "tac");
check(taiwan.length === 10 && taiwan[0] === "tai" && networkOf(taiwan)?.id === "tw", "Taichung starts Taiwan in Taipei");
check(clickRegion(taiwan, "tac").length === 0, "repeat clears Taiwan");
check(pickNames(taiwan).length === 1 && pickNames(taiwan)[0].name === "Taiwan" && !widerNetwork(taiwan), "whole country");
for (const id of ["tai", "kao"]) {
  const city = clickRegion(taiwan, id);
  check(networkOf(city)?.id === id && widerNetwork(city)?.id === "tw", "city before country");
  check(!clickRegion(city, id).length, "repeat clears city");
  check(clickRegion(city, "tac") === taiwan, "another Taiwan region picks the country");
}
const london = clickRegion(["tai"], "lon");
check(networkOf(london)?.id === "lon" && pickNames(london)[0].name === "London", "London replaces Taipei");
check(clickRegion(london, "none") === london, "unavailable region leaves pick alone");
const part = ["kao", "tai"];
check(!networkOf(part) && pickNames(part).map(row => row.regions[0]).join() === part.join(), "partial country stays in click order");
const many = REAL_STARTS.filter(row => !row.country).slice(0, 60).map(row => row.start);
check(!networkOf(many) && pickNames(many).length === 60, "60 individual regions");
export {};
