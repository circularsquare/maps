// docs/demand-rules.md "Who travels and where to" M37a: the zones near an attraction share its visitors
import "./testBrowser";
import { packAttractions, sharesOf, visitorsFrom } from "./attractions";

const rows = [7, 8, -9].map((id) => [id, `Sight ${id}`, 0, 0, 1000, 0, "museum"]) as Parameters<typeof packAttractions>[0]["rows"];
const a = packAttractions({ rows, shares: { "-9": ["sin", 1000], "7": ["ram", 622, "jer", 378] } });
const same = (got: unknown, want: unknown, what: string) => {
  if (JSON.stringify(got) !== JSON.stringify(want)) throw Error(`${what}: ${JSON.stringify(got)}, expected ${JSON.stringify(want)}`);
};

same([visitorsFrom(a, 0, ["jer"]), visitorsFrom(a, 0, ["ram"])], [378, 622], "each zone sends its share");
same(visitorsFrom(a, 0, ["jer", "ram"]), 1000, "two zones add up to the attraction's visitors");
same(visitorsFrom(a, 0, []), 0, "no zone sends nobody");
same(visitorsFrom(a, 1, ["jer"]), 1000, "an attraction with one zone near it has all its visitors from there");
same([visitorsFrom(a, 2, ["sin"]), visitorsFrom(a, 2, ["joo"])], [1000, 0], "a zone left out of an entry sends nobody");
same([...sharesOf(a, 0)!.keys(), sharesOf(a, 1)], ["ram", "jer", null], "the zones that share each attraction");
same(visitorsFrom(packAttractions({ rows }), 0, ["jer"]), 1000, "a list without shares gives every zone all the visitors");
