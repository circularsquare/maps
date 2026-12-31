# How can I give riders cat ears?

Open Cities, click the medal and click the shop button beside Total. Click a picture to see that hat on three riders.

You earn points for each achievement, including each tier. Hover over a medal or an empty spot to see how many. You also earn points for each [[points-and-goals|region goal]]. By the time a region reaches {{app/src/game/goalRules.ts:GOAL_SHARES[4]|0}}% transit share, you’ve earned {{app/src/game/goalRules.ts:GOAL_POINTS[0]+GOAL_POINTS[1]+GOAL_POINTS[2]+GOAL_POINTS[3]+GOAL_POINTS[4]|0}} achievement points from its goals. That is for a region with up to {{app/src/game/big-regions.json:double.overMillions|0}}M trips a day, and [[points-and-goals|bigger regions]] give more.

A pale medal is one you earned in another game. Its points count only in that game.

You can spend your unspent points on hats and return a hat to get the points back. You keep your medals.

Watch riders disembark with Faces on. Some will wear the hats you bought, in any city. Buying another hat leaves your chances of seeing cat ears the same.

You keep your hats and points in this game. A copy starts with the same collection. You can shop independently in each copy. In sandbox you can’t earn points or shop.

Exact rule: `docs/ui-windows.md` "Achievements", `docs/ui-map.md` "Life at stations".
In the code: `app/src/game/shop.ts` `points`, `changePurchase`, `hatAt`, `app/src/map/faces.ts` `pickLook`
