# T-3850: friends, then messages. Build plan

This plan is only in this reply because I have no write tool here. I read code and changed and ran nothing.

## Context

Anita approved a friends and messages design on 12-01 and held it until v0.5. She added search by display name. Friends stay opt-in and off by default, and reporting stays quiet.

That design was written without reading the server, so this plan checks it against today's code and cuts it down.

`GOALS.md` has no community goals section, so there is nothing there to measure this against. No existing goal gets further away.

**The one rule:** only people who turned friends on can be found, asked or messaged. Everyone else gets the same answer as a name that doesn't exist.

## What no longer fits from 12-01

| 12-01 design | Today | This plan |
|---|---|---|
| No player search | She added it | Search by whole name, among opted-in people |
| Three modes, a resettable friend code, and Add friend on shared networks | Name search does the same job | One on/off switch. Codes and the share button are dropped (question 1) |
| Settings kept on `twProfile` | An older server rewrites all of `players.json` (`saveProfilesLocked`, `trainworld.go:526`) and would drop unknown fields | Its own file, which an older server never touches |
| Preview mode with testers | The game can already use a local server (`?acct=local`) | One on/off server flag per feature |
| 7-day cooldown after a decline | Needs a second timer | A request lasts 30 days, answered or not |
| Mute after 3 reports in 7 days | Shared networks hide at 3 reports, with no time window (`trainworld_community.go:70`) | Muted while 3 different people's reports are open |

Three more facts from the code:

- **Hiding names:** Anita's Names inbox lists only names on leaderboards or shared networks (`trainworld_names.go:237-290`). It must also cover people with friends on, or she couldn't hide those names.
- **Save lineage:** the game reads `sig` and `lineage` on shared networks, but the server doesn't have them. Nothing here relies on them.
- **Beta:** Community is off in beta builds, so friends is too.

## Landings

| | What | Needs a server deploy | Builder minutes |
|---|---|---|---|
| 1a | Friends, server | **Yes, waits for Anita's yes** | 50 |
| 1b | Friends, game | No, but shows nothing until 1a is live | 60 |
| 2a | Messages, server | **Yes, waits for Anita's yes** | 45 |
| 2b | Messages, game and inbox | No, but shows nothing until 2a is live | 60 |

The minutes are estimates from smaller Community tasks (5-15 min) and one larger UI task (63 min). Checking is extra.

### Landing 1: friends

This is the smallest piece that is useful alone: find a friend and see their shared networks in one place.

**What the player sees**
- A Friends tab in Community. Signed in and switched off, it has two sentences and a button.
- Switched on: a name search, requests, the friends list, friends' shared networks, and blocked people.
- A dot on the Community button when a request is waiting.

**Server rules**
- **Storage:** one new file, `social/graph.json`, holds who is on, requests, friendships, blocks and reports. A friendship is stored once as a pair, so the two sides can't disagree.
- **Turning on:** needs a display name (through the existing `PUT /trainworld/name`), 60 minutes played (`accountPlayedEnough`) and no Community ban.
- **Ids:** turning on creates a random id for requests. The account id is never sent out.
- **Search:** the whole name must match, folded with `twSearchFold`. It returns up to 20 people with name, flag and number of shared networks. The searcher must have friends on too.
- **Same answer:** off, blocked, banned, hidden name and no such person all give an identical empty result. Asking a stale id gives the same 404 in each case.
- **Asking:** if the other person has already asked you, you become friends.
- **Declining:** the asker isn't told. They keep seeing "Asked" until the 30 days end, and can't ask again before then.
- **Blocking:** ends the friendship and removes requests both ways. To the blocked person, it looks as if the other turned friends off.
- **Turning off:** ends friendships and removes waiting requests. Blocks and declined requests stay, so switching off and on can't get around them.
- **Friends' networks:** a new `friends` view in `handleCommunityList`, limited to the friend set. It needs sign-in and is never cached.
- **Locks:** copy the friend set out and release its lock before taking any other.

### Landing 2: messages

**What the player sees:** a Message button on each friend, a plain conversation, and a dot when something is unread.

**Server rules**
- One file per pair in `social/threads/`, following the feedback threads: a memory index and read counts (`trainworld_feedback.go`).
- Friends only, checked on every send.
- Conversations stay readable after a friendship ends, so someone can't unfriend to stop a report. Nobody can send in them.
- Text is stripped of control and invisible characters, without the word filter, as she approved. `twCleanText` also filters words, so this needs its own small cleaner.
- The game checks every 20 seconds with a conversation open, and every 5 minutes otherwise, only for people with friends on.

## Different versions of game and server

| Case | What happens |
|---|---|
| Older game, newer server | It ignores the new flags. Requests wait up to 30 days for a newer page |
| Newer game, older server | The flag is missing from `/noritetsu/config`, so no tab shows and no calls are made |
| Game has messages, server has only friends | Friends works and there is no Message button |
| Server rolled back | Friends disappears at the next page load. Its files stay untouched and return with the newer server |
| Flag switched off in an emergency | Same as a rollback; open pages get a plain error |

An account deleted during a rollback would leave its random account id in `graph.json`, and any messages until they expire. Neither would show to anyone. I would not add an automatic cleanup: if the accounts file ever failed to load, the cleanup could wipe everyone's friends.

Order each time: server deploy, then game publish. The flag can go on with the deploy, since older games ignore it.

## Safety

**What a stranger can learn about someone who hasn't opted in: nothing from this feature.** Names already public on leaderboards and shared networks stay public there. Community search finds sharers by name today.

| Limit | Value |
|---|---|
| Requests sent | 10 per day, 20 waiting |
| Requests received | 50 waiting |
| Friends | 100 |
| Blocks | 500 |
| Message length | 500 characters, 5 line breaks |
| Messages sent | 30 per hour, 100 per day |
| Kept per conversation | Newest 200 |

**Minors play this, and the server doesn't know anyone's age beyond the 13+ rule.** That rules out:
- messages from anyone who isn't an accepted friend, and any text in a request
- pictures, files and clickable links
- group chats, suggested friends and browsing a list of people
- showing age, location, online status or last played
- public friend lists or friend counts

What it can't stop is an adult who is accepted as a friend asking a child to talk elsewhere. Blocking and reporting are the only tools for that, which is why question 2 exists.

**What is stored**

| Thing | Kept |
|---|---|
| On/off and random id | Until turned off |
| Friendships | Until either person ends them |
| Requests | 30 days |
| Blocks | Until unblocked or either account is deleted |
| Messages | 90 days |
| Reports, with the name and the last 20 messages | Until Anita decides, 90 days at most |
| Backups | Up to 7 more days |

**How a player deletes it**
- "Turn off friends" ends friendships and requests.
- "Delete conversation" removes their own copy. The other person keeps theirs until it expires.
- Deleting the account removes everything above, including their messages from other people's conversations. Copies in an open report stay until the report closes.

The privacy and terms pages must say all this before each publish.

**Check before deploy:** the privacy page promises 7 days of backups, but `deploy/shonei-backup.sh:16` defaults to 14. `deploy/README.md` says the server is set to 7. Confirm that on the server.

## Cost and moderation

- **Money:** no new service or bill. Friends data should be well under a few MB. Messages are capped at 256 MB, after which sending stops with a clear error.
- **Who can report:** only someone who received a request from that person or was their friend, once each while a report is open.
- **Mail:** one per reported person until Anita decides, through the existing mail limiter. More reports on the same person add no mail.
- **How many:** not measured. T-3821 counted 8,218 accounts with games. If a tenth turn friends on and 1 in 100 of those is reported each month, that is about 8 mails per month.
- **By itself:** the server enforces the limits, expires data, and mutes someone at 3 open reports. Muted people can't send requests or messages.
- **Anita's choices:** Keep (clears the reports), Hide name, or Ban (the existing Community ban).
- **If she does nothing:** muted people stay muted until enough reports expire at 90 days. Three people acting together could mute someone they know.
- **Quiet:** the reported person is never told and sees no count. The reporter sees "Reported".

A report about a child being approached sexually can't wait in a batch. It may also carry legal reporting duties, which I haven't researched.

## What T-5138 needs left open

- One server check, `areFriends(a, b)`.
- One function that ends a friendship, used by remove, block, turn off and account deletion, so shared editing can end there too.
- Friend ids that stay the same while a friendship lasts.

Build nothing else for it now.

## Wording, for Anita to read

**Landing 1**
- Tab: `Friends`
- Signed out: `Sign in to add friends`
- Switched off: `Friends can see each other's shared networks here. People with friends on can find you by your name and see your flag.`
- Buttons: `Turn on friends`, `Turn off friends`
- Turning off: `Turn off friends? Your friends list and requests will be deleted.` with `Turn off` and `Keep on`
- Search: `Find by name`
- Search hover: `Type the whole name`
- No result: `Nobody found`
- Result: `Maple 🇨🇦` with `3 shared networks`
- Buttons: `Add friend`, `Accept`, `Decline`, `Remove friend`, `Block`, `Unblock`, `Report`
- After asking: `Asked`
- Headings: `Requests`, `Your friends`, `Shared by friends`, `Blocked`
- Empty: `No friends yet`, `Your friends haven't shared a network yet`
- Removing: `Remove {name} from your friends?`
- Blocking: `Block {name}? They can't find you or send you requests.`
- Reporting: `Report {name}?` with `Offensive name`, `Bothering me`, `Something else`, then `Send report`
- After reporting: `Reported`
- Dot hover: `New friend request`
- Errors:
  - `You can add friends after playing with an account for 60 minutes.`
  - `That's 10 requests today. Try again tomorrow.`
  - `You have 20 requests waiting. Try again when one is answered.`
  - `You have 100 friends. Remove one first.`
  - `This person can't be added right now.`
  - `You can't send requests right now.`
  - `Friends is down right now. Try again later.`
- Delete account: `Delete your account? Its games, its leaderboard entries, its friends and its noritetsu rides go too. Games in this browser stay.`

**Landing 2**
- Buttons: `Message`, `Send`, `Delete conversation`
- Box: `Write a message`
- Note in an empty conversation: `Messages are deleted after 90 days.`
- Friendship ended: `You can't send messages here anymore.`
- Deleting: `Delete this conversation? {name} keeps their copy.`
- Blocking, replacing the line above: `Block {name}? They can't find you, send you requests or message you.`
- Reporting: `The last 20 messages will be sent to the moderator.`
- Dot hover: `New message`
- Errors:
  - `That's 30 messages this hour. Try again later.`
  - `That's 100 messages today. Try again tomorrow.`
  - `You can't send messages right now.`
  - `Messages are full right now. Try again later.`
- Delete account: add `messages` to the list

**Privacy page:** `Friends is off until you turn it on. While it is on, other players with friends on can find you by your exact display name and see your flag and how many networks you share. We store your friends, requests, blocks and reports.` Landing 2 adds: `Messages are kept for 90 days. If someone reports you, the moderator can read the last 20 messages between you.`

**Terms page:** `Don't harass people, pretend to be someone else, or ask other players for personal details.`

## Production files

- trainworld/app/src/game/friends.ts (new)
- trainworld/app/src/game/account.ts
- trainworld/app/src/game/community.ts
- trainworld/app/src/ui/Friends.tsx (new)
- trainworld/app/src/ui/Community.tsx
- trainworld/app/src/ui/community.css
- trainworld/app/src/i18n/messages/en.json
- trainworld/app/src/i18n/context.json
- trainworld/app/public/privacy.html
- trainworld/app/public/terms.html
- trainworld/tools/feedback-inbox/index.html
- trainworld/docs/ui-panels.md
- trainworld/docs/code-map.md

Landing 2b also adds `trainworld/app/src/ui/Messages.tsx` (new), and otherwise reuses this list. `en.json` and `context.json` are shared with other queued tasks, so 1b and 2b wait their turn. Each game landing adds a changelog item (area `community`) and needs a translation batch before publish.

**Server files, in `C:\Users\anita\projects\shonei-server`**
- `trainworld_friends.go`, `trainworld_friends_test.go` (new, 1a)
- `trainworld_messages.go`, `trainworld_messages_test.go` (new, 2a)
- `trainworld.go`: start the store, add routes, extend `deleteAccount` (583-611)
- `trainworld_community.go`: the `friends` view
- `trainworld_names.go`: include opted-in names
- `noritetsu.go`: `trainworldFriends` and `trainworldMessages` in `handleConfig` (719)
- `trainworld_test.go`, `cors_test.go`: route count and preflights
- `docs/trainworld-api.md`, `CLAUDE.md`, `deploy/README.md`

**Reuse:** `plain()` and `reportShare` in `game/community.ts`; `startFeedbackWatch` in `game/account.ts` for the request dot; `Named` in `ui/Flag.tsx`; `ReportAsk` and `Card` in `ui/Community.tsx`; the thread layout in `ui/FeedbackPanel.tsx`.

## Verification

1. **Server tests:**
   - Search and asking give identical answers for off, blocked, banned, hidden and missing people.
   - Two people asking at once become one friendship.
   - Turning off and on doesn't clear a block or a decline.
   - A request racing an account deletion leaves nothing behind.
   - A damaged file refuses writes and is never overwritten.
   - Every new route is rate limited.
   - Landing 2: expiry, the 3-report mute, and a report surviving an unfriend.
2. **Game:** typecheck, then one run on a local server (`?acct=local`) with two made-up accounts: turn on, find, ask, accept, see a shared network, block. In landing 2, also message, report and delete.
3. **Version check:** open the new game against the server with the flags off. There should be no tab and no calls.
4. **Screenshot:** one of the Friends tab, and one of a conversation in landing 2.
5. **Inbox:** the reported person shows up, and Keep, Hide name and Ban work.

## Open questions for Anita

1. **Can friend codes and the Add friend button on shared networks be dropped?** You approved both on 12-01, before adding name search. My pick: drop them, and add codes later if people with common names can't find each other.
2. **Should messages be built right after friends?** My pick: publish friends first, then decide. Private messages between strangers' accounts are the part with real risk to minors, and you would be the only moderator. Legal duties for services with messaging (the UK's Online Safety Act, for one) should be checked before a yes.

VERDICT: simplest
