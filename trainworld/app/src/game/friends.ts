import { effect, signal } from "@preact/signals";
import { accountConfig, api, ApiError, friendsState, session } from "./account";
import { communityOn, plain } from "./community";
import { t } from "../i18n";

export interface Person {
  id: string;
  name: string;
  flag?: string;
  shares: number;
  reported?: boolean;
}
export type Reason = "offensive" | "bothering" | "other";
export type FriendsView = { on: false } | {
  on: true;
  requests: Person[];
  asked: Person[];
  friends: Person[];
  blocked: Pick<Person, "id" | "name">[];
};

export const friendsOn = () => communityOn() && accountConfig.value?.trainworldFriends === true;
export const friendsView = signal<FriendsView | null>(null);
export const banned = signal(false);
const path = "trainworld/friends";
let revision = 0;

effect(() => {
  void session.value;
  revision++;
  friendsView.value = null;
  banned.value = false;
});

export async function friendError(e: unknown, asking = false): Promise<void> {
  if (e instanceof ApiError) {
    switch (e.code) {
      case "banned":
        banned.value = true;
        friendsView.value = null;
        friendsState.value = { ...friendsState.peek(), on: false, requests: 0 };
        return;
      case "off": return loadFriends();
      case "gone":
      case "cant-add":
        if (e.code === "gone" && !asking) return loadFriends();
        throw new Error(t("friends.cantAdd"));
      case "ask-daily": throw new Error(t("friends.daily"));
      case "ask-waiting": throw new Error(t("friends.waiting"));
      case "friends-full": throw new Error(t("friends.full"));
      case "blocks-full": throw new Error(t("community.errBusy"));
      case "need-name": case "bad-name": throw Object.assign(plain(e, "friends"), { code: e.code });
    }
  }
  throw plain(e, "friends");
}

async function call(method: string, suffix = "", body?: unknown, asking = false) {
  if (!friendsOn() || !session.peek()) return;
  const current = ++revision;
  try {
    const view = await api<FriendsView>(method, path + suffix, body);
    if (current !== revision) return;
    banned.value = false;
    friendsView.value = view;
    friendsState.value = { ...friendsState.peek(), on: view.on, requests: view.on ? view.requests.length : 0 };
  } catch (e) {
    if (current === revision) await friendError(e, asking);
  }
}

export const loadFriends = () => call("GET");
export const turnOn = () => call("PUT", "", { on: true });
export const turnOff = () => call("PUT", "", { on: false });
export const ask = (id: string) => call("PUT", "/" + id, undefined, true);
export const drop = (id: string) => call("DELETE", "/" + id);
export const block = (id: string) => call("PUT", "/" + id + "/block");
export const unblock = (id: string) => call("DELETE", "/" + id + "/block");
export const report = (id: string, reason: Reason) => call("POST", "/" + id + "/report", { reason });

export async function findPeople(q: string) {
  const owner = session.peek();
  const current = revision;
  try {
    const result = await api<{ people: Person[] }>("GET", path + "/find?q=" + encodeURIComponent(q));
    if (owner === session.peek()) return result.people;
  } catch (e) {
    if (current === revision) await friendError(e);
  }
  return undefined;
}
