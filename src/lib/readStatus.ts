/**
 * Which posts this browser has read, kept in localStorage as one
 * `{ slug: readAtMs }` map. Listings read it once; nothing goes to a server
 * except as the filter body of the paginated /blog listing.
 */

import { clearFinished } from "./readingList";

export const READ_STORAGE_KEY = "blog-read:v1";

export type ReadMap = Readonly<Record<string, number>>;

export type ReadFilter = "all" | "unread" | "read";

export const READ_FILTERS: { key: ReadFilter; label: string }[] = [
  { key: "all", label: "All" },
  { key: "unread", label: "Unread" },
  { key: "read", label: "Read" },
];

export const isReadFilter = (v: unknown): v is ReadFilter =>
  v === "all" || v === "unread" || v === "read";

export function parseReadMap(raw: string | null): ReadMap {
  if (!raw) return {};
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return {};
    }
    const out: Record<string, number> = {};
    for (const [slug, at] of Object.entries(parsed)) {
      if (typeof at === "number" && Number.isFinite(at)) out[slug] = at;
    }
    return out;
  } catch {
    return {};
  }
}

export const isRead = (map: ReadMap, slug: string): boolean =>
  Object.prototype.hasOwnProperty.call(map, slug);

export function matchesReadFilter(
  map: ReadMap,
  slug: string,
  filter: ReadFilter,
): boolean {
  return filter === "all" || isRead(map, slug) === (filter === "read");
}

const EMPTY: ReadMap = {};
const listeners = new Set<() => void>();
// Snapshot cache: useSyncExternalStore needs a stable reference until the data
// actually changes. `null` = re-read storage on next access.
let cache: ReadMap | null = null;

function emit() {
  for (const l of listeners) l();
}

export function getReadSnapshot(): ReadMap {
  if (typeof window === "undefined") return EMPTY;
  if (cache === null) {
    try {
      cache = parseReadMap(window.localStorage.getItem(READ_STORAGE_KEY));
    } catch {
      cache = EMPTY; // storage blocked
    }
  }
  return cache;
}

/** The server has no reading history: everything renders as unread. */
export const getServerReadSnapshot = (): ReadMap => EMPTY;

function onStorage(e: StorageEvent) {
  if (e.key !== null && e.key !== READ_STORAGE_KEY) return;
  cache = null;
  emit();
}

export function subscribeReadStatus(listener: () => void): () => void {
  if (listeners.size === 0) {
    window.addEventListener("storage", onStorage);
    cache = null; // another tab may have written while nothing was listening
  }
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
    if (listeners.size === 0) window.removeEventListener("storage", onStorage);
  };
}

export function setRead(slug: string, read: boolean, now = Date.now()): void {
  if (typeof window === "undefined" || !slug) return;
  // Re-read before writing so a mark made in another tab is never overwritten.
  cache = null;
  const current = getReadSnapshot();
  if (isRead(current, slug) === read) return;
  const next: Record<string, number> = { ...current };
  if (read) {
    next[slug] = now;
    clearFinished(slug);
  } else delete next[slug];
  cache = next;
  try {
    window.localStorage.setItem(READ_STORAGE_KEY, JSON.stringify(next));
  } catch {
    // quota or private mode: the mark lasts until reload
  }
  emit();
}
