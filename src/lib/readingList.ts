/**
 * "Read later" queue and in-progress positions, kept in localStorage. Each is a
 * `{ slug: entry }` map that carries the title, so the reading list page needs
 * no server call.
 */

export interface LaterEntry {
  title: string;
  at: number;
}

export interface ProgressEntry extends LaterEntry {
  /** How far through the article body, 0..1. */
  ratio: number;
}

export type EntryMap<T> = Readonly<Record<string, T>>;

/** Positions outside this band are "not started" or "finished". */
export const MIN_PROGRESS = 0.05;
export const MAX_PROGRESS = 0.95;

function createStore<T extends LaterEntry>(
  key: string,
  valid: (e: T) => boolean,
) {
  const empty: EntryMap<T> = {};
  const listeners = new Set<() => void>();
  let cache: EntryMap<T> | null = null;

  const emit = () => listeners.forEach((l) => l());

  function getSnapshot(): EntryMap<T> {
    if (typeof window === "undefined") return empty;
    if (cache !== null) return cache;
    const out: Record<string, T> = {};
    try {
      const parsed: unknown = JSON.parse(
        window.localStorage.getItem(key) ?? "{}",
      );
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        for (const [slug, e] of Object.entries(parsed as Record<string, T>)) {
          if (
            e &&
            typeof e.title === "string" &&
            Number.isFinite(e.at) &&
            valid(e)
          ) {
            out[slug] = e;
          }
        }
      }
    } catch {
      // corrupt or blocked storage reads as empty
    }
    cache = out;
    return cache;
  }

  function onStorage(e: StorageEvent) {
    if (e.key !== null && e.key !== key) return;
    cache = null;
    emit();
  }

  return {
    getSnapshot,
    getServerSnapshot: () => empty,
    subscribe(listener: () => void) {
      if (listeners.size === 0) {
        window.addEventListener("storage", onStorage);
        cache = null;
      }
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
        if (listeners.size === 0) {
          window.removeEventListener("storage", onStorage);
        }
      };
    },
    /** `null` removes the entry. */
    set(slug: string, entry: T | null) {
      if (typeof window === "undefined" || !slug) return;
      cache = null; // never overwrite what another tab wrote
      const current = getSnapshot();
      if (!entry && !Object.prototype.hasOwnProperty.call(current, slug)) return;
      const next: Record<string, T> = { ...current };
      if (entry) next[slug] = entry;
      else delete next[slug];
      cache = next;
      try {
        window.localStorage.setItem(key, JSON.stringify(next));
      } catch {
        // quota or private mode: lasts until reload
      }
      emit();
    },
  };
}

export const laterStore = createStore<LaterEntry>("blog-later:v1", () => true);

export const progressStore = createStore<ProgressEntry>(
  "blog-progress:v1",
  (e) => e.ratio >= MIN_PROGRESS && e.ratio <= MAX_PROGRESS,
);

/** A finished article leaves both lists. */
export function clearFinished(slug: string): void {
  laterStore.set(slug, null);
  progressStore.set(slug, null);
}
