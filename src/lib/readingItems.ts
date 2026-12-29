import type { EntryMap, LaterEntry, ProgressEntry } from "./readingList";

/** One post on the reading list, whether in progress, saved, or both. */
export interface ReadingItem {
  slug: string;
  title: string;
  /** Latest of the two timestamps. */
  at: number;
  ratio?: number;
  saved: boolean;
}

/** Merge both maps into one row per post, most recently touched first. */
export function readingItems(
  later: EntryMap<LaterEntry>,
  progress: EntryMap<ProgressEntry>,
): ReadingItem[] {
  const bySlug = new Map<string, ReadingItem>();
  for (const [slug, e] of Object.entries(progress)) {
    bySlug.set(slug, {
      slug,
      title: e.title,
      at: e.at,
      ratio: e.ratio,
      saved: false,
    });
  }
  for (const [slug, e] of Object.entries(later)) {
    const item = bySlug.get(slug);
    if (item) {
      item.saved = true;
      item.at = Math.max(item.at, e.at);
    } else {
      bySlug.set(slug, { slug, title: e.title, at: e.at, saved: true });
    }
  }
  return [...bySlug.values()].sort((a, b) => b.at - a.at);
}

const UNITS: [Intl.RelativeTimeFormatUnit, number][] = [
  ["year", 31_536_000_000],
  ["month", 2_592_000_000],
  ["week", 604_800_000],
  ["day", 86_400_000],
  ["hour", 3_600_000],
  ["minute", 60_000],
];

export function timeAgo(at: number, now = Date.now()): string {
  const rtf = new Intl.RelativeTimeFormat("en", { numeric: "auto" });
  for (const [unit, ms] of UNITS) {
    if (now - at >= ms) return rtf.format(-Math.floor((now - at) / ms), unit);
  }
  return "just now";
}
