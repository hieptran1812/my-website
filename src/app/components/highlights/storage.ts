import type { Highlight } from "./types";

const KEY_PREFIX = "blog-highlights:";

export function loadHighlights(slug: string): Highlight[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(KEY_PREFIX + slug);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed as Highlight[];
  } catch {
    return [];
  }
}

export function saveHighlights(slug: string, highlights: Highlight[]): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(
      KEY_PREFIX + slug,
      JSON.stringify(highlights),
    );
  } catch {
    // quota exceeded or disabled
  }
}

export function createId(): string {
  return (
    Date.now().toString(36) + Math.random().toString(36).slice(2, 8)
  );
}

/** Free-form note for a whole article, one plain string per slug. */
export const NOTE_KEY_PREFIX = "blog-note:";

export function loadNote(slug: string): string {
  if (typeof window === "undefined") return "";
  try {
    return window.localStorage.getItem(NOTE_KEY_PREFIX + slug) ?? "";
  } catch {
    return "";
  }
}

/** Returns false when the browser refused the write (quota, storage blocked). */
export function saveNoteText(slug: string, text: string): boolean {
  if (typeof window === "undefined") return false;
  try {
    if (text) window.localStorage.setItem(NOTE_KEY_PREFIX + slug, text);
    else window.localStorage.removeItem(NOTE_KEY_PREFIX + slug);
    return true;
  } catch {
    return false;
  }
}
