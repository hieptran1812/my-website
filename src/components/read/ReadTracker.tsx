"use client";

import { useEffect, useRef } from "react";
import { useReadStatus } from "@/components/hooks/useReadStatus";
import ReadIcon from "./ReadIcon";
import { isRead, setRead } from "@/lib/readStatus";

/** Visible-tab time needed before reaching the end counts as reading. */
const MIN_DWELL_MS = 60_000;
/** Very short posts need less: a third of their stated read time. */
function requiredDwell(readTime?: string): number {
  const minutes = parseInt(readTime ?? "", 10);
  return minutes > 0 ? Math.min(MIN_DWELL_MS, minutes * 20_000) : MIN_DWELL_MS;
}

/**
 * Sits right after the article body. Marks the post read once its end has been
 * on screen AND the tab has been visible long enough, and offers a manual
 * toggle. Mount with `key={slug}` so each post starts fresh.
 * `auto={false}` (paywalled teaser) leaves only the toggle.
 */
export default function ReadTracker({
  slug,
  readTime,
  auto = true,
}: {
  slug: string;
  readTime?: string;
  auto?: boolean;
}) {
  const read = isRead(useReadStatus(), slug);
  const ref = useRef<HTMLDivElement>(null);
  // Set by the manual toggle: the reader's choice beats auto-marking.
  const manual = useRef(false);

  useEffect(() => {
    const end = ref.current;
    if (!end || !auto) return;
    const need = requiredDwell(readTime);
    let visibleMs = 0;
    let since = document.visibilityState === "visible" ? Date.now() : null;
    let reachedEnd = false;
    // Auto-mark at most once per visit, so a later unmark is never undone.
    let done = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const check = () => {
      clearTimeout(timer);
      if (done || manual.current || !reachedEnd) return;
      const total = visibleMs + (since === null ? 0 : Date.now() - since);
      if (total >= need) {
        done = true;
        setRead(slug, true);
      } else if (since !== null) timer = setTimeout(check, need - total);
    };

    const onVisibility = () => {
      if (document.visibilityState === "visible") {
        since ??= Date.now();
      } else if (since !== null) {
        visibleMs += Date.now() - since;
        since = null;
      }
      check();
    };

    const observer = new IntersectionObserver(([entry]) => {
      // Sticky, and a jump straight past the end counts as reaching it.
      if (entry.isIntersecting || entry.boundingClientRect.top < 0) {
        reachedEnd = true;
      }
      check();
    });
    observer.observe(end);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      clearTimeout(timer);
      observer.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [slug, readTime, auto]);

  return (
    <div ref={ref} className="flex justify-center my-8">
      <button
        type="button"
        onClick={() => {
          manual.current = true;
          setRead(slug, !read);
        }}
        aria-pressed={read}
        className="inline-flex items-center gap-2 px-4 py-2 rounded-full border text-sm font-medium transition-colors"
        style={{
          borderColor: read ? "var(--accent)" : "var(--border)",
          backgroundColor: read ? "var(--accent)" : "var(--surface)",
          color: read ? "white" : "var(--text-primary)",
        }}
      >
        <ReadIcon filled={read} />
        {read ? "Read · click to unmark" : "Mark as read"}
      </button>
    </div>
  );
}
