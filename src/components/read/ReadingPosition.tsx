"use client";

import { useEffect, useRef, useState } from "react";
import {
  MAX_PROGRESS,
  MIN_PROGRESS,
  progressStore,
} from "@/lib/readingList";
import { getReadSnapshot, isRead } from "@/lib/readStatus";

/**
 * Remembers how far through the article the reader is and offers to jump back
 * there. It never scrolls by itself, so hash links keep working. Mount with
 * `key={slug}`.
 */
export default function ReadingPosition({
  slug,
  title,
  articleRef,
}: {
  slug: string;
  title: string;
  articleRef: React.RefObject<HTMLElement | null>;
}) {
  const [resume, setResume] = useState<number | null>(null);
  // While the offer is open, scrolling above the saved spot must not lose it.
  const pending = useRef(0);

  useEffect(() => {
    const saved = progressStore.getSnapshot()[slug];
    if (saved) {
      pending.current = saved.ratio;
      setResume(saved.ratio);
    }
    let timer: ReturnType<typeof setTimeout> | undefined;
    let latest: number | null = null;

    const flush = () => {
      clearTimeout(timer);
      timer = undefined;
      if (latest === null) return;
      const ratio = latest;
      latest = null;
      if (ratio < MIN_PROGRESS || ratio < pending.current) return;
      // Scrolling back through a finished post must not re-queue it.
      if (isRead(getReadSnapshot(), slug)) return;
      if (pending.current) {
        pending.current = 0;
        setResume(null);
      }
      progressStore.set(
        slug,
        ratio > MAX_PROGRESS ? null : { title, ratio, at: Date.now() },
      );
    };
    // Measured while scrolling, so leaving the page cannot record the next one.
    const onScroll = () => {
      const el = articleRef.current;
      if (!el) return;
      const { top, height } = el.getBoundingClientRect();
      const span = height - window.innerHeight;
      if (span <= 0) return;
      latest = Math.min(1, Math.max(0, -top / span));
      timer ??= setTimeout(flush, 500);
    };

    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("pagehide", flush);
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("pagehide", flush);
      flush();
    };
  }, [slug, title, articleRef]);

  if (resume === null) return null;

  const jump = () => {
    const el = articleRef.current;
    if (!el) return;
    pending.current = 0;
    setResume(null);
    const { top, height } = el.getBoundingClientRect();
    window.scrollTo({
      top: window.scrollY + top + resume * (height - window.innerHeight),
      behavior: "instant",
    });
  };

  return (
    <div
      role="status"
      className="fixed bottom-6 left-1/2 -translate-x-1/2 z-[60] flex items-center gap-1 rounded-full border shadow-xl pl-1 pr-2 py-1 whitespace-nowrap"
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--accent)",
      }}
    >
      <button
        type="button"
        onClick={jump}
        className="px-3 py-1.5 rounded-full text-sm font-medium"
        style={{ color: "var(--accent)" }}
      >
        Resume at {Math.round(resume * 100)}%
      </button>
      <button
        type="button"
        aria-label="Dismiss"
        onClick={() => {
          pending.current = 0;
          setResume(null);
        }}
        className="px-2 text-lg leading-none"
        style={{ color: "var(--text-secondary)" }}
      >
        ×
      </button>
    </div>
  );
}
