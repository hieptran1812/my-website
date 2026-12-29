"use client";

import { useLaterList } from "@/components/hooks/useReadingList";
import { laterStore } from "@/lib/readingList";

/** "Read later" toggle. Safe to place inside a card link. */
export default function SaveButton({
  slug,
  title,
  withLabel = false,
  className = "",
}: {
  slug: string;
  title: string;
  withLabel?: boolean;
  className?: string;
}) {
  const saved = Object.prototype.hasOwnProperty.call(useLaterList(), slug);
  const label = saved ? "Saved for later" : "Read later";
  return (
    <button
      type="button"
      onClick={(e) => {
        e.preventDefault();
        e.stopPropagation();
        laterStore.set(slug, saved ? null : { title, at: Date.now() });
      }}
      aria-pressed={saved}
      aria-label={label}
      title={label}
      className={`inline-flex items-center justify-center gap-2 rounded-full border text-sm font-medium transition-colors ${
        withLabel ? "px-4 py-2" : "w-8 h-8"
      } ${className}`}
      style={{
        borderColor: saved ? "var(--accent)" : "var(--border)",
        backgroundColor: saved ? "var(--accent)" : "var(--card-bg)",
        color: saved ? "white" : "var(--text-primary)",
      }}
    >
      <svg
        width="15"
        height="15"
        viewBox="0 0 24 24"
        fill={saved ? "currentColor" : "none"}
        stroke="currentColor"
        strokeWidth="2"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <path d="M6 3h12v18l-6-4-6 4z" />
      </svg>
      {withLabel && label}
    </button>
  );
}
