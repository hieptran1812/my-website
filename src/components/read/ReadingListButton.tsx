"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { useLaterList, useProgressList } from "@/components/hooks/useReadingList";
import { readingItems } from "@/lib/readingItems";

const PREVIEW = 5;
const muted = { color: "var(--text-secondary)" };

/**
 * Navbar entry for the reading list, shown in the blog section: a bookmark with
 * a count, opening a short preview.
 */
export default function ReadingListButton() {
  const pathname = usePathname();
  const items = readingItems(useLaterList(), useProgressList());
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => setOpen(false), [pathname]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  if (!pathname.startsWith("/blog")) return null;

  const label = `Reading list, ${items.length} ${items.length === 1 ? "post" : "posts"}`;

  return (
    // Not positioned on phones, so the panel spans the navbar instead of
    // hanging off the left edge of the screen.
    <div ref={ref} className="sm:relative">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        aria-label={label}
        title="Reading list"
        className="relative w-9 h-9 inline-flex items-center justify-center rounded-full border transition-colors hover:text-[var(--accent)] hover:border-[var(--accent)]"
        style={{
          borderColor: open ? "var(--accent)" : "var(--border)",
          color: open ? "var(--accent)" : "var(--text-secondary)",
        }}
      >
        <svg
          width="16"
          height="16"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <path d="M6 3h12v18l-6-4-6 4z" />
        </svg>
        {items.length > 0 && (
          <span
            className="absolute -top-1 -right-1 min-w-4 h-4 px-1 rounded-full text-[10px] font-bold leading-4 text-white text-center"
            style={{ backgroundColor: "var(--accent)" }}
          >
            {items.length > 99 ? "99+" : items.length}
          </span>
        )}
      </button>

      {open && (
        <div
          className="absolute right-4 sm:right-0 left-4 sm:left-auto top-full mt-3 sm:w-80 rounded-2xl border shadow-2xl overflow-hidden"
          style={{
            backgroundColor: "var(--surface)",
            borderColor: "var(--border)",
          }}
        >
          <div
            className="px-4 py-3 border-b text-sm font-semibold"
            style={{
              borderColor: "var(--border)",
              color: "var(--text-primary)",
            }}
          >
            Reading list
          </div>
          {items.length === 0 ? (
            <p className="px-4 py-6 text-sm text-center" style={muted}>
              Nothing yet. Bookmark an article to keep it here.
            </p>
          ) : (
            <ul className="max-h-80 overflow-y-auto">
              {items.slice(0, PREVIEW).map((item) => (
                <li key={item.slug}>
                  <Link
                    href={`/blog/${item.slug}`}
                    onClick={() => setOpen(false)}
                    className="block px-4 py-2.5 hover:bg-[var(--accent-subtle)]"
                  >
                    <span
                      className="line-clamp-2 text-sm"
                      style={{ color: "var(--text-primary)" }}
                    >
                      {item.title}
                    </span>
                    {item.ratio === undefined ? (
                      <span className="block text-xs mt-1" style={muted}>
                        Saved
                      </span>
                    ) : (
                      <span className="flex items-center gap-2 mt-1.5">
                        <span
                          className="h-1 flex-1 rounded-full overflow-hidden"
                          style={{ backgroundColor: "var(--border)" }}
                        >
                          <span
                            className="block h-full"
                            style={{
                              width: `${item.ratio * 100}%`,
                              backgroundColor: "var(--accent)",
                            }}
                          />
                        </span>
                        <span className="text-xs tabular-nums" style={muted}>
                          {Math.round(item.ratio * 100)}%
                        </span>
                      </span>
                    )}
                  </Link>
                </li>
              ))}
            </ul>
          )}
          <Link
            href="/blog/reading-list"
            onClick={() => setOpen(false)}
            className="block px-4 py-3 border-t text-sm font-medium text-center hover:bg-[var(--accent-subtle)]"
            style={{ borderColor: "var(--border)", color: "var(--accent)" }}
          >
            {items.length > PREVIEW
              ? `View all ${items.length} →`
              : "Open reading list →"}
          </Link>
        </div>
      )}
    </div>
  );
}
