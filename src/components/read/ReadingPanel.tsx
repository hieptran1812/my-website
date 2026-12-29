"use client";

import Link from "next/link";
import { useLaterList, useProgressList } from "@/components/hooks/useReadingList";
import { readingItems } from "@/lib/readingItems";

/** How many posts show before "View all" is the way to see the rest. */
const PREVIEW = 3;

/** The reading list at the top of /blog; a single line while it is empty. */
export default function ReadingPanel() {
  const items = readingItems(useLaterList(), useProgressList());
  return (
    <div
      className="mb-12 rounded-2xl border px-5 py-4"
      style={{
        backgroundColor: "var(--card-bg)",
        borderColor: "var(--card-border)",
      }}
    >
      <div className="flex items-center justify-between gap-4">
        <h2
          className="text-base font-bold"
          style={{ color: "var(--text-primary)" }}
        >
          Reading list
          {items.length > 0 && (
            <span
              className="ml-2 text-sm font-normal"
              style={{ color: "var(--text-secondary)" }}
            >
              {items.length}
            </span>
          )}
        </h2>
        <Link
          href="/blog/reading-list"
          className="text-sm font-medium whitespace-nowrap"
          style={{ color: "var(--accent)" }}
        >
          {items.length > 0 ? "View all →" : "Open →"}
        </Link>
      </div>
      {items.length > 0 && (
        <ul className="grid md:grid-cols-3 gap-3 mt-3">
          {items.slice(0, PREVIEW).map((item) => (
            <li key={item.slug} className="min-w-0">
              <Link
                href={`/blog/${item.slug}`}
                className="flex h-full flex-col justify-between gap-2 rounded-xl border p-3 hover:border-[var(--accent)]"
                style={{ borderColor: "var(--border)" }}
              >
                <span
                  className="line-clamp-2 text-sm font-medium"
                  style={{ color: "var(--text-primary)" }}
                >
                  {item.title}
                </span>
                <span
                  className="text-xs"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {item.ratio !== undefined
                    ? `${Math.round(item.ratio * 100)}% read`
                    : "Saved"}
                </span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
