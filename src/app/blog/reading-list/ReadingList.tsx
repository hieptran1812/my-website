"use client";

import Link from "next/link";
import { useLaterList, useProgressList } from "@/components/hooks/useReadingList";
import {
  laterStore,
  progressStore,
  type EntryMap,
  type LaterEntry,
} from "@/lib/readingList";

const newestFirst = <T extends LaterEntry>(map: EntryMap<T>) =>
  Object.entries(map).sort(([, a], [, b]) => b.at - a.at);

function Section({
  heading,
  empty,
  items,
  onRemove,
}: {
  heading: string;
  empty: string;
  items: { slug: string; title: string; percent?: number }[];
  onRemove: (slug: string) => void;
}) {
  return (
    <div className="mb-10">
      <h2
        className="text-xl font-bold mb-4"
        style={{ color: "var(--text-primary)" }}
      >
        {heading}{" "}
        <span
          className="text-sm font-normal"
          style={{ color: "var(--text-secondary)" }}
        >
          {items.length}
        </span>
      </h2>
      {items.length === 0 ? (
        <p style={{ color: "var(--text-secondary)" }}>{empty}</p>
      ) : (
        <ul className="space-y-2">
          {items.map((item) => (
            <li
              key={item.slug}
              className="flex items-center gap-3 rounded-xl border px-4 py-3"
              style={{
                backgroundColor: "var(--card-bg)",
                borderColor: "var(--card-border)",
              }}
            >
              <Link href={`/blog/${item.slug}`} className="flex-1 min-w-0">
                <span
                  className="block font-medium hover:text-[var(--accent)]"
                  style={{ color: "var(--text-primary)" }}
                >
                  {item.title}
                </span>
                <span
                  className="block text-xs mt-1"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {item.slug.split("/")[0]}
                  {item.percent !== undefined && ` · ${item.percent}% read`}
                </span>
              </Link>
              <button
                type="button"
                onClick={() => onRemove(item.slug)}
                aria-label={`Remove ${item.title}`}
                className="px-2 text-xl leading-none"
                style={{ color: "var(--text-secondary)" }}
              >
                ×
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default function ReadingList() {
  const later = useLaterList();
  const progress = useProgressList();
  return (
    <div className="max-w-3xl mx-auto px-6 py-16">
      <h1
        className="text-3xl font-bold mb-2"
        style={{ color: "var(--text-primary)" }}
      >
        Reading list
      </h1>
      <p className="mb-10" style={{ color: "var(--text-secondary)" }}>
        Saved in this browser only.
      </p>
      <Section
        heading="Continue reading"
        empty="Nothing in progress."
        items={newestFirst(progress).map(([slug, e]) => ({
          slug,
          title: e.title,
          percent: Math.round(e.ratio * 100),
        }))}
        onRemove={(slug) => progressStore.set(slug, null)}
      />
      <Section
        heading="Saved for later"
        empty="Use the bookmark button on any article to save it here."
        items={newestFirst(later).map(([slug, e]) => ({
          slug,
          title: e.title,
        }))}
        onRemove={(slug) => laterStore.set(slug, null)}
      />
    </div>
  );
}
