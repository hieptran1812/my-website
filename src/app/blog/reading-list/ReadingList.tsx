"use client";

import Link from "next/link";
import { useEffect, useState, useSyncExternalStore } from "react";
import { useLaterList, useProgressList } from "@/components/hooks/useReadingList";
import ReadIcon from "@/components/read/ReadIcon";
import SaveButton from "@/components/read/SaveButton";
import { categoryLabel } from "@/lib/categoryLabels";
import { readingItems, timeAgo, type ReadingItem } from "@/lib/readingItems";
import { laterStore, progressStore } from "@/lib/readingList";
import { setRead } from "@/lib/readStatus";

type Tab = "all" | "progress" | "saved";

const panel = {
  backgroundColor: "var(--card-bg)",
  borderColor: "var(--card-border)",
};
const muted = { color: "var(--text-secondary)" };

function topicOf(slug: string): string {
  const parts = slug.split("/");
  const sub =
    parts.length > 2
      ? parts[1]
          .replace(/-/g, " ")
          .replace(/\b\w/g, (c) => c.toUpperCase())
          .replace(/\b(Ai|Ci|Cd|Sre|Hpc)\b/g, (w) => w.toUpperCase())
      : "";
  return [categoryLabel(parts[0]), sub].filter(Boolean).join(" · ");
}

function ProgressBar({ ratio }: { ratio: number }) {
  return (
    <div
      role="progressbar"
      aria-valuenow={Math.round(ratio * 100)}
      aria-valuemin={0}
      aria-valuemax={100}
      className="h-1 w-full rounded-full overflow-hidden"
      style={{ backgroundColor: "var(--border)" }}
    >
      <div
        className="h-full rounded-full"
        style={{
          width: `${ratio * 100}%`,
          backgroundColor: "var(--accent)",
        }}
      />
    </div>
  );
}

function IconButton({
  label,
  onClick,
  children,
}: {
  label: string;
  onClick: () => void;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={label}
      title={label}
      className="w-8 h-8 inline-flex items-center justify-center rounded-lg transition-colors hover:bg-[var(--surface)] hover:text-[var(--accent)]"
      style={muted}
    >
      {children}
    </button>
  );
}

/** Shown when nothing is listed: the newest posts, one bookmark away. */
function Suggestions() {
  const [posts, setPosts] = useState<{ slug: string; title: string }[]>([]);
  useEffect(() => {
    const ctrl = new AbortController();
    fetch("/api/blog/posts/?page=1&limit=5", { signal: ctrl.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setPosts(d.posts))
      .catch(() => {}); // suggestions are optional
    return () => ctrl.abort();
  }, []);
  if (posts.length === 0) return null;
  return (
    <div className="mt-8">
      <h2
        className="text-[11px] font-semibold uppercase tracking-wider mb-3"
        style={muted}
      >
        Fresh articles to save
      </h2>
      <ul className="rounded-2xl border divide-y" style={panel}>
        {posts.map((p) => (
          <li
            key={p.slug}
            className="flex items-center gap-3 px-4 py-3"
            style={{ borderColor: "var(--card-border)" }}
          >
            <Link href={`/blog/${p.slug}`} className="flex-1 min-w-0 group">
              <span
                className="block text-sm font-medium group-hover:text-[var(--accent)]"
                style={{ color: "var(--text-primary)" }}
              >
                {p.title}
              </span>
              <span className="block text-xs mt-0.5" style={muted}>
                {topicOf(p.slug)}
              </span>
            </Link>
            <SaveButton slug={p.slug} title={p.title} className="shrink-0" />
          </li>
        ))}
      </ul>
    </div>
  );
}

const subscribeNever = () => () => {};

export default function ReadingList() {
  const items = readingItems(useLaterList(), useProgressList());
  // The server has no list; render nothing list-shaped until on the client,
  // so a full list never flashes the empty state first.
  const ready = useSyncExternalStore(
    subscribeNever,
    () => true,
    () => false,
  );
  const [tab, setTab] = useState<Tab>("all");
  const [query, setQuery] = useState("");
  const [undo, setUndo] = useState<{
    message: string;
    restore: () => void;
  } | null>(null);

  useEffect(() => {
    if (!undo) return;
    const t = setTimeout(() => setUndo(null), 6000);
    return () => clearTimeout(t);
  }, [undo]);

  const drop = (item: ReadingItem, asRead: boolean) => {
    const later = laterStore.getSnapshot()[item.slug];
    const progress = progressStore.getSnapshot()[item.slug];
    if (asRead) setRead(item.slug, true);
    laterStore.set(item.slug, null);
    progressStore.set(item.slug, null);
    setUndo({
      message: asRead ? "Marked as read" : "Removed",
      restore: () => {
        if (asRead) setRead(item.slug, false);
        if (later) laterStore.set(item.slug, later);
        if (progress) progressStore.set(item.slug, progress);
        setUndo(null);
      },
    });
  };

  const counts: Record<Tab, number> = {
    all: items.length,
    progress: items.filter((i) => i.ratio !== undefined).length,
    saved: items.filter((i) => i.saved).length,
  };
  const q = query.trim().toLowerCase();
  const visible = items.filter(
    (i) =>
      (tab === "all" || (tab === "saved" ? i.saved : i.ratio !== undefined)) &&
      (!q || `${i.title} ${topicOf(i.slug)}`.toLowerCase().includes(q)),
  );
  const current = items.find((i) => i.ratio !== undefined);

  return (
    <div className="max-w-3xl mx-auto px-6 py-14">
      <Link href="/blog" className="text-sm hover:underline" style={muted}>
        ← Blog
      </Link>
      <h1
        className="text-3xl font-bold mt-3 mb-1"
        style={{ color: "var(--text-primary)" }}
      >
        Reading list
      </h1>
      <p className="text-sm mb-8" style={muted}>
        Kept in this browser. Posts leave the list once you mark them read.
      </p>

      {!ready ? null : items.length === 0 ? (
        <>
          <div
            className="rounded-2xl border border-dashed px-6 py-10 text-center"
            style={{ borderColor: "var(--border)" }}
          >
            <p
              className="font-semibold mb-1"
              style={{ color: "var(--text-primary)" }}
            >
              Your list is empty
            </p>
            <p className="text-sm max-w-md mx-auto" style={muted}>
              Bookmark an article to read it later. Anything you start and
              don&apos;t finish shows up here on its own.
            </p>
          </div>
          <Suggestions />
        </>
      ) : (
        <>
          {current && (
            <Link
              href={`/blog/${current.slug}`}
              className="block rounded-2xl border p-5 mb-6 transition-shadow hover:shadow-lg"
              style={{ ...panel, borderColor: "var(--accent)" }}
            >
              <span
                className="text-[11px] font-semibold uppercase tracking-wider"
                style={{ color: "var(--accent)" }}
              >
                Pick up where you left off
              </span>
              <span
                className="block text-lg font-semibold mt-1 mb-3"
                style={{ color: "var(--text-primary)" }}
              >
                {current.title}
              </span>
              <ProgressBar ratio={current.ratio!} />
              <span className="flex justify-between text-xs mt-2" style={muted}>
                <span>
                  {Math.round(current.ratio! * 100)}% · {timeAgo(current.at)}
                </span>
                <span style={{ color: "var(--accent)" }}>Continue →</span>
              </span>
            </Link>
          )}

          <div className="flex flex-col sm:flex-row gap-2 mb-3">
            <div
              role="group"
              aria-label="Filter the reading list"
              className="inline-flex self-start gap-0.5 p-1 rounded-xl border"
              style={panel}
            >
              {(
                [
                  ["all", "All"],
                  ["progress", "In progress"],
                  ["saved", "Saved"],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  aria-pressed={tab === key}
                  onClick={() => setTab(key)}
                  className="px-3 py-1.5 rounded-lg text-[13px] font-medium whitespace-nowrap"
                  style={{
                    backgroundColor:
                      tab === key ? "var(--accent)" : "transparent",
                    color: tab === key ? "white" : "var(--text-primary)",
                  }}
                >
                  {label}
                  <span className="ml-1.5 text-xs opacity-60">
                    {counts[key]}
                  </span>
                </button>
              ))}
            </div>
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search your list…"
              aria-label="Search your list"
              className="flex-1 min-w-0 rounded-xl border px-3 py-2 text-sm outline-none focus:border-[var(--accent)]"
              style={{ ...panel, color: "var(--text-primary)" }}
            />
          </div>

          {visible.length === 0 ? (
            <p className="text-sm text-center py-10" style={muted}>
              Nothing matches.
            </p>
          ) : (
            <ul className="rounded-2xl border divide-y" style={panel}>
              {visible.map((item) => (
                <li
                  key={item.slug}
                  className="flex items-center gap-2 pl-4 pr-2 py-3"
                  style={{ borderColor: "var(--card-border)" }}
                >
                  <Link
                    href={`/blog/${item.slug}`}
                    className="flex-1 min-w-0 group"
                  >
                    <span
                      className="block text-sm font-medium group-hover:text-[var(--accent)]"
                      style={{ color: "var(--text-primary)" }}
                    >
                      {item.title}
                    </span>
                    <span className="block text-xs mt-0.5" style={muted}>
                      {topicOf(item.slug)} · {timeAgo(item.at)}
                      {item.saved && " · saved"}
                    </span>
                    {item.ratio !== undefined && (
                      <span className="flex items-center gap-2 mt-2 max-w-60">
                        <ProgressBar ratio={item.ratio} />
                        <span className="text-xs tabular-nums" style={muted}>
                          {Math.round(item.ratio * 100)}%
                        </span>
                      </span>
                    )}
                  </Link>
                  <IconButton
                    label="Mark as read"
                    onClick={() => drop(item, true)}
                  >
                    <ReadIcon />
                  </IconButton>
                  <IconButton
                    label="Remove from list"
                    onClick={() => drop(item, false)}
                  >
                    <span className="text-xl leading-none">×</span>
                  </IconButton>
                </li>
              ))}
            </ul>
          )}
        </>
      )}

      {undo && (
        <div
          role="status"
          className="fixed bottom-6 left-1/2 -translate-x-1/2 z-[60] flex items-center gap-3 rounded-full border shadow-xl px-4 py-2 text-sm whitespace-nowrap"
          style={{
            backgroundColor: "var(--surface)",
            borderColor: "var(--border)",
            color: "var(--text-primary)",
          }}
        >
          {undo.message}
          <button
            type="button"
            onClick={undo.restore}
            className="font-semibold"
            style={{ color: "var(--accent)" }}
          >
            Undo
          </button>
        </div>
      )}
    </div>
  );
}
