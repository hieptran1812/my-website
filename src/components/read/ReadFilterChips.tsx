"use client";

import { READ_FILTERS, type ReadFilter } from "@/lib/readStatus";

export default function ReadFilterChips({
  value,
  onChange,
  counts,
}: {
  value: ReadFilter;
  onChange: (v: ReadFilter) => void;
  counts?: Partial<Record<ReadFilter, number>>;
}) {
  return (
    <div
      role="group"
      aria-label="Filter by reading status"
      className="flex flex-wrap items-center justify-center gap-2"
    >
      <span
        className="shrink-0 text-[11px] font-semibold uppercase tracking-wider"
        style={{ color: "var(--text-secondary)" }}
      >
        Status
      </span>
      {READ_FILTERS.map((f) => {
        const active = value === f.key;
        const n = counts?.[f.key];
        return (
          <button
            key={f.key}
            type="button"
            aria-pressed={active}
            onClick={() => onChange(f.key)}
            className="shrink-0 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-sm border transition-colors duration-150"
            style={{
              backgroundColor: active ? "var(--accent)" : "var(--surface)",
              borderColor: active ? "var(--accent)" : "var(--border)",
              color: active ? "white" : "var(--text-primary)",
            }}
          >
            {f.label}
            {n !== undefined && (
              <span
                className="text-xs tabular-nums"
                style={{ opacity: active ? 0.85 : 0.55 }}
              >
                {n.toLocaleString("en-US")}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}
