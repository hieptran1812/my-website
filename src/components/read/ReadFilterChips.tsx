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
      className="inline-flex items-center gap-0.5 h-10 p-1 rounded-xl border"
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--border)",
      }}
    >
      {READ_FILTERS.map((f) => {
        const active = value === f.key;
        const n = counts?.[f.key];
        return (
          <button
            key={f.key}
            type="button"
            aria-pressed={active}
            onClick={() => onChange(f.key)}
            className="inline-flex items-center gap-1.5 h-full px-3 rounded-lg text-[13px] font-medium whitespace-nowrap transition-colors duration-150"
            style={{
              backgroundColor: active ? "var(--accent)" : "transparent",
              color: active ? "white" : "var(--text-primary)",
            }}
          >
            {f.label}
            {n !== undefined && (
              <span
                className="text-xs font-normal tabular-nums"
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
