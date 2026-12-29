"use client";

import { useReadStatus } from "@/components/hooks/useReadStatus";
import { isRead } from "@/lib/readStatus";
import ReadIcon from "./ReadIcon";

/** "✓ Read" chip; renders nothing for unread posts. */
export default function ReadBadge({
  slug,
  className = "",
}: {
  slug: string;
  className?: string;
}) {
  const map = useReadStatus();
  if (!isRead(map, slug)) return null;
  return (
    <span
      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-semibold normal-case tracking-normal whitespace-nowrap border ${className}`}
      style={{
        color: "var(--accent)",
        borderColor: "var(--accent)",
        backgroundColor: "var(--card-bg)",
      }}
    >
      <ReadIcon size={13} /> Read
    </span>
  );
}
