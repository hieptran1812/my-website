"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useReadStatus } from "@/components/hooks/useReadStatus";
import { isReadFilter, type ReadFilter } from "@/lib/readStatus";

interface Page<T> {
  posts: T[];
  total: number;
  hasMore: boolean;
  page: number;
}

/**
 * Read/unread filtering for the server-paginated /blog listing, mirrored in
 * `?status=`. The server cannot see localStorage, so the read slugs go in a
 * POST body. Every page of one result set uses the same read snapshot (no
 * skipped or repeated rows); a changed read map restarts from page 1.
 */
export function useStatusListing<T>(limit: number) {
  const readMap = useReadStatus();
  const [status, setStatusState] = useState<ReadFilter>("all");
  const [result, setResult] = useState<(Page<T> & { key: object }) | null>(
    null,
  );
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(false);
  const request = useRef<AbortController | null>(null);
  // Identity of the current (status, readMap) pair; results from any other
  // pair are stale and never shown.
  const keyRef = useRef<object>({});

  useEffect(() => {
    const q = new URLSearchParams(window.location.search).get("status");
    if (isReadFilter(q)) setStatusState(q);
  }, []);

  const setStatus = useCallback((next: ReadFilter) => {
    setStatusState(next);
    const url = new URL(window.location.href);
    if (next === "all") url.searchParams.delete("status");
    else url.searchParams.set("status", next);
    window.history.replaceState(null, "", url);
  }, []);

  const load = useCallback(
    async (page: number, previous: T[]) => {
      request.current?.abort();
      const ctrl = new AbortController();
      request.current = ctrl;
      const key = keyRef.current;
      setLoading(true);
      setError(false);
      try {
        const res = await fetch("/api/blog/posts/", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            status,
            readSlugs: Object.keys(readMap),
            page,
            limit,
          }),
          signal: ctrl.signal,
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        setResult({
          key,
          posts: [...previous, ...(data.posts as T[])],
          total: data.pagination.total,
          hasMore: data.pagination.hasMore,
          page,
        });
        setLoading(false);
      } catch (e) {
        if (ctrl.signal.aborted) return;
        console.error("Error filtering posts:", e);
        setError(true);
        setLoading(false);
      }
    },
    [status, readMap, limit],
  );

  useEffect(() => {
    keyRef.current = {};
    setResult(null);
    if (status !== "all") load(1, []);
    else setLoading(false);
    return () => request.current?.abort();
  }, [status, load]);

  const current = result && result.key === keyRef.current ? result : null;

  return {
    status,
    setStatus,
    posts: current?.posts ?? [],
    total: current?.total ?? 0,
    hasMore: current?.hasMore ?? false,
    pending: status !== "all" && !current && !error,
    loading,
    error,
    loadMore: () => {
      if (current && !loading) load(current.page + 1, current.posts);
    },
    retry: () => load(current ? current.page + 1 : 1, current?.posts ?? []),
  };
}
