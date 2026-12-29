"use client";

import { useSyncExternalStore } from "react";
import { laterStore, progressStore } from "@/lib/readingList";

export function useLaterList() {
  return useSyncExternalStore(
    laterStore.subscribe,
    laterStore.getSnapshot,
    laterStore.getServerSnapshot,
  );
}

export function useProgressList() {
  return useSyncExternalStore(
    progressStore.subscribe,
    progressStore.getSnapshot,
    progressStore.getServerSnapshot,
  );
}
