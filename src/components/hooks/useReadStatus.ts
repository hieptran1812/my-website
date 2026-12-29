"use client";

import { useSyncExternalStore } from "react";
import {
  getReadSnapshot,
  getServerReadSnapshot,
  subscribeReadStatus,
  type ReadMap,
} from "@/lib/readStatus";

export function useReadStatus(): ReadMap {
  return useSyncExternalStore(
    subscribeReadStatus,
    getReadSnapshot,
    getServerReadSnapshot,
  );
}
