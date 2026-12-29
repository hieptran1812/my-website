import type { Metadata } from "next";
import ReadingList from "./ReadingList";

export const metadata: Metadata = {
  title: "Reading list | Hiep Tran",
  robots: { index: false },
};

export default function ReadingListPage() {
  return <ReadingList />;
}
