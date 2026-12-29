"use client";

import React from "react";

interface Props {
  value: string;
  onChange: (text: string) => void;
  failed: boolean;
}

/** The "my notes on this article" box at the top of the Notes panel. */
export default function ArticleNote({ value, onChange, failed }: Props) {
  return (
    <div className="bh-article-note">
      <label htmlFor="bh-article-note">Notes on this article</label>
      <textarea
        id="bh-article-note"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="Write down what you want to remember…"
      />
      <span className={failed ? "error" : undefined} role="status">
        {failed
          ? "Couldn't save: browser storage is full or blocked."
          : value
            ? "Saved in this browser"
            : ""}
      </span>
    </div>
  );
}
