"use client";

export default function ListingLoadError() {
  return (
    <div
      role="alert"
      className="flex flex-col min-h-screen items-center justify-center px-4 text-center"
    >
      <h1 className="text-2xl font-bold mb-2">Could not load the articles</h1>
      <p className="mb-6">The server took too long or returned an error.</p>
      <button
        type="button"
        onClick={() => window.location.reload()}
        className="rounded-lg bg-blue-600 px-5 py-2 text-white hover:bg-blue-700"
      >
        Try again
      </button>
    </div>
  );
}
