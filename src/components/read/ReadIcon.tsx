/** Check in a circle: hollow while unread, filled once read. */
export default function ReadIcon({
  filled = false,
  size = 16,
}: {
  filled?: boolean;
  size?: number;
}) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <circle
        cx="12"
        cy="12"
        r="10"
        stroke="currentColor"
        fill={filled ? "currentColor" : "none"}
      />
      <path d="m8 12.5 2.7 2.7L16 9.5" stroke={filled ? "var(--accent)" : "currentColor"} />
    </svg>
  );
}
