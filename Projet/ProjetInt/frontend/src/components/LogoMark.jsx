export default function LogoMark({ size = 18 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      aria-hidden="true"
    >
      <path d="M5 18C9 17.2 14.5 13.5 19 6" />
      <circle cx="5" cy="18" r="2.1" fill="currentColor" stroke="none" />
      <circle cx="19" cy="6" r="2.1" fill="currentColor" stroke="none" />
    </svg>
  );
}
