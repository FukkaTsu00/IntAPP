export default function SourceNotice({
  synthetic,
  source_label,
  fallback_reason,
}) {
  if (synthetic) {
    return (
      <p className="alert alert-warning" role="status">
        SYNTHETIC DEMO DATA - {fallback_reason}
      </p>
    );
  }
  return (
    <p className="caption muted source-caption">
      Demo data: {source_label}. Validation split only.
    </p>
  );
}
