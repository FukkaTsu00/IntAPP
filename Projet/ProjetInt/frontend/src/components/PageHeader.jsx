export default function PageHeader({
  eyebrow,
  title,
  description,
  children,
}) {
  return (
    <header className="page-head">
      <div>
        {eyebrow && <p className="eyebrow eyebrow-dark">{eyebrow}</p>}
        <h2>{title}</h2>
        {description && <p className="muted">{description}</p>}
      </div>
      {children}
    </header>
  );
}
