import { useState } from "react";

import { apiRequest, ApiError } from "../api";
import LogoMark from "../components/LogoMark";

const HIGHLIGHTS = [
  "Predictions proxied server-side",
  "HttpOnly session cookie",
  "Login lockout kept in place",
];

export default function LoginPage({ onLogin }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState(null);
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(event) {
    event.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const result = await apiRequest("/ui/api/login", {
        method: "POST",
        body: { username, password },
      });
      onLogin(result.username);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Login failed.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="auth-page">
      <div className="auth-card">
        <section className="auth-hero">
          <div className="brand brand-on-dark">
            <span className="brand-mark">
              <LogoMark />
            </span>
            <span className="brand-copy">
              <strong>Late-delivery</strong>
              <span>Risk viewer</span>
            </span>
          </div>

          <div className="auth-hero-body">
            <p className="eyebrow">DataCo operations</p>
            <h1>Spot late-delivery risk before it ships.</h1>
            <p className="auth-lede">
              Score a single order against the trained approval model and
              review the decision in seconds.
            </p>
          </div>

          <ul className="auth-points">
            {HIGHLIGHTS.map((item) => (
              <li key={item}>
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M20 6 9 17l-5-5" />
                </svg>
                {item}
              </li>
            ))}
          </ul>
        </section>

        <section className="auth-panel">
          <div className="auth-panel-inner">
            <p className="eyebrow">Sign in</p>
            <h2>Welcome back</h2>
            <p className="muted">
              Use your operator credentials to open the workspace.
            </p>

            <form onSubmit={handleSubmit} className="auth-form">
              <label className="field">
                <span className="field-label">Username</span>
                <input
                  type="text"
                  name="username"
                  autoComplete="username"
                  placeholder="e.g. demo"
                  value={username}
                  onChange={(event) => setUsername(event.target.value)}
                />
              </label>
              <label className="field">
                <span className="field-label">Password</span>
                <input
                  type="password"
                  name="password"
                  autoComplete="current-password"
                  placeholder="Enter your password"
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                />
              </label>
              {error && (
                <p className="alert alert-error" role="alert">
                  {error}
                </p>
              )}
              <button
                type="submit"
                className="btn btn-primary btn-block"
                disabled={submitting}
              >
                {submitting ? "Signing in..." : "Log in"}
              </button>
            </form>

            <p className="auth-footnote">
              Access is limited to authorised operators.
            </p>
          </div>
        </section>
      </div>
    </div>
  );
}
