import { lazy, Suspense, useEffect, useState } from "react";

import { apiRequest } from "./api";
import LogoMark from "./components/LogoMark";
import AssistantPage from "./pages/AssistantPage";
import LoginPage from "./pages/LoginPage";
import OrderDetailPage from "./pages/OrderDetailPage";
import RiskQueuePage from "./pages/RiskQueuePage";
import ScoreOrderPage from "./pages/ScoreOrderPage";
import UploadPage from "./pages/UploadPage";

const OrderMapPage = lazy(() => import("./pages/OrderMapPage"));

const PAGES = [
  {
    id: "risk-queue",
    label: "Risk queue",
    icon: (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <path d="M4 6h16" />
        <path d="M4 12h10" />
        <path d="M4 18h7" />
        <circle cx="19" cy="15" r="2.4" />
      </svg>
    ),
  },
  {
    id: "order-detail",
    label: "Order detail",
    icon: (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <circle cx="11" cy="11" r="6.5" />
        <path d="m20 20-4.2-4.2" />
      </svg>
    ),
  },
  {
    id: "upload",
    label: "Upload",
    icon: (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <path d="M12 16V4" />
        <path d="m7 9 5-5 5 5" />
        <path d="M5 15v4a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-4" />
      </svg>
    ),
  },
  {
    id: "score-order",
    label: "Score order",
    icon: (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <path d="M4 18V9" />
        <path d="M10 18V5" />
        <path d="M16 18v-7" />
        <path d="M22 18H2" />
      </svg>
    ),
  },
  {
    id: "assistant",
    label: "Assistant",
    icon: (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <path d="M21 12a8 8 0 0 1-8 8H5l-2 2V9a8 8 0 0 1 8-8h2a8 8 0 0 1 8 8z" />
        <path d="M8.5 10.5h.01" />
        <path d="M12.5 10.5h.01" />
        <path d="M16.5 10.5h.01" />
      </svg>
    ),
  },
  {
    id: "order-map",
    label: "Order map",
    icon: (
      <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <circle cx="12" cy="12" r="8.5" />
        <path d="M3.5 12h17" />
        <path d="M12 3.5c2.6 2.4 4 5.2 4 8.5s-1.4 6.1-4 8.5c-2.6-2.4-4-5.2-4-8.5s1.4-6.1 4-8.5z" />
      </svg>
    ),
  },
];

function pageFromHash() {
  const raw = window.location.hash.replace(/^#\/?/, "");
  return PAGES.some((page) => page.id === raw) ? raw : "risk-queue";
}

function renderPage(pageId) {
  switch (pageId) {
    case "order-detail":
      return <OrderDetailPage />;
    case "upload":
      return <UploadPage />;
    case "score-order":
      return <ScoreOrderPage />;
    case "assistant":
      return <AssistantPage />;
    case "order-map":
      return (
        <Suspense
          fallback={
            <div className="card loading-card">
              <span className="spinner" aria-hidden="true" />
              <p className="muted">Loading the order map...</p>
            </div>
          }
        >
          <OrderMapPage />
        </Suspense>
      );
    case "risk-queue":
    default:
      return <RiskQueuePage />;
  }
}

export default function App() {
  const [session, setSession] = useState({
    loading: true,
    authenticated: false,
    username: null,
  });
  const [activePage, setActivePage] = useState(pageFromHash);

  useEffect(() => {
    let cancelled = false;
    apiRequest("/ui/api/session")
      .then((data) => {
        if (!cancelled) {
          setSession({
            loading: false,
            authenticated: Boolean(data.authenticated),
            username: data.username ?? null,
          });
        }
      })
      .catch(() => {
        if (!cancelled) {
          setSession({ loading: false, authenticated: false, username: null });
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    function handleHashChange() {
      setActivePage(pageFromHash());
    }
    function handleUnauthorized() {
      setSession({ loading: false, authenticated: false, username: null });
    }
    window.addEventListener("hashchange", handleHashChange);
    window.addEventListener("ui:unauthorized", handleUnauthorized);
    return () => {
      window.removeEventListener("hashchange", handleHashChange);
      window.removeEventListener("ui:unauthorized", handleUnauthorized);
    };
  }, []);

  function navigate(pageId) {
    setActivePage(pageId);
    if (window.location.hash !== `#/${pageId}`) {
      window.location.hash = `#/${pageId}`;
    }
  }

  async function handleLogout() {
    try {
      await apiRequest("/ui/api/logout", { method: "POST" });
    } catch {
      // The local session is cleared even if the server call fails.
    }
    setSession({ loading: false, authenticated: false, username: null });
    if (window.location.hash) {
      window.history.replaceState(null, "", window.location.pathname);
      setActivePage("risk-queue");
    }
  }

  if (session.loading) {
    return (
      <div className="splash">
        <div className="splash-mark">
          <LogoMark size={22} />
        </div>
        <p>Loading workspace...</p>
      </div>
    );
  }

  if (!session.authenticated) {
    return (
      <LoginPage
        onLogin={(username) =>
          setSession({ loading: false, authenticated: true, username })
        }
      />
    );
  }

  const initial = (session.username || "?").slice(0, 1).toUpperCase();

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark">
            <LogoMark />
          </span>
          <span className="brand-copy">
            <strong>Late-delivery</strong>
            <span>Risk viewer</span>
          </span>
        </div>

        <div className="nav-group">
          <span className="nav-label">Workspace</span>
          <nav aria-label="Pages">
            {PAGES.map((page) => (
              <button
                key={page.id}
                type="button"
                className={`nav-item${activePage === page.id ? " active" : ""}`}
                aria-current={activePage === page.id ? "page" : undefined}
                onClick={() => navigate(page.id)}
              >
                {page.icon}
                {page.label}
              </button>
            ))}
          </nav>
        </div>

        <div className="sidebar-footer">
          <div className="user-chip">
            <span className="avatar">{initial}</span>
            <span className="user-meta">
              <span className="user-name">{session.username}</span>
              <span className="user-role">Signed in</span>
            </span>
          </div>
          <button
            type="button"
            className="btn btn-ghost-on-dark"
            onClick={handleLogout}
          >
            Log out
          </button>
        </div>
      </aside>

      <main className="main">{renderPage(activePage)}</main>
    </div>
  );
}
