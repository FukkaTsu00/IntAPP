import { useEffect, useRef, useState } from "react";

import { apiRequest, ApiError } from "../api";
import PageHeader from "../components/PageHeader";
import SourceNotice from "../components/SourceNotice";
import StateMultiSelect from "../components/StateMultiSelect";
import { buildQueueQuery, formatDateTime, formatScore } from "../format";

export default function RiskQueuePage() {
  const [meta, setMeta] = useState(null);
  const [filters, setFilters] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);
  const [downloadError, setDownloadError] = useState(null);
  const [downloading, setDownloading] = useState(false);

  const requestSeq = useRef(0);
  const skipInitialFetch = useRef(false);

  useEffect(() => {
    let cancelled = false;

    async function loadInitial() {
      try {
        const data = await apiRequest("/ui/api/risk-queue");
        if (cancelled) return;
        setMeta({
          synthetic: data.synthetic,
          source_label: data.source_label,
          fallback_reason: data.fallback_reason,
          min_date: data.min_date,
          max_date: data.max_date,
          states: data.states,
          csv_filename: data.csv_filename,
        });
        skipInitialFetch.current = true;
        setFilters({
          start: data.start_date,
          end: data.end_date,
          states: [],
          threshold: data.threshold,
        });
        setResult({
          flagged_count: data.flagged_count,
          matching_count: data.matching_count,
          rows: data.rows,
        });
        setError(null);
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof ApiError
              ? err.message
              : "Could not load the risk queue.",
          );
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    loadInitial();
    return () => {
      cancelled = true;
      requestSeq.current += 1;
    };
  }, []);

  async function fetchQueue(nextFilters) {
    const requestId = ++requestSeq.current;
    setLoading(true);
    setDownloadError(null);
    try {
      const data = await apiRequest(
        `/ui/api/risk-queue${buildQueueQuery(nextFilters)}`,
      );
      if (requestId !== requestSeq.current) return;
      setMeta((previous) => ({
        ...(previous ?? {}),
        synthetic: data.synthetic,
        source_label: data.source_label,
        fallback_reason: data.fallback_reason,
        min_date: data.min_date,
        max_date: data.max_date,
        states: data.states,
        csv_filename: data.csv_filename,
      }));
      setResult({
        flagged_count: data.flagged_count,
        matching_count: data.matching_count,
        rows: data.rows,
      });
      setError(null);
    } catch (err) {
      if (requestId !== requestSeq.current) return;
      setError(
        err instanceof ApiError
          ? err.message
          : "Could not load the risk queue.",
      );
      setResult(null);
    } finally {
      if (requestId === requestSeq.current) setLoading(false);
    }
  }

  useEffect(() => {
    if (!filters) return undefined;
    if (skipInitialFetch.current) {
      skipInitialFetch.current = false;
      return undefined;
    }
    const timer = setTimeout(() => {
      fetchQueue(filters);
    }, 200);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filters]);

  function updateFilters(patch) {
    setFilters((previous) => ({ ...previous, ...patch }));
  }

  async function handleDownload() {
    if (!result || result.flagged_count === 0 || !filters) return;
    setDownloadError(null);
    setDownloading(true);
    try {
      const response = await fetch(
        `/ui/api/risk-queue.csv${buildQueueQuery(filters)}`,
        { credentials: "same-origin" },
      );
      if (!response.ok) {
        let detail = `Download failed (HTTP ${response.status}).`;
        try {
          const payload = await response.json();
          if (typeof payload?.detail === "string") detail = payload.detail;
        } catch {
          // Keep the generic download message.
        }
        throw new ApiError(response.status, detail);
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = meta?.csv_filename || "risk_queue.csv";
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setDownloadError(
        err instanceof ApiError ? err.message : "Download failed.",
      );
    } finally {
      setDownloading(false);
    }
  }

  return (
    <>
      <PageHeader
        eyebrow="Operations"
        title="Risk queue"
        description="Orders scored by the approval-time model, filtered by approval date, customer state and risk threshold."
      />

      {meta && <SourceNotice {...meta} />}

      {error && (
        <p className="alert alert-error" role="alert">
          {error}
        </p>
      )}

      {!meta && loading && (
        <div className="card loading-card">
          <span className="spinner" aria-hidden="true" />
          <p className="muted">Loading the risk queue...</p>
        </div>
      )}

      {meta && filters && (
        <>
          <section className="card filter-card" aria-label="Risk queue filters">
            <div className="card-head">
              <div>
                <h3>Filters</h3>
                <p className="card-hint">
                  Narrow the queue by approval date, customer state or risk
                  threshold.
                </p>
              </div>
            </div>

            <div className="field-grid cols-3">
              <label className="field">
                <span className="field-label">Approved from</span>
                <input
                  type="date"
                  value={filters.start}
                  min={meta.min_date}
                  max={meta.max_date}
                  onChange={(event) =>
                    updateFilters({ start: event.target.value })
                  }
                />
              </label>
              <label className="field">
                <span className="field-label">Approved to</span>
                <input
                  type="date"
                  value={filters.end}
                  min={meta.min_date}
                  max={meta.max_date}
                  onChange={(event) =>
                    updateFilters({ end: event.target.value })
                  }
                />
              </label>
              <StateMultiSelect
                options={meta.states}
                value={filters.states}
                onChange={(states) => updateFilters({ states })}
              />
            </div>

            <div className="threshold-field">
              <div className="threshold-head">
                <span className="field-label">Risk score threshold</span>
                <output className="threshold-output">
                  {filters.threshold.toFixed(2)}
                </output>
              </div>
              <input
                type="range"
                min="0"
                max="1"
                step="0.01"
                value={filters.threshold}
                aria-label="Risk score threshold"
                onChange={(event) =>
                  updateFilters({ threshold: Number(event.target.value) })
                }
              />
              <div className="threshold-scale" aria-hidden="true">
                <span>0.00</span>
                <span>1.00</span>
              </div>
            </div>
          </section>

          {result ? (
            <div className={loading ? "queue-results is-updating" : "queue-results"}>
              <div className="metrics-row">
                <div className="metric-card">
                  <span className="metric-label">Flagged orders</span>
                  <strong className="metric-value">
                    {result.flagged_count.toLocaleString("en-US")}
                  </strong>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Matching filters</span>
                  <strong className="metric-value">
                    {result.matching_count.toLocaleString("en-US")}
                  </strong>
                </div>
              </div>

              <p className="caption muted">
                Flagged means risk score &gt;= {filters.threshold.toFixed(2)}.
                Orders are sorted by risk score, highest first.
              </p>

              <section className="card table-card">
                <div className="card-head card-head-split">
                  <div>
                    <h3>Flagged orders</h3>
                    <p className="card-hint">
                      {result.flagged_count.toLocaleString("en-US")} of{" "}
                      {result.matching_count.toLocaleString("en-US")} matching
                      orders.
                    </p>
                  </div>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={handleDownload}
                    disabled={
                      result.flagged_count === 0 || downloading || loading
                    }
                  >
                    {downloading
                      ? "Preparing..."
                      : "Download flagged orders (CSV)"}
                  </button>
                </div>

                {downloadError && (
                  <p className="alert alert-error" role="alert">
                    {downloadError}
                  </p>
                )}

                {result.rows.length === 0 ? (
                  <p className="alert alert-info">
                    No orders meet the current filters and threshold.
                  </p>
                ) : (
                  <div className="table-scroll">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Order ID</th>
                          <th>Approved at</th>
                          <th>Customer state</th>
                          <th className="num">Risk score</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.rows.map((row) => (
                          <tr key={row.order_id}>
                            <td className="mono">{row.order_id}</td>
                            <td>{formatDateTime(row.order_approved_at)}</td>
                            <td>{row.customer_state}</td>
                            <td className="num">
                              {formatScore(row.risk_score)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>
            </div>
          ) : (
            loading && (
              <div className="card loading-card">
                <span className="spinner" aria-hidden="true" />
                <p className="muted">Updating the risk queue...</p>
              </div>
            )
          )}
        </>
      )}
    </>
  );
}
