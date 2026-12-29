import { useEffect, useRef, useState } from "react";

import { apiRequest, ApiError } from "../api";
import PageHeader from "../components/PageHeader";
import SourceNotice from "../components/SourceNotice";
import { formatScore } from "../format";

export default function OrderDetailPage() {
  const [meta, setMeta] = useState(null);
  const [orders, setOrders] = useState([]);
  const [selectedId, setSelectedId] = useState("");
  const [detail, setDetail] = useState(null);
  const [listError, setListError] = useState(null);
  const [detailError, setDetailError] = useState(null);
  const [loadingList, setLoadingList] = useState(true);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const detailSeq = useRef(0);

  useEffect(() => {
    let cancelled = false;
    apiRequest("/ui/api/orders")
      .then((data) => {
        if (cancelled) return;
        setMeta({
          synthetic: data.synthetic,
          source_label: data.source_label,
          fallback_reason: data.fallback_reason,
        });
        setOrders(data.orders ?? []);
        setSelectedId(data.orders?.[0]?.order_id ?? "");
        setListError(null);
      })
      .catch((err) => {
        if (!cancelled) {
          setListError(
            err instanceof ApiError
              ? err.message
              : "Could not load the orders.",
          );
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingList(false);
      });
    return () => {
      cancelled = true;
      detailSeq.current += 1;
    };
  }, []);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return undefined;
    }
    const requestId = ++detailSeq.current;
    let cancelled = false;
    setLoadingDetail(true);
    setDetailError(null);
    apiRequest(`/ui/api/orders/${encodeURIComponent(selectedId)}`)
      .then((data) => {
        if (cancelled || requestId !== detailSeq.current) return;
        setDetail(data);
      })
      .catch((err) => {
        if (cancelled || requestId !== detailSeq.current) return;
        setDetail(null);
        setDetailError(
          err instanceof ApiError
            ? err.message
            : "Could not load the order detail.",
        );
      })
      .finally(() => {
        if (!cancelled && requestId === detailSeq.current) {
          setLoadingDetail(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [selectedId]);

  return (
    <>
      <PageHeader
        eyebrow="Operations"
        title="Order detail"
        description="Inspect the score and input features for a single order."
      />

      {meta && <SourceNotice {...meta} />}

      {listError && (
        <p className="alert alert-error" role="alert">
          {listError}
        </p>
      )}

      {loadingList && (
        <div className="card loading-card">
          <span className="spinner" aria-hidden="true" />
          <p className="muted">Loading orders...</p>
        </div>
      )}

      {!loadingList && !listError && orders.length === 0 && (
        <p className="alert alert-info">No orders are available.</p>
      )}

      {!loadingList && !listError && orders.length > 0 && (
        <div className="detail-layout">
          <section className="card">
            <div className="detail-select">
              <label className="field">
                <span className="field-label">Order ID</span>
                <select
                  value={selectedId}
                  onChange={(event) => setSelectedId(event.target.value)}
                >
                  {orders.map((order) => (
                    <option key={order.order_id} value={order.order_id}>
                      {order.order_id}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {detailError && (
              <p className="alert alert-error" role="alert">
                {detailError}
              </p>
            )}

            {loadingDetail && !detail && (
              <div className="loading-inline">
                <span className="spinner" aria-hidden="true" />
                <span className="muted">Loading order detail...</span>
              </div>
            )}

            {detail && (
              <>
                <div className="metrics-row metrics-three">
                  <div className="metric-card">
                    <span className="metric-label">Risk score</span>
                    <strong className="metric-value metric-value-sm">
                      {formatScore(detail.risk_score)}
                    </strong>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">Approved at</span>
                    <strong className="metric-value metric-value-sm">
                      {detail.order_approved_at}
                    </strong>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">Customer state</span>
                    <strong className="metric-value metric-value-sm">
                      {detail.customer_state}
                    </strong>
                  </div>
                </div>

                <p className="caption muted detail-note">
                  Input features are shown for context only, not as explanations
                  of the score. Scores come from the real approval-time model
                  and depend on the order&apos;s input features.
                </p>
              </>
            )}
          </section>

          {detail && (
            <section className="card table-card">
              <div className="card-head card-head-split">
                <div>
                  <h3>Input features</h3>
                  <p className="card-hint">
                    Values supplied to the model for this order.
                  </p>
                </div>
                <span className="count-pill">
                  {detail.features.length} features
                </span>
              </div>
              <div className="table-scroll table-tall">
                <table className="data-table feature-table">
                  <thead>
                    <tr>
                      <th>Feature</th>
                      <th>Value</th>
                    </tr>
                  </thead>
                  <tbody>
                    {detail.features.map((item) => (
                      <tr key={item.feature}>
                        <td className="feature-name">{item.feature}</td>
                        <td className="mono feature-value">{item.value}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </div>
      )}
    </>
  );
}
