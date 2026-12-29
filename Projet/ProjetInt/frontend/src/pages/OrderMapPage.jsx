import { useEffect, useState } from "react";

import { apiRequest, ApiError } from "../api";
import OrderArcMap from "../components/OrderArcMap";
import PageHeader from "../components/PageHeader";
import { formatDays } from "../format";

function formatCount(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toLocaleString("en-US") : "0";
}

export default function OrderMapPage() {
  const [data, setData] = useState(null);
  const [selectedId, setSelectedId] = useState("");
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    apiRequest("/ui/api/order-map")
      .then((payload) => {
        if (cancelled) return;
        setData(payload);
        setSelectedId(payload.orders?.[0]?.order_id ?? "");
        setError(null);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err instanceof ApiError
              ? err.message
              : "Could not load the order map.",
          );
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const orders = data?.orders ?? [];
  const row =
    orders.find((order) => order.order_id === selectedId) ?? orders[0] ?? null;

  return (
    <>
      <PageHeader
        eyebrow="Geography"
        title="Order map"
        description="Approximate lines from each sampled order's coordinates to its destination country center."
      />

      {error && (
        <p className="alert alert-warning" role="alert">
          {error}
        </p>
      )}

      {loading && (
        <div className="card loading-card">
          <span className="spinner" aria-hidden="true" />
          <p className="muted">Loading the order map...</p>
        </div>
      )}

      {!loading && !error && data && orders.length === 0 && (
        <p className="alert alert-info">
          No mapped orders are available. Left out:{" "}
          {formatCount(data.left_out_orders)} orders (
          {Number(data.left_out_pct).toFixed(1)}%).
        </p>
      )}

      {!loading && !error && data && row && (
        <section className="card map-card">
          <div className="map-toolbar">
            <label className="field map-select">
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
            <span className="count-pill">
              Sample of {orders.length} orders
            </span>
          </div>

          <OrderArcMap order={row} />

          <div className="map-details">
            <div className="metrics-row metrics-three">
              <div className="metric-card">
                <span className="metric-label">Destination country</span>
                <strong className="metric-value metric-value-sm">
                  {row.destination_country}
                </strong>
              </div>
              <div className="metric-card">
                <span className="metric-label">Shipping mode</span>
                <strong className="metric-value metric-value-sm">
                  {row.shipping_mode}
                </strong>
              </div>
              <div className="metric-card">
                <span className="metric-label">Scheduled shipping days</span>
                <strong className="metric-value metric-value-sm">
                  {formatDays(row.scheduled_days)}
                </strong>
              </div>
            </div>

            <p className="caption muted">
              Approximate line, not the actual delivery route
            </p>
            <p className="caption muted">
              Random sample of {orders.length} mapped orders (
              {formatCount(data.mapped_orders)} mapped of{" "}
              {formatCount(data.total_orders)} unique orders). Left out:{" "}
              {formatCount(data.left_out_orders)} orders (
              {Number(data.left_out_pct).toFixed(1)}%) with an unmapped
              destination country.
            </p>
          </div>
        </section>
      )}
    </>
  );
}
