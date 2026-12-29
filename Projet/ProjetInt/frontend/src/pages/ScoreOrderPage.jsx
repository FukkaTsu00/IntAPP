import { useEffect, useState } from "react";

import { apiRequest, ApiError } from "../api";
import { buildItems } from "../items";

const EMPTY_ITEM = {
  category: "",
  department: "",
  quantity: "1",
  total: "",
  discount_rate: "0",
};

function cleanText(value) {
  return String(value ?? "").trim();
}

function clampPercent(value) {
  return Math.max(0, Math.min(100, value * 100));
}

export default function ScoreOrderPage() {
  const [fixed, setFixed] = useState(null);
  const [loadError, setLoadError] = useState(null);

  const [orderDate, setOrderDate] = useState("2017-01-15");
  const [orderTime, setOrderTime] = useState("14:30");
  const [shippingMode, setShippingMode] = useState("");
  const [paymentType, setPaymentType] = useState("DEBIT");
  const [market, setMarket] = useState("LATAM");
  const [customerSegment, setCustomerSegment] = useState("");
  const [destinationRegion, setDestinationRegion] = useState("Caribbean");
  const [destinationCountry, setDestinationCountry] =
    useState("Dominican Republic");
  const [destinationState, setDestinationState] = useState("Santo Domingo");
  const [destinationCity, setDestinationCity] = useState("Santo Domingo");
  const [customerState, setCustomerState] = useState("Santo Domingo");

  const [items, setItems] = useState([
    {
      category: "Electronics",
      department: "Fan Shop",
      quantity: "1",
      total: "159.99",
      discount_rate: "0.10",
    },
  ]);

  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    let cancelled = false;
    apiRequest("/ui/api/score-order/options")
      .then((data) => {
        if (cancelled) return;
        const enums = data.fixed_enums;
        setFixed(enums);
        setShippingMode(enums.shipping_mode.values[0]);
        setCustomerSegment(enums.customer_segment.values[0]);
        setPaymentType((previous) =>
          enums.payment_type.values.includes(previous)
            ? previous
            : enums.payment_type.values[0],
        );
        setMarket((previous) =>
          enums.market.values.includes(previous)
            ? previous
            : enums.market.values[0],
        );
      })
      .catch((err) => {
        if (!cancelled) {
          setLoadError(
            err instanceof ApiError
              ? err.message
              : "Could not load the contract options.",
          );
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  function updateItem(index, field, value) {
    setItems((previous) =>
      previous.map((item, itemIndex) =>
        itemIndex === index ? { ...item, [field]: value } : item,
      ),
    );
  }

  function addItem() {
    setItems((previous) => [...previous, { ...EMPTY_ITEM }]);
  }

  function removeItem(index) {
    setItems((previous) =>
      previous.filter((_, itemIndex) => itemIndex !== index),
    );
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setError(null);
    setResult(null);

    let preparedItems;
    try {
      preparedItems = buildItems(items);
    } catch (err) {
      setError(err.message);
      return;
    }

    const time = orderTime.length === 5 ? `${orderTime}:00` : orderTime;
    const payload = {
      order_date: `${orderDate}T${time}`,
      shipping_mode: shippingMode,
      payment_type: paymentType,
      market,
      destination_region: cleanText(destinationRegion),
      destination_country: cleanText(destinationCountry),
      destination_state: cleanText(destinationState),
      destination_city: cleanText(destinationCity),
      customer_segment: customerSegment,
      customer_state: cleanText(customerState),
      items: preparedItems,
    };

    setSubmitting(true);
    try {
      const prediction = await apiRequest("/ui/api/score-order/predict", {
        method: "POST",
        body: payload,
      });
      setResult(prediction);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Prediction failed.");
    } finally {
      setSubmitting(false);
    }
  }

  if (loadError) {
    return (
      <>
        <header className="page-head">
          <div>
            <h2>Score order</h2>
            <p className="muted">Single-order late-delivery estimate.</p>
          </div>
        </header>
        <p className="alert alert-error" role="alert">
          {loadError}
        </p>
      </>
    );
  }

  if (!fixed) {
    return (
      <>
        <header className="page-head">
          <div>
            <h2>Score order</h2>
            <p className="muted">Single-order late-delivery estimate.</p>
          </div>
        </header>
        <div className="card loading-card">
          <span className="spinner" aria-hidden="true" />
          <p className="muted">Loading contract options...</p>
        </div>
      </>
    );
  }

  return (
    <>
      <header className="page-head">
        <div>
          <p className="eyebrow eyebrow-dark">Scoring</p>
          <h2>Score order</h2>
          <p className="muted">
            Score one order with the trained DataCo model. The request is sent
            from the UI server to the prediction API.
          </p>
        </div>
      </header>

      <div className="workspace">
        <form onSubmit={handleSubmit} className="form-column">
          <section className="card">
            <div className="card-head">
              <span className="step-badge">01</span>
              <div>
                <h3>Schedule &amp; shipping</h3>
                <p className="card-hint">
                  When the order was placed and how it travels.
                </p>
              </div>
            </div>

            <div className="field-grid cols-4">
              <label className="field">
                <span className="field-label">Order date</span>
                <input
                  type="date"
                  value={orderDate}
                  onChange={(event) => setOrderDate(event.target.value)}
                />
              </label>
              <label className="field">
                <span className="field-label">Order time</span>
                <input
                  type="time"
                  value={orderTime}
                  onChange={(event) => setOrderTime(event.target.value)}
                />
              </label>
              <label className="field">
                <span className="field-label">Shipping mode</span>
                <select
                  value={shippingMode}
                  onChange={(event) => setShippingMode(event.target.value)}
                >
                  {fixed.shipping_mode.values.map((value) => (
                    <option key={value} value={value}>
                      {value}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span className="field-label">Payment type</span>
                <select
                  value={paymentType}
                  onChange={(event) => setPaymentType(event.target.value)}
                >
                  {fixed.payment_type.values.map((value) => (
                    <option key={value} value={value}>
                      {value}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </section>

          <section className="card">
            <div className="card-head">
              <span className="step-badge">02</span>
              <div>
                <h3>Market &amp; destination</h3>
                <p className="card-hint">
                  Where the customer sits and which segment they belong to.
                </p>
              </div>
            </div>

            <div className="field-grid cols-3">
              <label className="field">
                <span className="field-label">Market</span>
                <select
                  value={market}
                  onChange={(event) => setMarket(event.target.value)}
                >
                  {fixed.market.values.map((value) => (
                    <option key={value} value={value}>
                      {value}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span className="field-label">Customer segment</span>
                <select
                  value={customerSegment}
                  onChange={(event) => setCustomerSegment(event.target.value)}
                >
                  {fixed.customer_segment.values.map((value) => (
                    <option key={value} value={value}>
                      {value}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span className="field-label">Customer state</span>
                <input
                  type="text"
                  value={customerState}
                  onChange={(event) => setCustomerState(event.target.value)}
                />
              </label>
              <label className="field">
                <span className="field-label">Destination region</span>
                <input
                  type="text"
                  value={destinationRegion}
                  onChange={(event) => setDestinationRegion(event.target.value)}
                />
              </label>
              <label className="field">
                <span className="field-label">Destination country</span>
                <input
                  type="text"
                  value={destinationCountry}
                  onChange={(event) =>
                    setDestinationCountry(event.target.value)
                  }
                />
              </label>
              <label className="field">
                <span className="field-label">Destination state</span>
                <input
                  type="text"
                  value={destinationState}
                  onChange={(event) => setDestinationState(event.target.value)}
                />
              </label>
              <label className="field">
                <span className="field-label">Destination city</span>
                <input
                  type="text"
                  value={destinationCity}
                  onChange={(event) => setDestinationCity(event.target.value)}
                />
              </label>
            </div>
          </section>

          <section className="card">
            <div className="card-head card-head-split">
              <div className="card-head-group">
                <span className="step-badge">03</span>
                <div>
                  <h3>Items</h3>
                  <p className="card-hint">
                    Line items packed in this order.
                  </p>
                </div>
              </div>
              <span className="count-pill">
                {items.length} {items.length === 1 ? "item" : "items"}
              </span>
            </div>

            <div className="items-list">
              {items.map((item, index) => (
                <div className="item-row" key={index}>
                  <label className="field item-field">
                    <span className="field-label">Category</span>
                    <input
                      type="text"
                      aria-label={`Item ${index + 1} category`}
                      value={item.category}
                      onChange={(event) =>
                        updateItem(index, "category", event.target.value)
                      }
                    />
                  </label>
                  <label className="field item-field">
                    <span className="field-label">Department</span>
                    <input
                      type="text"
                      aria-label={`Item ${index + 1} department`}
                      value={item.department}
                      onChange={(event) =>
                        updateItem(index, "department", event.target.value)
                      }
                    />
                  </label>
                  <label className="field item-field">
                    <span className="field-label">Quantity</span>
                    <input
                      type="number"
                      min="1"
                      step="1"
                      aria-label={`Item ${index + 1} quantity`}
                      value={item.quantity}
                      onChange={(event) =>
                        updateItem(index, "quantity", event.target.value)
                      }
                    />
                  </label>
                  <label className="field item-field">
                    <span className="field-label">Item total</span>
                    <input
                      type="number"
                      step="0.01"
                      aria-label={`Item ${index + 1} total`}
                      value={item.total}
                      onChange={(event) =>
                        updateItem(index, "total", event.target.value)
                      }
                    />
                  </label>
                  <label className="field item-field">
                    <span className="field-label">Discount</span>
                    <input
                      type="number"
                      min="0"
                      max="1"
                      step="0.01"
                      aria-label={`Item ${index + 1} discount rate`}
                      value={item.discount_rate}
                      onChange={(event) =>
                        updateItem(index, "discount_rate", event.target.value)
                      }
                    />
                  </label>
                  <button
                    type="button"
                    className="btn-icon remove-btn"
                    aria-label={`Remove item ${index + 1}`}
                    title="Remove item"
                    onClick={() => removeItem(index)}
                  >
                    <svg
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      aria-hidden="true"
                    >
                      <path d="M18 6 6 18M6 6l12 12" />
                    </svg>
                  </button>
                </div>
              ))}
            </div>

            <button type="button" className="btn btn-dashed" onClick={addItem}>
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                aria-hidden="true"
              >
                <path d="M12 5v14M5 12h14" />
              </svg>
              Add item
            </button>
          </section>

          {error && (
            <p className="alert alert-error" role="alert">
              {error}
            </p>
          )}

          <div className="form-actions">
            <button
              type="submit"
              className="btn btn-primary btn-lg"
              disabled={submitting}
            >
              {submitting && <span className="spinner spinner-light" />}
              {submitting ? "Scoring..." : "Score order"}
            </button>
            <span className="form-actions-hint">
              Runs a live prediction through the prediction API.
            </span>
          </div>
        </form>

        <aside className="result-column">
          <section className="card result-card" aria-live="polite">
            {!result ? (
              <div className="empty-result">
                <span className="empty-icon" aria-hidden="true">
                  <svg
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  >
                    <path d="M4 19V5" />
                    <path d="M4 19h16" />
                    <path d="M8 15l3-4 3 2 4-6" />
                  </svg>
                </span>
                <h3>Awaiting a score</h3>
                <p className="muted">
                  Fill in the order and run a prediction. The decision and
                  probability will appear here.
                </p>
              </div>
            ) : (
              <>
                <div className="result-head">
                  <div>
                    <p className="eyebrow eyebrow-dark">Prediction</p>
                    <h3>Order scored</h3>
                  </div>
                  <span
                    className={`badge ${
                      result.predicted_late ? "badge-danger" : "badge-success"
                    }`}
                  >
                    <span className="badge-dot" />
                    {result.predicted_late ? "Late" : "On time"}
                  </span>
                </div>

                <div className="probability-block">
                  <div className="probability-value">
                    <strong>
                      {(Number(result.late_probability) * 100).toFixed(1)}
                    </strong>
                    <span>%</span>
                  </div>
                  <p className="probability-caption">Late-delivery probability</p>
                </div>

                <div className="gauge">
                  <div className="gauge-track">
                    <div
                      className={`gauge-fill ${
                        result.predicted_late ? "danger" : "success"
                      }`}
                      style={{
                        width: `${clampPercent(
                          Number(result.late_probability),
                        )}%`,
                      }}
                    />
                    <div
                      className="gauge-threshold"
                      title={`Threshold ${Number(result.threshold).toFixed(3)}`}
                      style={{
                        left: `${clampPercent(Number(result.threshold))}%`,
                      }}
                    />
                  </div>
                  <div className="gauge-labels">
                    <span>
                      <i className="legend-dot fill" /> Probability
                    </span>
                    <span>
                      <i className="legend-dot threshold" /> Threshold{" "}
                      {Number(result.threshold).toFixed(3)}
                    </span>
                  </div>
                </div>

                <dl className="result-details">
                  <div>
                    <dt>Late probability</dt>
                    <dd>{Number(result.late_probability).toFixed(3)}</dd>
                  </div>
                  <div>
                    <dt>Threshold</dt>
                    <dd>{Number(result.threshold).toFixed(3)}</dd>
                  </div>
                  <div>
                    <dt>Model version</dt>
                    <dd>{result.model_version}</dd>
                  </div>
                </dl>
              </>
            )}
          </section>
        </aside>
      </div>
    </>
  );
}
