import { useEffect, useRef, useState } from "react";

import { apiRequest, ApiError, apiUpload } from "../api";
import PageHeader from "../components/PageHeader";
import { formatScore } from "../format";

export default function UploadPage() {
  const [schema, setSchema] = useState(null);
  const [schemaError, setSchemaError] = useState(null);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [fileName, setFileName] = useState("");
  const [dragging, setDragging] = useState(false);
  const uploadSeq = useRef(0);

  useEffect(() => {
    let cancelled = false;
    apiRequest("/ui/api/upload/schema")
      .then((data) => {
        if (!cancelled) setSchema(data);
      })
      .catch((err) => {
        if (!cancelled) {
          setSchemaError(
            err instanceof ApiError
              ? err.message
              : "Could not load the upload schema.",
          );
        }
      });
    return () => {
      cancelled = true;
      uploadSeq.current += 1;
    };
  }, []);

  async function handleFile(file) {
    if (!file) return;
    const requestId = ++uploadSeq.current;
    setFileName(file.name);
    setError(null);
    setResult(null);

    if (schema?.max_bytes && file.size > schema.max_bytes) {
      setError("The uploaded file is too large (max 10 MB).");
      return;
    }

    setUploading(true);
    const formData = new FormData();
    formData.append("file", file, file.name);
    try {
      const data = await apiUpload("/ui/api/upload", formData);
      if (requestId !== uploadSeq.current) return;
      setResult(data);
    } catch (err) {
      if (requestId !== uploadSeq.current) return;
      setError(
        err instanceof ApiError ? err.message : "Could not score this file.",
      );
    } finally {
      if (requestId === uploadSeq.current) setUploading(false);
    }
  }

  const maxMegabytes = schema?.max_bytes
    ? Math.round(schema.max_bytes / (1024 * 1024))
    : 10;

  return (
    <>
      <PageHeader
        eyebrow="Data"
        title="Upload prepared features"
        description="Score a prepared CSV or Parquet table with the DataCo item feature schema; probabilities are averaged per order."
      />

      {schemaError && (
        <p className="alert alert-error" role="alert">
          {schemaError}
        </p>
      )}

      {!schema && !schemaError && (
        <div className="card loading-card">
          <span className="spinner" aria-hidden="true" />
          <p className="muted">Loading upload schema...</p>
        </div>
      )}

      {schema && (
        <>
          <p className="caption muted upload-requirement">
            Required: order_id (or Order Id) plus {schema.feature_count} DataCo
            item feature columns. Accepted formats: CSV or Parquet.
          </p>

          <section className="card">
            <label
              className={`dropzone${dragging ? " is-dragging" : ""}`}
              onDragOver={(event) => {
                event.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(event) => {
                event.preventDefault();
                setDragging(false);
                handleFile(event.dataTransfer.files?.[0]);
              }}
            >
              <input
                type="file"
                accept=".csv,.parquet"
                className="visually-hidden"
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  handleFile(file);
                  event.target.value = "";
                }}
              />
              <span className="dropzone-icon" aria-hidden="true">
                {uploading ? (
                  <span className="spinner" />
                ) : (
                  <svg
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.7"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  >
                    <path d="M12 16V4" />
                    <path d="m7 9 5-5 5 5" />
                    <path d="M5 16v3a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-3" />
                  </svg>
                )}
              </span>
              <strong>
                {uploading
                  ? "Scoring file..."
                  : "Choose a CSV or Parquet file"}
              </strong>
              <span className="muted">or drag and drop it here</span>
              <span className="dropzone-meta">
                Accepted: .csv, .parquet &middot; Max {maxMegabytes} MB
              </span>
            </label>

            {fileName && !uploading && (
              <p className="file-chip">
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z" />
                  <path d="M14 3v5h5" />
                </svg>
                {fileName}
              </p>
            )}
          </section>

          {error && (
            <p className="alert alert-error" role="alert">
              {error}
            </p>
          )}

          {result && (
            <section className="card table-card upload-result">
              <div className="card-head card-head-split">
                <div>
                  <p className="success-message">Scored {result.count} orders.</p>
                  <p className="card-hint">
                    Item probabilities are averaged per order. Only order_id and
                    risk score are shown; extra input columns, including
                    outcomes, are not passed to the model.
                  </p>
                </div>
                <span className="count-pill">
                  {result.count.toLocaleString("en-US")} rows
                </span>
              </div>

              {result.rows.length === 0 ? (
                <p className="alert alert-info">No orders were scored.</p>
              ) : (
                <div className="table-scroll">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Order ID</th>
                        <th className="num">Risk score</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.rows.map((row, index) => (
                        <tr key={`${row.order_id}-${index}`}>
                          <td className="mono">{row.order_id}</td>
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
          )}
        </>
      )}
    </>
  );
}
