import { CLASS_METADATA } from '../../utils/constants.js';

const PROB_ORDER = ['sehat', 'menguning', 'kering'];

// Laporan hasil pemeriksaan kondisi daun melati dengan tipografi editorial tenang
export default function PredictionResult({
  result,
  liveFps,
  isLiveDetecting,
  history,
  onResetResult,
}) {
  if (!result) return null;

  const meta = CLASS_METADATA[result.predicted_class] || CLASS_METADATA.sehat;
  const confidencePct = Math.round((result.confidence || 0) * 100);
  const leafDetected = result.leaf_detected !== false;

  return (
    <section className="diagnosis-card" aria-live="polite">
      <div className="diagnosis-header">
        <div className="diagnosis-meta-left">
          <span className="diagnosis-kicker">Hasil pemeriksaan</span>
          <span className="diagnosis-method-tag">
            · <code>{result.method_used}</code>
          </span>
        </div>

        <div className="diagnosis-meta-right">
          {result.processing_time_ms != null && (
            <span className="mono-badge">{result.processing_time_ms} ms</span>
          )}
          {isLiveDetecting && (
            <span className="mono-badge">{liveFps.toFixed(1)} FPS</span>
          )}
          {!isLiveDetecting && onResetResult && (
            <button
              type="button"
              className="btn-pill btn-pill-ghost btn-pill-sm"
              onClick={onResetResult}
            >
              Tutup
            </button>
          )}
        </div>
      </div>

      {!leafDetected ? (
        <div className="care-note">
          <strong>Daun belum terdeteksi jelas.</strong> Cakupan area daun di bingkai masih terlalu
          kecil ({result.region_stats?.leaf_coverage_pct ?? 0}%). Dekatkan daun di atas latar
          putih/terang atau sesuaikan ambang <strong>S minimum</strong> di panel kalibrasi.
        </div>
      ) : (
        <>
          <div className="diagnosis-summary">
            <div>
              <div className="diagnosis-class-subtitle">
                <span className={`condition-dot dot-${meta.id}`} />
                <span>{meta.subtitle}</span>
              </div>
              <h2 className="diagnosis-class-title">{meta.title}</h2>
              <p className="diagnosis-desc">{meta.description}</p>
            </div>

            <div className="diagnosis-confidence">
              <span className="confidence-num">{confidencePct}%</span>
              <span className="confidence-label">Keyakinan</span>
            </div>
          </div>

          <div className="prob-list">
            <span className="field-label">Distribusi probabilitas kelas</span>
            {PROB_ORDER.map((clsKey) => {
              const clsMeta = CLASS_METADATA[clsKey];
              const val = Number(result.class_probabilities?.[clsKey] ?? 0);
              const pct = Math.round(val * 100);
              const isWinner = result.predicted_class === clsKey;
              return (
                <div key={clsKey} className={`prob-item ${isWinner ? 'winner' : ''}`}>
                  <div className="prob-meta">
                    <span>{clsMeta.title}</span>
                    <span className="mono-text">{pct}%</span>
                  </div>
                  <div className="prob-track">
                    <div
                      className={`prob-fill fill-${clsKey}`}
                      style={{ width: `${Math.max(2, pct)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div className="care-note">
            <strong>Saran perawatan:</strong> {meta.recommendation}
          </div>
        </>
      )}

      {result.model_notice && (
        <div className="notice-inline">{result.model_notice}</div>
      )}

      {history && history.length > 0 && (
        <div className="history-block">
          <span className="field-label">Riwayat pemeriksaan sesi ini</span>
          <div className="history-list">
            {history.map((item) => {
              const hMeta = CLASS_METADATA[item.predicted_class];
              return (
                <div key={item.id} className="history-item">
                  <span className={`condition-dot dot-${item.predicted_class}`} />
                  <span className="history-label">
                    {item.leaf_detected ? hMeta?.title : 'Tidak terdeteksi'}
                  </span>
                  <span className="history-meta">
                    {item.source} · {Math.round((item.confidence || 0) * 100)}%
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
