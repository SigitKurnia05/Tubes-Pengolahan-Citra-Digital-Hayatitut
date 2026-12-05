import { CLASS_METADATA } from '../../utils/constants.js';

const RATE_OPTIONS = [
  { ms: 500, label: '2 FPS (Hemat CPU)' },
  { ms: 200, label: '5 FPS (Seimbang)' },
  { ms: 100, label: '10 FPS (Cepat)' },
];

// Komponen kamera real-time untuk pemeriksaan langsung kondisi daun melati
export default function CameraCapture({
  webcam,
  isLiveDetecting,
  onToggleLiveDetect,
  captureIntervalMs,
  onChangeIntervalMs,
  onCaptureSnapshot,
  isProcessingSnapshot,
  showOverlaySplit,
  onToggleOverlaySplit,
  latestResult,
  liveFps,
  apiOnline,
}) {
  const {
    videoRef,
    devices,
    selectedDeviceId,
    isStreaming,
    isStarting,
    isMirrored,
    setIsMirrored,
    resolution,
    error,
    startCamera,
    stopCamera,
    changeCamera,
  } = webcam;

  const predMeta = latestResult ? CLASS_METADATA[latestResult.predicted_class] : null;

  return (
    <section className="camera-card">
      <div className="camera-header">
        <div>
          <h2 className="camera-title">Kamera langsung</h2>
          <p className="camera-subtitle">
            Posisikan daun melati di atas latar putih atau permukaan terang agar segmentasi akurat.
          </p>
        </div>

        <div>
          {!isStreaming ? (
            <button
              type="button"
              className="btn-pill btn-pill-primary btn-pill-sm"
              onClick={() => startCamera()}
              disabled={isStarting}
            >
              {isStarting ? 'Membuka kamera...' : 'Buka kamera'}
            </button>
          ) : (
            <button
              type="button"
              className="btn-pill btn-pill-danger btn-pill-sm"
              onClick={stopCamera}
            >
              Tutup kamera
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="calm-notice error" role="alert" style={{ marginBottom: '1rem' }}>
          <span>
            <strong>Kamera tidak dapat dibuka:</strong> {error}
          </span>
        </div>
      )}

      <div
        className={`viewport-grid ${
          showOverlaySplit && latestResult?.overlay_image_base64 ? 'split' : ''
        }`}
      >
        <div className="video-stage">
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            className={`video-element ${isMirrored ? 'mirrored' : ''} ${
              isStreaming ? 'visible' : 'hidden'
            }`}
          />

          {!isStreaming && (
            <div className="camera-placeholder">
              <div className="placeholder-icon" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
                  <path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z" />
                  <circle cx="12" cy="13" r="3.5" />
                </svg>
              </div>
              <h3>Kamera belum aktif</h3>
              <p>
                Aktifkan kamera untuk deteksi otomatis secara langsung atau mengambil foto daun
                untuk pemeriksaan detail.
              </p>
              <button
                type="button"
                className="btn-pill btn-pill-white"
                onClick={() => startCamera()}
                disabled={isStarting}
              >
                {isStarting ? 'Menghubungkan...' : 'Aktifkan kamera'}
              </button>
            </div>
          )}

          {isStreaming && (
            <>
              <div className="reticle" aria-hidden="true">
                <span className="corner tl" />
                <span className="corner tr" />
                <span className="corner bl" />
                <span className="corner br" />
              </div>

              <div className="hud-top-left">
                <span className="hud-pill hud-live">
                  <span className="live-dot" />
                  LIVE
                </span>
                {resolution && (
                  <span className="hud-pill">
                    {resolution.width}×{resolution.height}
                  </span>
                )}
                {isLiveDetecting && (
                  <span className="hud-pill hud-fps">{liveFps.toFixed(1)} FPS</span>
                )}
              </div>

              {latestResult && (
                <div className="hud-top-right">
                  {latestResult.leaf_detected ? (
                    <span className={`hud-prediction ${predMeta?.badgeClass || ''}`}>
                      {predMeta?.title} · {Math.round((latestResult.confidence || 0) * 100)}%
                    </span>
                  ) : (
                    <span className="hud-prediction badge-muted">Arahkan daun ke kamera</span>
                  )}
                </div>
              )}

              <div className="hud-bottom-hint">
                Posisikan daun melati di tengah bingkai berlatar terang
              </div>
            </>
          )}
        </div>

        {showOverlaySplit && latestResult?.overlay_image_base64 && (
          <div className="overlay-stage">
            <img
              src={latestResult.overlay_image_base64}
              alt="Overlay segmentasi HSV daun melati"
              className="overlay-image"
            />
            <div className="overlay-caption">
              Segmentasi HSV ({latestResult.processing_time_ms ?? '-'} ms)
            </div>
          </div>
        )}
      </div>

      <div className="camera-controls-bar">
        <div className="control-group">
          <button
            type="button"
            className={`btn-pill btn-pill-sm ${
              isLiveDetecting ? 'btn-pill-live-active' : 'btn-pill-primary'
            }`}
            onClick={onToggleLiveDetect}
            disabled={!isStreaming || !apiOnline}
            title={!apiOnline ? 'Nyalakan backend API terlebih dahulu' : ''}
          >
            <span className={`toggle-dot ${isLiveDetecting ? 'on' : ''}`} />
            {isLiveDetecting ? 'Hentikan live' : 'Mulai deteksi live'}
          </button>

          <button
            type="button"
            className="btn-pill btn-pill-outline btn-pill-sm"
            onClick={onCaptureSnapshot}
            disabled={!isStreaming || isProcessingSnapshot || !apiOnline}
          >
            {isProcessingSnapshot ? 'Memproses...' : 'Ambil foto & analisis'}
          </button>
        </div>

        <div className="control-group">
          <label className="inline-control">
            <span>Laju</span>
            <select
              value={captureIntervalMs}
              onChange={(e) => onChangeIntervalMs(Number(e.target.value))}
              aria-label="Laju deteksi live"
            >
              {RATE_OPTIONS.map((opt) => (
                <option key={opt.ms} value={opt.ms}>
                  {opt.label}
                </option>
              ))}
            </select>
          </label>

          {devices.length > 1 && (
            <label className="inline-control">
              <span>Kamera</span>
              <select
                value={selectedDeviceId}
                onChange={(e) => changeCamera(e.target.value)}
                aria-label="Pilih perangkat kamera"
              >
                {devices.map((dev, index) => (
                  <option key={dev.deviceId || index} value={dev.deviceId}>
                    {dev.label || `Kamera ${index + 1}`}
                  </option>
                ))}
              </select>
            </label>
          )}

          <label className="checkbox-pill">
            <input
              type="checkbox"
              checked={isMirrored}
              onChange={(e) => setIsMirrored(e.target.checked)}
            />
            <span>Mirror</span>
          </label>

          <label className="checkbox-pill">
            <input
              type="checkbox"
              checked={showOverlaySplit}
              onChange={(e) => onToggleOverlaySplit(e.target.checked)}
            />
            <span>Overlay</span>
          </label>
        </div>
      </div>
    </section>
  );
}
