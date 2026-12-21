// Komponen kamera foto satu kali untuk mengambil citra daun melati.
export default function CameraCapture({
  webcam,
  capturedPhoto,
  onCapturePhoto,
  onRetakePhoto,
  onAnalyzePhoto,
  isProcessingSnapshot,
  showOverlaySplit,
  onToggleOverlaySplit,
  latestResult,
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

  const hasPhoto = Boolean(capturedPhoto);

  return (
    <section className="camera-card">
      <div className="camera-header">
        <div>
          <h2 className="camera-title">Kamera foto</h2>
          <p className="camera-subtitle">
            Buka kamera, ambil satu foto daun melati, lalu jalankan deteksi penyakit dari foto
            tersebut.
          </p>
        </div>

        <div>
          {!isStreaming && !hasPhoto ? (
            <button
              type="button"
              className="btn-pill btn-pill-primary btn-pill-sm"
              onClick={() => startCamera()}
              disabled={isStarting}
            >
              {isStarting ? 'Membuka kamera...' : 'Buka kamera'}
            </button>
          ) : isStreaming ? (
            <button
              type="button"
              className="btn-pill btn-pill-danger btn-pill-sm"
              onClick={stopCamera}
            >
              Tutup kamera
            </button>
          ) : null}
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
          {hasPhoto ? (
            <img src={capturedPhoto} alt="Foto daun melati yang diambil" className="video-element" />
          ) : (
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className={`video-element ${isMirrored ? 'mirrored' : ''} ${
                isStreaming ? 'visible' : 'hidden'
              }`}
            />
          )}

          {!isStreaming && !hasPhoto && (
            <div className="camera-placeholder">
              <div className="placeholder-icon" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
                  <path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z" />
                  <circle cx="12" cy="13" r="3.5" />
                </svg>
              </div>
              <h3>Kamera siap mengambil foto</h3>
              <p>
                Aktifkan kamera untuk mengatur posisi daun, kemudian tekan Ambil foto. Deteksi
                dilakukan setelah foto dipilih.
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

          {isStreaming && !hasPhoto && (
            <>
              <div className="reticle" aria-hidden="true">
                <span className="corner tl" />
                <span className="corner tr" />
                <span className="corner bl" />
                <span className="corner br" />
              </div>

              <div className="hud-top-left">
                <span className="hud-pill">SIAP FOTO</span>
                {resolution && (
                  <span className="hud-pill">
                    {resolution.width}×{resolution.height}
                  </span>
                )}
              </div>

              <div className="hud-bottom-hint">Posisikan daun melati di tengah bingkai berlatar terang</div>
            </>
          )}

          {hasPhoto && (
            <div className="hud-top-left">
              <span className="hud-pill">FOTO TERSIMPAN</span>
            </div>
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
          {isStreaming && !hasPhoto && (
            <button
              type="button"
              className="btn-pill btn-pill-primary btn-pill-sm"
              onClick={onCapturePhoto}
            >
              Ambil foto
            </button>
          )}

          {hasPhoto && (
            <>
              <button
                type="button"
                className="btn-pill btn-pill-outline btn-pill-sm"
                onClick={onRetakePhoto}
                disabled={isProcessingSnapshot}
              >
                Ambil ulang
              </button>
              <button
                type="button"
                className="btn-pill btn-pill-primary btn-pill-sm"
                onClick={onAnalyzePhoto}
                disabled={isProcessingSnapshot || !apiOnline}
                title={!apiOnline ? 'Nyalakan backend API terlebih dahulu' : ''}
              >
                {isProcessingSnapshot ? 'Mendeteksi...' : 'Deteksi penyakit'}
              </button>
            </>
          )}
        </div>

        <div className="control-group">
          {devices.length > 1 && !hasPhoto && (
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

          {!hasPhoto && (
            <label className="checkbox-pill">
              <input
                type="checkbox"
                checked={isMirrored}
                onChange={(e) => setIsMirrored(e.target.checked)}
              />
              <span>Mirror</span>
            </label>
          )}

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
