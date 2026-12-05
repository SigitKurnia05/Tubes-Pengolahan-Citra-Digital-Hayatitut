import { useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import CameraCapture from '../components/classification/CameraCapture.jsx';
import HsvCalibrationPanel from '../components/classification/HsvCalibrationPanel.jsx';
import ImageUploader from '../components/classification/ImageUploader.jsx';
import PipelineVisualizer from '../components/classification/PipelineVisualizer.jsx';
import PredictionResult from '../components/classification/PredictionResult.jsx';
import { useWebcam } from '../hooks/useWebcam.js';
import { predictCameraFrame, predictLeafImage } from '../services/api.js';
import { DEFAULT_HSV_THRESHOLDS, DEFAULT_METHOD } from '../utils/constants.js';

function isDefaultHsv(hsv) {
  return (
    hsv.s_min === DEFAULT_HSV_THRESHOLDS.s_min &&
    hsv.v_max_bg === DEFAULT_HSV_THRESHOLDS.v_max_bg &&
    hsv.hue_brown[0] === DEFAULT_HSV_THRESHOLDS.hue_brown[0] &&
    hsv.hue_brown[1] === DEFAULT_HSV_THRESHOLDS.hue_brown[1] &&
    hsv.hue_yellow[0] === DEFAULT_HSV_THRESHOLDS.hue_yellow[0] &&
    hsv.hue_yellow[1] === DEFAULT_HSV_THRESHOLDS.hue_yellow[1] &&
    hsv.hue_green[0] === DEFAULT_HSV_THRESHOLDS.hue_green[0] &&
    hsv.hue_green[1] === DEFAULT_HSV_THRESHOLDS.hue_green[1]
  );
}

// Halaman utama pemeriksaan kondisi daun melati (Ref 1 editorial canvas + progressive disclosure)
export default function ClassifyPage({
  healthStatus,
  onReloadModel,
  isReloadingModel,
  history = [],
  onRecordHistory,
}) {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialMode = searchParams.get('mode') === 'camera' ? 'camera' : 'upload';

  const webcam = useWebcam();

  const [inputTab, setInputTab] = useState(initialMode);
  const [method, setMethod] = useState(DEFAULT_METHOD);
  const [hsvParams, setHsvParams] = useState({ ...DEFAULT_HSV_THRESHOLDS });
  const [showSettings, setShowSettings] = useState(false);

  const [isLiveDetecting, setIsLiveDetecting] = useState(false);
  const [captureIntervalMs, setCaptureIntervalMs] = useState(200);
  const [showOverlaySplit, setShowOverlaySplit] = useState(true);
  const [includeStagesInLive, setIncludeStagesInLive] = useState(false);

  const [isProcessingSingle, setIsProcessingSingle] = useState(false);
  const [latestResult, setLatestResult] = useState(null);
  const [apiError, setApiError] = useState(null);
  const [liveFps, setLiveFps] = useState(0);

  const userSelectedMethodRef = useRef(false);
  const resultsAnchorRef = useRef(null);

  const apiOnline = healthStatus?.status === 'ok';
  const hasCustomHsv = !isDefaultHsv(hsvParams);

  // Sinkronkan mode dari query param ?mode=camera bila berubah dari navigasi luar
  useEffect(() => {
    const queryMode = searchParams.get('mode') === 'camera' ? 'camera' : 'upload';
    setInputTab(queryMode);
  }, [searchParams]);

  // Otomatis pakai mobilenet bila berkas .pth tersedia dan pengguna belum memilih manual
  useEffect(() => {
    if (!userSelectedMethodRef.current && healthStatus?.pth_ready) {
      setMethod('mobilenet');
    }
  }, [healthStatus?.pth_ready]);

  const handleMethodChange = (nextMethod) => {
    userSelectedMethodRef.current = true;
    setMethod(nextMethod);
  };

  // Ref agar loop live detection selalu memakai parameter terbaru tanpa restart loop
  const liveConfigRef = useRef({
    method,
    hsvParams,
    captureIntervalMs,
    includeStagesInLive,
  });
  liveConfigRef.current = {
    method,
    hsvParams,
    captureIntervalMs,
    includeStagesInLive,
  };

  // Hentikan mode live otomatis jika kamera ditutup atau backend offline
  useEffect(() => {
    if (!webcam.isStreaming || !apiOnline) {
      setIsLiveDetecting(false);
    }
  }, [webcam.isStreaming, apiOnline]);

  // Loop deteksi kamera real-time non-overlapping
  useEffect(() => {
    if (!isLiveDetecting || !webcam.isStreaming || !apiOnline) {
      setLiveFps(0);
      return;
    }

    let cancelled = false;
    let timerId = null;
    const controller = new AbortController();
    let lastTimestamp = performance.now();

    const runStep = async () => {
      if (cancelled) return;

      const frameStart = performance.now();
      const frameBase64 = webcam.captureFrame({ maxWidth: 640, quality: 0.82 });

      if (frameBase64) {
        try {
          const cfg = liveConfigRef.current;
          const result = await predictCameraFrame(
            {
              image_base64: frameBase64,
              method: cfg.method,
              hsv_params: cfg.hsvParams,
              include_stages: cfg.includeStagesInLive,
            },
            controller.signal
          );

          if (!cancelled) {
            setLatestResult(result);
            setApiError(null);
            const now = performance.now();
            const delta = Math.max(1, now - lastTimestamp);
            lastTimestamp = now;
            setLiveFps((prev) => {
              const instantFps = 1000 / delta;
              return prev === 0 ? instantFps : prev * 0.65 + instantFps * 0.35;
            });
          }
        } catch (err) {
          if (!cancelled && err.name !== 'AbortError') {
            setApiError(err.message || 'Gagal memproses frame kamera.');
          }
        }
      }

      if (!cancelled) {
        const elapsed = performance.now() - frameStart;
        const waitMs = Math.max(20, liveConfigRef.current.captureIntervalMs - elapsed);
        timerId = window.setTimeout(runStep, waitMs);
      }
    };

    runStep();

    return () => {
      cancelled = true;
      controller.abort();
      if (timerId !== null) window.clearTimeout(timerId);
    };
  }, [isLiveDetecting, webcam.isStreaming, apiOnline, webcam.captureFrame]);

  const scrollToResults = () => {
    window.requestAnimationFrame(() => {
      resultsAnchorRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    });
  };

  const handleToggleLive = () => {
    setApiError(null);
    setIsLiveDetecting((prev) => !prev);
  };

  const handleCaptureSnapshot = async () => {
    const frameBase64 = webcam.captureFrame({ maxWidth: 800, quality: 0.9 });
    if (!frameBase64) return;

    setApiError(null);
    setIsProcessingSingle(true);
    try {
      const result = await predictCameraFrame({
        image_base64: frameBase64,
        method,
        hsv_params: hsvParams,
        include_stages: true,
      });
      setLatestResult(result);
      onRecordHistory?.(result, 'Snapshot Kamera');
      scrollToResults();
    } catch (err) {
      setApiError(err.message || 'Gagal menganalisis tangkapan kamera.');
    } finally {
      setIsProcessingSingle(false);
    }
  };

  const handleAnalyzeFile = async (file) => {
    setApiError(null);
    setIsProcessingSingle(true);
    try {
      const result = await predictLeafImage(file, {
        method,
        hsvParams,
        includeStages: true,
      });
      setLatestResult(result);
      onRecordHistory?.(result, file.name);
      scrollToResults();
    } catch (err) {
      setApiError(err.message || 'Gagal menganalisis foto unggahan.');
    } finally {
      setIsProcessingSingle(false);
    }
  };

  const handleTabChange = (tab) => {
    if (tab !== 'camera' && isLiveDetecting) {
      setIsLiveDetecting(false);
    }
    setInputTab(tab);
    if (tab === 'camera') {
      setSearchParams({ mode: 'camera' }, { replace: true });
    } else {
      setSearchParams({}, { replace: true });
    }
  };

  const useWideContainer =
    (inputTab === 'camera' && showOverlaySplit && Boolean(latestResult?.overlay_image_base64)) ||
    Boolean(latestResult?.pipeline_stages && Object.keys(latestResult.pipeline_stages).length > 0);

  return (
    <div className={`editorial-container page-section ${useWideContainer ? 'wide' : ''}`}>
      <header className="page-header">
        <h1 className="editorial-title">
          Pemeriksaan <em>baru</em>
        </h1>
        <p className="editorial-subtitle">
          Unggah foto atau arahkan kamera ke daun melati. Sistem membaca warna, tekstur, dan
          segmentasi HSV untuk mendeteksi kondisi sehat, menguning, atau kering.
        </p>
      </header>

      {!apiOnline && (
        <div className="calm-notice" role="status">
          <span>
            <strong>Server API belum terhubung.</strong> Jalankan backend FastAPI di port{' '}
            <code>8000</code> agar proses analisis daun dapat berjalan.
          </span>
          <button
            type="button"
            className="btn-pill btn-pill-outline btn-pill-sm"
            onClick={onReloadModel}
            disabled={isReloadingModel}
          >
            {isReloadingModel ? 'Memeriksa...' : 'Coba hubungkan'}
          </button>
        </div>
      )}

      {apiError && (
        <div className="calm-notice error" role="alert">
          <span>
            <strong>Kesalahan inferensi:</strong> {apiError}
          </span>
        </div>
      )}

      <div className="workspace-toolbar">
        <div className="mode-switcher" role="tablist" aria-label="Sumber citra daun">
          <button
            type="button"
            role="tab"
            aria-selected={inputTab === 'upload'}
            className={`mode-btn ${inputTab === 'upload' ? 'active' : ''}`}
            onClick={() => handleTabChange('upload')}
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="17 8 12 3 7 8" />
              <line x1="12" y1="3" x2="12" y2="15" />
            </svg>
            Unggah Foto
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={inputTab === 'camera'}
            className={`mode-btn ${inputTab === 'camera' ? 'active' : ''}`}
            onClick={() => handleTabChange('camera')}
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
              <circle cx="12" cy="13" r="4" />
            </svg>
            Kamera Langsung
          </button>
        </div>

        <button
          type="button"
          className="btn-pill btn-pill-outline btn-pill-sm"
          aria-expanded={showSettings}
          onClick={() => setShowSettings((prev) => !prev)}
        >
          {hasCustomHsv && <span className="settings-toggle-dot" aria-hidden="true" />}
          <span>{showSettings ? 'Tutup kalibrasi HSV' : 'Model & kalibrasi HSV'}</span>
        </button>
      </div>

      {showSettings && (
        <HsvCalibrationPanel
          method={method}
          onMethodChange={handleMethodChange}
          hsvParams={hsvParams}
          onHsvChange={setHsvParams}
          healthStatus={healthStatus}
        />
      )}

      {inputTab === 'upload' ? (
        <ImageUploader
          onAnalyzeFile={handleAnalyzeFile}
          isProcessing={isProcessingSingle}
          apiOnline={apiOnline}
          method={method}
          showTips={!latestResult}
        />
      ) : (
        <CameraCapture
          webcam={webcam}
          isLiveDetecting={isLiveDetecting}
          onToggleLiveDetect={handleToggleLive}
          captureIntervalMs={captureIntervalMs}
          onChangeIntervalMs={setCaptureIntervalMs}
          onCaptureSnapshot={handleCaptureSnapshot}
          isProcessingSnapshot={isProcessingSingle}
          showOverlaySplit={showOverlaySplit}
          onToggleOverlaySplit={setShowOverlaySplit}
          latestResult={latestResult}
          liveFps={liveFps}
          apiOnline={apiOnline}
        />
      )}

      {latestResult && (
        <div ref={resultsAnchorRef} style={{ display: 'flex', flexDirection: 'column', gap: '1.35rem' }}>
          <PredictionResult
            result={latestResult}
            liveFps={liveFps}
            isLiveDetecting={isLiveDetecting}
            history={history}
            onResetResult={() => setLatestResult(null)}
          />
          <PipelineVisualizer
            result={latestResult}
            includeStagesInLive={includeStagesInLive}
            onToggleIncludeStages={setIncludeStagesInLive}
          />
        </div>
      )}
    </div>
  );
}
