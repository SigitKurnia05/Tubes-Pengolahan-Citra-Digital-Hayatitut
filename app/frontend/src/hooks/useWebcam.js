import { useCallback, useEffect, useRef, useState } from 'react';

function mapCameraError(err) {
  const name = err?.name || '';
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return 'Izin akses kamera ditolak oleh browser. Izinkan akses kamera pada ikon gembok di address bar lalu coba lagi.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'Perangkat kamera tidak ditemukan. Pastikan webcam terpasang atau tidak dinonaktifkan.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Kamera sedang digunakan oleh aplikasi lain (misalnya Zoom/Meet/OBS). Tutup aplikasi lain lalu coba lagi.';
  }
  if (name === 'OverconstrainedError') {
    return 'Resolusi atau kamera yang dipilih tidak didukung perangkat ini.';
  }
  return err?.message || 'Gagal membuka kamera pada browser.';
}

// Custom hook untuk mengelola stream webcam MediaDevices, pemilihan kamera, dan capture frame cepat
export function useWebcam() {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const canvasRef = useRef(null);

  const [devices, setDevices] = useState([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [isStarting, setIsStarting] = useState(false);
  const [isMirrored, setIsMirrored] = useState(false);
  const [resolution, setResolution] = useState(null);
  const [error, setError] = useState(null);

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return [];
    try {
      const allDevices = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = allDevices.filter((d) => d.kind === 'videoinput');
      setDevices(videoInputs);
      return videoInputs;
    } catch {
      return [];
    }
  }, []);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsStreaming(false);
    setResolution(null);
  }, []);

  const startCamera = useCallback(
    async (overrideDeviceId) => {
      setError(null);

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setError(
          'Browser tidak mendukung akses kamera atau halaman tidak dibuka melalui localhost/HTTPS.'
        );
        return false;
      }

      stopCamera();
      setIsStarting(true);

      const targetDeviceId = overrideDeviceId ?? selectedDeviceId;
      const baseVideoConstraints = targetDeviceId
        ? {
            deviceId: { exact: targetDeviceId },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          }
        : {
            facingMode: { ideal: 'environment' },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          };

      let stream = null;
      try {
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: baseVideoConstraints,
            audio: false,
          });
        } catch (firstErr) {
          if (
            firstErr?.name === 'OverconstrainedError' ||
            firstErr?.name === 'ConstraintNotSatisfiedError'
          ) {
            stream = await navigator.mediaDevices.getUserMedia({
              video: true,
              audio: false,
            });
          } else {
            throw firstErr;
          }
        }

        streamRef.current = stream;
        const activeTrack = stream.getVideoTracks()[0];
        const trackSettings = activeTrack?.getSettings?.() || {};
        if (trackSettings.deviceId) {
          setSelectedDeviceId(trackSettings.deviceId);
        }

        const videoEl = videoRef.current;
        if (videoEl) {
          videoEl.srcObject = stream;
          await new Promise((resolve) => {
            if (videoEl.readyState >= 1) {
              resolve();
              return;
            }
            const onMeta = () => {
              videoEl.removeEventListener('loadedmetadata', onMeta);
              resolve();
            };
            videoEl.addEventListener('loadedmetadata', onMeta);
          });
          await videoEl.play();
          setResolution({
            width: videoEl.videoWidth || trackSettings.width || 0,
            height: videoEl.videoHeight || trackSettings.height || 0,
          });
        }

        setIsStreaming(true);
        await refreshDevices();
        return true;
      } catch (err) {
        stopCamera();
        setError(mapCameraError(err));
        return false;
      } finally {
        setIsStarting(false);
      }
    },
    [refreshDevices, selectedDeviceId, stopCamera]
  );

  const changeCamera = useCallback(
    async (newDeviceId) => {
      setSelectedDeviceId(newDeviceId);
      if (isStreaming) {
        await startCamera(newDeviceId);
      }
    },
    [isStreaming, startCamera]
  );

  const captureFrame = useCallback(({ maxWidth = 640, quality = 0.85 } = {}) => {
    const videoEl = videoRef.current;
    if (!videoEl || videoEl.readyState < 2 || !videoEl.videoWidth || !videoEl.videoHeight) {
      return null;
    }

    const srcW = videoEl.videoWidth;
    const srcH = videoEl.videoHeight;
    const scale = srcW > maxWidth ? maxWidth / srcW : 1;
    const dstW = Math.max(1, Math.round(srcW * scale));
    const dstH = Math.max(1, Math.round(srcH * scale));

    if (!canvasRef.current) {
      canvasRef.current = document.createElement('canvas');
    }
    const canvas = canvasRef.current;
    if (canvas.width !== dstW || canvas.height !== dstH) {
      canvas.width = dstW;
      canvas.height = dstH;
    }

    const ctx = canvas.getContext('2d', { willReadFrequently: false });
    if (!ctx) return null;

    ctx.drawImage(videoEl, 0, 0, dstW, dstH);
    return canvas.toDataURL('image/jpeg', quality);
  }, []);

  useEffect(() => {
    refreshDevices();
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, [refreshDevices]);

  return {
    videoRef,
    devices,
    selectedDeviceId,
    isStreaming,
    isStarting,
    isMirrored,
    setIsMirrored,
    resolution,
    error,
    setError,
    startCamera,
    stopCamera,
    changeCamera,
    captureFrame,
  };
}
