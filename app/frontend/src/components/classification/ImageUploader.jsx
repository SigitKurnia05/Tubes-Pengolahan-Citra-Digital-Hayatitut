import { useEffect, useRef, useState } from 'react';
import { CLASSIFIER_METHODS, PHOTO_TIPS } from '../../utils/constants.js';

function createSyntheticLeafBlob(variant) {
  return new Promise((resolve) => {
    const canvas = document.createElement('canvas');
    canvas.width = 480;
    canvas.height = 360;
    const ctx = canvas.getContext('2d');

    ctx.fillStyle = '#f8faf8';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    ctx.save();
    ctx.translate(240, 180);
    ctx.rotate(-0.22);

    ctx.beginPath();
    ctx.moveTo(-125, 0);
    ctx.quadraticCurveTo(-20, -105, 130, 0);
    ctx.quadraticCurveTo(-20, 105, -125, 0);
    ctx.closePath();

    if (variant === 'sehat') {
      ctx.fillStyle = '#2f8f3b';
      ctx.fill();
    } else if (variant === 'menguning') {
      ctx.fillStyle = '#d4b81f';
      ctx.fill();
      ctx.fillStyle = '#539e38';
      ctx.beginPath();
      ctx.ellipse(-45, -10, 45, 22, 0.1, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.fillStyle = '#8d5324';
      ctx.fill();
      ctx.fillStyle = '#b47b2b';
      ctx.beginPath();
      ctx.ellipse(25, 12, 42, 20, -0.2, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.strokeStyle = 'rgba(255,255,255,0.35)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(-110, 0);
    ctx.lineTo(115, 0);
    ctx.stroke();
    ctx.restore();

    canvas.toBlob((blob) => resolve(blob), 'image/png');
  });
}

// Komponen pengunggah foto daun melati terinspirasi tata letak dropzone editorial (Ref 1)
export default function ImageUploader({
  onAnalyzeFile,
  isProcessing,
  apiOnline,
  method,
  showTips = true,
}) {
  const inputRef = useRef(null);
  const previewUrlRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isDragging, setIsDragging] = useState(false);

  useEffect(() => {
    return () => {
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
      }
    };
  }, []);

  const handleSelectFile = (file) => {
    if (!file) return;
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
    }
    const nextUrl = URL.createObjectURL(file);
    previewUrlRef.current = nextUrl;
    setSelectedFile(file);
    setPreviewUrl(nextUrl);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer?.files?.[0];
    if (file && file.type.startsWith('image/')) {
      handleSelectFile(file);
    }
  };

  const handleClear = () => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
    setSelectedFile(null);
    setPreviewUrl(null);
    if (inputRef.current) inputRef.current.value = '';
  };

  const handleRunSample = async (variant) => {
    const blob = await createSyntheticLeafBlob(variant);
    if (!blob) return;
    const sampleFile = new File([blob], `sampel-melati-${variant}.png`, {
      type: 'image/png',
    });
    handleSelectFile(sampleFile);
    if (apiOnline) {
      onAnalyzeFile(sampleFile);
    }
  };

  const activeMethodLabel =
    CLASSIFIER_METHODS.find((m) => m.id === method)?.shortLabel || 'Random Forest';

  return (
    <div className="upload-flow">
      <div
        className={`upload-dropzone ${isDragging ? 'dragging' : ''}`}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          className="sr-only"
          onChange={(e) => handleSelectFile(e.target.files?.[0])}
        />

        {previewUrl ? (
          <div className="upload-preview-wrap" onClick={(e) => e.stopPropagation()}>
            <img src={previewUrl} alt="Pratinjau foto daun melati" className="upload-preview-img" />
            <div className="upload-file-meta">
              <div className="file-name">{selectedFile?.name}</div>
              <div className="file-size">
                {selectedFile ? `${(selectedFile.size / 1024).toFixed(1)} KB` : ''}
              </div>
              <div className="upload-actions">
                <button
                  type="button"
                  className="btn-pill btn-pill-outline btn-pill-sm"
                  onClick={() => inputRef.current?.click()}
                >
                  Ganti foto
                </button>
                <button
                  type="button"
                  className="btn-pill btn-pill-ghost btn-pill-sm"
                  onClick={handleClear}
                >
                  Hapus
                </button>
              </div>
            </div>
          </div>
        ) : (
          <div className="dropzone-empty">
            <div className="upload-icon-circle" aria-hidden="true">
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.9"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                <polyline points="17 8 12 3 7 8" />
                <line x1="12" y1="3" x2="12" y2="15" />
              </svg>
            </div>
            <p className="dropzone-title">Seret foto daun ke sini, atau pilih berkas</p>
            <span className="dropzone-hint">JPG, PNG atau WEBP · berlatar terang disarankan</span>
          </div>
        )}
      </div>

      <div className="upload-action-bar">
        <div className="upload-meta-left">
          <div className="method-caption">
            Metode aktif: <strong>{activeMethodLabel}</strong>
          </div>
          <div className="quick-sample-row">
            <span className="quick-sample-label">Uji cepat pola sintetis:</span>
            <button
              type="button"
              className="chip-quiet"
              disabled={isProcessing || !apiOnline}
              onClick={() => handleRunSample('sehat')}
            >
              Sehat
            </button>
            <button
              type="button"
              className="chip-quiet"
              disabled={isProcessing || !apiOnline}
              onClick={() => handleRunSample('menguning')}
            >
              Menguning
            </button>
            <button
              type="button"
              className="chip-quiet"
              disabled={isProcessing || !apiOnline}
              onClick={() => handleRunSample('kering')}
            >
              Kering
            </button>
          </div>
        </div>

        <button
          type="button"
          className="btn-pill btn-pill-primary btn-diagnose"
          disabled={!selectedFile || isProcessing || !apiOnline}
          onClick={() => selectedFile && onAnalyzeFile(selectedFile)}
        >
          {isProcessing ? 'Menganalisis...' : 'Analisis daun'}
        </button>
      </div>

      {showTips && (
        <section className="tips-grid" aria-label="Panduan pengambilan foto">
          {PHOTO_TIPS.map((tip) => (
            <article key={tip.title} className="tip-card">
              <h3>{tip.title}</h3>
              <p>{tip.detail}</p>
            </article>
          ))}
        </section>
      )}
    </div>
  );
}
