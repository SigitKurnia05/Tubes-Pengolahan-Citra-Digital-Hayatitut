import {
  CLASSIFIER_METHODS,
  DEFAULT_HSV_THRESHOLDS,
  HSV_PRESETS,
} from '../../utils/constants.js';

function HueRangeControl({ label, colorClass, range, onChange }) {
  const [minVal, maxVal] = range;

  const handleMin = (nextMin) => {
    const val = Math.min(Number(nextMin), maxVal);
    onChange([val, maxVal]);
  };

  const handleMax = (nextMax) => {
    const val = Math.max(Number(nextMax), minVal);
    onChange([minVal, val]);
  };

  return (
    <div className="hue-control">
      <div className="slider-head">
        <span className="hue-label">
          <span className={`swatch ${colorClass}`} />
          {label}
        </span>
        <span className="mono-badge">
          {minVal}–{maxVal}
        </span>
      </div>
      <div className="dual-sliders">
        <label className="mini-slider">
          <span>Min</span>
          <input
            type="range"
            min="0"
            max="179"
            value={minVal}
            onChange={(e) => handleMin(e.target.value)}
          />
        </label>
        <label className="mini-slider">
          <span>Max</span>
          <input
            type="range"
            min="0"
            max="179"
            value={maxVal}
            onChange={(e) => handleMax(e.target.value)}
          />
        </label>
      </div>
    </div>
  );
}

// Drawer kalibrasi ambang HSV dan pemilihan metode klasifikasi
export default function HsvCalibrationPanel({
  method,
  onMethodChange,
  hsvParams,
  onHsvChange,
  healthStatus,
}) {
  const updateRange = (key, nextRange) => {
    onHsvChange({ ...hsvParams, [key]: nextRange });
  };

  const toPct = (hue) => `${((hue / 179) * 100).toFixed(1)}%`;
  const bandStyle = ([lo, hi]) => ({
    left: toPct(lo),
    width: `${Math.max(1.5, ((hi - lo) / 179) * 100).toFixed(1)}%`,
  });

  const pthReady = Boolean(healthStatus?.pth_ready);
  const bundleReady = Boolean(healthStatus?.bundle_ready);

  let methodHint = CLASSIFIER_METHODS.find((m) => m.id === method)?.note || '';
  if (method === 'mobilenet' && !pthReady) {
    methodHint = bundleReady
      ? 'Berkas .pth belum tersedia di models/ — memakai Random Forest terlatih otomatis.'
      : 'Berkas .pth belum tersedia di models/ — memakai aturan HSV sebagai cadangan.';
  } else if ((method === 'random_forest' || method === 'svm_rbf') && !bundleReady) {
    methodHint = 'model_bundle.joblib belum tersedia — memakai aturan HSV sebagai cadangan.';
  }

  return (
    <section className="settings-drawer" aria-label="Pengaturan model dan kalibrasi HSV">
      <div className="drawer-header">
        <div>
          <h2 className="drawer-title">Model &amp; kalibrasi ruang warna HSV</h2>
          <p className="drawer-subtitle">
            Pilih metode klasifikasi dan sesuaikan ambang pencahayaan (skala OpenCV H 0–179, S/V
            0–255).
          </p>
        </div>
        <button
          type="button"
          className="btn-pill btn-pill-ghost btn-pill-sm"
          onClick={() => onHsvChange({ ...DEFAULT_HSV_THRESHOLDS })}
        >
          Reset ambang
        </button>
      </div>

      <div className="drawer-top-grid">
        <div>
          <label className="field-label" htmlFor="classifier-method-select">
            Metode klasifikasi
          </label>
          <select
            id="classifier-method-select"
            className="select-input"
            value={method}
            onChange={(e) => onMethodChange(e.target.value)}
          >
            {CLASSIFIER_METHODS.map((item) => (
              <option key={item.id} value={item.id}>
                {item.label}
              </option>
            ))}
          </select>
          <div className="field-hint">{methodHint}</div>
        </div>

        <div>
          <span className="field-label">Preset pencahayaan</span>
          <div className="preset-row">
            {HSV_PRESETS.map((preset) => {
              const isSelected =
                hsvParams.s_min === preset.params.s_min &&
                hsvParams.v_max_bg === preset.params.v_max_bg;
              return (
                <button
                  key={preset.id}
                  type="button"
                  className={`chip-quiet ${isSelected ? 'active' : ''}`}
                  onClick={() => onHsvChange({ ...preset.params })}
                >
                  {preset.label}
                </button>
              );
            })}
          </div>
          <div className="field-hint">
            Sesuaikan preset bila daun difoto di ruangan redup atau cahaya terang.
          </div>
        </div>
      </div>

      <div className="sv-sliders-grid">
        <div className="slider-row">
          <div className="slider-head">
            <label htmlFor="slider-s-min">S minimum (daun vs latar)</label>
            <span className="mono-badge">{hsvParams.s_min}</span>
          </div>
          <input
            id="slider-s-min"
            type="range"
            min="0"
            max="255"
            value={hsvParams.s_min}
            onChange={(e) => onHsvChange({ ...hsvParams, s_min: Number(e.target.value) })}
          />
        </div>

        <div className="slider-row">
          <div className="slider-head">
            <label htmlFor="slider-v-max">V maksimum latar putih</label>
            <span className="mono-badge">{hsvParams.v_max_bg}</span>
          </div>
          <input
            id="slider-v-max"
            type="range"
            min="100"
            max="255"
            value={hsvParams.v_max_bg}
            onChange={(e) =>
              onHsvChange({ ...hsvParams, v_max_bg: Number(e.target.value) })
            }
          />
        </div>
      </div>

      <div className="hue-spectrum-wrap">
        <span className="field-label">Peta rentang Hue OpenCV (0–179)</span>
        <div className="hue-spectrum-bar">
          <div className="hue-band band-brown" style={bandStyle(hsvParams.hue_brown)} />
          <div className="hue-band band-yellow" style={bandStyle(hsvParams.hue_yellow)} />
          <div className="hue-band band-green" style={bandStyle(hsvParams.hue_green)} />
        </div>
      </div>

      <div className="hue-controls-grid">
        <HueRangeControl
          label="Cokelat (Kering)"
          colorClass="swatch-brown"
          range={hsvParams.hue_brown}
          onChange={(r) => updateRange('hue_brown', r)}
        />
        <HueRangeControl
          label="Kuning (Menguning)"
          colorClass="swatch-yellow"
          range={hsvParams.hue_yellow}
          onChange={(r) => updateRange('hue_yellow', r)}
        />
        <HueRangeControl
          label="Hijau (Sehat)"
          colorClass="swatch-green"
          range={hsvParams.hue_green}
          onChange={(r) => updateRange('hue_green', r)}
        />
      </div>
    </section>
  );
}
