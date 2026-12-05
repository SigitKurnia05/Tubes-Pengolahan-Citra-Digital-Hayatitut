import { PIPELINE_STAGES_INFO } from '../../utils/constants.js';

// Visualisasi hasil pipeline pengolahan citra: proporsi warna HSV, statistik region, dan 4 tahap citra
export default function PipelineVisualizer({
  result,
  includeStagesInLive,
  onToggleIncludeStages,
}) {
  if (!result) return null;

  const colors = result.color_percentages || {};
  const regions = result.region_stats || {};
  const stages = result.pipeline_stages || {};
  const hasStages = Object.keys(stages).length > 0;

  const greenPct = Number(colors.hijau ?? 0);
  const yellowPct = Number(colors.kuning ?? 0);
  const brownPct = Number(colors.cokelat ?? 0);
  const otherPct = Number(colors.lainnya ?? 0);

  return (
    <section className="pipeline-card">
      <div className="pipeline-header">
        <div>
          <h2 className="pipeline-title">Visualisasi pengolahan citra</h2>
          <p className="pipeline-subtitle">
            Distribusi warna HSV pada area daun, statistik region 8-tetangga, dan pratinjau tiap
            tahap segmentasi.
          </p>
        </div>

        <label className="checkbox-pill">
          <input
            type="checkbox"
            checked={includeStagesInLive}
            onChange={(e) => onToggleIncludeStages(e.target.checked)}
          />
          <span>Render 4 tahap saat live</span>
        </label>
      </div>

      <div className="metrics-grid">
        <div className="metric-panel">
          <span className="field-label">Zona warna daun (HSV)</span>
          <div className="stacked-bar" aria-label="Distribusi warna daun">
            <div className="seg-green" style={{ width: `${greenPct}%` }} title={`Hijau ${greenPct}%`} />
            <div className="seg-yellow" style={{ width: `${yellowPct}%` }} title={`Kuning ${yellowPct}%`} />
            <div className="seg-brown" style={{ width: `${brownPct}%` }} title={`Cokelat ${brownPct}%`} />
            <div className="seg-other" style={{ width: `${otherPct}%` }} title={`Lainnya ${otherPct}%`} />
          </div>
          <div className="color-stat-grid">
            <div className="color-stat">
              <span className="swatch swatch-green" />
              <span>Hijau</span>
              <strong>{greenPct.toFixed(1)}%</strong>
            </div>
            <div className="color-stat">
              <span className="swatch swatch-yellow" />
              <span>Kuning</span>
              <strong>{yellowPct.toFixed(1)}%</strong>
            </div>
            <div className="color-stat">
              <span className="swatch swatch-brown" />
              <span>Cokelat</span>
              <strong>{brownPct.toFixed(1)}%</strong>
            </div>
            <div className="color-stat">
              <span className="swatch swatch-other" />
              <span>Lainnya</span>
              <strong>{otherPct.toFixed(1)}%</strong>
            </div>
          </div>
        </div>

        <div className="metric-panel">
          <span className="field-label">Statistik region</span>
          <div className="region-kpi-grid">
            <div className="kpi-box">
              <span className="kpi-label">Jumlah region</span>
              <strong className="kpi-value">{Math.round(regions.region_count ?? 0)}</strong>
            </div>
            <div className="kpi-box">
              <span className="kpi-label">Area terbesar</span>
              <strong className="kpi-value">
                {Math.round(regions.largest_region_area ?? 0)} px
              </strong>
            </div>
            <div className="kpi-box">
              <span className="kpi-label">Cakupan daun</span>
              <strong className="kpi-value">
                {Number(regions.leaf_coverage_pct ?? 0).toFixed(1)}%
              </strong>
            </div>
            <div className="kpi-box">
              <span className="kpi-label">Solidity</span>
              <strong className="kpi-value">{Number(regions.solidity ?? 0).toFixed(2)}</strong>
            </div>
          </div>
        </div>
      </div>

      {hasStages ? (
        <div className="stages-grid">
          {PIPELINE_STAGES_INFO.map((stage) => {
            const imgSrc = stages[stage.key];
            return (
              <div key={stage.key} className="stage-tile">
                <div className="stage-thumb-wrap">
                  {imgSrc ? (
                    <img src={imgSrc} alt={stage.title} className="stage-thumb" />
                  ) : (
                    <div className="stage-thumb-empty">Tidak tersedia</div>
                  )}
                </div>
                <div className="stage-info">
                  <span className="stage-num">0{stage.step}</span>
                  <h4>{stage.title}</h4>
                  <p>{stage.detail}</p>
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        result.overlay_image_base64 && (
          <div className="single-overlay-row">
            <img
              src={result.overlay_image_base64}
              alt="Overlay segmentasi daun melati"
              className="single-overlay-thumb"
            />
            <div>
              <h4>Overlay segmentasi aktif</h4>
              <p>
                Tekan <strong>Ambil foto &amp; analisis</strong> atau aktifkan{' '}
                <strong>Render 4 tahap saat live</strong> untuk menampilkan seluruh gambar tahapan
                pra-pemrosesan hingga morfologi.
              </p>
            </div>
          </div>
        )
      )}
    </section>
  );
}
