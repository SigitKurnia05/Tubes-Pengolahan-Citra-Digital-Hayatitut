import { Link } from 'react-router-dom';
import { CLASS_METADATA, PIPELINE_STAGES_INFO } from '../utils/constants.js';

// Halaman panduan pipeline pengolahan citra & sinkronisasi model terlatih
export default function GuidePage({ healthStatus, onReloadModel, isReloadingModel }) {
  const apiOnline = healthStatus?.status === 'ok';
  const joblibFiles = healthStatus?.available_joblib_files || [];
  const pthFiles = healthStatus?.available_pth_files || [];

  return (
    <div className="editorial-container page-section">
      <header className="page-header">
        <h1 className="editorial-title">
          Panduan <em>pipeline</em> &amp; model
        </h1>
        <p className="editorial-subtitle">
          Ringkasan tahapan pengolahan citra digital untuk daun <em>Jasminum sambac</em> pada
          dataset AJLCD-2025 beserta status model yang aktif di server lokal.
        </p>
      </header>

      <section>
        <div className="section-heading-row">
          <h2 className="section-heading">Empat tahap pengolahan citra</h2>
          <Link to="/deteksi" className="section-link">
            Uji di pemeriksaan →
          </Link>
        </div>
        <div className="four-col-grid">
          {PIPELINE_STAGES_INFO.map((stage) => (
            <article key={stage.key} className="guide-stage-card">
              <span className="stage-num">0{stage.step}</span>
              <h3>{stage.title}</h3>
              <p>{stage.detail}</p>
            </article>
          ))}
        </div>
      </section>

      <section>
        <div className="section-heading-row">
          <h2 className="section-heading">Tiga kelas kondisi (AJLCD-2025)</h2>
        </div>
        <div className="three-col-grid">
          {Object.values(CLASS_METADATA).map((item) => (
            <article key={item.id} className="condition-card">
              <span className="condition-kicker">
                <span className={`condition-dot dot-${item.id}`} />
                {item.subtitle}
              </span>
              <h3>{item.title}</h3>
              <p>{item.description}</p>
              <div className="condition-note">{item.recommendation}</div>
            </article>
          ))}
        </div>
      </section>

      <section className="editorial-card">
        <div className="section-heading-row">
          <div>
            <h2 className="section-heading">Status &amp; sinkronisasi model lokal</h2>
          </div>
          <button
            type="button"
            className="btn-pill btn-pill-outline btn-pill-sm"
            onClick={onReloadModel}
            disabled={isReloadingModel}
          >
            {isReloadingModel ? 'Memeriksa...' : 'Periksa ulang model'}
          </button>
        </div>

        <div className="guide-status-grid">
          <div className="guide-status-box">
            <span className="stat-kicker">STATUS API</span>
            <strong>{apiOnline ? 'Terhubung' : 'Tidak terhubung'}</strong>
          </div>
          <div className="guide-status-box">
            <span className="stat-kicker">MODEL KLASIK (.JOBLIB)</span>
            <strong>{joblibFiles.length > 0 ? joblibFiles.join(', ') : 'Belum ditemukan'}</strong>
          </div>
          <div className="guide-status-box">
            <span className="stat-kicker">MODEL PYTORCH (.PTH)</span>
            <strong>{pthFiles.length > 0 ? pthFiles.join(', ') : 'Opsional (belum ada)'}</strong>
          </div>
        </div>

        <ol className="guide-steps">
          <li>
            Berkas model klasik tersimpan di folder{' '}
            <code>{healthStatus?.models_dir || 'models/'}</code> dengan nama{' '}
            <code>{healthStatus?.expected_bundle_file || 'model_bundle.joblib'}</code> untuk metode{' '}
            <strong>Random Forest</strong> dan <strong>SVM RBF</strong>.
          </li>
          <li>
            Jika ingin mengaktifkan <strong>MobileNetV3</strong>, salin berkas bobot PyTorch{' '}
            <code>{healthStatus?.expected_model_file || 'mobilenet_v3_small.pth'}</code> ke folder{' '}
            <code>models/</code> dengan urutan kelas <code>0: menguning</code>,{' '}
            <code>1: kering</code>, <code>2: sehat</code>.
          </li>
          <li>
            Setelah menyalin berkas model baru, tekan <strong>Periksa ulang model</strong> di atas
            agar backend memuat ulang bobot tanpa perlu memulai ulang server.
          </li>
        </ol>
      </section>
    </div>
  );
}
