import { useRef } from 'react';
import { Link } from 'react-router-dom';
import heroGardenImg from '../assets/hero-jasmine-garden.jpg';
import chlorosisImg from '../assets/jasmine-chlorosis.jpg';
import foliageImg from '../assets/jasmine-foliage.jpg';
import harvestImg from '../assets/jasmine-harvest.jpg';
import healthyImg from '../assets/jasmine-healthy.jpg';
import melatiImg from '../assets/melati.png';
import { useElementParallax } from '../hooks/useParallaxScroll.js';
import { CLASS_METADATA } from '../utils/constants.js';

const DISCOVER_CARDS = [
  {
    id: 'sehat',
    tag: 'Sehat',
    title: 'Daun Sehat',
    subtitle: 'Hijau merata dengan klorofil optimal',
    image: healthyImg,
    to: '/deteksi',
  },
  {
    id: 'menguning',
    tag: 'Klorosis',
    title: 'Daun Menguning',
    subtitle: 'Penurunan klorofil & defisiensi nutrisi',
    image: chlorosisImg,
    to: '/deteksi',
  },
  {
    id: 'kering',
    tag: 'Kering & Stres',
    title: 'Gejala Daun Kering',
    subtitle: 'Perubahan jaringan, bercak & tepi mengering',
    image: foliageImg,
    to: '/deteksi',
  },
  {
    id: 'panen',
    tag: 'Jasminum sambac',
    title: 'Kualitas Panen Melati',
    subtitle: 'Menjaga mutu bunga lewat deteksi dini daun',
    image: harvestImg,
    to: '/panduan',
  },
];

function getTimeGreeting() {
  const hour = new Date().getHours();
  if (hour >= 4 && hour < 11) return 'Selamat pagi';
  if (hour >= 11 && hour < 15) return 'Selamat siang';
  if (hour >= 15 && hour < 18) return 'Selamat sore';
  return 'Selamat malam';
}

function getModelSummary(healthStatus) {
  if (!healthStatus || healthStatus.status !== 'ok') {
    return {
      count: 0,
      caption: 'Server API belum terhubung',
    };
  }

  const available = Array.isArray(healthStatus.available_classifiers)
    ? healthStatus.available_classifiers
    : [];

  if (healthStatus.pth_ready && healthStatus.bundle_ready) {
    return {
      count: available.length || 4,
      caption: 'MobileNetV3, Random Forest, SVM & HSV',
    };
  }
  if (healthStatus.pth_ready) {
    return {
      count: available.length || 2,
      caption: 'MobileNetV3 (.pth) & aturan HSV',
    };
  }
  if (healthStatus.bundle_ready) {
    return {
      count: available.length || 3,
      caption: 'Random Forest, SVM & HSV',
    };
  }
  return {
    count: available.length || 1,
    caption: 'Segmentasi HSV aktif',
  };
}

// Halaman utama: Landing Hero kebun melati -> Discover kondisi daun -> Workspace pemeriksaan
export default function HomePage({ healthStatus, history = [] }) {
  const discoverRef = useRef(null);
  const workspaceRef = useRef(null);
  const bannerRef = useRef(null);
  const showcaseRef = useRef(null);

  useElementParallax(discoverRef);
  useElementParallax(workspaceRef);
  useElementParallax(bannerRef);
  useElementParallax(showcaseRef);

  const greeting = getTimeGreeting();
  const modelSummary = getModelSummary(healthStatus);

  return (
    <div className="landing-page">
      {/* Babak 1: Full-Bleed Landing Hero kebun melati dengan parallax scroll */}
      <section className="landing-hero" aria-label="Pengenalan Hayatitut">
        <div className="landing-hero-media" aria-hidden="true">
          <img
            src={heroGardenImg}
            alt=""
            className="landing-hero-bg"
            decoding="async"
          />
          <div className="landing-hero-scrim" />
        </div>

        {/* Depth-of-field bunga melati PNG (tajam & blur) */}
        <img
          src={melatiImg}
          alt=""
          aria-hidden="true"
          className="dof-bloom dof-hero-blur"
          draggable={false}
          decoding="async"
        />
        <img
          src={melatiImg}
          alt=""
          aria-hidden="true"
          className="dof-bloom dof-hero-sharp"
          draggable={false}
          decoding="async"
        />

        <div className="landing-hero-inner">
          <span className="landing-hero-kicker">
            HAYATITUT Â· SISTEM DETEKSI PENYAKIT TANAMAN MELATI
          </span>
          <h1 className="landing-hero-title">
            Deteksi Penyakit <em>Tanaman Jasmine</em>
          </h1>
          <p className="landing-hero-desc">
            Website deteksi kondisi dan penyakit daun tanaman melati (<em>Jasminum sambac</em>)
            berbasis pengolahan citra digital â€” mengenali daun sehat, menguning (klorosis), hingga
            kering secara cepat lewat unggah foto maupun kamera foto.
          </p>
          <div className="landing-hero-actions">
            <Link to="/deteksi" className="btn-pill btn-pill-white">
              Mulai pemeriksaan â†’
            </Link>
            <a href="#discover-conditions" className="btn-pill btn-pill-glass">
              Jelajahi kondisi daun â†“
            </a>
          </div>
          <span className="landing-scroll-cue" aria-hidden="true">
            Gulir untuk menjelajahi
          </span>
        </div>
      </section>

      {/* Babak 2: Dark Cinematic Discover Section dengan 4 kartu foto kondisi & melati DoF */}
      <section
        id="discover-conditions"
        ref={discoverRef}
        className="discover-section"
        aria-label="Kondisi dan penyakit daun melati"
      >
        <img
          src={melatiImg}
          alt=""
          aria-hidden="true"
          className="dof-bloom dof-discover-sharp-l"
          draggable={false}
          decoding="async"
        />
        <img
          src={melatiImg}
          alt=""
          aria-hidden="true"
          className="dof-bloom dof-discover-blur-r"
          draggable={false}
          decoding="async"
        />
        <img
          src={melatiImg}
          alt=""
          aria-hidden="true"
          className="dof-bloom dof-discover-sharp-br"
          draggable={false}
          decoding="async"
        />

        <div className="discover-container">
          <header className="discover-header">
            <h2 className="discover-title">
              Kenali kondisi &amp; penyakit <em>daun melati</em>
            </h2>
            <p className="discover-subtitle">
              Dari helai daun yang hijau segar hingga gejala klorosis menguning dan jaringan
              mengering â€” pahami tanda visual setiap kondisi tanaman jasmine sebelum menyebar.
            </p>
          </header>

          <div className="discover-grid">
            {DISCOVER_CARDS.map((card, idx) => (
              <Link
                key={card.id}
                to={card.to}
                className={`discover-card ${idx % 2 === 1 ? 'offset-even' : 'offset-odd'}`}
              >
                <img
                  src={card.image}
                  alt={card.title}
                  className="discover-card-img"
                  loading="lazy"
                  decoding="async"
                />
                <div className="discover-card-scrim" />
                <span className="discover-card-tag">{card.tag}</span>
                <div className="discover-card-body">
                  <h3>{card.title}</h3>
                  <p>{card.subtitle}</p>
                </div>
              </Link>
            ))}
          </div>

          <p className="discover-swipe-hint" aria-hidden="true">
            Geser ke samping untuk melihat kondisi lainnya â†’
          </p>
        </div>
      </section>

      {/* Babak 3: Transisi lembut menuju ruang kerja editorial */}
      <div className="discover-bridge" aria-hidden="true" />

      <div ref={workspaceRef} className="home-workspace">
        <img
          src={melatiImg}
          alt=""
          aria-hidden="true"
          className="dof-bloom dof-work-blur-l"
          draggable={false}
          decoding="async"
        />
        <img
          src={melatiImg}
          alt=""
          aria-hidden="true"
          className="dof-bloom dof-work-sharp-r"
          draggable={false}
          decoding="async"
        />

        <div className="landing-workspace-container page-section home-workspace-inner">
          <header className="page-header">
            <h2 className="editorial-title">
              {greeting} â€” siap memeriksa <em>daun melati Anda?</em>
            </h2>
          </header>

          <section ref={bannerRef} className="hero-banner" aria-label="Mulai pemeriksaan daun melati">
            <div className="hero-content">
              <h3 className="hero-heading">
                Daun melati tampak berubah? <em>Periksa kondisinya.</em>
              </h3>
              <p className="hero-copy">
                Unggah foto atau gunakan kamera untuk mengambil satu foto dan membaca proporsi warna, segmentasi
                HSV, serta status kesehatan daun <em>Jasminum sambac</em> dalam hitungan detik.
              </p>
              <div className="hero-actions">
                <Link to="/deteksi" className="btn-pill btn-pill-white">
                  Mulai pemeriksaan â†’
                </Link>
                <Link to="/deteksi?mode=camera" className="hero-text-link">
                  atau buka kamera foto
                </Link>
              </div>
            </div>

            <div className="hero-emblem-circle" aria-hidden="true">
              <img
                src={melatiImg}
                alt=""
                className="hero-melati-img"
                draggable={false}
                decoding="async"
              />
            </div>
          </section>

          <section className="stats-grid" aria-label="Ringkasan sistem">
            <article className="stat-card">
              <span className="stat-kicker">KONDISI TARGET</span>
              <strong className="stat-value">3</strong>
              <span className="stat-caption">Sehat Â· Menguning Â· Kering</span>
            </article>

            <article className="stat-card">
              <span className="stat-kicker">PEMERIKSAAN SESI</span>
              <strong className="stat-value">{history.length}</strong>
              <span className="stat-caption">
                {history.length > 0 ? 'Tersimpan di sesi ini' : 'Belum ada pemeriksaan'}
              </span>
            </article>

            <article className="stat-card">
              <span className="stat-kicker">MODEL TERSEDIA</span>
              <strong className="stat-value">{modelSummary.count}</strong>
              <span className="stat-caption">{modelSummary.caption}</span>
            </article>
          </section>

          {history.length > 0 && (
            <section className="editorial-card">
              <div className="section-heading-row">
                <h3 className="section-heading">Pemeriksaan terakhir</h3>
                <Link to="/deteksi" className="section-link">
                  Periksa lagi â†’
                </Link>
              </div>
              <div className="history-list">
                {history.map((item) => {
                  const hMeta = CLASS_METADATA[item.predicted_class];
                  return (
                    <div key={item.id} className="history-item">
                      <span className={`condition-dot dot-${item.predicted_class}`} />
                      <span className="history-label">
                        {item.leaf_detected ? hMeta?.title : 'Daun belum terdeteksi'}
                      </span>
                      <span className="history-meta">
                        {item.source} Â· {Math.round((item.confidence || 0) * 100)}%
                      </span>
                    </div>
                  );
                })}
              </div>
            </section>
          )}

          <section
            ref={showcaseRef}
            className="botanical-showcase"
            aria-label="Cara kerja pemeriksaan"
          >
            <div className="showcase-visual" aria-hidden="true">
              <div className="showcase-halo" />
              <img
                src={melatiImg}
                alt=""
                className="showcase-melati"
                draggable={false}
                decoding="async"
              />
              <span className="showcase-tag tag-top">Segmentasi HSV</span>
              <span className="showcase-tag tag-bottom">Dataset AJLCD-2025</span>
            </div>

            <div className="showcase-copy">
              <h3 className="showcase-heading">
                Dari satu foto menuju <em>analisis citra digital</em>
              </h3>
              <p className="showcase-desc">
                Setiap gambar daun diproses bertahap agar pencahayaan, batas objek, serta perubahan
                pigmen klorofil terbaca konsisten.
              </p>
              <ol className="showcase-steps">
                <li>
                  <span className="showcase-step-num">01</span>
                  <span>Pra-pemrosesan &amp; CLAHE</span>
                </li>
                <li>
                  <span className="showcase-step-num">02</span>
                  <span>Segmentasi warna HSV</span>
                </li>
                <li>
                  <span className="showcase-step-num">03</span>
                  <span>Klasifikasi &amp; saran perawatan</span>
                </li>
              </ol>
              <Link to="/panduan" className="section-link">
                Pelajari alur lengkap â†’
              </Link>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
