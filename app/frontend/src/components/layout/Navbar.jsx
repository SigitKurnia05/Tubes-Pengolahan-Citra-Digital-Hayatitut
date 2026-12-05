import { useEffect, useState } from 'react';
import { NavLink, useLocation } from 'react-router-dom';

// Bilah navigasi utama bergaya editorial dengan mode kaca gelap di atas landing hero
export default function Navbar({ healthStatus, onRefreshHealth, isCheckingHealth }) {
  const { pathname } = useLocation();
  const isHomeRoute = pathname === '/';
  const isDiagnosisRoute = pathname === '/deteksi' || pathname === '/classify';

  const [overHero, setOverHero] = useState(
    () => isHomeRoute && (typeof window === 'undefined' || window.scrollY < 320)
  );

  useEffect(() => {
    if (!isHomeRoute) {
      setOverHero(false);
      return undefined;
    }

    const update = () => {
      const next = window.scrollY < 320;
      setOverHero((prev) => (prev === next ? prev : next));
    };

    update();
    window.addEventListener('scroll', update, { passive: true });
    return () => window.removeEventListener('scroll', update);
  }, [isHomeRoute]);

  const apiOnline = healthStatus?.status === 'ok';
  const modelReady = Boolean(healthStatus?.model_ready);

  let statusTone = 'status-offline';
  let statusText = 'Offline';
  let statusTitle = 'Backend FastAPI belum terhubung';

  if (apiOnline && modelReady) {
    statusTone = 'status-ready';
    statusText = 'Model siap';
    statusTitle = `Model aktif: ${healthStatus.active_model_file} (${healthStatus.active_arch || 'Terlatih'})`;
  } else if (apiOnline) {
    statusTone = 'status-fallback';
    statusText = 'Mode HSV';
    statusTitle = 'Backend aktif memakai segmentasi HSV (belum ada model terlatih)';
  }

  return (
    <header className={`navbar ${overHero ? 'navbar-hero' : ''}`}>
      <div className="nav-container navbar-inner">
        <NavLink to="/" className="brand">
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
              <path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z" />
              <path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12" />
            </svg>
          </span>
          <span className="brand-name">Hayatitut</span>
        </NavLink>

        <nav className="nav-links" aria-label="Navigasi Utama">
          <NavLink
            to="/"
            end
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            Beranda
          </NavLink>
          <NavLink
            to="/deteksi"
            className={`nav-link ${isDiagnosisRoute ? 'active' : ''}`}
          >
            Pemeriksaan
          </NavLink>
          <NavLink
            to="/panduan"
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            Panduan
          </NavLink>
        </nav>

        <div className="navbar-right">
          <span className={`status-pill ${statusTone}`} title={statusTitle}>
            <span className="status-dot" />
            <span>{statusText}</span>
          </span>

          <button
            type="button"
            className="btn-icon"
            onClick={onRefreshHealth}
            disabled={isCheckingHealth}
            title="Periksa ulang status backend dan berkas model"
            aria-label="Periksa ulang status model"
          >
            <svg
              className={isCheckingHealth ? 'spin' : ''}
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8" />
              <path d="M21 3v5h-5" />
            </svg>
          </button>

          <NavLink to="/deteksi" className="btn-pill btn-pill-primary btn-pill-sm navbar-cta">
            <span className="cta-label-full">+ Pemeriksaan baru</span>
            <span className="cta-label-short">+ Periksa</span>
          </NavLink>
        </div>
      </div>
    </header>
  );
}
