import { useCallback, useEffect, useState } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import BotanicalParallax from './components/layout/BotanicalParallax.jsx';
import Footer from './components/layout/Footer.jsx';
import Navbar from './components/layout/Navbar.jsx';
import ClassifyPage from './pages/ClassifyPage.jsx';
import GuidePage from './pages/GuidePage.jsx';
import HomePage from './pages/HomePage.jsx';
import { checkApiHealth, reloadModelStatus } from './services/api.js';

// Komponen root aplikasi web pemeriksaan kondisi daun melati
export default function App() {
  const [healthStatus, setHealthStatus] = useState(null);
  const [isCheckingHealth, setIsCheckingHealth] = useState(false);
  const [history, setHistory] = useState([]);

  const fetchHealth = useCallback(async (forceReload = false) => {
    setIsCheckingHealth(true);
    try {
      const data = forceReload ? await reloadModelStatus() : await checkApiHealth();
      setHealthStatus(data);
    } catch {
      setHealthStatus(null);
    } finally {
      setIsCheckingHealth(false);
    }
  }, []);

  useEffect(() => {
    fetchHealth(false);
  }, [fetchHealth]);

  const handleRecordHistory = useCallback((res, source) => {
    setHistory((prev) => [
      {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        predicted_class: res.predicted_class,
        confidence: res.confidence,
        leaf_detected: res.leaf_detected,
        source,
      },
      ...prev.slice(0, 4),
    ]);
  }, []);

  return (
    <BrowserRouter>
      <div className="app-shell">
        <BotanicalParallax />
        <Navbar
          healthStatus={healthStatus}
          onRefreshHealth={() => fetchHealth(true)}
          isCheckingHealth={isCheckingHealth}
        />
        <main className="main-content">
          <Routes>
            <Route
              path="/"
              element={<HomePage healthStatus={healthStatus} history={history} />}
            />
            <Route
              path="/deteksi"
              element={
                <ClassifyPage
                  healthStatus={healthStatus}
                  onReloadModel={() => fetchHealth(true)}
                  isReloadingModel={isCheckingHealth}
                  history={history}
                  onRecordHistory={handleRecordHistory}
                />
              }
            />
            <Route
              path="/classify"
              element={
                <ClassifyPage
                  healthStatus={healthStatus}
                  onReloadModel={() => fetchHealth(true)}
                  isReloadingModel={isCheckingHealth}
                  history={history}
                  onRecordHistory={handleRecordHistory}
                />
              }
            />
            <Route
              path="/panduan"
              element={
                <GuidePage
                  healthStatus={healthStatus}
                  onReloadModel={() => fetchHealth(true)}
                  isReloadingModel={isCheckingHealth}
                />
              }
            />
            <Route path="/tentang" element={<Navigate to="/panduan" replace />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>
        <Footer />
      </div>
    </BrowserRouter>
  );
}
