import { useEffect, useState } from 'react';
import { Activity, BarChart3, FileText, Microscope } from 'lucide-react';
import PredictionPage from './pages/PredictionPage.jsx';
import DatasetAnalyticsPage from './pages/DatasetAnalyticsPage.jsx';
import TechnicalReportPage from './pages/TechnicalReportPage.jsx';
import { api } from './services/api.js';

// Exactement trois pages.
const PAGES = [
  { id: 'prediction', label: 'Prédiction', icon: Microscope, Component: PredictionPage },
  { id: 'donnees', label: 'Analyse des données', icon: BarChart3, Component: DatasetAnalyticsPage },
  { id: 'rapport', label: 'Rapport technique', icon: FileText, Component: TechnicalReportPage },
];

function currentPage() {
  const id = window.location.hash.replace('#/', '');
  return PAGES.some((p) => p.id === id) ? id : 'prediction';
}

export default function App() {
  const [page, setPage] = useState(currentPage);
  const [health, setHealth] = useState(null);

  useEffect(() => {
    const onHash = () => setPage(currentPage());
    window.addEventListener('hashchange', onHash);
    api.health().then(setHealth).catch(() => setHealth(false));
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  const go = (id) => {
    window.location.hash = `#/${id}`;
    window.scrollTo({ top: 0 });
  };
  const { Component } = PAGES.find((p) => p.id === page);

  return (
    <div className="app">
      <aside className="sidebar no-print">
        <div className="brand">
          <div className="brand-mark"><Activity size={19} /></div>
          <div>
            <div className="brand-title">MedCare</div>
            <div className="brand-sub">Recherche sur les lésions cutanées</div>
          </div>
        </div>
        <nav className="nav" aria-label="Navigation principale">
          {PAGES.map(({ id, label, icon: Icon }) => (
            <button key={id} className={`nav-item ${page === id ? 'active' : ''}`} onClick={() => go(id)}
              aria-current={page === id ? 'page' : undefined}>
              <Icon size={18} /> <span>{label}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div style={{ marginBottom: 6 }}>
            <span className={`status-dot ${health ? '' : 'off'}`} />
            {health ? 'Modèle chargé · empreintes vérifiées' : health === false ? 'Serveur hors ligne' : 'Connexion…'}
          </div>
          Prototype de recherche · usage clinique exclu
        </div>
      </aside>
      <main className="main">
        <Component />
      </main>
    </div>
  );
}
