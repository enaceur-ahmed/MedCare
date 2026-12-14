import { AlertTriangle, Info, Loader2, ShieldAlert } from 'lucide-react';

export const DISCLAIMER =
  "Cette application est un prototype de recherche conçu pour soutenir la recherche médicale. Il ne s'agit pas d'un système de diagnostic validé cliniquement. Les prédictions ne doivent pas remplacer un examen médical professionnel ni le jugement clinique.";

export function Card({ icon: Icon, title, subtitle, right, children, className = '' }) {
  return (
    <section className={`card ${className}`}>
      {(title || right) && (
        <div className="card-head">
          <div className="card-title">
            {Icon && <div className="icon-chip"><Icon size={17} /></div>}
            <div>
              <h2>{title}</h2>
              {subtitle && <div className="sub">{subtitle}</div>}
            </div>
          </div>
          {right}
        </div>
      )}
      {children}
    </section>
  );
}

export function Kpi({ icon: Icon, label, value, note, accent }) {
  return (
    <div className={`kpi ${accent ? 'accent' : ''}`}>
      <div className="kpi-label">{Icon && <Icon size={15} />} {label}</div>
      <div className="kpi-value">{value}</div>
      {note && <div className="kpi-note">{note}</div>}
    </div>
  );
}

export function Explain({ children }) {
  return <div className="explain">{children}</div>;
}

export function Loading({ text = 'Chargement…' }) {
  return <div className="loading"><Loader2 size={18} className="spin" /> {text}</div>;
}

export function ErrorBox({ error }) {
  if (!error) return null;
  return <div className="alert err"><AlertTriangle size={18} /> <span>{String(error.message || error)}</span></div>;
}

export function InfoBox({ children, tone = 'info' }) {
  return <div className={`alert ${tone}`}>{tone === 'warn' ? <AlertTriangle size={18} /> : <Info size={18} />}<div>{children}</div></div>;
}

export function Disclaimer() {
  return (
    <div className="disclaimer" role="note">
      <ShieldAlert size={18} style={{ flexShrink: 0, color: '#356b48' }} />
      <span>{DISCLAIMER}</span>
    </div>
  );
}

// Formats numériques français (virgule décimale, espace comme séparateur de milliers).
export const fr = (v, d = 3) => (v == null || Number.isNaN(Number(v)) ? '—'
  : Number(v).toLocaleString('fr-FR', { minimumFractionDigits: d, maximumFractionDigits: d }));
export const pct = (v, d = 1) => (v == null ? '—' : `${fr(100 * v, d)} %`);
export const fmt = (v, d = 3) => fr(v, d);
export const num = (v) => (v == null ? '—' : Number(v).toLocaleString('fr-FR'));
export const pm = (m, d = 3) => (m == null ? 'Non disponible' : m.sd == null ? fr(m.mean, d) : `${fr(m.mean, d)} ± ${fr(m.sd, d)}`);
