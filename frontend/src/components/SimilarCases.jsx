import { useEffect, useState } from 'react';
import { Bot, CheckCircle2, ChevronDown, Images, Loader2 } from 'lucide-react';
import { CLASS_COLORS } from '../charts/theme.js';
import { api } from '../services/api.js';
import { Card, ErrorBox, InfoBox, Loading, fr, pct } from './ui.jsx';

// Recherche de cas similaires : les 10 images d'ENTRAÎNEMENT les plus proches dans l'espace de la branche image (576 valeurs).
// Le texte est rédigé par un modèle de langage local (Llama 3.2 1B via Ollama) puis vérifié automatiquement par le backend ;
// s'il ne passe pas la vérification, le texte de référence calculé est affiché à sa place.
const CHECK_LABELS = {
  numbers_from_facts_only: 'Uniquement des nombres issus de la recherche',
  class_codes_from_facts_only: 'Uniquement les classes trouvées, avec leur nom officiel',
  numbers_attached_to_the_right_fact: 'Chaque nombre rattaché au bon fait',
  key_facts_present: 'Faits essentiels présents (classe majoritaire, classe proposée)',
  no_forbidden_claims: 'Aucune affirmation interdite (traitement, certitude…)',
  french: 'Texte en français',
  length_ok: 'Longueur raisonnable',
};

const dark = (code) => ['ACK', 'BCC'].includes(code);

export default function SimilarCases({ file, predictedCode }) {
  const [res, setRes] = useState(null);
  const [error, setError] = useState(null);
  const [narr, setNarr] = useState(null);
  const [narrBusy, setNarrBusy] = useState(false);
  const [showChecks, setShowChecks] = useState(false);

  useEffect(() => {
    let alive = true;
    setRes(null); setError(null); setNarr(null);
    if (!file) return undefined;
    api.similarCases(file, predictedCode)
      .then((r) => {
        if (!alive) return;
        setRes(r);
        setNarrBusy(true);
        return api.similarCasesNarration(file, predictedCode)
          .then((n) => alive && setNarr(n))
          .catch((e) => alive && setNarr({ source: 'template', text: r.template_text, reason: `Rédaction indisponible : ${e.message}` }))
          .finally(() => alive && setNarrBusy(false));
      })
      .catch((e) => alive && setError(e));
    return () => { alive = false; };
  }, [file, predictedCode]);

  if (error) return <Card icon={Images} title="Cas similaires"><ErrorBox error={error} /></Card>;
  if (!res) return <Card icon={Images} title="Cas similaires"><Loading text="Recherche des images d'entraînement les plus proches…" /></Card>;

  const { facts, neighbours, validation: v } = res;
  const counts = Object.entries(facts.counts).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1]);

  return (
    <Card icon={Images} title="Cas similaires parmi les images d'entraînement"
      subtitle={`Les ${res.k} images d'entraînement (sur ${res.index.n}) les plus proches de la photo, selon la représentation de la branche image`}>
      {/* --- Résumé rédigé */}
      <div className="sc-summary">
        <div className="sc-summary-head">
          <Bot size={17} />
          {narrBusy && <span><Loader2 size={14} className="spin" /> Rédaction du résumé par le modèle de langage local (llama3.2:1b)…</span>}
          {!narrBusy && narr?.source === 'llm' && <span>Résumé rédigé par <b>llama3.2:1b</b> (local, via Ollama) — <span className="tag"><CheckCircle2 size={11} /> vérifié automatiquement</span></span>}
          {!narrBusy && narr && narr.source !== 'llm' && <span>Texte de référence calculé (sans modèle de langage)</span>}
        </div>
        <p className="sc-text">{narrBusy || !narr ? res.template_text : narr.text}</p>
        {!narrBusy && narr?.reason && <p className="muted small">{narr.reason}</p>}
        {!narrBusy && narr?.source === 'llm' && (
          <>
            <button className="linkish" onClick={() => setShowChecks((s) => !s)}>
              <ChevronDown size={14} style={{ transform: showChecks ? 'rotate(180deg)' : 'none' }} /> Voir la vérification et le texte de référence
            </button>
            {showChecks && (
              <div className="sc-checks">
                <ul>
                  {Object.entries(narr.verification.checks).map(([k, ok]) => (
                    <li key={k}>{ok ? '✓' : '✗'} {CHECK_LABELS[k] || k}</li>
                  ))}
                </ul>
                <p className="muted small"><b>Texte de référence :</b> {narr.template_text}</p>
                <p className="muted small">Le modèle de langage reçoit uniquement ce texte de référence (aucune image, aucune donnée clinique). Il ne fait que le
                  reformuler ; la vérification compare chaque nombre et chaque classe de son texte aux résultats de la recherche.</p>
              </div>
            )}
          </>
        )}
      </div>

      {/* --- Répartition */}
      <div className="sc-counts">
        {counts.map(([c, n]) => (
          <div key={c} className="sc-count">
            <span className="sc-code" style={{ background: CLASS_COLORS[c], color: dark(c) ? '#fff' : '#17231b' }}>{c}</span>
            <div className="sc-bar"><i style={{ width: `${(100 * n) / res.k}%`, background: CLASS_COLORS[c] }} /></div>
            <span className="sc-n">{n} / {res.k}</span>
          </div>
        ))}
        {predictedCode && (
          <p className="muted small">Classe proposée par le modèle de fusion : <b>{predictedCode}</b> — {facts.predicted_count} cas similaire(s) sur {res.k} portent cette étiquette.</p>
        )}
      </div>

      {/* --- Vignettes */}
      <div className="sc-grid">
        {neighbours.map((n) => (
          <figure key={n.img_id} className="sc-case">
            <img src={`/api/similar-cases/image/${encodeURIComponent(n.img_id)}`} alt={`Cas d'entraînement ${n.rank} : ${n.name}`} loading="lazy" />
            <figcaption>
              <div className="sc-case-top">
                <span className="sc-code" style={{ background: CLASS_COLORS[n.code], color: dark(n.code) ? '#fff' : '#17231b' }}>{n.code}</span>
                <span className="muted small">n° {n.rank}</span>
              </div>
              <div className="small"><b>{n.name}</b></div>
              <div className="muted small">Similarité : {fr(n.similarity, 2)}</div>
              <div className="muted small">
                {[n.age != null ? `${fr(n.age, 0)} ans` : null, n.region, n.diameter_1 != null ? `${fr(n.diameter_1, 0)} mm` : null].filter(Boolean).join(' · ') || '—'}
              </div>
            </figcaption>
          </figure>
        ))}
      </div>
      <p className="muted small">{facts.distinct_patients} patients différents parmi les {res.k} cas. Les étiquettes affichées sont les diagnostics enregistrés dans le jeu de données.</p>

      {/* --- Fiabilité mesurée */}
      <InfoBox tone="warn">
        <b>Fiabilité mesurée de cette recherche (validation, {v.n} images) :</b> lorsque l'on attribue à chaque image de validation la classe
        majoritaire de ses {res.k} voisins d'entraînement, on obtient une exactitude de {pct(v.accuracy)}, un macro-F1 de {fr(v.macro_f1, 3)} et
        une exactitude équilibrée de {fr(v.balanced_accuracy, 3)}. Rappel par classe : {Object.entries(v.per_class).map(([c, m]) => `${c} ${pct(m.recall, 0)}`).join(', ')}.
        Les classes MEL et SCC sont rarement retrouvées parmi les voisins : leur absence dans les cas similaires ne permet pas de les écarter.
        <div className="muted small" style={{ marginTop: 6 }}>{v.note}</div>
      </InfoBox>
      <p className="muted small" style={{ marginTop: 10 }}>{res.caveat}</p>
    </Card>
  );
}
