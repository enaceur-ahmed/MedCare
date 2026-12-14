import { AlertTriangle, BrainCircuit, ChevronDown, ClipboardCheck, Image as ImageIcon, Scale, Stethoscope } from 'lucide-react';
import ProbabilityChart from '../charts/ProbabilityChart.jsx';
import { Card, Explain, InfoBox, fmt, pct } from './ui.jsx';

// Descriptions brèves et neutres des six catégories de PAD-UFES-20.
const CLASS_TEXT = {
  ACK: "Plaque rugueuse et squameuse liée à une exposition solaire prolongée. Elle est considérée comme précancéreuse, car une faible part peut évoluer vers un carcinome épidermoïde.",
  BCC: "Le cancer de la peau le plus fréquent. Il évolue généralement lentement et métastase rarement, mais il nécessite un traitement.",
  MEL: "Cancer de la peau développé à partir des cellules pigmentaires. Il peut se propager et justifie un avis spécialisé rapide.",
  NEV: "Grain de beauté courant : prolifération bénigne de cellules pigmentaires.",
  SEK: "Lésion cutanée bénigne fréquente, souvent d'aspect verruqueux ou « posé sur la peau », habituelle chez les personnes âgées.",
  SCC: "Cancer de la peau issu des cellules de l'épiderme. Dans ce jeu de données, la catégorie inclut aussi la maladie de Bowen (carcinome épidermoïde in situ).",
};
const FIELD_LABELS = {
  gender: 'Sexe', fitz_pickerick: 'Phototype de Fitzpatrick', diameter_1: 'Diamètre 1', diameter_2: 'Diamètre 2', smoke: 'Tabagisme',
  drink: "Consommation d'alcool", pesticide: 'Exposition aux pesticides', has_piped_water: "Accès à l'eau courante",
  has_sewage_system: "Raccordement à l'assainissement", skin_cancer_history: 'Antécédent de cancer cutané',
  cancer_history: 'Antécédent de cancer', itch: 'Démangeaisons', grew: 'Croissance de la lésion', hurt: 'Douleur',
  changed: 'Modification de la lésion', bleed: 'Saignement', elevation: 'Lésion surélevée',
};
const SIGNIFICANT = 0.1; // seuil d'affichage des alternatives (convention de présentation)

function ConfidenceRing({ value }) {
  const deg = Math.round(360 * value);
  return (
    <div className="confidence-ring" style={{ background: `conic-gradient(#356b48 ${deg}deg, #dcefe1 ${deg}deg)` }}
      aria-label={`Confiance du modèle : ${pct(value)}`}>
      <div><div><strong>{pct(value, 0)}</strong><span>confiance</span></div></div>
    </div>
  );
}

// Confusions observées en validation (graine 42) pour une classe donnée.
function confusionFacts(cm, code) {
  if (!cm) return null;
  const i = cm.labels.indexOf(code);
  const row = cm.matrix[i];
  const col = cm.matrix.map((r) => r[i]);
  const total = row.reduce((a, b) => a + b, 0);
  const predicted = col.reduce((a, b) => a + b, 0);
  const missed = cm.labels.map((l, j) => ({ code: l, n: row[j] })).filter((x) => x.code !== code && x.n > 0).sort((a, b) => b.n - a.n);
  const wrongly = cm.labels.map((l, j) => ({ code: l, n: col[j] })).filter((x) => x.code !== code && x.n > 0).sort((a, b) => b.n - a.n);
  return { total, predicted, correct: row[i], missed, wrongly };
}

export default function PredictionResult({ result, validation }) {
  const { prediction: top, second, margin, certainty, probabilities } = result;
  const sorted = [...probabilities].sort((a, b) => b.probability - a.probability);
  const others = sorted.filter((p) => p.code !== top.code && p.probability >= SIGNIFICANT);
  const vClass = validation?.perClass?.find((c) => c.code === top.code);
  const ece = validation?.ece;
  const cf = confusionFacts(validation?.confusion, top.code);
  const ma = result.modality_analysis;
  const topRow = ma.per_class.find((c) => c.code === top.code);
  const secRow = ma.per_class.find((c) => c.code === second.code);
  const imgGap = topRow.image_logit - secRow.image_logit;
  const tabGap = topRow.tabular_logit - secRow.tabular_logit;
  const biasGap = topRow.bias_logit - secRow.bias_logit;
  const singles = ma.single_modality_models;
  const nameOf = (code) => probabilities.find((p) => p.code === code)?.name ?? code;
  const uncertain = certainty.level === 'uncertain';

  const answers = [
    ['Quelle classe le modèle a-t-il proposée ?',
      <>La sortie du modèle désigne le plus fortement la classe <strong>{top.name}</strong> ({top.code}).</>],
    ['Que représente cette classe ?',
      <>{CLASS_TEXT[top.code]} Catégorie : <em>{top.group}</em>.</>],
    ['Quel est le niveau de confiance du modèle ?',
      <>Le modèle attribue <strong>{pct(top.confidence)}</strong> de sa sortie à cette classe — <span className={`badge ${certainty.level}`}>{certainty.label}</span>.{' '}
        Ce chiffre est un score relatif réparti entre les six classes connues du modèle ; ce n'est <strong>pas</strong> la probabilité que le patient soit atteint de cette maladie.
        {ece != null && <> En validation, les scores du modèle s'écartaient en moyenne d'environ {Math.round(100 * ece)} points de sa justesse réelle (ECE) : ils ne doivent donc pas être lus au pied de la lettre.</>}</>],
    ['Quelles autres classes ont reçu une probabilité notable ?',
      others.length
        ? <>{others.map((o, k) => <span key={o.code}>{k > 0 && ', '}<strong>{o.name}</strong> ({o.code}) : {pct(o.probability)}</span>)}.
          {' '}L'écart entre les deux premières classes est de {pct(margin)}.</>
        : <>Aucune autre classe ne dépasse {pct(SIGNIFICANT, 0)}. La deuxième classe est <strong>{second.name}</strong> ({second.code}) avec {pct(second.probability)}.</>],
    ['Que doit retenir le médecin ?',
      <>
        {uncertain
          ? <>Le résultat est <strong>incertain</strong> : plusieurs classes sont proches et le modèle ne permet pas de privilégier une hypothèse. </>
          : <>Le modèle oriente vers {top.code}, mais il s'agit d'une aide à la réflexion et non d'un diagnostic. </>}
        {vClass && <>En validation, lorsque la lésion était réellement {top.code}, le modèle l'a retrouvée dans {pct(vClass.recall, 0)} des cas ; lorsqu'il proposait {top.code}, il avait raison dans {pct(vClass.precision, 0)} des cas. </>}
        L'examen clinique et, si nécessaire, la biopsie restent indispensables.
      </>],
  ];

  return (
    <div className="grid" style={{ gap: 20 }}>
      <Card icon={Stethoscope} title="Résultat de l'analyse" subtitle={`Modèle : fusion image + données cliniques (tête de fusion de la phase 4, graine ${result.model.fusion_head_seed})`}>
        <div className="result-hero">
          <div>
            <span className="result-code">{top.code}</span>
            <div className="result-class">{top.name}</div>
            <p className="muted" style={{ marginTop: 6 }}>{CLASS_TEXT[top.code]}</p>
            <div style={{ marginTop: 12, display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
              <span className={`badge ${certainty.level}`}>{certainty.label}</span>
              <span className="muted small">Deuxième classe : {second.code} · {pct(second.probability)}</span>
            </div>
          </div>
          <ConfidenceRing value={top.confidence} />
        </div>
        {uncertain && (
          <div style={{ marginTop: 16 }}>
            <InfoBox tone="warn"><strong>Prédiction incertaine.</strong> {certainty.text} Interprétez ce résultat avec une prudence particulière.</InfoBox>
          </div>
        )}
        {result.imputed_fields.length > 0 && (
          <div style={{ marginTop: 12 }}>
            <InfoBox>
              {result.imputed_fields.length} champ(s) laissé(s) sur « Inconnu » ont été complétés comme les valeurs manquantes de l'entraînement :{' '}
              {result.imputed_fields.map((f) => FIELD_LABELS[f] ?? f).join(', ')}.
            </InfoBox>
          </div>
        )}
      </Card>

      <div className="grid grid-2">
        <Card icon={Scale} title="Probabilités des six classes" subtitle="La barre foncée correspond à la classe proposée.">
          <ProbabilityChart probabilities={probabilities} predicted={top.code} />
        </Card>
        <Card icon={ClipboardCheck} title="Alternatives les plus probables" subtitle="Classées par probabilité décroissante">
          <div className="table-wrap">
            <table className="tbl">
              <thead><tr><th>Rang</th><th>Classe</th><th className="r">Probabilité</th></tr></thead>
              <tbody>
                {sorted.map((p, i) => (
                  <tr key={p.code} className={p.code === top.code ? 'hl' : ''}>
                    <td>{i + 1}</td><td>{p.code} · {p.name}</td><td className="r">{pct(p.probability, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>

      <Card icon={ClipboardCheck} title="Explication simple pour le médecin" subtitle="Lecture du résultat en langage clair">
        <ul className="plain-list">
          {answers.map(([q, a], i) => (
            <li key={q}><span className="num">{i + 1}</span><div><div className="q">{q}</div><div className="a">{a}</div></div></li>
          ))}
        </ul>
      </Card>

      <details className="details">
        <summary><span style={{ display: 'flex', gap: 10, alignItems: 'center' }}><BrainCircuit size={18} color="#356b48" /> Explication détaillée</span>
          <ChevronDown size={18} className="chev" /></summary>
        <div className="details-body">
          <div>
            <h3>Interprétation de la sortie du modèle</h3>
            <p className="muted" style={{ marginTop: 6 }}>
              Le modèle calcule un score brut (logit) pour chacune des six classes, puis la fonction softmax transforme ces scores en six valeurs positives dont la somme vaut 100 %.
              La classe proposée est simplement celle qui obtient la valeur la plus élevée ; aucune règle clinique n'est ajoutée.
            </p>
          </div>

          <div>
            <h3>Répartition des probabilités</h3>
            <div className="table-wrap" style={{ marginTop: 8 }}>
              <table className="tbl">
                <thead><tr><th>Rang</th><th>Classe</th><th>Catégorie</th><th className="r">Sortie du modèle</th>
                  <th className="r">Rappel en validation</th><th className="r">Précision en validation</th></tr></thead>
                <tbody>
                  {sorted.map((p, i) => {
                    const v = validation?.perClass?.find((c) => c.code === p.code);
                    return (
                      <tr key={p.code} className={p.code === top.code ? 'hl' : ''}>
                        <td>{i + 1}</td><td>{p.code} · {p.name}</td><td className="muted">{p.group}</td>
                        <td className="r">{pct(p.probability, 2)}</td>
                        <td className="r">{v ? pct(v.recall, 0) : '—'}</td><td className="r">{v ? pct(v.precision, 0) : '—'}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <p className="note">Le rappel et la précision sont les résultats de validation enregistrés pour ce modèle exact (graine 42). Ils sont donnés à titre de contexte et ne sont pas propres à ce patient.</p>
          </div>

          <div className="grid grid-3">
            <div className="kpi"><div className="kpi-label">Classe principale</div><div className="kpi-value">{pct(top.confidence)}</div><div className="kpi-note">{top.code}</div></div>
            <div className="kpi"><div className="kpi-label">Deuxième classe</div><div className="kpi-value">{pct(second.probability)}</div><div className="kpi-note">{second.code}</div></div>
            <div className="kpi accent"><div className="kpi-label">Écart entre les deux</div><div className="kpi-value">{pct(margin)}</div><div className="kpi-note">{certainty.label}</div></div>
          </div>
          <p className="muted small" style={{ marginTop: -8 }}>
            Niveaux utilisés : « plutôt net » = classe principale ≥ 80 % et écart ≥ 50 points ; « modérément net » = classe principale ≥ 55 % et écart ≥ 20 points ; sinon « incertain ».
            Ces seuils sont des conventions de présentation, non des seuils validés cliniquement.
          </p>

          <div>
            <h3 style={{ display: 'flex', gap: 8, alignItems: 'center' }}><AlertTriangle size={16} /> Incertitude et erreurs de classification possibles</h3>
            {cf ? (
              <ul className="muted small" style={{ margin: '8px 0 0', paddingLeft: 18 }}>
                <li>En validation, {cf.total} lésions étaient réellement {top.code} ; le modèle en a correctement reconnu {cf.correct}.
                  {cf.missed.length > 0 && <> Les autres ont surtout été classées {cf.missed.slice(0, 2).map((m) => `${m.code} (${m.n})`).join(' et ')}.</>}</li>
                <li>Parmi les {cf.predicted} cas que le modèle a classés {top.code}, {cf.predicted - cf.correct} appartenaient à une autre classe
                  {cf.wrongly.length > 0 && <>, surtout {cf.wrongly.slice(0, 2).map((m) => `${m.code} (${m.n})`).join(' et ')}</>}.</li>
                <li>Une probabilité élevée ne garantit pas une bonne réponse : le modèle est trop confiant en moyenne (ECE de validation {ece != null ? fmt(ece, 3) : 'non disponible'}).</li>
              </ul>
            ) : <p className="muted small">Matrice de confusion de validation non disponible.</p>}
            <p className="note">Source : matrice de confusion de validation du modèle utilisé (787 cas, graine 42).</p>
          </div>

          <div>
            <h3 style={{ display: 'flex', gap: 8, alignItems: 'center' }}><ImageIcon size={16} /> Part de la photo et des données cliniques (calcul exact)</h3>
            <p className="muted small" style={{ marginTop: 6 }}>{ma.method} Une valeur positive pousse vers la classe proposée. Il s'agit d'un calcul arithmétique exact pour ce modèle, vérifié par les tests, et non d'une estimation de type SHAP.</p>
            <div className="table-wrap" style={{ marginTop: 10 }}>
              <table className="tbl">
                <thead><tr><th>Pourquoi {top.code} plutôt que {second.code} ?</th><th className="r">Différence de score</th></tr></thead>
                <tbody>
                  <tr><td>Apport de la photo</td><td className="r">{imgGap >= 0 ? '+' : ''}{fmt(imgGap, 2)}</td></tr>
                  <tr><td>Apport des données cliniques</td><td className="r">{tabGap >= 0 ? '+' : ''}{fmt(tabGap, 2)}</td></tr>
                  <tr><td>Constante (biais de la classe)</td><td className="r">{biasGap >= 0 ? '+' : ''}{fmt(biasGap, 2)}</td></tr>
                  <tr className="hl"><td>Total</td><td className="r">+{fmt(imgGap + tabGap + biasGap, 2)}</td></tr>
                </tbody>
              </table>
            </div>
            <div className="grid grid-2" style={{ marginTop: 12 }}>
              <div className="kpi"><div className="kpi-label">Modèle « photo seule »</div>
                <div className="kpi-value" style={{ fontSize: '1.25rem' }}>{singles.image_only.code} · {pct(singles.image_only.probability, 0)}</div>
                <div className="kpi-note">{nameOf(singles.image_only.code)} (tête d'origine de la branche image)</div></div>
              <div className="kpi"><div className="kpi-label">Modèle « données cliniques seules »</div>
                <div className="kpi-value" style={{ fontSize: '1.25rem' }}>{singles.clinical_only.code} · {pct(singles.clinical_only.probability, 0)}</div>
                <div className="kpi-note">{nameOf(singles.clinical_only.code)} (tête d'origine de la branche tabulaire)</div></div>
            </div>
            <Explain>{ma.caveat} Non disponible pour ce modèle : {result.not_available.join(' ; ')}.</Explain>
          </div>

          <div>
            <h3>Limites du modèle</h3>
            <ul className="muted small" style={{ margin: '8px 0 0', paddingLeft: 18 }}>
              <li>Toutes les performances citées sont des résultats de validation ; la validation a aussi guidé les choix de modélisation, elles sont donc optimistes. Il n'existe aucune validation clinique indépendante.</li>
              <li>Le modèle ne distingue que six types de lésions et ne peut reconnaître aucune autre affection.</li>
              <li>Certaines classes sont rares à l'entraînement (le mélanome représente environ 2 % des enregistrements) : les performances sur ces classes sont les moins fiables.</li>
              {validation?.weak && <li>Classes les plus faibles en validation (rappel le plus bas) : {validation.weak}.</li>}
              <li>Une qualité de photo, un éclairage ou un cadrage différents de ceux des images d'entraînement peuvent modifier le résultat.</li>
            </ul>
          </div>

          <InfoBox tone="warn">
            <strong>Aide à la décision, pas un diagnostic.</strong> Le modèle compare ce cas à des motifs appris sur des images et des dossiers passés. Il n'examine pas le patient,
            ne connaît pas l'ensemble de ses antécédents et n'a pas été validé cliniquement. Le résultat n'est qu'un élément parmi d'autres pour le clinicien, qui reste responsable du diagnostic.
          </InfoBox>
        </div>
      </details>
    </div>
  );
}
