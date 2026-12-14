import { useEffect, useMemo, useState } from 'react';
import ReportChat from '../components/ReportChat.jsx';
import {
  BookOpen, Boxes, ChevronDown, Cpu, FileDown, FlaskConical, GitCommitVertical, Layers, ListChecks, Printer, Settings2, Target, Workflow,
} from 'lucide-react';
import { ConfusionMatrix, MetricCompareChart, PerClassChart } from '../charts/AnalyticsCharts.jsx';
import { Card, Disclaimer, ErrorBox, Explain, InfoBox, Loading, fr, num, pm } from '../components/ui.jsx';
import { api } from '../services/api.js';

// Page 3 : rapport technique complet, construit à partir de /api/report/technical (fichiers réels du projet).
const SECTIONS = [
  ['architecture', '1. Architecture du projet'],
  ['modeles', '2. Inventaire des modèles'],
  ['techniques', "3. Techniques d'entraînement"],
  ['configurations', '4. Configurations'],
  ['performances', '5. Comparaison des performances'],
  ['historique', '6. Historique et décisions'],
  ['configuration-finale', '7. Configuration finale'],
  ['glossaire', '8. Glossaire'],
  ['export', '9. Export du rapport'],
];
const CATEGORIES = [
  ['existing', 'Modèles existants entraînés (projet initial, Architecture A)', 'Entraînés avant les phases d’amélioration ; leurs points de contrôle sont dans models/.'],
  ['new', 'Modèles nouvellement entraînés (phase 4)', 'Entraînés pendant la phase 4, sur plusieurs graines.'],
  ['variant', 'Variantes expérimentales exécutées (phases 3 et 4, tabulaire)', 'Études contrôlées ; aucun modèle sauvegardé, sauf indication contraire.'],
  ['original_other', 'Autres modèles du projet initial (hors Architecture A)', 'Modèles utilisant la « modalité texte », qui n’est qu’une réécriture des données cliniques.'],
  ['designed', 'Expériences conçues mais jamais exécutées', 'Aucun entraînement, aucun résultat : elles ne doivent pas être lues comme des modèles.'],
  ['reviewed', 'Techniques examinées mais jamais appliquées', 'Analyse écrite uniquement.'],
  ['invalidated', 'Expériences invalidées', 'Exécutées puis rejetées pour un défaut technique ; résultats non affichés.'],
];
const CAT_BADGE = {
  existing: ['Existant', 'clear'], new: ['Nouveau', 'clear'], variant: ['Variante exécutée', 'moderate'], original_other: ['Projet initial', 'moderate'],
  designed: ['Conçu, non exécuté', 'uncertain'], reviewed: ['Examiné, non appliqué', 'uncertain'], invalidated: ['Invalidé', 'uncertain'],
};
const STATUS = { executed: ['Exécutée', 'clear'], designed: ['Conçue uniquement', 'uncertain'], reviewed: ['Examinée, non appliquée', 'uncertain'] };
const MAIN = ['A-IMG', 'A-TAB-NN', 'A-TAB-RF', 'A-FUSION', 'F-IMGTAB-NEWHEAD', 'D0-REPRO', 'P4T-BASE-RF', 'P4T-BASE-MLP'];
const SHORT = {
  'A-IMG': 'A-IMG', 'A-TAB-NN': 'A-TAB-NN', 'A-TAB-RF': 'A-TAB-RF', 'A-FUSION': 'A-FUSION', 'F-IMGTAB-NEWHEAD': 'Nouvelle fusion',
  'D0-REPRO': 'D0-REPRO', 'P4T-BASE-RF': 'P4T-RF', 'P4T-BASE-MLP': 'P4T-MLP',
};
const f3 = (v) => fr(v, 3);
const params = (n, e) => (n != null ? num(n)
  : e?.architecture?.includes('RandomForest') ? 'Non applicable (arbres)' : 'Non disponible');

function Section({ id, icon: Icon, title, sub }) {
  return (
    <div className="section-title report-section" id={id}>
      <h2 style={{ display: 'flex', gap: 10, alignItems: 'center' }}>{Icon && <Icon size={20} color="#356b48" />}{title}</h2>
      {sub && <span>{sub}</span>}
    </div>
  );
}

function Badge({ cat }) {
  const [label, tone] = CAT_BADGE[cat] ?? [cat, 'moderate'];
  return <span className={`badge ${tone}`}>{label}</span>;
}

function KV({ rows }) {
  return (
    <dl className="kv">
      {rows.filter(([, v]) => v !== undefined).map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v ?? 'Non disponible'}</dd></div>)}
    </dl>
  );
}

function PerClassTable({ rows }) {
  return (
    <div className="table-wrap">
      <table className="tbl">
        <thead><tr><th>Classe</th><th className="r">Précision</th><th className="r">Rappel</th><th className="r">Score F1</th><th className="r">Effectif</th></tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.code} className={r.code === 'MEL' || r.code === 'SCC' ? 'hl' : ''}>
              <td><strong>{r.code}</strong></td>
              <td className="r">{pm({ mean: r.precision, sd: r.precision_sd })}</td>
              <td className="r">{pm({ mean: r.recall, sd: r.recall_sd })}</td>
              <td className="r">{pm({ mean: r.f1, sd: r.f1_sd })}</td>
              <td className="r">{r.support}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ModelEntry({ e }) {
  const m = e.metrics;
  return (
    <details className="details inv-entry">
      <summary>
        <span className="inv-sum">
          <strong>{e.name}</strong>
          <span className="muted small">{e.modality}</span>
          <Badge cat={e.category} />
          {m && <span className="muted small">macro-F1 {pm(m.macro_f1)}</span>}
        </span>
        <ChevronDown size={18} className="chev" />
      </summary>
      <div className="details-body">
        <KV rows={[
          ['Identifiant', <code key="id">{e.id}</code>],
          ['Phase', e.phase],
          ['Architecture', e.architecture],
          ['Modalité d’entrée', e.modality],
          ['Dimensions', e.dims],
          ['Nombre de paramètres', params(e.params, e)],
          ['Statut d’entraînement', e.training],
          ['Statut d’évaluation', e.evaluation],
          ['Point de contrôle', e.checkpoint],
          ['Exécutions et graines', e.runs],
          ['Source', <code key="src">{e.source}</code>],
        ]} />
        {e.params_note && <p className="note">{e.params_note}</p>}
        <Explain><strong>Rôle dans le projet :</strong> {e.role}</Explain>
        {m ? (
          <>
            <div className="grid grid-3">
              <div className="kpi"><div className="kpi-label">Exactitude</div><div className="kpi-value">{pm(m.accuracy)}</div></div>
              <div className="kpi accent"><div className="kpi-label">Macro-F1</div><div className="kpi-value">{pm(m.macro_f1)}</div></div>
              <div className="kpi"><div className="kpi-label">Exactitude équilibrée</div><div className="kpi-value">{pm(m.balanced_accuracy)}</div></div>
            </div>
            <p className="note">
              Validation · {m.n_runs > 1 ? `moyenne ± écart-type (n − 1) sur ${m.n_runs} exécutions` : 'exécution unique'}.
              {m.balanced_accuracy_note && ` ${m.balanced_accuracy_note}`}
            </p>
            <PerClassTable rows={m.per_class} />
          </>
        ) : <InfoBox tone="warn">Aucune métrique disponible pour cette entrée.</InfoBox>}
        {e.designed_hyperparameters && (
          <div>
            <h3>Configuration prévue (non exécutée)</h3>
            <pre className="code-block">{JSON.stringify(e.designed_hyperparameters, null, 2)}</pre>
          </div>
        )}
      </div>
    </details>
  );
}

function ArchitectureDiagram({ a }) {
  const Box = ({ title, sub, tone = '' }) => <div className={`arch-box ${tone}`}><strong>{title}</strong>{sub && <span>{sub}</span>}</div>;
  const Arrow = () => <div className="arch-arrow" aria-hidden="true">→</div>;
  return (
    <div className="arch" role="img" aria-label="Schéma de l'architecture A">
      <div className="arch-row">
        <Box title="Photo de la lésion" sub="RGB 224×224, normalisation ImageNet" tone="in" />
        <Arrow />
        <Box title="Encodeur d'image" sub="MobileNetV3-Small + pooling moyen" />
        <Arrow />
        <Box title="Caractéristiques image" sub={`${a.image_branch.embedding_dim} valeurs`} tone="feat" />
      </div>
      <div className="arch-row">
        <Box title="Métadonnées cliniques" sub="19 champs" tone="in" />
        <Arrow />
        <Box title="Prétraitement" sub={`imputation, standardisation, one-hot → ${a.tabular_branch.encoded_dim}`} />
        <Arrow />
        <Box title="Encodeur tabulaire" sub={`${a.tabular_branch.encoded_dim} → 32 → ${a.tabular_branch.embedding_dim}`} />
        <Arrow />
        <Box title="Caractéristiques tabulaires" sub={`${a.tabular_branch.embedding_dim} valeurs`} tone="feat" />
      </div>
      <div className="arch-merge">
        <Box title="Concaténation" sub={`${a.image_branch.embedding_dim} + ${a.tabular_branch.embedding_dim} = ${a.fusion.input_dim}`} tone="feat" />
        <Arrow />
        <Box title="Tête de fusion" sub={a.fusion.head} />
        <Arrow />
        <Box title="Prédiction à six classes" sub="softmax : ACK, BCC, MEL, NEV, SEK, SCC" tone="out" />
      </div>
    </div>
  );
}

export default function TechnicalReportPage() {
  const [r, setR] = useState(null);
  const [error, setError] = useState(null);
  const [selected, setSelected] = useState('F-IMGTAB-NEWHEAD');

  useEffect(() => {
    api.technicalReport().then(setR).catch(setError);
    // À l'impression, toutes les sections repliables sont ouvertes pour figurer dans le PDF.
    const open = () => document.querySelectorAll('.report details').forEach((d) => { d.dataset.wasOpen = d.open ? '1' : ''; d.open = true; });
    const restore = () => document.querySelectorAll('.report details').forEach((d) => { d.open = d.dataset.wasOpen === '1'; });
    window.addEventListener('beforeprint', open);
    window.addEventListener('afterprint', restore);
    return () => { window.removeEventListener('beforeprint', open); window.removeEventListener('afterprint', restore); };
  }, []);

  const derived = useMemo(() => {
    if (!r) return null;
    const by = Object.fromEntries(r.inventory.map((e) => [e.id, e]));
    const main = MAIN.map((id) => by[id]).filter((e) => e?.metrics);
    const compare = main.map((e) => ({
      code: e.id, short: SHORT[e.id], model: e.name, highlight: e.id === 'F-IMGTAB-NEWHEAD',
      accuracy: e.metrics.accuracy.mean, macro_f1: e.metrics.macro_f1.mean, balanced_accuracy: e.metrics.balanced_accuracy.mean,
      sd: { accuracy: e.metrics.accuracy.sd ?? 0, macro_f1: e.metrics.macro_f1.sd ?? 0, balanced_accuracy: e.metrics.balanced_accuracy.sd ?? 0 },
    }));
    const rare = main.map((e) => {
      const pc = Object.fromEntries(e.metrics.per_class.map((c) => [c.code, c]));
      return { id: e.id, name: e.name, mel: pc.MEL, scc: pc.SCC };
    });
    const evaluated = r.inventory.filter((e) => e.metrics);
    return { by, main, compare, rare, evaluated };
  }, [r]);

  if (error) return <div className="page"><ErrorBox error={error} /></div>;
  if (!r) return <div className="page"><Loading text="Chargement du rapport technique…" /></div>;

  const a = r.architecture;
  const { by, main, compare, rare, evaluated } = derived;
  const sel = by[selected];
  const bestF1 = [...main].sort((x, y) => y.metrics.macro_f1.mean - x.metrics.macro_f1.mean)[0];
  const bestBal = [...main].sort((x, y) => y.metrics.balanced_accuracy.mean - x.metrics.balanced_accuracy.mean)[0];
  const bestMel = [...rare].sort((x, y) => y.mel.recall - x.mel.recall)[0];
  const bestScc = [...rare].sort((x, y) => y.scc.recall - x.scc.recall)[0];
  const fc = r.final_configuration;
  const counts = r.counts;

  return (
    <div className="page report">
      <header className="page-header">
        <div>
          <div className="eyebrow">Page 3 · Rapport technique</div>
          <h1>Rapport technique de l'Architecture A</h1>
          <p>Modèles, architectures, techniques d'entraînement, expériences, configurations et résultats, lus dans les fichiers réels du projet
            (points de contrôle, résultats enregistrés, matrices de conception et rapports). Aucune valeur n'est inventée ; une information non vérifiable est indiquée « Non disponible ».</p>
        </div>
        <button className="btn btn-primary no-print" onClick={() => window.print()}><Printer size={17} /> Imprimer / exporter en PDF</button>
      </header>

      <InfoBox tone="warn">{r.validation_note}</InfoBox>

      <nav className="toc no-print" aria-label="Sommaire du rapport">
        {SECTIONS.map(([id, label]) => <a key={id} href={`#/rapport`} onClick={(ev) => { ev.preventDefault(); document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' }); }}>{label}</a>)}
      </nav>

      {/* ============================================================ 1. architecture */}
      <Section id="architecture" icon={Workflow} title="1. Architecture du projet" sub="Architecture A : image + données cliniques" />
      <Card icon={Workflow} title="Schéma de l'architecture" subtitle="Dimensions lues dans les points de contrôle">
        <ArchitectureDiagram a={a} />
      </Card>
      <div className="grid arch-cards">
        <Card icon={Cpu} title="Branche image">
          <KV rows={[['Entrée', a.image_branch.input], ['Encodeur', a.image_branch.encoder], ['Agrégation', a.image_branch.pooling],
            ['Caractéristiques', `${a.image_branch.embedding_dim} valeurs`], ['Tête d’origine', a.image_branch.head],
            ['Paramètres', params(a.image_branch.params)], ['Point de contrôle', <code key="c">{a.image_branch.checkpoint}</code>]]} />
          <p className="note">{a.image_branch.params_note}</p>
        </Card>
        <Card icon={Layers} title="Branche tabulaire">
          <KV rows={[['Entrée', a.tabular_branch.input], ['Prétraitement', a.tabular_branch.preprocessing],
            ['Caractéristiques encodées', a.tabular_branch.encoded_dim], ['Encodeur', a.tabular_branch.encoder],
            ['Caractéristiques', `${a.tabular_branch.embedding_dim} valeurs`], ['Paramètres (avec la tête d’origine)', params(a.tabular_branch.params)],
            ['Points de contrôle', <code key="c">{a.tabular_branch.checkpoint} · {a.tabular_branch.preprocessor}</code>]]} />
        </Card>
        <Card icon={Boxes} title="Fusion">
          <KV rows={[['Entrée', `${a.fusion.input_dim} valeurs (concaténation)`], ['Tête', a.fusion.head], ['Sortie', a.fusion.output],
            ['Paramètres entraînés', params(a.fusion.params)], ['Branches', a.fusion.frozen_branches ? 'Gelées pendant l’entraînement de la fusion' : 'Non disponible']]} />
        </Card>
      </div>
      <Card icon={ListChecks} title="Chaîne de prédiction complète">
        <ol className="steps">{a.pipeline.map((s) => <li key={s}>{s}</li>)}</ol>
      </Card>

      {/* ============================================================ 2. inventaire */}
      <Section id="modeles" icon={Boxes} title="2. Inventaire de tous les modèles et expériences"
        sub={`${r.inventory.length} entrées · ${counts.existing} existants · ${counts.new} nouveaux · ${counts.variant} variantes · ${counts.designed} conçues non exécutées`} />
      {CATEGORIES.map(([cat, title, sub]) => {
        const items = r.inventory.filter((e) => e.category === cat);
        if (!items.length) return null;
        return (
          <Card key={cat} title={title} subtitle={sub} right={<Badge cat={cat} />}>
            <div className="table-wrap">
              <table className="tbl">
                <thead><tr><th>Nom</th><th>Modalité</th><th>Architecture</th><th className="r">Paramètres</th><th>Exécutions</th><th>Point de contrôle</th></tr></thead>
                <tbody>
                  {items.map((e) => (
                    <tr key={e.id}><td><strong>{e.name}</strong></td><td>{e.modality}</td><td className="muted small">{e.architecture}</td>
                      <td className="r">{params(e.params, e)}</td><td className="small">{e.runs}</td><td className="small"><code>{e.checkpoint}</code></td></tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="inv-list">{items.map((e) => <ModelEntry key={e.id} e={e} />)}</div>
          </Card>
        );
      })}

      {/* ============================================================ 3. techniques */}
      <Section id="techniques" icon={FlaskConical} title="3. Techniques d'entraînement" sub="Statut déterminé par la présence de résultats enregistrés" />
      <div className="grid grid-2">
        {r.techniques.map((t) => (
          <Card key={t.name} title={t.name} right={<span className={`badge ${STATUS[t.status][1]}`}>{STATUS[t.status][0]}</span>}>
            <KV rows={[['De quoi s’agit-il ?', t.what], ['Pourquoi ?', t.why], ['Application dans le projet', t.how],
              ['Modèles / expériences', t.used_by.map((u) => <code key={u} style={{ marginRight: 6 }}>{u}</code>)]]} />
            {t.results.length > 0 && (
              <div className="table-wrap" style={{ marginTop: 10 }}>
                <table className="tbl">
                  <thead><tr><th>Variante (vs référence)</th><th className="r">Δ macro-F1</th><th className="r">Δ exactitude équilibrée</th><th className="r">Δ exactitude</th></tr></thead>
                  <tbody>{t.results.map((x) => (
                    <tr key={x.variant}><td>{x.variant} <span className="muted small">vs {x.baseline}</span></td>
                      <td className="r">{x.macro_f1 >= 0 ? '+' : ''}{f3(x.macro_f1)}</td><td className="r">{x.balanced_accuracy >= 0 ? '+' : ''}{f3(x.balanced_accuracy)}</td>
                      <td className="r">{x.accuracy >= 0 ? '+' : ''}{f3(x.accuracy)}</td></tr>
                  ))}</tbody>
                </table>
                <p className="note">Différences de moyennes sur 5 graines (validation). Aucune variante ne remplit le critère d’amélioration pré-enregistré.</p>
              </div>
            )}
          </Card>
        ))}
      </div>

      {/* ============================================================ 4. configurations */}
      <Section id="configurations" icon={Settings2} title="4. Configurations d'entraînement" sub="Valeurs lues dans les scripts et les fichiers de configuration" />
      <div className="grid grid-2">
        {r.configurations.map((c) => (
          <Card key={c.model} title={c.model} right={<span className={`badge ${STATUS[c.status][1]}`}>{STATUS[c.status][0]}</span>}>
            <KV rows={[['Optimiseur', c.optimizer], ['Taux d’apprentissage', c.lr], ['Taille de lot', c.batch], ['Époques', c.epochs],
              ['Fonction de perte', c.loss], ['Dropout', c.dropout], ['Weight decay', c.weight_decay], ['Early stopping', c.early_stopping],
              ['Graines', c.seeds], ['Couches gelées / entraînables', c.layers], ['Autres paramètres', c.other], ['Source', <code key="s">{c.source}</code>]]} />
          </Card>
        ))}
      </div>

      {/* ============================================================ 5. performances */}
      <Section id="performances" icon={Target} title="5. Comparaison des performances" sub="Validation uniquement" />
      <div className="grid grid-3">
        <Card title="Exactitude" subtitle="Part des cas correctement classés"><MetricCompareChart data={compare} metric="accuracy" label="Exactitude" /></Card>
        <Card title="Macro-F1" subtitle="Moyenne des F1 des six classes"><MetricCompareChart data={compare} metric="macro_f1" label="Macro-F1" /></Card>
        <Card title="Exactitude équilibrée" subtitle="Moyenne des rappels des six classes"><MetricCompareChart data={compare} metric="balanced_accuracy" label="Exactitude équilibrée" /></Card>
      </div>
      <Explain>
        Meilleur macro-F1 parmi les modèles principaux : <strong>{bestF1.name}</strong> ({pm(bestF1.metrics.macro_f1)}). Meilleure exactitude équilibrée :
        <strong> {bestBal.name}</strong> ({pm(bestBal.metrics.balanced_accuracy)}). La fusion améliore l'exactitude et le macro-F1 par rapport aux données cliniques seules,
        mais pas l'exactitude équilibrée. La branche image seule et D0-REPRO sont les plus faibles. Les barres d'erreur représentent ± 1 écart-type entre graines.
        Des écarts inférieurs à environ 0,01 de macro-F1 doivent être considérés comme du bruit.
      </Explain>

      <Card icon={Target} title="Classes difficiles : MEL et SCC" subtitle="Rappel et score F1 en validation (17 MEL et 65 SCC dans la validation)">
        <div className="table-wrap">
          <table className="tbl">
            <thead><tr><th>Modèle</th><th className="r">Rappel MEL</th><th className="r">F1 MEL</th><th className="r">Rappel SCC</th><th className="r">F1 SCC</th></tr></thead>
            <tbody>{rare.map((x) => (
              <tr key={x.id}><td>{x.name}</td><td className="r">{pm({ mean: x.mel.recall, sd: x.mel.recall_sd })}</td><td className="r">{pm({ mean: x.mel.f1, sd: x.mel.f1_sd })}</td>
                <td className="r">{pm({ mean: x.scc.recall, sd: x.scc.recall_sd })}</td><td className="r">{pm({ mean: x.scc.f1, sd: x.scc.f1_sd })}</td></tr>
            ))}</tbody>
          </table>
        </div>
        <Explain>
          Tous les modèles reconnaissent mal ces deux classes. Meilleur rappel MEL : {bestMel.name} ({fr(bestMel.mel.recall, 3)}) ; meilleur rappel SCC : {bestScc.name} ({fr(bestScc.scc.recall, 3)}).
          Avec seulement 17 mélanomes en validation, chaque cas compte pour environ 6 points de rappel : ces estimations sont très imprécises.
          Les SCC sont le plus souvent confondus avec des BCC (voir les matrices de confusion).
        </Explain>
      </Card>

      <Card icon={Layers} title="Détail par modèle" subtitle="Performances par classe et matrice de confusion enregistrées"
        right={(
          <select className="no-print" value={selected} onChange={(ev) => setSelected(ev.target.value)} aria-label="Choisir un modèle">
            {evaluated.map((e) => <option key={e.id} value={e.id}>{e.name}</option>)}
          </select>
        )}>
        {sel?.metrics && (
          <div className="grid grid-2">
            <div>
              <PerClassChart data={sel.metrics.per_class} />
              <PerClassTable rows={sel.metrics.per_class} />
            </div>
            <div>
              <h3 style={{ marginBottom: 8 }}>Matrice de confusion ({sel.metrics.confusion.label})</h3>
              <ConfusionMatrix labels={['ACK', 'BCC', 'MEL', 'NEV', 'SEK', 'SCC']} matrix={sel.metrics.confusion.matrix} />
              <p className="note">{sel.role}</p>
            </div>
          </div>
        )}
      </Card>

      <Card icon={ListChecks} title="Tableau comparatif de toutes les entrées évaluées" subtitle="Validation · moyenne ± écart-type quand plusieurs graines">
        <div className="table-wrap">
          <table className="tbl">
            <thead><tr><th>Modèle / expérience</th><th>Catégorie</th><th>Modalité</th><th className="r">Exécutions</th><th className="r">Exactitude</th><th className="r">Macro-F1</th><th className="r">Exactitude équilibrée</th></tr></thead>
            <tbody>{evaluated.map((e) => (
              <tr key={e.id} className={e.id === 'F-IMGTAB-NEWHEAD' ? 'hl' : ''}>
                <td>{e.name}{e.id.startsWith('P3-CC-P4') && <span className="muted small"> · population réduite (514), non comparable</span>}</td>
                <td><Badge cat={e.category} /></td><td className="small">{e.modality}</td><td className="r">{e.metrics.n_runs}</td>
                <td className="r">{pm(e.metrics.accuracy)}</td><td className="r">{pm(e.metrics.macro_f1)}</td><td className="r">{pm(e.metrics.balanced_accuracy)}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
        <p className="note">
          Toutes les valeurs sont des résultats de validation ; aucun résultat de test n'est affiché. Les lignes ne sont directement comparables que sur la même population
          (787 enregistrements) ; les modèles « texte » du projet initial réutilisent les mêmes informations cliniques sous une autre forme.
        </p>
      </Card>

      {/* ============================================================ 6. historique */}
      <Section id="historique" icon={GitCommitVertical} title="6. Historique technique et décisions" sub="Faits confirmés et interprétations séparés" />
      <Card>
        <ol className="timeline">
          {r.history.map((h) => (
            <li key={h.phase}>
              <h3>{h.phase}</h3>
              <div className="small"><span className="tag">Faits confirmés</span></div>
              <ul className="small">{h.facts.map((f) => <li key={f}>{f}</li>)}</ul>
              {h.interpretation && <div className="small interp"><span className="tag soft">Interprétation</span> {h.interpretation}</div>}
            </li>
          ))}
        </ol>
      </Card>

      {/* ============================================================ 7. configuration finale */}
      <Section id="configuration-finale" icon={Settings2} title="7. Configuration finale utilisée par l'application" sub={`Graine sélectionnée : ${fc.selected_seed}`} />
      <Card>
        <div className="table-wrap">
          <table className="tbl">
            <thead><tr><th>Rôle</th><th>Chemin</th><th>SHA-256</th><th>Explication</th></tr></thead>
            <tbody>{fc.artifacts.map((x) => (
              <tr key={x.role}><td><strong>{x.role}</strong></td><td className="small"><code>{x.path}</code></td>
                <td className="small"><code>{x.sha256.slice(0, 16)}…</code></td><td className="small">{x.explanation}</td></tr>
            ))}</tbody>
          </table>
        </div>
        <div className="grid grid-2" style={{ marginTop: 16 }}>
          <KV rows={[['Pipeline d’inférence', <code key="p">{fc.pipeline_file}</code>],
            ['Dimensions', `image ${fc.dimensions.image} · tabulaire ${fc.dimensions.tabular_encoded} → ${fc.dimensions.tabular_embedding} · fusion ${fc.dimensions.fusion_input} → ${fc.dimensions.classes} classes`],
            ['Graine de la tête de fusion', `${fc.selected_seed} (fixée à l’avance, non choisie selon le score)`]]} />
          <div className="table-wrap">
            <table className="tbl">
              <thead><tr><th className="r">Indice</th><th>Code</th><th>Classe</th></tr></thead>
              <tbody>{fc.class_mapping.map((c) => <tr key={c.code}><td className="r">{c.index}</td><td><strong>{c.code}</strong></td><td>{c.name}</td></tr>)}</tbody>
            </table>
          </div>
        </div>
      </Card>

      {/* ============================================================ 8. glossaire */}
      <Section id="glossaire" icon={BookOpen} title="8. Glossaire technique" />
      <Card>
        <dl className="glossary">
          {r.glossary.map((g) => <div key={g.term}><dt>{g.term}</dt><dd>{g.definition}</dd></div>)}
        </dl>
      </Card>

      {/* ============================================================ 9. export */}
      <Section id="export" icon={FileDown} title="9. Export du rapport" />
      <Card>
        <p>Le bouton ci-dessous ouvre la fenêtre d'impression du navigateur. Choisissez « Enregistrer au format PDF » pour obtenir un rapport structuré contenant
          l'architecture, l'inventaire des modèles, les techniques, les configurations, les performances, l'historique, la configuration finale et le glossaire.
          La navigation et les commandes interactives sont masquées ; les sections repliables sont automatiquement ouvertes.</p>
        <button className="btn btn-primary no-print" onClick={() => window.print()}><Printer size={17} /> Imprimer / exporter en PDF</button>
      </Card>

      <Disclaimer />
      <ReportChat />
    </div>
  );
}
