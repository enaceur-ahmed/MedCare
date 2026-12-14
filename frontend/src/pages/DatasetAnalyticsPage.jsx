import { useEffect, useState } from 'react';
import {
  Activity, BadgeCheck, Copy, Database, FileWarning, GitBranch, Grid3x3, Image as ImageIcon, Layers, ListTree, PieChart as PieIcon,
  Ruler, Scale, Target, Users,
} from 'lucide-react';
import {
  CategoryBarChart, ClassBarChart, DonutChart, HistogramChart, MissingChart, PatientRecordsChart, RegionStackedChart,
  SplitClassChart, YesNoChart,
} from '../charts/AnalyticsCharts.jsx';
import { C } from '../charts/theme.js';
import DatasetChat from '../components/DatasetChat.jsx';
import { Card, Disclaimer, ErrorBox, Explain, Kpi, Loading, fr, num, pct } from '../components/ui.jsx';
import { api } from '../services/api.js';

// Page 2 : uniquement le jeu de données (aucun modèle, aucune métrique de performance).
const NAMES = {
  ACK: 'Kératose actinique', BCC: 'Carcinome basocellulaire', MEL: 'Mélanome', NEV: 'Nævus',
  SEK: 'Kératose séborrhéique', SCC: 'Carcinome épidermoïde',
};
const CLASSES = ['ACK', 'BCC', 'MEL', 'NEV', 'SEK', 'SCC'];
const SPLIT_PURPOSE = {
  Entraînement: "Données sur lesquelles les paramètres sont appris.",
  Validation: "Données mises de côté pour comparer des réglages et vérifier la généralisation à de nouveaux patients.",
  'Test (réservé)': "Données réservées à une évaluation finale ; elles sont seulement dénombrées ici, jamais chargées ni analysées.",
};
const p1 = (v) => `${fr(v, 1)} %`;

function Section({ id, title, sub }) {
  return <div className="section-title" id={id}><h2>{title}</h2>{sub && <span>{sub}</span>}</div>;
}

export default function DatasetAnalyticsPage() {
  const [d, setD] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    Promise.all([api.overview(), api.classDistribution(), api.metadataDistribution(), api.quality(), api.structure()])
      .then(([overview, classes, meta, quality, structure]) => setD({ overview, classes, meta, quality, structure }))
      .catch(setError);
  }, []);

  if (error) return <div className="page"><ErrorBox error={error} /></div>;
  if (!d) return <div className="page"><Loading text="Chargement des statistiques du jeu de données…" /></div>;

  const { overview, classes, meta, quality, structure } = d;
  const k = overview.kpis;
  const parts = overview.split.parts;
  const cls = classes.classes.map((c) => ({ ...c, name: NAMES[c.code] }));
  const sorted = [...cls].sort((a, b) => b.count - a.count);
  const top2 = sorted[0].percent + sorted[1].percent;
  const minor = sorted.filter((c) => c.percent < 5);
  const missingCols = quality.missing_by_column.filter((c) => c.missing > 0 || c.unk > 0)
    .sort((a, b) => b.missing_percent + b.unk_percent - (a.missing_percent + a.unk_percent));
  const blk = quality.missing_block;
  const pp = quality.records_per_patient;
  const single = pp.find((r) => r.images === 1)?.patients ?? 0;
  const ageCls = meta.age.by_class;
  const fitzKnown = meta.fitzpatrick.filter((f) => f.label !== 'Inconnu');
  const fitzTop = [...fitzKnown].sort((a, b) => b.count - a.count)[0];
  const regTop = meta.region.slice(0, 3);
  const unknownSex = meta.sex.find((s) => s.label === 'Inconnu')?.count ?? 0;
  const symptomUnk = blk.unk_columns.filter((c) => !c.startsWith('background'));
  const imbalance = classes.imbalance_ratio_largest_to_smallest;

  return (
    <div className="page">
      <header className="page-header">
        <div>
          <div className="eyebrow">Page 2 · Analyse des données</div>
          <h1>Le jeu de données PAD-UFES-20</h1>
          <p>Statistiques descriptives, structure, qualité et découpage du jeu de données. Tous les chiffres sont lus dans les fichiers du projet
            ({overview.source.metadata_csv}, manifeste de découpage figé, audit du jeu de données) ; rien n'est simulé.</p>
        </div>
      </header>

      {/* ------------------------------------------------------------ indicateurs */}
      <Section title="Indicateurs clés" sub="Ensemble du jeu de données" />
      <div className="grid grid-4">
        <Kpi icon={Database} label="Enregistrements" value={num(k.records)} note="une image par enregistrement" accent />
        <Kpi icon={Users} label="Patients" value={num(k.patients)} note={`${num(k.lesions)} lésions distinctes`} />
        <Kpi icon={Target} label="Classes diagnostiques" value={k.classes} note="ACK, BCC, MEL, NEV, SEK, SCC" />
        <Kpi icon={ImageIcon} label="Images" value={num(k.images_resolved_on_disk)} note={`sur ${num(k.images_referenced)} référencées, toutes trouvées`} />
        <Kpi icon={ListTree} label="Variables de métadonnées" value={k.dataset_columns} note={`colonnes, dont ${k.clinical_columns} variables cliniques`} />
        <Kpi icon={FileWarning} label="Valeurs manquantes" value={num(k.missing_cells)} note={`cellules vides + ${num(k.unk_cells)} saisies « UNK »`} />
        <Kpi icon={Copy} label="Doublons" value={quality.duplicates.duplicate_full_rows} note={`lignes identiques · ${quality.duplicates.byte_identical_image_groups} groupes d'images identiques`} />
        <Kpi icon={BadgeCheck} label="Complétude" value={p1(structure.completeness_percent)} note={`des ${num(k.total_cells)} cellules sont renseignées`} />
      </div>
      <Explain>
        Le jeu de données compte <strong>{num(k.records)} enregistrements</strong> (une image chacun) provenant de <strong>{num(k.patients)} patients</strong> :
        de nombreux patients ont fourni plusieurs images. {num(k.biopsy_confirmed)} enregistrements ({pct(k.biopsy_confirmed / k.records)}) ont un
        diagnostic confirmé par biopsie (colonne <code>biopsed</code>).
      </Explain>

      {/* ------------------------------------------------------------ classes */}
      <Section title="Répartition des six classes" />
      <div className="grid grid-2">
        <Card icon={PieIcon} title="Enregistrements par classe" subtitle={`${num(classes.total)} enregistrements ; étiquette = part du total`}>
          <ClassBarChart data={cls} />
          <Explain>
            <strong>{sorted[0].code}</strong> et <strong>{sorted[1].code}</strong> représentent à elles deux {p1(top2)} des données, alors que{' '}
            {minor.map((c) => `${c.code} (${p1(c.percent)})`).join(', ') || 'aucune classe'} {minor.length > 1 ? 'restent' : 'reste'} sous 5 %.
          </Explain>
        </Card>
        <Card icon={Grid3x3} title="Effectifs et pourcentages">
          <div className="table-wrap">
            <table className="tbl">
              <thead><tr><th>Classe</th><th>Nom</th><th className="r">Enregistrements</th><th className="r">Part</th></tr></thead>
              <tbody>
                {cls.map((c) => (
                  <tr key={c.code}><td><strong>{c.code}</strong></td><td>{c.name}</td><td className="r">{num(c.count)}</td><td className="r">{p1(c.percent)}</td></tr>
                ))}
                <tr className="hl"><td>Total</td><td /><td className="r">{num(classes.total)}</td><td className="r">100 %</td></tr>
              </tbody>
            </table>
          </div>
          <div className="bar-split" style={{ marginTop: 16 }}>
            {cls.map((c, i) => <div key={c.code} title={`${c.code} ${p1(c.percent)}`} style={{ width: `${c.percent}%`, background: [C.dark, '#4f8a61', C.main, C.soft, C.pale, '#8fa897'][i] }} />)}
          </div>
          <div className="legend">{cls.map((c, i) => <span key={c.code}><i style={{ background: [C.dark, '#4f8a61', C.main, C.soft, C.pale, '#8fa897'][i] }} />{c.code}</span>)}</div>
        </Card>
        <Card icon={Scale} title="Déséquilibre des classes" className="span-2">
          <div className="grid grid-3">
            <Kpi label="Classe la plus fréquente" value={classes.largest} note={`${num(sorted[0].count)} enregistrements`} />
            <Kpi label="Classe la plus rare" value={classes.smallest} note={`${num(sorted[sorted.length - 1].count)} enregistrements`} />
            <Kpi label="Rapport entre les deux" value={`${fr(imbalance, 2)} ×`} note="plus grande / plus petite classe" accent />
          </div>
          <Explain>
            En termes simples : pour un cas de {classes.smallest} ({NAMES[classes.smallest].toLowerCase()}), le jeu de données contient environ {Math.round(imbalance)} cas
            de {classes.largest}. Le jeu de données est donc <strong>fortement déséquilibré</strong> : les classes rares, dont le mélanome, sont représentées
            par très peu d'exemples, ce qui rend leur étude plus difficile et leurs statistiques plus fragiles.
          </Explain>
        </Card>
      </div>

      {/* ------------------------------------------------------------ structure */}
      <Section title="Structure du jeu de données" sub={`${structure.n_columns} colonnes · ${num(structure.n_rows)} lignes`} />
      <Card icon={ListTree} title="Description des variables" subtitle="Rôle et type issus de l'audit du jeu de données ; complétude = valeurs ni vides ni « UNK »">
        <div className="table-wrap">
          <table className="tbl">
            <thead><tr><th>Colonne</th><th>Description</th><th>Rôle</th><th>Type</th><th className="r">Valeurs distinctes</th>
              <th className="r">Vides</th><th className="r">« UNK »</th><th className="r">Complétude</th></tr></thead>
            <tbody>
              {structure.rows.map((r) => (
                <tr key={r.column}>
                  <td><code>{r.column}</code></td><td>{r.description}</td><td className="muted">{r.role}</td><td className="muted">{r.type}</td>
                  <td className="r">{num(r.unique_values)}</td><td className="r">{num(r.missing)}</td><td className="r">{num(r.unk)}</td>
                  <td className="r">{p1(r.complete_percent)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="note">Source : {structure.source}.</p>
      </Card>

      {/* ------------------------------------------------------------ catégorielles */}
      <Section title="Variables catégorielles" />
      <div className="grid grid-2">
        <Card icon={Users} title="Sexe" subtitle="Y compris les enregistrements sans cette information">
          <DonutChart data={meta.sex} />
          <Explain>Le sexe est renseigné pour {pct(1 - unknownSex / meta.total)} des enregistrements ; les autres appartiennent au bloc d'enregistrements sans données cliniques détaillées (voir Qualité des données).</Explain>
        </Card>
        <Card icon={Activity} title="Phototype de Fitzpatrick" subtitle="I (peau très claire) à VI (peau très pigmentée)">
          <CategoryBarChart data={meta.fitzpatrick} />
          <Explain>Parmi les valeurs renseignées, le phototype {fitzTop.label.replace('Type ', '')} est le plus fréquent ({p1(fitzTop.percent)} de l'ensemble). Les peaux foncées (V–VI) sont presque absentes : les conclusions ne peuvent pas leur être généralisées.</Explain>
        </Card>
        <Card icon={Target} title="Région anatomique par classe" subtitle="Effectifs empilés" className="span-2">
          <RegionStackedChart data={meta.region} classes={CLASSES} />
          <Explain>Les régions les plus fréquentes sont : {regTop.map((r) => `${r.label.toLowerCase()} (${p1(r.percent)})`).join(', ')}, ce qui correspond à des zones exposées au soleil.</Explain>
        </Card>
        <Card icon={FileWarning} title="Symptômes, antécédents et environnement" subtitle="Part de Oui / Non / Inconnu pour chaque variable binaire" className="span-2">
          <YesNoChart data={meta.clinical_yes_no} />
        </Card>
      </div>

      {/* ------------------------------------------------------------ numériques */}
      <Section title="Variables numériques" />
      <div className="grid grid-2">
        <Card icon={Users} title="Âge" subtitle={`Médiane ${fr(meta.age.summary['50%'], 0)} ans · de ${fr(meta.age.summary.min, 0)} à ${fr(meta.age.summary.max, 0)} ans · ${meta.age.missing} valeur manquante`}>
          <HistogramChart data={meta.age.histogram} />
          <Explain>
            La plupart des patients sont des adultes âgés (la moitié a entre {fr(meta.age.summary['25%'], 0)} et {fr(meta.age.summary['75%'], 0)} ans).
            Âge médian par classe : {ageCls.map((a) => `${a.code} ${fr(a.median, 0)}`).join(', ')} ; les patients <strong>{[...ageCls].sort((a, b) => a.median - b.median)[0].code}</strong> sont les plus jeunes.
          </Explain>
        </Card>
        <Card icon={Grid3x3} title="Âge par classe" subtitle="Médiane et intervalle interquartile (années)">
          <div className="table-wrap">
            <table className="tbl">
              <thead><tr><th>Classe</th><th className="r">1er quartile</th><th className="r">Médiane</th><th className="r">3e quartile</th><th className="r">Moyenne</th></tr></thead>
              <tbody>{ageCls.map((a) => (
                <tr key={a.code}><td><strong>{a.code}</strong> · {NAMES[a.code]}</td><td className="r">{fr(a.q1, 0)}</td><td className="r">{fr(a.median, 0)}</td><td className="r">{fr(a.q3, 0)}</td><td className="r">{fr(a.mean, 1)}</td></tr>
              ))}</tbody>
            </table>
          </div>
        </Card>
        <Card icon={Ruler} title="Diamètre 1 de la lésion" subtitle={`Médiane ${fr(meta.diameter_1.median, 0)} mm · ${num(meta.diameter_1.missing)} enregistrements sans valeur`}>
          <HistogramChart data={meta.diameter_1.histogram} />
        </Card>
        <Card icon={Ruler} title="Diamètre 2 de la lésion" subtitle={`Médiane ${fr(meta.diameter_2.median, 0)} mm · ${num(meta.diameter_2.missing)} enregistrements sans valeur`}>
          <HistogramChart data={meta.diameter_2.histogram} />
        </Card>
      </div>

      {/* ------------------------------------------------------------ qualité */}
      <Section title="Valeurs manquantes et qualité des données" sub="Contrôles vérifiés" />
      <div className="grid grid-4">
        <Kpi icon={FileWarning} label="Bloc de valeurs manquantes" value={num(blk.rows)} note={`${p1(blk.percent)} des lignes · ${blk.columns.length} variables vides ensemble`} />
        <Kpi icon={BadgeCheck} label="Lignes sans variable clinique vide" value={num(quality.rows_with_all_model_inputs)} note={`${p1(quality.rows_with_all_model_inputs_percent)} (les « UNK » comptent comme renseignés)`} />
        <Kpi icon={ImageIcon} label="Images trouvées / manquantes" value={`${num(quality.images.resolved_image_paths)} / ${quality.images.missing_image_paths}`} note="chaque img_id correspond à un fichier PNG" />
        <Kpi icon={Layers} label="Groupes d'images identiques" value={quality.duplicates.byte_identical_image_groups} note={`${quality.duplicates.byte_identical_image_files} fichiers identiques octet par octet`} />
      </div>
      <div className="grid grid-2">
        <Card icon={FileWarning} title="Valeurs manquantes par variable" subtitle="Cellules vides et saisies explicites « UNK »">
          <MissingChart data={missingCols} />
          <Explain>
            Les {blk.columns.length} variables {blk.columns.join(', ')} sont vides exactement dans les <strong>mêmes {num(blk.rows)} lignes</strong> ({p1(blk.percent)}) :
            un bloc d'enregistrements collectés sans détails cliniques. Les variables de symptômes utilisent à la place une valeur explicite « UNK »
            ({symptomUnk.join(', ')}).
          </Explain>
        </Card>
        <div className="grid" style={{ gap: 20 }}>
          <Card icon={Users} title="Enregistrements par patient" subtitle={`${num(quality.patients)} patients`}>
            <PatientRecordsChart data={pp} />
            <p className="note">{num(single)} patients ({pct(single / quality.patients)}) n'ont qu'un enregistrement ; les autres en ont plusieurs, d'où un découpage par patient.</p>
          </Card>
          <Card icon={BadgeCheck} title="Intégrité des images et doublons">
            <ul className="small" style={{ margin: 0, paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 6 }}>
              <li>{quality.images.verified_by}</li>
              <li>{quality.duplicates.byte_identical_image_groups} groupes ({quality.duplicates.byte_identical_image_files} fichiers) d'images identiques octet par octet ;
                {' '}{quality.duplicates.groups_with_label_conflict} de ces groupes portent des diagnostics contradictoires ; {quality.duplicates.groups_crossing_split} franchissent une frontière du découpage.</li>
              <li>Lignes entièrement dupliquées : {quality.duplicates.duplicate_full_rows} ; img_id dupliqués : {quality.duplicates.duplicate_img_id_rows}.</li>
            </ul>
          </Card>
        </div>
      </div>

      {/* ------------------------------------------------------------ découpage */}
      <Section title="Découpage entraînement / validation / test" sub="Manifeste de découpage figé" />
      <div className="grid grid-2">
        <Card icon={GitBranch} title="Taille des trois parties" subtitle={`Découpage par patient · graine ${overview.split.seed}`}>
          <div className="bar-split" style={{ height: 18 }}>
            {parts.map((p, i) => <div key={p.name} style={{ width: `${p.percent}%`, background: [C.dark, C.main, C.pale][i] }} title={`${p.name} : ${p.records}`} />)}
          </div>
          <div className="table-wrap" style={{ marginTop: 14 }}>
            <table className="tbl">
              <thead><tr><th>Partie</th><th className="r">Enregistrements</th><th className="r">Part</th><th className="r">Patients</th><th>Rôle</th></tr></thead>
              <tbody>{parts.map((p) => (
                <tr key={p.name}><td><strong>{p.name}</strong></td><td className="r">{num(p.records)}</td><td className="r">{p1(p.percent)}</td>
                  <td className="r">{num(p.patients)}</td><td className="muted small">{SPLIT_PURPOSE[p.name]}</td></tr>
              ))}</tbody>
            </table>
          </div>
          <Explain>{overview.split.note} Patients présents dans plus d'une partie : <strong>{overview.split.patient_overlap}</strong>.</Explain>
        </Card>
        <Card icon={Layers} title="Composition des classes dans chaque partie" subtitle="Effectifs issus du manifeste de découpage">
          <SplitClassChart data={cls} />
          <p className="note">Les trois parties conservent une répartition des classes comparable, y compris le même déséquilibre.</p>
        </Card>
      </div>

      <Disclaimer />
      <DatasetChat />
    </div>
  );
}
