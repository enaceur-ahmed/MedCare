import { useEffect, useMemo, useState } from 'react';
import { ClipboardList, ImagePlus, Loader2, RotateCcw, Sparkles } from 'lucide-react';
import ImageUpload from '../components/ImageUpload.jsx';
import MetadataForm, { emptyValues, toPayload, validate } from '../components/MetadataForm.jsx';
import PredictionResult from '../components/PredictionResult.jsx';
import SimilarCases from '../components/SimilarCases.jsx';
import { Card, Disclaimer, ErrorBox, Loading } from '../components/ui.jsx';
import { api } from '../services/api.js';

export default function PredictionPage() {
  const [schema, setSchema] = useState(null);
  const [values, setValues] = useState(null);
  const [file, setFile] = useState(null);
  const [errors, setErrors] = useState({});
  const [imageError, setImageError] = useState(null);
  const [loadError, setLoadError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [requestError, setRequestError] = useState(null);
  const [validation, setValidation] = useState(null);

  useEffect(() => {
    api.schema().then((s) => { setLoadError(null); setSchema(s); setValues(emptyValues(s.fields)); }).catch(setLoadError);
    Promise.all([api.perClassMetrics(), api.modelMetrics(), api.confusionMatrix()]).then(([pc, mm, cm]) => {
      const app = mm.models.find((m) => m.code === 'F-IMGTAB-NEWHEAD seed 42');
      const weak = [...pc.classes].sort((a, b) => a.recall - b.recall).slice(0, 2)
        .map((c) => `${c.code} (rappel ${Math.round(100 * c.recall)} %)`).join(' et ');
      setValidation({ perClass: pc.classes, ece: app?.ece, weak, confusion: cm });
    }).catch(() => setValidation(null));
  }, []);

  const changeFile = (f) => { setFile(f); setImageError(null); setResult(null); };
  const changeValues = (v) => { setValues(v); setResult(null); if (Object.keys(errors).length) setErrors(validate(schema.fields, v)); };

  const canSubmit = useMemo(() => !busy && schema, [busy, schema]);

  const submit = async () => {
    const errs = validate(schema.fields, values);
    setErrors(errs);
    setImageError(file ? null : 'Veuillez ajouter une photo de la lésion : le modèle de fusion a besoin de la photo et des données cliniques.');
    if (!file || Object.keys(errs).length) return;
    setBusy(true);
    setRequestError(null);
    setResult(null);
    try {
      setResult(await api.predict(file, toPayload(schema.fields, values)));
      setTimeout(() => document.getElementById('results')?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 50);
    } catch (e) {
      setRequestError(e);
    } finally {
      setBusy(false);
    }
  };

  const reset = () => { setFile(null); setValues(emptyValues(schema.fields)); setErrors({}); setImageError(null); setResult(null); setRequestError(null); };

  return (
    <div className="page">
      <header className="page-header">
        <div>
          <div className="eyebrow">Page 1 · Prédiction et explication médicale</div>
          <h1>Analyse d'une lésion cutanée</h1>
          <p>Ajoutez une photo de la lésion et saisissez les informations cliniques du patient. Le modèle de fusion image + données cliniques indique
            auquel des six types de lésions le cas ressemble le plus, et précise à quel point cette proposition est nette.</p>
        </div>
      </header>

      {loadError && <ErrorBox error={loadError} />}
      {!schema && !loadError && <Loading text="Chargement du formulaire…" />}

      {schema && (
        <>
          <div className="grid grid-pred">
            <Card icon={ImagePlus} title="1. Photo de la lésion" subtitle="Obligatoire">
              <ImageUpload file={file} onChange={changeFile} error={imageError} />
            </Card>
            <Card icon={ClipboardList} title="2. Informations sur le patient et la lésion" subtitle="Uniquement les informations utilisées à l'entraînement du modèle">
              <MetadataForm schema={schema.fields} values={values} onChange={changeValues} errors={errors} />
            </Card>
          </div>

          <div className="card action-bar">
            <div>
              <h3>3. Lancer l'analyse</h3>
              <p className="muted small">La photo et les données sont envoyées au serveur d'analyse local ; rien n'est conservé.</p>
            </div>
            <div style={{ display: 'flex', gap: 10 }}>
              <button className="btn" onClick={reset} disabled={busy}><RotateCcw size={16} /> Réinitialiser</button>
              <button className="btn btn-primary" onClick={submit} disabled={!canSubmit}>
                {busy ? <><Loader2 size={18} className="spin" /> Analyse en cours…</> : <><Sparkles size={18} /> Analyser la lésion</>}
              </button>
            </div>
          </div>
          {Object.keys(errors).length > 0 && <ErrorBox error="Veuillez corriger les champs signalés." />}
          <ErrorBox error={requestError} />

          <div id="results">
            {busy && <Card><Loading text="Exécution du modèle de fusion image + données cliniques…" /></Card>}
            {result && <PredictionResult result={result} validation={validation} />}
            {result && <div style={{ marginTop: 20 }}><SimilarCases file={file} predictedCode={result.prediction.code} /></div>}
          </div>
        </>
      )}

      <Disclaimer />
    </div>
  );
}
