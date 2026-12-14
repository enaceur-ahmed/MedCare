// Formulaire des 19 entrées exactes du modèle, renvoyées par /api/schema (aucune variable inventée).
// Les valeurs envoyées à l'API restent yes / no / unknown ; seuls les libellés sont traduits.
const BIN_LABELS = { yes: 'Oui', no: 'Non', unknown: 'Inconnu' };

export function emptyValues(schema) {
  const v = {};
  schema.numeric.forEach((f) => { v[f.key] = ''; });
  schema.categorical.forEach((f) => { v[f.key] = ''; });
  schema.binary.forEach((f) => { v[f.key] = 'unknown'; });
  return v;
}

export function validate(schema, values) {
  const errors = {};
  schema.numeric.forEach((f) => {
    const raw = values[f.key];
    if (raw === '' || raw == null) {
      if (f.required) errors[f.key] = `Le champ « ${f.label} » est obligatoire.`;
      return;
    }
    const n = Number(raw);
    if (!Number.isFinite(n)) errors[f.key] = 'Veuillez saisir un nombre.';
    else if (n < f.min || n > f.max) errors[f.key] = `La valeur doit être comprise entre ${f.min} et ${f.max}.`;
    else if (f.integer && !Number.isInteger(n)) errors[f.key] = 'Veuillez saisir un nombre entier.';
  });
  schema.categorical.forEach((f) => {
    if (f.required && !values[f.key]) errors[f.key] = `Le champ « ${f.label} » est obligatoire.`;
  });
  return errors;
}

export function toPayload(schema, values) {
  const out = {};
  schema.numeric.forEach((f) => { out[f.key] = values[f.key] === '' ? 'unknown' : Number(values[f.key]); });
  schema.categorical.forEach((f) => { out[f.key] = values[f.key] || 'unknown'; });
  schema.binary.forEach((f) => { out[f.key] = values[f.key]; });
  return out;
}

const HINTS = {
  fitz_pickerick: 'I = peau très claire, brûle toujours … VI = peau très pigmentée, ne brûle jamais.',
  diameter_1: 'Plus grand diamètre de la lésion.',
  diameter_2: 'Diamètre perpendiculaire au premier.',
};

export default function MetadataForm({ schema, values, onChange, errors }) {
  const set = (k, v) => onChange({ ...values, [k]: v });
  const field = (f, control) => (
    <div key={f.key} className={`field ${errors[f.key] ? 'error' : ''}`}>
      <label htmlFor={f.key}>
        {f.label}{f.required && <span className="req">*</span>}
        {f.unit && <span className="unit">({f.unit})</span>}
      </label>
      {control}
      {errors[f.key] ? <span className="field-error">{errors[f.key]}</span>
        : HINTS[f.key] ? <span className="muted small">{HINTS[f.key]}</span> : null}
    </div>
  );
  const [age, fitz, d1, d2] = schema.numeric;
  const [sex, region] = schema.categorical;
  const numberInput = (f, placeholder) => (
    <input id={f.key} type="number" inputMode="decimal" min={f.min} max={f.max} step={f.step}
      placeholder={placeholder ?? (f.required ? '' : 'Inconnu')} value={values[f.key]} onChange={(e) => set(f.key, e.target.value)} />
  );
  return (
    <div>
      <div className="form-section">
        <h3>Patient</h3>
        <div className="fields fields-3">
          {field(age, numberInput(age, 'ex. : 62'))}
          {field(sex, (
            <select id="gender" value={values.gender} onChange={(e) => set('gender', e.target.value)}>
              <option value="">Inconnu</option>
              {sex.options.map((o) => <option key={o} value={o}>{sex.option_labels?.[o] ?? o}</option>)}
            </select>
          ))}
          {field(fitz, (
            <select id="fitz_pickerick" value={values.fitz_pickerick} onChange={(e) => set('fitz_pickerick', e.target.value)}>
              <option value="">Inconnu</option>
              {[1, 2, 3, 4, 5, 6].map((n) => <option key={n} value={n}>Type {['I', 'II', 'III', 'IV', 'V', 'VI'][n - 1]}</option>)}
            </select>
          ))}
        </div>
      </div>
      <div className="form-section">
        <h3>Lésion</h3>
        <div className="fields fields-3">
          {field(region, (
            <select id="region" value={values.region} onChange={(e) => set('region', e.target.value)}>
              <option value="">Choisir une région…</option>
              {region.options.map((o) => <option key={o} value={o}>{region.option_labels?.[o] ?? o}</option>)}
            </select>
          ))}
          {field(d1, numberInput(d1))}
          {field(d2, numberInput(d2))}
        </div>
      </div>
      <div className="form-section">
        <h3>Symptômes, antécédents et environnement</h3>
        <div className="binary-grid">
          {schema.binary.map((f) => (
            <div key={f.key} className="binary-row">
              <span>{f.label}</span>
              <div className="seg" role="radiogroup" aria-label={f.label}>
                {['yes', 'no', 'unknown'].map((o) => (
                  <button type="button" key={o} role="radio" aria-checked={values[f.key] === o}
                    className={values[f.key] === o ? 'on' : ''} onClick={() => set(f.key, o)}>
                    {BIN_LABELS[o]}
                  </button>
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>
      <p className="note">* Champ obligatoire. {schema.missing_value_note}</p>
    </div>
  );
}
