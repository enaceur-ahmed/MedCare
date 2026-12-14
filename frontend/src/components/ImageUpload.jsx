import { useEffect, useRef, useState } from 'react';
import { ImagePlus, RefreshCw, Trash2, UploadCloud } from 'lucide-react';

const TYPES = ['image/png', 'image/jpeg'];
const MAX_MB = 20;

export default function ImageUpload({ file, onChange, error }) {
  const input = useRef(null);
  const [drag, setDrag] = useState(false);
  const [preview, setPreview] = useState(null);
  const [localError, setLocalError] = useState(null);

  useEffect(() => {
    if (!file) return setPreview(null);
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const accept = (f) => {
    if (!f) return;
    if (!TYPES.includes(f.type)) return setLocalError('Veuillez choisir une image PNG ou JPEG.');
    if (f.size > MAX_MB * 1024 * 1024) return setLocalError(`L'image dépasse ${MAX_MB} Mo.`);
    setLocalError(null);
    onChange(f);
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDrag(false);
    accept(e.dataTransfer.files?.[0]);
  };

  const shownError = localError || error;
  return (
    <div>
      <input ref={input} type="file" accept=".png,.jpg,.jpeg,image/png,image/jpeg" hidden
        onChange={(e) => { accept(e.target.files?.[0]); e.target.value = ''; }} />
      {!file ? (
        <div className={`dropzone ${drag ? 'drag' : ''} ${shownError ? 'invalid' : ''}`} role="button" tabIndex={0}
          onClick={() => input.current?.click()} onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && input.current?.click()}
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)} onDrop={onDrop}>
          <div className="icon-chip" style={{ width: 46, height: 46, borderRadius: 13 }}><UploadCloud size={22} /></div>
          <div><strong>Glissez-déposez la photo de la lésion ici</strong></div>
          <div className="muted small">ou</div>
          <button type="button" className="btn btn-sm" onClick={(e) => { e.stopPropagation(); input.current?.click(); }}>
            <ImagePlus size={15} /> Parcourir les fichiers
          </button>
          <div className="muted small">PNG ou JPEG, {MAX_MB} Mo au maximum. Une photo rapprochée d'une seule lésion donne les meilleurs résultats.</div>
        </div>
      ) : (
        <div className="preview">
          <img src={preview} alt="Aperçu de la photo de la lésion" />
          <div className="preview-bar">
            <span className="preview-name" title={file.name}>{file.name} · {Math.round(file.size / 1024).toLocaleString('fr-FR')} Ko</span>
            <span style={{ display: 'flex', gap: 6 }}>
              <button type="button" className="btn btn-sm" onClick={() => input.current?.click()}><RefreshCw size={14} /> Remplacer</button>
              <button type="button" className="btn btn-sm btn-ghost" onClick={() => onChange(null)}><Trash2 size={14} /> Supprimer</button>
            </span>
          </div>
        </div>
      )}
      {shownError && <div className="field-error" style={{ marginTop: 8 }}>{shownError}</div>}
    </div>
  );
}
