// Client REST du backend FastAPI (redirigé vers :8000 par Vite en développement).
async function request(path, options = {}) {
  let res;
  try {
    res = await fetch(path, options);
  } catch {
    throw new Error("Le serveur d'analyse est injoignable. Vérifiez que le backend est démarré.");
  }
  let body = null;
  try {
    body = await res.json();
  } catch {
    /* erreur sans corps JSON */
  }
  if (!res.ok) {
    if (!body && [500, 502, 503, 504].includes(res.status)) {
      // the dev proxy answers 500 without a JSON body when the backend is down or still starting
      throw new Error("Le serveur d'analyse n'est pas encore accessible. Vérifiez que le backend est démarré, puis rechargez la page.");
    }
    const detail = body && body.detail;
    throw new Error(typeof detail === 'string' ? detail : `Échec de la requête (HTTP ${res.status})`);
  }
  return body;
}

export const api = {
  health: () => request('/api/health'),
  schema: () => request('/api/schema'),
  overview: () => request('/api/dataset/overview'),
  classDistribution: () => request('/api/dataset/class-distribution'),
  metadataDistribution: () => request('/api/dataset/metadata-distribution'),
  quality: () => request('/api/dataset/quality'),
  structure: () => request('/api/dataset/structure'),
  technicalReport: () => request('/api/report/technical'),
  datasetChatStatus: () => request('/api/dataset/chat/status'),
  reportChatStatus: () => request('/api/report/chat/status'),
  reportChat: (question, history) => request('/api/report/chat', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question, history }),
  }),
  datasetChat: (question, history) => request('/api/dataset/chat', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question, history }),
  }),
  modelMetrics: () => request('/api/model/metrics'),
  perClassMetrics: () => request('/api/model/per-class-metrics'),
  confusionMatrix: () => request('/api/model/confusion-matrix'),
  predict: (file, metadata) => {
    const form = new FormData();
    form.append('image', file);
    form.append('metadata', JSON.stringify(metadata));
    return request('/api/predict', { method: 'POST', body: form });
  },
  similarCases: (file, predictedCode) => {
    const form = new FormData();
    form.append('image', file);
    if (predictedCode) form.append('predicted_code', predictedCode);
    return request('/api/similar-cases', { method: 'POST', body: form });
  },
  similarCasesNarration: (file, predictedCode) => {
    const form = new FormData();
    form.append('image', file);
    if (predictedCode) form.append('predicted_code', predictedCode);
    return request('/api/similar-cases/narration', { method: 'POST', body: form });
  },
};
