import { ChatBubble } from './DatasetChat.jsx';
import { api } from '../services/api.js';

// Assistant RAG de la page « Rapport technique » : compare l'article de référence (PDF placé dans docs/article/)
// avec les résultats de validation du projet. Réponses de llama3.2:1b (local) vérifiées par le backend.
const SUGGESTIONS = [
  'Quels résultats l’article obtient-il avec les données cliniques ?',
  'Compare le meilleur résultat de l’article avec notre modèle final.',
  'Quel est le macro-F1 de notre modèle final ?',
  'Quels exemples l’article donne-t-il pour le mélanome ?',
  'Pourquoi nos résultats ne sont-ils pas directement comparables ?',
];

const WELCOME = {
  role: 'bot', source: 'accueil',
  text: 'Bonjour ! Je compare l’article de référence sur PAD-UFES-20 avec les résultats de ce projet. Chaque chiffre '
    + 'est vérifié et sa source est indiquée : [A…] pour l’article, [R…] pour notre rapport.',
};

const label = (st) => {
  if (st == null) return 'Connexion…';
  const art = st.article?.available ? `article : ${st.article.file} (${st.article.pages} p.)` : 'article non fourni (docs/article/)';
  return st.llm?.available ? `llama3.2:1b · local · ${art}` : `Modèle local indisponible · ${art}`;
};

export default function ReportChat() {
  return (
    <ChatBubble title="Assistant article ↔ rapport" welcome={WELCOME} suggestions={SUGGESTIONS}
      askApi={api.reportChat} statusApi={api.reportChatStatus} statusLabel={label}
      placeholder="Question sur l’article ou nos résultats…"
      footer="Les résultats de l’article et du projet ne sont pas directement comparables (protocoles différents)." />
  );
}
