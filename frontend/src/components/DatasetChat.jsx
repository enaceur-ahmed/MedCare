import { useEffect, useRef, useState } from 'react';
import { BookOpen, CheckCircle2, ChevronDown, Loader2, MessageCircle, Send, X } from 'lucide-react';
import { api } from '../services/api.js';
import VirtualCat from './cat/VirtualCat.jsx';

// Assistant RAG du jeu de données (page 2) : bulle flottante, réponses du modèle de langage local llama3.2:1b
// rédigées à partir de fiches statistiques du jeu de données et vérifiées par le backend avant affichage.
const SUGGESTIONS = [
  'Combien de mélanomes y a-t-il ?',
  'Quelle région est la plus fréquente ?',
  'Quel est l’âge moyen des patients avec un BCC ?',
  'Combien de valeurs manquantes ?',
  'Comment le jeu de données est-il découpé ?',
];

const WELCOME = {
  role: 'bot', source: 'accueil',
  text: 'Bonjour ! Posez-moi une question sur le jeu de données PAD-UFES-20 : classes, âge, sexe, régions, symptômes, '
    + 'valeurs manquantes, découpage… Je réponds uniquement à partir des statistiques du jeu de données.',
};

function Sources({ sources, open: initial = false }) {
  const [open, setOpen] = useState(initial);
  if (!sources?.length) return null;
  return (
    <div className="chat-sources">
      <button className="linkish" onClick={() => setOpen((o) => !o)}>
        <BookOpen size={13} /> Sources ({sources.length})
        <ChevronDown size={13} style={{ transform: open ? 'rotate(180deg)' : 'none' }} />
      </button>
      {open && (
        <ol>
          {sources.map((s) => (
            <li key={s.id} className={s.origin === 'article' ? 'src-article' : ''}><b>[{s.n}] {s.title}</b><span>{s.text}</span></li>
          ))}
        </ol>
      )}
    </div>
  );
}

function BotMessage({ m }) {
  return (
    <div className="chat-msg bot">
      <div className="chat-bubble">
        <p>{m.text}</p>
        {m.source === 'llm' && (
          <div className="chat-meta"><CheckCircle2 size={12} /> Rédigé par llama3.2:1b (local) · vérifié automatiquement</div>
        )}
        {m.source === 'rapport_direct' && (
          <div className="chat-meta"><CheckCircle2 size={12} /> Lu directement dans les résultats sauvegardés (sans modèle de langage)</div>
        )}
        {m.source === 'extraits' && (
          <div className="chat-meta warn">{m.reason} Voici directement les extraits sources.</div>
        )}
        {m.note && <div className="chat-meta warn">{m.note}</div>}
        {m.source === 'hors_sujet' && <div className="chat-meta">Question hors du périmètre de cet assistant.</div>}
        {m.source === 'erreur' && <div className="chat-meta warn">Erreur</div>}
        <Sources sources={m.sources} open={m.source === 'extraits'} />
      </div>
    </div>
  );
}

export function ChatBubble({ title, welcome, suggestions, askApi, statusApi, statusLabel, footer, placeholder, roaming = true }) {
  const [open, setOpen] = useState(false);
  const [messages, setMessages] = useState([welcome]);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState(null);
  const listRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    if (open && !status) statusApi().then(setStatus).catch(() => setStatus({ llm: { available: false } }));
    if (open) setTimeout(() => inputRef.current?.focus(), 50);
  }, [open, status]);

  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight, behavior: 'smooth' });
  }, [messages, busy]);

  const ask = async (q) => {
    const question = (q ?? input).trim();
    if (!question || busy) return;
    setInput('');
    const lastUser = [...messages].reverse().find((m) => m.role === 'user');
    const lastBot = [...messages].reverse().find((m) => m.role === 'bot' && m.source !== 'accueil');
    const history = lastUser && lastBot ? [{ question: lastUser.text, answer: lastBot.text }] : [];
    setMessages((ms) => [...ms, { role: 'user', text: question }]);
    setBusy(true);
    try {
      const r = await askApi(question, history);
      setMessages((ms) => [...ms, { role: 'bot', text: r.answer, source: r.source, sources: r.sources, reason: r.reason, note: r.note }]);
    } catch (e) {
      setMessages((ms) => [...ms, { role: 'bot', text: e.message, source: 'erreur' }]);
    } finally {
      setBusy(false);
    }
  };

  const onKey = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); ask(); }
  };

  return (
    <div className="no-print">
      {open && (
        <section className="chat-panel" role="dialog" aria-label={title}>
          <header className="chat-head">
            <div className="chat-avatar"><MessageCircle size={18} /></div>
            <div>
              <div className="chat-title">{title}</div>
              <div className="chat-sub">
                <span className={`dot ${status?.llm?.available ? 'on' : status ? 'off' : ''}`} />
                {statusLabel(status)}
              </div>
            </div>
            <button className="chat-close" onClick={() => setOpen(false)} aria-label="Fermer l'assistant"><X size={18} /></button>
          </header>

          <div className="chat-list" ref={listRef}>
            {messages.map((m, i) => (m.role === 'user'
              ? <div key={i} className="chat-msg user"><div className="chat-bubble">{m.text}</div></div>
              : <BotMessage key={i} m={m} />))}
            {busy && (
              <div className="chat-msg bot"><div className="chat-bubble typing"><Loader2 size={14} className="spin" /> Recherche dans le jeu de données et rédaction…</div></div>
            )}
            {messages.length === 1 && !busy && (
              <div className="chat-suggestions">
                {suggestions.map((s) => <button key={s} onClick={() => ask(s)}>{s}</button>)}
              </div>
            )}
          </div>

          <div className="chat-input">
            <textarea ref={inputRef} rows={1} value={input} maxLength={500} placeholder={placeholder}
              onChange={(e) => setInput(e.target.value)} onKeyDown={onKey} disabled={busy} aria-label="Votre question" />
            <button className="chat-send" onClick={() => ask()} disabled={busy || !input.trim()} aria-label="Envoyer"><Send size={17} /></button>
          </div>
          <div className="chat-foot">{footer}</div>
        </section>
      )}
      {roaming ? (
        // Le chat vert se promène dans la fenêtre ; un clic sur lui ouvre / ferme cet assistant.
        <VirtualCat open={open} label={title} onActivate={() => setOpen((o) => !o)} />
      ) : (
        <button className={`chat-fab ${open ? 'open' : ''}`} onClick={() => setOpen((o) => !o)}
          aria-label={open ? "Fermer l'assistant" : `Ouvrir : ${title}`} title={title}>
          {open ? <X size={24} /> : <MessageCircle size={24} />}
        </button>
      )}
    </div>
  );
}

const datasetStatus = (st) => (st == null ? 'Connexion…' : st.llm?.available ? 'llama3.2:1b · local · réponses vérifiées'
  : 'Modèle local indisponible : réponses par extraits');

export default function DatasetChat() {
  return (
    <ChatBubble title="Assistant du jeu de données" welcome={WELCOME} suggestions={SUGGESTIONS}
      askApi={api.datasetChat} statusApi={api.datasetChatStatus} statusLabel={datasetStatus}
      placeholder="Posez votre question sur le jeu de données…"
      footer="Statistiques descriptives uniquement : pas de diagnostic ni de conseil médical." />
  );
}
