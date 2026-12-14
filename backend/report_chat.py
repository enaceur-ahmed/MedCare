"""Assistant RAG of Page 3 (Rapport technique): compares the reference article with the project's own results.

Two knowledge sources, retrieved separately so that every answer can see both sides:
* « A » - the article PDF placed by the user in docs/article/ (text extracted locally with pypdf, split into
  passages with their page number; the reference list is dropped). Nothing from the article is stored elsewhere.
* « R » - the project's results, built from backend.technical_report.report() (saved VALIDATION results only).
Generation uses the same local Llama 3.2 1B (Ollama). Every number of the answer must come from the extracts
(or the question), numbers attributed to « l'article » must come from article extracts and numbers attributed
to « notre projet » from report extracts; otherwise the extracts themselves are returned. A fixed
comparability note is appended whenever both sources are used.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import dataset_chat as dc
from . import similar_cases as sc
from . import technical_report as tr
from .inference import ROOT

ARTICLE_DIR = ROOT / "docs" / "article"
TOP_A, TOP_R = 3, 3
CHUNK_CHARS, OVERLAP_CHARS = 900, 150
MAX_QUESTION = 500
NOT_FOUND = "Je ne trouve pas cette information dans l'article ni dans le rapport technique."
COMPARABILITY = ("Attention : les chiffres de l'article et ceux du projet ne sont pas directement comparables "
                 "(découpage des données, protocole d'évaluation, prétraitement et parfois définition des métriques "
                 "différents). Nos résultats sont des résultats de validation sur un découpage par patient (787 images).")
OFF_TOPIC_MEDICAL = ("Cet assistant compare des résultats de recherche. Il ne donne ni diagnostic, ni conseil de prise en "
                     "charge, ni avis sur un patient particulier.")


# ------------------------------------------------------------------------------ article (PDF)
def _article_file() -> Optional[Any]:
    if not ARTICLE_DIR.is_dir():
        return None
    files = sorted(ARTICLE_DIR.glob("*.pdf")) or sorted(ARTICLE_DIR.glob("*.txt"))
    return files[0] if files else None


def _clean(text: str) -> str:
    text = text.replace("­", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # words split at line ends
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


def _pages(path) -> List[Tuple[int, str]]:
    if path.suffix.lower() == ".txt":
        raw = path.read_text(encoding="utf-8", errors="ignore")
        parts = re.split(r"\f", raw)
        return [(i + 1, _clean(p)) for i, p in enumerate(parts) if p.strip()]
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [(i + 1, _clean(page.extract_text() or "")) for i, page in enumerate(reader.pages)]


def chunk_pages(pages: List[Tuple[int, str]]) -> List[Dict[str, Any]]:
    """Split page texts into overlapping passages; stop at the reference list."""
    out: List[Dict[str, Any]] = []
    stop = False
    for page, text in pages:
        if stop:
            break
        m = re.search(r"\n(References|REFERENCES|Bibliography)\s*\n", "\n" + text + "\n")
        if m:
            text, stop = text[: max(m.start() - 1, 0)], True
        flat = re.sub(r"\s*\n\s*", " ", text).strip()
        if len(flat) < 40:
            continue
        start, i = 0, 0
        while start < len(flat):
            end = min(len(flat), start + CHUNK_CHARS)
            if end < len(flat):  # cut at a sentence end when possible
                cut = flat.rfind(". ", start + CHUNK_CHARS // 2, end)
                end = cut + 1 if cut > 0 else end
            out.append({"id": f"A-p{page}-{i}", "title": f"Article, page {page}", "page": page,
                        "text": flat[start:end].strip(), "origin": "article"})
            if end >= len(flat):
                break
            start, i = max(end - OVERLAP_CHARS, start + 1), i + 1
    return out


_article_cache: Dict[str, Any] = {}


def article() -> Dict[str, Any]:
    """Passages of the article (cached by file hash, so a new PDF is picked up without restart)."""
    path = _article_file()
    if path is None:
        return {"available": False, "file": None, "passages": [], "pages": 0}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if _article_cache.get("sha256") != digest:
        pages = _pages(path)
        passages = chunk_pages(pages)
        _article_cache.clear()
        _article_cache.update({"sha256": digest, "file": path.name, "pages": len(pages), "passages": passages,
                               "index": _build_index(passages, english=True) if passages else None})
    return {"available": bool(_article_cache["passages"]), **_article_cache}


# ------------------------------------------------------------------------------ report (project results)
def _m(x: Optional[float]) -> str:
    return "Non disponible" if x is None else f"{x:.3f}".replace(".", ",")


def _metric(ms: Dict[str, Any], key: str) -> str:
    v = ms.get(key)
    if not v:
        return "Non disponible"
    s = _m(v["mean"])
    if v.get("sd") is not None and v.get("n", 1) > 1:
        s += f" ± {_m(v['sd'])} ({v['n']} exécutions)"
    return s


def report_docs() -> List[Dict[str, Any]]:
    r = tr.report()
    docs: List[Dict[str, Any]] = []

    def add(i, title, text, kw=""):
        docs.append({"id": i, "title": title, "text": text, "keywords": kw, "origin": "rapport"})

    add("R-protocole", "Protocole d'évaluation du projet",
        "Jeu de données PAD-UFES-20, 2298 images, 6 classes (ACK, BCC, MEL, NEV, SEK, SCC). Découpage unique par patient "
        "(graine 42) : 758 images d'entraînement, 787 de validation, 753 de test. " + r["validation_note"],
        "protocole évaluation validation découpage split cross-validation métriques comparaison")
    add("R-comparabilite", "Comparabilité avec d'autres travaux", COMPARABILITY,
        "comparer comparaison article littérature état de l'art comparable")
    for e in r["inventory"]:
        ms = e.get("metrics") or {}
        txt = (f"{e['name']} [{e['id']}] : {e.get('architecture', '')}. Modalité : {e.get('modality', '')}. "
               f"Statut : {e.get('training', '')} ; {e.get('evaluation', '')}. ")
        if ms:
            txt += (f"Résultats de validation : macro-F1 {_metric(ms, 'macro_f1')} ; exactitude équilibrée "
                    f"{_metric(ms, 'balanced_accuracy')} ; exactitude {_metric(ms, 'accuracy')}. ")
            pc = ms.get("per_class") or []
            if pc:
                txt += "Par classe : " + " ; ".join(
                    f"{p['code']} : précision {_m(p.get('precision'))}, rappel {_m(p.get('recall'))}, F1 {_m(p.get('f1'))}"
                    for p in pc) + ". "
        else:
            txt += "Aucune métrique (expérience non exécutée ou sans résultat enregistré). "
        if e.get("role"):
            txt += f"Rôle : {e['role']}"
        add(f"R-{e['id']}", e["name"], txt, f"{e['id']} {e.get('modality', '')} {e.get('architecture', '')} résultats modèle")
    for t in r["techniques"]:
        add(f"R-tech-{t['name'][:30]}", f"Technique : {t['name']}",
            f"{t['name']} — quoi : {t['what']} Pourquoi : {t['why']} Comment : {t['how']} Statut : {t['status']}. "
            f"Utilisé par : {', '.join(t.get('used_by') or []) or 'aucun'}.", "technique entraînement méthode")
    for c in r["configurations"]:
        add(f"R-config-{c['model'][:30]}", f"Configuration : {c['model']}",
            "; ".join(f"{k} : {v}" for k, v in c.items() if k not in ("source",)), "configuration hyperparamètres optimiseur")
    for h in r["history"]:
        add(f"R-hist-{h['phase'][:30]}", f"Historique : {h['phase']}",
            " ".join(h["facts"]) + " Interprétation : " + h["interpretation"], "historique phase décision")
    arch = r["architecture"]
    add("R-architecture", "Architecture finale (application)",
        "Branche image MobileNetV3-Small (576 valeurs), encodeur tabulaire 33 → 32 → 64, concaténation 640, tête "
        "Dropout(0,25) + Linear(640, 6). L'application utilise la tête F-IMGTAB-NEWHEAD, graine 42. "
        + json.dumps(arch, ensure_ascii=False)[:600], "architecture réseau fusion image métadonnées concaténation")
    return docs


# ------------------------------------------------------------------------------ retrieval
FR_EN = {
    "resultat": "results result performance", "resultats": "results performance", "exemple": "example examples",
    "exemples": "examples example", "precision": "precision", "rappel": "recall sensitivity",
    "exactitude": "accuracy", "equilibree": "balanced accuracy bacc", "metadonnees": "metadata clinical information",
    "cliniques": "clinical metadata patient information", "clinique": "clinical metadata", "fusion": "fusion combination concatenation metadata",
    "image": "image images", "images": "images image", "melanome": "melanoma mel", "melanomes": "melanoma mel",
    "carcinome": "carcinoma", "basocellulaire": "basal cell carcinoma bcc", "epidermoide": "squamous cell carcinoma scc",
    "keratose": "keratosis", "actinique": "actinic keratosis ack", "seborrheique": "seborrheic keratosis sek",
    "naevus": "nevus nev", "reseau": "network cnn", "reseaux": "networks cnn", "modele": "model network",
    "modeles": "models networks", "entrainement": "training", "apprentissage": "learning training",
    "validation": "validation cross-validation folds", "croisee": "cross-validation folds", "augmentation": "augmentation",
    "donnees": "data dataset", "jeu": "dataset", "comparaison": "comparison compared", "comparer": "compare comparison",
    "meilleur": "best", "meilleurs": "best", "tableau": "table", "figure": "figure", "methode": "method approach",
    "methodes": "methods approaches", "conclusion": "conclusion conclusions", "auteurs": "authors", "article": "paper study",
    "pretraitement": "preprocessing", "desequilibre": "imbalance imbalanced weighted", "ponderation": "weights weighted",
    "classes": "classes", "matrice": "confusion matrix", "confusion": "confusion matrix",
}


def _expand(q: str, english: bool) -> str:
    base = dc._expand(q)
    if not english:
        return base
    extra = [FR_EN[w] for w in re.findall(r"[a-z]+", dc._norm(q)) if w in FR_EN]
    return base + " " + " ".join(extra)


def _build_index(docs: List[Dict[str, Any]], english: bool):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion

    texts = [dc._expand(f"{d['title']} {d.get('keywords', '')} {d['text']}") for d in docs]
    vec = FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))])
    return vec, vec.fit_transform(texts)


_report_cache: Dict[str, Any] = {}


def _report_index():
    if not _report_cache:
        docs = report_docs()
        _report_cache.update({"docs": docs, "index": _build_index(docs, english=False)})
    return _report_cache


def _search(docs, index, query: str, k: int, english: bool, boost_ids=()) -> List[Dict[str, Any]]:
    vec, mat = index
    scores = (mat @ vec.transform([_expand(query, english)]).T).toarray().ravel()
    for i, d in enumerate(docs):
        if d["id"] in boost_ids:
            scores[i] += 0.25
        if re.search(r"\d", d["text"]) and re.search(r"resultat|performance|chiffre|score|exactitude|precision|f1", dc._norm(query)):
            scores[i] += 0.02 * min(len(re.findall(r"\d+[.,]\d+", d["text"])), 10)  # favour passages with figures
    order = np.argsort(-scores)[:k]
    return [{**docs[i], "score": float(scores[i])} for i in order]


def retrieve(question: str) -> Dict[str, List[Dict[str, Any]]]:
    rep = _report_index()
    nq = dc._norm(question)
    boost = {"R-comparabilite", "R-protocole"} if re.search(r"compar|difference|mieux|meilleur|versus|\bvs\b", nq) else set()
    for e in rep["docs"]:  # a model id named in the question
        if e["id"].startswith("R-") and dc._norm(e["id"][2:]) in nq:
            boost.add(e["id"])
    if re.search(r"notre|nos |projet|application|final", nq):
        boost.add("R-F-IMGTAB-NEWHEAD")
    r = _search(rep["docs"], rep["index"], question, TOP_R, english=False, boost_ids=boost)
    art = article()
    a = _search(art["passages"], art["index"], question, TOP_A, english=True) if art["available"] else []
    return {"article": a, "rapport": r}


# ------------------------------------------------------------------------------ verification
def _variants(v: float) -> List[float]:
    out = [v, round(v, 1), round(v, 2), round(v, 3), float(round(v))]
    for w in (v * 100, v / 100):  # 0,604 <-> 60,4 %
        out += [w, round(w, 1), round(w, 2), round(w, 3), float(round(w))]
    return out


def _nums(text: str) -> List[float]:
    return dc._numbers(text)


_METRIC_RE = re.compile(
    r"(?P<bal>exactitude equilibree|balanced accuracy|\bbacc\b)|(?P<macro>macro[- ]?f1|f1[- ]macro|macro[- ]averaged f1)"
    r"|(?P<f1>\bf1\b|f-score|f1-score|f-measure)|(?P<acc>exactitude|accuracy|\bacc\b)|(?P<prec>precision)"
    r"|(?P<rec>rappel|recall|sensibilite|sensitivity)|(?P<auc>\bauc\b|roc)")
_NUM_POS = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?")
_CLS_RE = re.compile(r"\b(ack|bcc|mel|nev|sek|scc)\b")


def _occurrences(text: str, answer_side: bool):
    """(value, metric, class) for each number. Source side: nearest metric/class BEFORE the number in its clause.
    Answer side: nearest metric before (40 chars) or after (25 chars); classes = all classes of the sentence."""
    t = dc._flat(text)
    out = []
    for m in _NUM_POS.finditer(t):
        v = float(m.group().replace(",", "."))
        seg_start = max(t.rfind(". ", 0, m.start()), t.rfind("; ", 0, m.start()), -1) + 1
        before = t[max(seg_start, m.start() - 60):m.start()]
        mets = [x.lastgroup for x in _METRIC_RE.finditer(before)]
        metric = mets[-1] if mets else None
        if answer_side and metric is None:
            after = t[m.end():m.end() + 25]
            ma = _METRIC_RE.search(after)
            metric = ma.lastgroup if ma else None
        if answer_side:
            seg_end = t.find(". ", m.end())
            cls = set(c.upper() for c in _CLS_RE.findall(t[seg_start:seg_end if seg_end > 0 else len(t)]))
        else:
            cs = _CLS_RE.findall(t[seg_start:m.start()])
            cls = cs[-1].upper() if cs else None
        out.append((v, metric, cls))
    return out


def check_answer(answer: str, art: List[Dict[str, Any]], rep: List[Dict[str, Any]], question: str) -> Dict[str, Any]:
    q_vals = set(_nums(question))
    a_vals = {x for s in art for v in _nums(s["text"]) for x in _variants(v)}
    r_vals = {x for s in rep for v in _nums(s["text"]) for x in _variants(v)}
    has = lambda pool, v: any(abs(v - x) < 1e-9 for x in pool)  # noqa: E731
    bad, misattributed = [], []
    for sent in re.split(r"(?<=[.!?])\s+", answer):
        ls = dc._norm(sent)
        says_article = bool(re.search(r"\barticle\b|auteurs|l'etude|cette etude|\bils\b", ls))
        says_ours = bool(re.search(r"\bnotre\b|\bnos\b|projet|rapport|application|f-imgtab", ls))
        for v in _nums(sent):
            if v in q_vals:
                continue
            in_a, in_r = has(a_vals, v), has(r_vals, v)
            if not (in_a or in_r):
                bad.append(v)
            elif says_article and not says_ours and not in_a:
                misattributed.append(f"{v} attribué à l'article")
            elif says_ours and not says_article and not in_r:
                misattributed.append(f"{v} attribué au projet")
    src_occ = [o for s in art + rep for o in _occurrences(s["text"], answer_side=False)]
    wrong_metric = []
    for v, met, cls in _occurrences(answer, answer_side=True):
        if v in q_vals:
            continue
        occ = [(sm, sc_) for sv, sm, sc_ in src_occ if any(abs(v - x) < 1e-9 for x in _variants(sv))]
        # a per-class number may only be quoted for that class; a global number only without a class
        if occ and not any((met is None or sm is None or met == sm) and ((sc_ is None) if not cls else (sc_ is None or sc_ in cls))
                           for sm, sc_ in occ):
            wrong_metric.append(f"{v} ({met or '?'}, {'/'.join(sorted(cls)) or '-'})")
    ctx = " ".join(s["text"] for s in art + rep) + " " + question
    codes = set(re.findall(r"\b(ACK|BCC|MEL|NEV|SEK|SCC)\b", answer)) - set(re.findall(r"\b(ACK|BCC|MEL|NEV|SEK|SCC)\b", ctx))
    low = f" {answer.lower()} "
    forbidden = [w for w in ("traitement", "traiter", "médicament", "chirurg", "je vous conseille", "certainement") if w in low]
    english = sum(low.count(w) for w in dc.ENGLISH)
    for code, inside in re.findall(r"\b(ACK|BCC|MEL|NEV|SEK|SCC)\b\s*\(([^)]*)\)", answer):
        from .inference import CLASS_INFO
        if dc._norm(inside.split(" (")[0].strip()) not in dc._norm(CLASS_INFO[code]["name"]) and not re.fullmatch(r"[\d\s,.%±]+", inside):
            codes = set(codes) | {f"{code} ({inside})"}
    checks = {"numbers_from_sources_only": not bad, "numbers_attributed_to_the_right_source": not misattributed,
              "numbers_with_the_right_metric_and_class": not wrong_metric,
              "class_codes_from_sources_only": not codes, "no_forbidden_content": not forbidden,
              "french": english < 3, "length_ok": 10 <= len(answer) <= 1800}
    return {"passed": all(checks.values()), "checks": checks,
            "details": {"unexpected_numbers": sorted(set(bad)), "misattributed": misattributed, "wrong_metric": wrong_metric,
                        "unexpected_classes": sorted(codes), "forbidden": forbidden}}


# ------------------------------------------------------------------------------ chat
SYSTEM_PROMPT = (
    "Tu es l'assistant de la page « Rapport technique » d'un prototype de recherche sur le jeu de données PAD-UFES-20. "
    "Tu compares un article scientifique (extraits [A1], [A2]… en anglais) avec les résultats du projet (extraits [R1], "
    "[R2]… en français). Règles strictes : réponds en français, en 2 à 5 phrases ; utilise UNIQUEMENT les extraits ; "
    "recopie les nombres exactement ; indique toujours d'où vient chaque nombre (« dans l'article [A1] » ou « dans notre "
    "projet [R1] ») ; n'invente rien ; ne donne aucun conseil médical. Les codes de classe désignent des lésions : "
    "ACK = kératose actinique, BCC = carcinome basocellulaire, MEL = mélanome, NEV = nævus, SEK = kératose "
    "séborrhéique, SCC = carcinome épidermoïde ; ne les développe jamais autrement. Si l'information manque, réponds exactement : "
    f"« {NOT_FOUND} »"
)


def _public(items: List[Dict[str, Any]], prefix: str) -> List[Dict[str, Any]]:
    return [{"n": f"{prefix}{i + 1}", "id": s["id"], "title": s["title"], "text": s["text"], "origin": s["origin"],
             "page": s.get("page"), "score": round(s["score"], 3)} for i, s in enumerate(items)]


def _ask(messages: List[Dict[str, str]], seed: int) -> str:
    body = json.dumps({"model": sc.OLLAMA_MODEL, "stream": False, "messages": messages,
                       "options": {"temperature": 0 if seed == 42 else 0.3, "seed": seed, "num_predict": 380,
                                   "num_ctx": 6144}}).encode("utf-8")
    req = urllib.request.Request(sc.OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    with sc._llm_lock, urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))["message"]["content"].strip()


# ------------------------------------------------------------------------------ direct answers (no LLM)
_DIRECT_METRICS = [("balanced_accuracy", r"exactitude equilibree|balanced accuracy|\bbacc\b", "l'exactitude équilibrée"),
                   ("macro_f1", r"macro[- ]?f1|f1[- ]macro", "le macro-F1"),
                   ("accuracy", r"exactitude|accuracy", "l'exactitude"),
                   ("precision", r"precision", "la précision"), ("recall", r"rappel|recall|sensibilite", "le rappel"),
                   ("f1", r"\bf1\b", "le F1")]


def direct_answer(question: str) -> Optional[Dict[str, Any]]:
    """A single metric of a single named model is read directly from the saved results (exact, no LLM)."""
    nq = dc._norm(question)
    if re.search(r"article|auteurs|compar|pourquoi|comment|explique", nq):
        return None
    inv = {e["id"]: e for e in tr.report()["inventory"]}
    named = [i for i in sorted(inv, key=len, reverse=True) if re.search(rf"(?<![\w-]){re.escape(dc._norm(i))}(?![\w-])", nq)]
    if not named and re.search(r"(modele|tete) final|notre modele|l'application|modele de l'app", nq):
        named = ["F-IMGTAB-NEWHEAD"]
    if len(named) != 1:
        return None
    metric = next(((k, lab) for k, pat, lab in _DIRECT_METRICS if re.search(pat, nq)), None)
    if metric is None:
        return None
    e = inv[named[0]]
    ms = e.get("metrics") or {}
    key, lab = metric
    cls = [c for c in ("ACK", "BCC", "MEL", "NEV", "SEK", "SCC") if re.search(rf"\b{c.lower()}\b", nq)]
    doc = next(d for d in _report_index()["docs"] if d["id"] == f"R-{e['id']}")
    src = _public([{**doc, "score": 1.0}], "R")
    if not ms:
        text = f"{e['name']} n'a aucune métrique enregistrée ({e.get('training', '')})."
    elif key in ("precision", "recall", "f1") or cls:
        if len(cls) != 1 or key not in ("precision", "recall", "f1"):
            return None
        p = next((x for x in ms.get("per_class") or [] if x["code"] == cls[0]), None)
        if p is None or p.get(key) is None:
            return None
        sd = p.get(f"{key}_sd")
        text = (f"Pour la classe {cls[0]}, {lab} de {e['name']} est de {_m(p[key])}"
                + (f" ± {_m(sd)}" if sd is not None and (ms.get("macro_f1") or {}).get("n", 1) > 1 else "")
                + f" en validation (support : {p['support']} images) [R1].")
    else:
        if not ms.get(key):
            return None
        text = f"Sur la validation, {lab} de {e['name']} est de {_metric(ms, key)} [R1]."
    return {"answer": text, "source": "rapport_direct", "sources": src, "model": None, "article_available": None,
            "note": None}


def status() -> Dict[str, Any]:
    a = article()
    return {"llm": sc.ollama_status(), "article": {"available": a["available"], "file": a.get("file"),
                                                   "pages": a.get("pages", 0), "passages": len(a.get("passages", []))},
            "report_documents": len(_report_index()["docs"]), "article_folder": "docs/article/"}


def answer(question: str, history: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
    question = (question or "").strip()
    if not question:
        raise dc.ChatError("La question est vide.")
    if len(question) > MAX_QUESTION:
        raise dc.ChatError(f"La question dépasse {MAX_QUESTION} caractères.")
    if re.search(dc.MEDICAL_WORDS, dc._norm(question)):
        return {"answer": OFF_TOPIC_MEDICAL, "source": "hors_sujet", "sources": []}
    direct = direct_answer(question)
    if direct:
        return direct
    prev = [h for h in (history or [])[-1:] if isinstance(h, dict) and h.get("question")]
    found = retrieve(" ".join([p["question"] for p in prev] + [question]))
    art, rep = found["article"], found["rapport"]
    sources = _public(art, "A") + _public(rep, "R")
    note = None if art else ("Aucun article n'est encore disponible : placez le PDF de l'article dans docs/article/. "
                             "La réponse utilise uniquement le rapport technique.")
    extracts = "\n".join([f"[A{i + 1}] (article, page {s['page']}) {s['text']}" for i, s in enumerate(art)]
                         + [f"[R{i + 1}] ({s['title']}) {s['text']}" for i, s in enumerate(rep)])
    if not art and re.search(r"article|auteurs|papier|publication|litterature|etat de l'art", dc._norm(question)):
        return {"answer": note, "source": "extraits", "sources": _public(rep, "R"), "model": sc.OLLAMA_MODEL,
                "article_available": False, "note": note, "reason": "Article absent."}
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for p in prev:
        messages += [{"role": "user", "content": p["question"]}, {"role": "assistant", "content": str(p.get("answer", ""))[:600]}]
    messages.append({"role": "user", "content": f"Extraits :\n{extracts}\n\nQuestion : {question}"})
    base = {"sources": sources, "model": sc.OLLAMA_MODEL, "article_available": bool(art), "note": note}
    rejected = []
    for seed in (42, 43):
        try:
            text = dc._clean(_ask(messages, seed))
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as exc:
            return {**base, "answer": "Voici les extraits les plus pertinents :", "source": "extraits",
                    "reason": f"Modèle de langage local indisponible ({exc.__class__.__name__})."}
        if dc._norm(NOT_FOUND)[:40] in dc._norm(text):
            return {**base, "answer": NOT_FOUND, "source": "llm"}
        verdict = check_answer(text, art, rep, question)
        if verdict["passed"]:
            both = bool(re.search(r"\[A\d\]|article", text)) and bool(re.search(r"\[R\d\]|notre|nos |projet", text, re.I))
            if both and "comparables" not in text:
                text = f"{text} {COMPARABILITY}"
            return {**base, "answer": text, "source": "llm", "verification": verdict, "attempts": len(rejected) + 1}
        rejected.append({"text": text, "verification": verdict})
    failed = sorted({k for x in rejected for k, ok in x["verification"]["checks"].items() if not ok})
    return {**base, "answer": "Voici les extraits les plus pertinents :", "source": "extraits", "rejected": rejected,
            "reason": "La réponse rédigée n'a pas passé la vérification automatique (" + ", ".join(failed) + ")."}
