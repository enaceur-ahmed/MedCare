"""Assistant RAG of Page 2 (dataset only): questions about PAD-UFES-20, answered by the local LLM.

Pipeline (no training, no new model download):
1. Knowledge base = short French fact sheets computed from metadata.csv and the frozen split manifest
   (counts only), via backend.dataset_analytics. Dataset content only: no model, metric or training fact.
2. Retrieval = TF-IDF (words + character n-grams, accents removed) over those fact sheets; top 4.
3. Generation = the same local Llama 3.2 1B served by Ollama (backend.similar_cases.OLLAMA_*), told to answer in
   French from the retrieved extracts only.
4. Verification = every number and class code of the answer must come from the extracts (or the question);
   no treatment/diagnosis advice, no model talk, French only. If the answer fails, the extracts themselves are
   returned ("extraits"), so the doctor never sees an unverified sentence.
"""

from __future__ import annotations

import json
import re
import unicodedata
import urllib.error
import urllib.request
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from . import dataset_analytics as da
from . import similar_cases as sc
from .inference import CLASS_INFO

CLASSES = da.CLASSES
TOP_K = 4
MAX_QUESTION = 500
NOT_FOUND = "Je ne trouve pas cette information dans les statistiques du jeu de données."
OFF_TOPIC_MODEL = ("Cet assistant répond uniquement sur le contenu du jeu de données PAD-UFES-20 (patients, lésions, "
                   "variables, valeurs manquantes, découpage). Les informations sur les modèles et leurs résultats se "
                   "trouvent dans la page « Rapport technique ».")
OFF_TOPIC_MEDICAL = ("Cet assistant décrit uniquement les statistiques du jeu de données. Il ne donne ni diagnostic, ni "
                     "conseil de prise en charge, ni avis sur un patient particulier.")
MODEL_WORDS = r"\b(mod[eè]les?|algorithmes?|r[ée]seaux? de neurones|intelligence artificielle|\bia\b|macro-?f1|f1|performances?|exactitude|checkpoints?|fusion|mobilenet|llm|llama|pr[ée]dictions?|pr[ée]dire)\b"
MEDICAL_WORDS = r"\b(traitements?|traiter|soigner|soins?|m[ée]dicaments?|chirurgie|que (dois|faut)-?(je|il)|mon patient|ma patiente|mes patients|diagnostiquer|conseil(s|le)?)\b"
FORBIDDEN = ["traitement", "traiter", "médicament", "chirurg", "je vous conseille", "il faut opérer", "le modèle",
             "les modèles", "réseau de neurones", "intelligence artificielle", "certainement"]
ENGLISH = [" the ", " and ", " of ", " is ", " with ", " this ", " are ", " there "]


# ------------------------------------------------------------------------------ knowledge base
def _f(x: float, d: int = 1) -> str:
    s = f"{x:.{d}f}".replace(".", ",")
    return s[:-2] if d and s.endswith(",0") else s


def _p(n: int, tot: int) -> str:
    return _f(100.0 * n / tot if tot else 0.0)


def _name(code: str) -> str:
    return CLASS_INFO[code]["name"]


def _tri_counts(series: pd.Series) -> Dict[str, int]:
    t = series.map(da._tri).value_counts()
    return {k: int(t.get(k, 0)) for k in (da.YES, da.NO, da.UNKNOWN)}


@lru_cache(maxsize=1)
def corpus() -> List[Dict[str, str]]:
    df = da._meta()
    n = len(df)
    o = da.overview()
    k = o["kpis"]
    docs: List[Dict[str, str]] = []

    def add(doc_id: str, title: str, text: str, keywords: str = "") -> None:
        docs.append({"id": doc_id, "title": title, "text": text, "keywords": keywords})

    # --- vue d'ensemble
    add("apercu", "Vue d'ensemble du jeu de données",
        f"Le jeu de données PAD-UFES-20 contient {k['records']} enregistrements (une image de lésion par enregistrement), "
        f"{k['patients']} patients et {k['lesions']} lésions distinctes. Il compte {k['dataset_columns']} colonnes, dont "
        f"{k['clinical_columns']} variables cliniques, et {k['classes']} classes de diagnostic. {k['biopsy_confirmed']} "
        f"enregistrements ({_p(k['biopsy_confirmed'], n)} %) ont un diagnostic confirmé par biopsie. Les {k['images_referenced']} "
        f"images référencées sont toutes présentes sur le disque.",
        "taille nombre combien total images patients lésions colonnes variables résumé")

    # --- classes
    cd = da.class_distribution()
    parts = [f"{c['code']} ({_name(c['code'])}) : {c['count']} enregistrements ({_f(c['percent'])} %)" for c in cd["classes"]]
    add("classes", "Répartition des six classes de diagnostic",
        "Répartition des diagnostics sur les " + str(cd["total"]) + " enregistrements : " + " ; ".join(parts) + ". "
        f"La classe la plus fréquente est {cd['largest']} et la plus rare est {cd['smallest']} ; le rapport entre les deux "
        f"est de {_f(cd['imbalance_ratio_largest_to_smallest'], 2)}. Le jeu de données est donc fortement déséquilibré.",
        "classes diagnostics répartition déséquilibre fréquence rare " + " ".join(CLASSES))
    groups = {}
    for c in CLASSES:
        groups.setdefault(CLASS_INFO[c]["group"], []).append(f"{c} ({_name(c)})")
    add("classes_definition", "Signification des codes de classe",
        "Codes de diagnostic utilisés dans PAD-UFES-20 : " + " ; ".join(f"{g} : {', '.join(v)}" for g, v in groups.items())
        + ". Ces groupes sont des catégories générales, pas des informations sur un patient.",
        "signification code abréviation définition bénin malin cancer " + " ".join(CLASSES))

    # --- profil de chaque classe
    for c in CLASSES:
        d = df[df["diagnostic"] == c]
        m = len(d)
        age = d["age"]
        sex = d["gender"].map(lambda v: da.SEX_FR.get(v, da.UNKNOWN)).value_counts()
        reg = d["region"].map(lambda v: da.REGION_FR.get(v, v)).value_counts().head(3)
        fitz = d["fitspatrick"].dropna().astype(int).value_counts().sort_index()
        d1 = d["diameter_1"].dropna()
        bio = int(d["biopsed"].sum())
        sym = []
        for col in ("itch", "grew", "hurt", "changed", "bleed", "elevation"):
            t = _tri_counts(d[col])
            known = t[da.YES] + t[da.NO]
            sym.append(f"{da.BINARY_LABELS[col].lower()} : {t[da.YES]} oui sur {known} renseignés ({_p(t[da.YES], known)} %)")
        fitz_txt = ", ".join(f"type {['I','II','III','IV','V','VI'][int(t) - 1]} : {int(v)}" for t, v in fitz.items()) or "non renseigné"
        add(f"classe_{c}", f"Profil de la classe {c} ({_name(c)})",
            f"Classe {c} ({_name(c)}, {CLASS_INFO[c]['group']}) : {m} enregistrements ({_p(m, n)} % du jeu de données), "
            f"{d['patient_id'].nunique()} patients. Âge : moyenne {_f(age.mean())} ans, médiane {_f(age.median())} ans, "
            f"minimum {int(age.min())} ans, maximum {int(age.max())} ans. Sexe : {int(sex.get('Femme', 0))} femmes, "
            f"{int(sex.get('Homme', 0))} hommes, {int(sex.get(da.UNKNOWN, 0))} non renseignés. Régions les plus fréquentes : "
            + ", ".join(f"{r} ({int(v)})" for r, v in reg.items()) + f". Phototype de Fitzpatrick : {fitz_txt}. "
            f"Plus grand diamètre (renseigné pour {len(d1)} enregistrements) : médiane {_f(d1.median())} mm, moyenne "
            f"{_f(d1.mean())} mm. Confirmés par biopsie : {bio} ({_p(bio, m)} %). Symptômes : " + " ; ".join(sym) + ".",
            f"{c} {_name(c)} profil âge sexe région symptômes biopsie diamètre phototype")

    # --- âge
    bands = [(0, 29, "moins de 30 ans"), (30, 44, "30 à 44 ans"), (45, 59, "45 à 59 ans"), (60, 74, "60 à 74 ans"), (75, 200, "75 ans et plus")]
    band_txt = []
    for lo, hi, lab in bands:
        d = df[(df["age"] >= lo) & (df["age"] <= hi)]
        vc = d["diagnostic"].value_counts()
        band_txt.append(f"{lab} : {len(d)} enregistrements (" + ", ".join(f"{c} {int(vc.get(c, 0))}" for c in CLASSES) + ")")
    a = df["age"]
    add("age", "Âge des patients",
        f"Le plus jeune patient a {int(a.min())} ans et le plus âgé {int(a.max())} ans. "
        f"Âge (renseigné pour tous les {n} enregistrements) : moyenne {_f(a.mean())} ans, médiane {_f(a.median())} ans, "
        f"écart-type {_f(a.std())} ans, minimum {int(a.min())} ans, maximum {int(a.max())} ans. Répartition par tranche d'âge "
        "et par classe : " + " ; ".join(band_txt) + ".",
        "âge ans tranche jeunes âgés vieux moyenne médiane " + " ".join(CLASSES))

    # --- sexe
    sx = df["gender"].map(lambda v: da.SEX_FR.get(v, da.UNKNOWN))
    tab = pd.crosstab(df["diagnostic"], sx)
    add("sexe", "Sexe des patients",
        f"Sexe : {int((sx == 'Femme').sum())} enregistrements de femmes, {int((sx == 'Homme').sum())} d'hommes et "
        f"{int((sx == da.UNKNOWN).sum())} non renseignés. Par classe : " + " ; ".join(
            f"{c} : {int(tab.loc[c].get('Femme', 0))} femmes, {int(tab.loc[c].get('Homme', 0))} hommes, "
            f"{int(tab.loc[c].get(da.UNKNOWN, 0))} non renseignés" for c in CLASSES) + ".",
        "sexe femmes hommes genre masculin féminin " + " ".join(CLASSES))

    # --- régions
    rg = df["region"].map(lambda v: da.REGION_FR.get(v, v))
    rtab = pd.crosstab(rg, df["diagnostic"])
    order = rg.value_counts()
    add("regions", "Régions anatomiques des lésions",
        f"La région la plus fréquente est {order.index[0]} ({int(order.iloc[0])} enregistrements) et la moins fréquente est "
        f"{order.index[-1]} ({int(order.iloc[-1])}). Régions anatomiques ({len(order)} modalités) : "
        + " ; ".join(f"{r} : {int(v)}" for r, v in order.items()) + ".",
        "région localisation anatomique corps site " + " ".join(order.index))
    for r, v in order.items():
        add(f"region_{r}", f"Région « {r} »",
            f"Région {r} : {int(v)} enregistrements ({_p(int(v), n)} %). Diagnostic le plus fréquent dans cette région : "
            f"{rtab.loc[r].idxmax()}. Diagnostics dans cette région : "
            + ", ".join(f"{c} {int(rtab.loc[r].get(c, 0))}" for c in CLASSES) + ".",
            f"région {r} localisation " + " ".join(CLASSES))

    # --- phototype
    fz = df["fitspatrick"]
    ftab = pd.crosstab(fz.dropna().astype(int), df.loc[fz.notna(), "diagnostic"])
    ftot = ftab.sum(axis=1)
    add("phototype", "Phototype de Fitzpatrick",
        f"Le phototype le plus fréquent est le type {['I','II','III','IV','V','VI'][int(ftot.idxmax()) - 1]} "
        f"({int(ftot.max())} enregistrements). "
        f"Phototype de Fitzpatrick renseigné pour {int(fz.notna().sum())} enregistrements, manquant pour {int(fz.isna().sum())}. "
        + " ; ".join(f"type {['I','II','III','IV','V','VI'][t - 1]} : {int(ftab.loc[t].sum())} enregistrements ("
                     + ", ".join(f"{c} {int(ftab.loc[t].get(c, 0))}" for c in CLASSES) + ")" for t in ftab.index)
        + (". Aucun enregistrement de type VI." if 6 not in ftab.index else "."),
        "phototype fitzpatrick peau couleur type I II III IV V VI")

    # --- diamètres
    for col, lab in (("diameter_1", "Plus grand diamètre"), ("diameter_2", "Diamètre perpendiculaire")):
        s = df[col]
        per = df.groupby("diagnostic")[col].median()
        add(col, f"{lab} de la lésion",
            f"{lab} de la lésion (en mm) renseigné pour {int(s.notna().sum())} enregistrements et manquant pour "
            f"{int(s.isna().sum())}. Médiane {_f(s.median())} mm, moyenne {_f(s.mean())} mm, minimum {_f(s.min())} mm, "
            f"maximum {_f(s.max())} mm. Médiane par classe : " + ", ".join(f"{c} {_f(per[c])} mm" for c in CLASSES) + ".",
            "diamètre taille dimension mm millimètres lésion " + " ".join(CLASSES))

    # --- variables oui/non
    for col in da.BINARY_COLS:
        t = _tri_counts(df[col])
        by = []
        for c in CLASSES:
            tc = _tri_counts(df.loc[df["diagnostic"] == c, col])
            known = tc[da.YES] + tc[da.NO]
            by.append(f"{c} {tc[da.YES]}/{known} ({_p(tc[da.YES], known)} %)")
        add(f"bin_{col}", f"{da.BINARY_LABELS[col]}",
            f"Variable « {da.BINARY_LABELS[col]} », définie comme : {da.COLUMN_FR[col].lower()}. Réponses (en enregistrements) : "
            f"{t[da.YES]} oui, {t[da.NO]} non, {t[da.UNKNOWN]} non renseignés. Proportion de « oui » parmi les enregistrements "
            f"renseignés, par classe : " + ", ".join(by) + ".",
            f"{col} {da.BINARY_LABELS[col]} oui non proportion " + " ".join(CLASSES))

    # --- biopsie, origines
    bt = pd.crosstab(df["diagnostic"], df["biopsed"])
    add("biopsie", "Confirmation par biopsie",
        f"{int(df['biopsed'].sum())} enregistrements sur {n} ont un diagnostic confirmé par biopsie. Par classe (confirmés / total) : "
        + ", ".join(f"{c} {int(bt.loc[c].get(True, 0))}/{int(bt.loc[c].sum())}" for c in CLASSES) + ".",
        "biopsie confirmé histologie " + " ".join(CLASSES))
    for col, lab in (("background_father", "Origine du père"), ("background_mother", "Origine de la mère")):
        vc = df[col].fillna("non renseigné").value_counts().head(6)
        add(col, lab, f"{lab} (6 modalités les plus fréquentes) : " + ", ".join(f"{k} {int(v)}" for k, v in vc.items()) + ".",
            "origine ascendance père mère pays famille")

    # --- qualité
    q = da.quality()
    mb = q["missing_block"]
    miss = sorted(q["missing_by_column"], key=lambda r: -(r["missing"] + r["unk"]))
    add("manquants", "Valeurs manquantes",
        f"Le jeu de données contient {k['missing_cells']} cellules vides et {k['unk_cells']} cellules saisies « UNK » sur "
        f"{k['total_cells']} cellules. {mb['rows']} enregistrements ({_f(mb['percent'])} %) n'ont aucune des informations "
        f"cliniques du questionnaire (même bloc de colonnes vide). Colonnes les plus incomplètes : "
        + ", ".join(f"{r['column']} ({r['missing']} vides, {r['unk']} UNK)" for r in miss[:6]) + ".",
        "valeurs manquantes vides inconnues UNK qualité incomplet complétude")
    dup = q["duplicates"]
    per = q["records_per_patient"]
    multi = sum(r["patients"] for r in per if r["images"] > 1)
    add("doublons", "Doublons et images par patient",
        f"Lignes entièrement dupliquées : {dup['duplicate_full_rows']}. Identifiants d'image dupliqués : {dup['duplicate_img_id_rows']}. "
        f"Groupes d'images identiques octet par octet : {dup['byte_identical_image_groups']} ({dup['byte_identical_image_files']} fichiers). "
        f"{multi} patients ont plusieurs enregistrements. Nombre d'enregistrements par patient : " + ", ".join(f"{r['patients']} patients avec {r['images']} enregistrement(s)" for r in per) + ".",
        "doublons duplicats identiques images par patient plusieurs")

    # --- structure (une fiche par colonne)
    for r in da.structure()["rows"]:
        add(f"col_{r['column']}", f"Colonne {r['column']}",
            f"Colonne « {r['column']} » : {r['description']}. Rôle : {r['role']}. Type : {r['type']}. Valeurs distinctes : "
            f"{r['unique_values']}. Cellules vides : {r['missing']}, saisies « UNK » : {r['unk']}, complétude {_f(r['complete_percent'])} %.",
            f"colonne variable {r['column']} {r['description']} type rôle")

    # --- découpage
    sp = o["split"]
    add("decoupage", "Découpage entraînement / validation / test",
        "Découpage au niveau du patient (aucun patient dans deux parties) : " + " ; ".join(
            f"{p['name']} : {p['records']} enregistrements ({_f(p['percent'])} %), {p['patients']} patients" for p in sp["parts"])
        + ". Par classe (entraînement / validation / test) : " + ", ".join(
            f"{c['code']} {c['train']}/{c['validation']}/{c['test']}" for c in cd["classes"])
        + ". La partie test est seulement dénombrée ; ses données ne sont pas analysées par cette application.",
        "découpage split entraînement validation test partition répartition")
    return docs


# ------------------------------------------------------------------------------ retrieval
def _norm(x: str) -> str:
    x = x.lower().replace("æ", "ae").replace("œ", "oe")
    return "".join(ch for ch in unicodedata.normalize("NFD", x) if unicodedata.category(ch) != "Mn")


SYNONYMS = {}
for _c in CLASSES:
    for _w in _norm(CLASS_INFO[_c]["name"]).replace("(", " ").replace(")", " ").split():
        if len(_w) > 5:
            SYNONYMS.setdefault(_w, set()).add(_c.lower())
SYNONYMS.update({"melanome": {"mel"}, "melanomes": {"mel"}, "naevus": {"nev"}, "nevus": {"nev"}, "grain": {"nev"},
                 "basocellulaire": {"bcc"}, "epidermoide": {"scc"}, "actinique": {"ack"}, "seborrheique": {"sek"},
                 "femmes": {"sexe"}, "hommes": {"sexe"}, "vieux": {"age"}, "ages": {"age"}, "jeunes": {"age"}})


def _expand(q: str) -> str:
    words = re.findall(r"[a-z0-9]+", _norm(q))
    extra = [s for w in words for s in SYNONYMS.get(w, ())]
    return " ".join(words + extra)


@lru_cache(maxsize=1)
def _index():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion

    docs = corpus()
    texts = [_expand(f"{d['title']} {d['title']} {d['keywords']} {d['text']}") for d in docs]
    vec = FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))])
    mat = vec.fit_transform(texts)
    return vec, mat


# Keyword routing (normalised question -> fact sheets), added to the TF-IDF score.
ROUTES = [
    (r"\b(fum\w*|tabac\w*|cigarette\w*)", ["bin_smoke"]), (r"\b(alcool\w*|boiv\w*|boit)", ["bin_drink"]),
    (r"\bpesticide", ["bin_pesticide"]), (r"\beau\b|courante", ["bin_has_piped_water"]),
    (r"egout|assainissement", ["bin_has_sewage_system"]), (r"demang|prurit|gratte", ["bin_itch"]),
    (r"grandi|croissance|grossi", ["bin_grew"]), (r"douleur|douloureu|\bmal\b", ["bin_hurt"]),
    (r"modifi|change", ["bin_changed"]), (r"saign", ["bin_bleed"]), (r"sureleve|relief|elevation", ["bin_elevation"]),
    (r"antecedent\w*.{0,30}cutane|cancer de la peau", ["bin_skin_cancer_history"]),
    (r"antecedent", ["bin_cancer_history", "bin_skin_cancer_history"]),
    (r"\bregion|localisation|\bsiege|endroit|\bcorps\b", ["regions"]), (r"\bage\b|\bages\b|\bans\b|jeune|vieu|tranche", ["age"]),
    (r"\bsexe|femme|homme|genre|masculin|feminin", ["sexe"]), (r"phototype|fitzpatrick|\bpeau\b", ["phototype"]),
    (r"diametre|taille de|dimension|\bmm\b|millimetre", ["diameter_1", "diameter_2"]), (r"biops|histolog", ["biopsie"]),
    (r"manquant|\bvide|\bunk\b|incomplet|completude|renseign", ["manquants"]), (r"doublon|duplique|identique|par patient", ["doublons"]),
    (r"decoup|split|partition|validation|entrainement|\btest\b", ["decoupage"]), (r"origine|\bpere\b|\bmere\b|ascendance", ["background_father", "background_mother"]),
    (r"\bclasses?\b|diagnostic|repartition|desequilibr|frequen|rare", ["classes"]),
    (r"signifi|veut dire|abreviation|definition|benin|malin", ["classes_definition"]),
    (r"combien.{0,20}(patients|images|enregistrements|lesions)|taille du jeu|\btotal\b", ["apercu"]),
]
ROUTE_BOOST = 0.25


def retrieve(question: str, k: int = TOP_K) -> List[Dict[str, Any]]:
    vec, mat = _index()
    q = vec.transform([_expand(question)])
    scores = (mat @ q.T).toarray().ravel()
    ids = [d["id"] for d in corpus()]
    nq = _norm(question)
    for pattern, targets in ROUTES:
        if re.search(pattern, nq):
            for t in targets:
                if t in ids:
                    scores[ids.index(t)] += ROUTE_BOOST
    for c in CLASSES:  # class code or class name in the question -> its profile sheet
        if re.search(rf"\b{c.lower()}\b", nq) or any(c.lower() in SYNONYMS.get(w, ()) for w in re.findall(r"[a-z0-9]+", nq)):
            scores[ids.index(f"classe_{c}")] += ROUTE_BOOST
    for i, d in enumerate(corpus()):  # a named region -> its sheet
        if d["id"].startswith("region_") and _norm(d["id"][7:]) in nq:
            scores[i] += ROUTE_BOOST
    order = np.argsort(-scores)[:k]
    docs = corpus()
    return [{**docs[i], "score": float(scores[i])} for i in order]


# ------------------------------------------------------------------------------ verification
def _numbers(text: str) -> List[float]:
    t = re.sub(r"\[\d+\]", " ", text)
    t = re.sub(r"(?<=\d)[   ](?=\d{3}\b)", "", t)  # "2 298" -> "2298"
    return [float(x.replace(",", ".")) for x in re.findall(r"(?<![\w.,])\d+(?:[.,]\d+)?", t)]


def _allowed(context: str) -> List[float]:
    vals = set(_numbers(context))
    out = set(vals)
    for v in vals:  # the answer may round a context value (36,77 -> 36,8 or 37)
        out.add(round(v, 1))
        out.add(float(round(v)))
    return sorted(out)


_NUM_RE = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?")
_NEG = re.compile(r"\b(non|ne|n|pas|aucun|aucune|sans)\b")


def _flat(text: str) -> str:
    t = re.sub(r"\[\d+\]", " ", text)
    t = re.sub(r"(?<=\d)[   ](?=\d{3}\b)", "", t)
    return _norm(t)


_CODE_RE = re.compile(r"\b(ack|bcc|mel|nev|sek|scc)\b")


def _classes_in(text_norm: str) -> set:
    found = {c.upper() for c in _CODE_RE.findall(text_norm)}
    for w in re.findall(r"[a-z]+", text_norm):
        found |= {c.upper() for c in SYNONYMS.get(w, ()) if c.upper() in CLASSES}
    return found


def _windows(text: str, doc_class: Optional[str] = None, before: int = 6, after: int = 4):
    """(value, words before, words after, class it is attached to, followed by %) for every number (accents removed).

    The class of a source number is the class of its fact sheet (classe_X) or else the nearest class code before it
    in the same sentence; for an answer number it is the set of classes named in the same sentence."""
    t = _flat(text)
    out = []
    for m in _NUM_RE.finditer(t):
        b = re.findall(r"[a-z]+", t[:m.start()])[-before:]
        a = re.findall(r"[a-z]+", t[m.end():])[:after]
        sent_start = max(t.rfind(". ", 0, m.start()), t.rfind("; ", 0, m.start()), -1) + 1
        codes = _CODE_RE.findall(t[sent_start:m.start()])
        cls = doc_class or (codes[-1].upper() if codes else None)
        pct = bool(re.match(r"\s*%", t[m.end():]))
        out.append((float(m.group().replace(",", ".")), b, a, cls, pct))
    return out


def _same(v: float, w: float) -> bool:
    return abs(v - w) < 1e-9 or abs(round(w, 1) - v) < 1e-9 or abs(float(round(w)) - v) < 1e-9


def _consistent(a_before, a_after, s_before, s_after) -> bool:
    """Does the answer describe the number the way the source labels it? (oui/non/non renseignés, femmes/hommes, patients)"""
    near = " ".join(a_before[-4:] + a_after[:4])
    lab = " ".join(s_after[:2])
    if lab.startswith("non renseign"):
        if not re.search(r"renseign|inconnu|manqu|absent|vide|sans reponse", near):
            return False
    elif lab.startswith("non"):
        if not _NEG.search(near):
            return False
    elif lab.startswith("oui"):
        if _NEG.search(near):
            return False
    if s_after[:1] == ["femmes"] and "femme" not in near:
        return False
    if s_after[:1] == ["hommes"] and "homme" not in near:
        return False
    if re.search(r"\bpatients?\b", near) and "patient" not in " ".join(s_after[:2] + s_before[-3:]):
        return False
    return True


def check_answer(answer: str, sources: List[Dict[str, Any]], question: str) -> Dict[str, Any]:
    context = " ".join(s["text"] for s in sources) + " " + question
    low = f" {answer.lower()} "
    allowed = _allowed(context)
    bad_nums = sorted({n for n in _numbers(answer) if not any(abs(n - a) < 1e-9 for a in allowed)})
    ctx_codes = set(re.findall(r"\b(ACK|BCC|MEL|NEV|SEK|SCC)\b", context))
    bad_codes = sorted(set(re.findall(r"\b(ACK|BCC|MEL|NEV|SEK|SCC)\b", answer)) - ctx_codes)
    forbidden = [w for w in FORBIDDEN if w in low]
    english = sum(low.count(w) for w in ENGLISH)
    src_w = [w for s in sources for w in _windows(s["text"], s["id"][7:] if s["id"].startswith("classe_") else None)]
    q_vals = set(_numbers(question))
    mislabelled = []
    for sent in re.split(r"(?<=[.!?])\s+", re.sub(r"\[\d+\]", " ", answer)):
        a_cls = _classes_in(_flat(sent))  # classes named in the same sentence of the answer
        for v, b, a, _, pct in _windows(sent):
            if v in q_vals:
                continue
            occ = [(sb, sa, sc_, sp) for sv, sb, sa, sc_, sp in src_w if _same(v, sv)]
            ok = any(_consistent(b, a, sb, sa) and (not a_cls or sc_ is None or sc_ in a_cls) and (sp or not pct)
                     for sb, sa, sc_, sp in occ)
            if occ and not ok:
                mislabelled.append(f"{_f(v, 2)} ({' '.join(b[-3:] + a[:3])})")
    # official class names: "BCC (Bacille de Koch)" or "Bacille de Koch (BCC)" are rejected
    for code, inside in re.findall(r"\b(ACK|BCC|MEL|NEV|SEK|SCC)\b\s*\(([^)]*)\)", answer):
        official = _norm(CLASS_INFO[code]["name"].split(" (")[0])
        if _norm(inside.split(",")[0].split(" (")[0].strip()) not in official and not re.fullmatch(r"[\d\s,.%]+", inside):
            bad_codes.append(f"{code} ({inside})")
    for name, code in re.findall(r"([A-Za-zÀ-ÿ' -]{3,40})\(\s*(ACK|BCC|MEL|NEV|SEK|SCC)\s*\)", answer):
        official = _norm(CLASS_INFO[code]["name"].split(" (")[0])
        words = _norm(name).split()
        tail = " ".join(words[-len(official.split()):])
        if tail and tail not in official:
            bad_codes.append(f"{name.strip()} ({code})")
    # a negative claim ("il n'y a pas…", "aucun…") without any number cannot be checked against the sources
    unverifiable_negative = not _numbers(answer) and bool(re.search(r"\b(n'y a pas|n'y a aucun|aucun|aucune|jamais)\b", answer.lower()))
    checks = {"numbers_from_sources_only": not bad_nums, "numbers_with_the_right_meaning": not mislabelled,
              "no_unverifiable_negative_claim": not unverifiable_negative,
              "class_codes_from_sources_only": not bad_codes,
              "no_forbidden_content": not forbidden, "french": english < 2, "length_ok": 10 <= len(answer) <= 1500}
    return {"passed": all(checks.values()), "checks": checks,
            "details": {"unexpected_numbers": bad_nums, "mislabelled_numbers": mislabelled, "unexpected_classes": bad_codes,
                        "forbidden": forbidden}}


# ------------------------------------------------------------------------------ chat
SYSTEM_PROMPT = (
    "Tu es l'assistant de la page « Analyse des données » d'un prototype de recherche. Tu réponds à un médecin sur le "
    "jeu de données dermatologique PAD-UFES-20. Règles strictes : réponds en français, en 1 à 4 phrases courtes ; "
    "utilise UNIQUEMENT les extraits fournis ; recopie les nombres exactement comme dans les extraits ; les nombres comptent des enregistrements (images), pas des patients, sauf si l'extrait dit « patients » ; distingue bien « oui », « non » et « non renseignés » ; cite l'extrait "
    "utilisé entre crochets, par exemple [1] ; n'invente rien ; ne donne aucun conseil médical ni diagnostic ; ne parle "
    f"pas de modèles d'intelligence artificielle. Si la réponse n'est pas dans les extraits, réponds exactement : « {NOT_FOUND} »"
)


class ChatError(ValueError):
    pass


def _ask(messages: List[Dict[str, str]], seed: int) -> str:
    body = json.dumps({"model": sc.OLLAMA_MODEL, "stream": False, "messages": messages,
                       "options": {"temperature": 0 if seed == 42 else 0.3, "seed": seed, "num_predict": 300,
                                   "num_ctx": 4096}}).encode("utf-8")
    req = urllib.request.Request(sc.OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    with sc._llm_lock, urllib.request.urlopen(req, timeout=sc.OLLAMA_TIMEOUT_S) as r:
        return json.loads(r.read().decode("utf-8"))["message"]["content"].strip()


def _clean(text: str) -> str:
    text = text.replace("**", "").strip()
    text = re.sub(r"^\s*(r[ée]ponse|voici[^:]{0,60})\s*:\s*", "", text, flags=re.I)
    return " ".join(ln.strip() for ln in text.splitlines() if ln.strip())


def _public(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{"n": i + 1, "id": s["id"], "title": s["title"], "text": s["text"], "score": round(s["score"], 3)}
            for i, s in enumerate(sources)]


def answer(question: str, history: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
    question = (question or "").strip()
    if not question:
        raise ChatError("La question est vide.")
    if len(question) > MAX_QUESTION:
        raise ChatError(f"La question dépasse {MAX_QUESTION} caractères.")
    nq = _norm(question)
    if re.search(MEDICAL_WORDS, nq):
        return {"answer": OFF_TOPIC_MEDICAL, "source": "hors_sujet", "sources": []}
    if re.search(_norm(MODEL_WORDS), nq):
        return {"answer": OFF_TOPIC_MODEL, "source": "hors_sujet", "sources": []}

    prev = [h for h in (history or [])[-1:] if isinstance(h, dict) and h.get("question")]
    query = " ".join([p["question"] for p in prev] + [question])  # follow-up questions keep the previous topic
    sources = retrieve(query)
    extracts = "\n".join(f"[{i + 1}] {s['title']} : {s['text']}" for i, s in enumerate(sources))
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for p in prev:
        messages += [{"role": "user", "content": p["question"]}, {"role": "assistant", "content": str(p.get("answer", ""))[:600]}]
    messages.append({"role": "user", "content": f"Extraits :\n{extracts}\n\nQuestion : {question}"})

    fallback = {"answer": "Voici les informations les plus pertinentes du jeu de données :", "source": "extraits",
                "sources": _public(sources), "model": sc.OLLAMA_MODEL}
    rejected = []
    for seed in (42, 43):
        try:
            text = _clean(_ask(messages, seed))
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as exc:
            return {**fallback, "reason": f"Modèle de langage local indisponible ({exc.__class__.__name__})."}
        if _norm(NOT_FOUND)[:40] in _norm(text):
            return {"answer": NOT_FOUND, "source": "llm", "sources": _public(sources), "model": sc.OLLAMA_MODEL,
                    "verification": {"passed": True, "checks": {}, "details": {}}}
        verdict = check_answer(text, sources, question)
        if verdict["passed"]:
            return {"answer": text, "source": "llm", "sources": _public(sources), "model": sc.OLLAMA_MODEL,
                    "verification": verdict, "attempts": len(rejected) + 1}
        rejected.append({"text": text, "verification": verdict})
    failed = sorted({k for r in rejected for k, ok in r["verification"]["checks"].items() if not ok})
    return {**fallback, "rejected": rejected,
            "reason": "La réponse rédigée n'a pas passé la vérification automatique (" + ", ".join(failed) + ")."}
