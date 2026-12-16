"""Top-k retrieval: metadata filtering, query rewriting, hybrid scoring and reranking.

Pipeline for one question:
  1. Rewrite: synonym expansion + decomposition into sub-queries (plus optional LLM rewrites).
  2. Retrieve: BM25 per query over the (filtered) chunks.
  3. Fuse: Reciprocal Rank Fusion across the query variants. This is what lets a question that
     touches several policies pull a chunk from each one.
  4. Rerank: blend fused rank with IDF-weighted term coverage, title/section match and phrase match.
  5. Diversify: cap chunks per document so one long policy cannot crowd out the others.

Everything is dependency-free so it runs anywhere. To use dense embeddings or a cross-encoder,
replace `BM25Index.scores` / `Retriever._rerank` and keep the same return types.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .corpus import Chunk

# --------------------------------------------------------------------------- text utils

STOPWORDS = set(
    """a an the and or but if of to in on at by for with from as is are was were be been being am i me my
    we our you your it its this that these those what which who whom how when where why do does did can
    could will would should shall may might must have has had not no so than then there their they them
    also please just about into over under up out off any some many much more most other such only own
    same too very s t get got need want like policy policies company employee employees next last soon
    today tomorrow currently now rule rules know tell explain info information details another able allowed possible us take each both keep left""".split()
)

NUMBER_WORDS = set("zero one two three four five six seven eight nine ten eleven twelve twenty thirty".split())

_TOKEN = re.compile(r"\$?[a-z0-9]+(?:\.[0-9]+)?")


def stem(word: str) -> str:
    """Very light stemmer; good enough for policy prose and fully deterministic."""
    if word.isdigit() or word.startswith("$"):
        return word
    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"
    else:
        for suf in ("ations", "ation", "ments", "ment", "ings", "ing", "ed", "es", "s"):
            if word.endswith(suf) and len(word) - len(suf) >= 3:
                word = word[: -len(suf)]
                break
    if len(word) >= 4 and word.endswith("e"):
        word = word[:-1]
    return word


def raw_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if len(t) > 1 or t.isdigit()]


def tokenize(text: str) -> list[str]:
    """Stemmed tokens including stopwords' removal (used for indexing and matching)."""
    return [stem(t) for t in raw_tokens(text) if t not in STOPWORDS]


# ------------------------------------------------------------------- query rewriting

# Domain synonyms: employee vocabulary -> the manual's vocabulary. Keys and values are plain words.
# Only map words to terms the manual really uses; mapping an unknown concept onto an unrelated
# section would hide out-of-corpus questions from the coverage gate.
_SYNONYMS_RAW = {
    "wfh": "remote work home hybrid", "telework": "remote work", "telecommute": "remote work",
    "remotely": "remote work",
    "abroad": "country state location different", "overseas": "country state location different",
    "foreign": "country state location different", "international": "country state location different",
    "relocate": "location address state", "relocation": "location address state", "move": "location address",
    "vacation": "pto time off", "pto": "paid time off vacation",
    "sick": "illness leave", "ill": "illness leave", "illness": "sick leave",
    "maternity": "parental leave birth adoption child", "paternity": "parental leave birth adoption child",
    "newborn": "parental leave birth child", "baby": "parental leave birth child",
    "expecting": "parental leave birth child", "pregnant": "parental leave birth child",
    "pregnancy": "parental leave birth child", "birth": "parental leave child", "adopt": "adoption parental leave child",
    "equipment": "laptop monitor keyboard standard", "laptop": "equipment device", "computer": "laptop device equipment",
    "phone": "personal device mobile", "mobile": "personal device phone", "byod": "personal device mobile",
    "reimburse": "reimburse expense", "reimbursement": "reimburse expense", "refund": "reimburse expense",
    "cover": "reimburse expense", "covered": "reimburse expense",
    "internet": "internet utilities home", "wifi": "internet utilities home", "broadband": "internet utilities home",
    "401k": "401 retirement match", "pension": "retirement 401", "retirement": "401 match plan",
    "healthcare": "health care insurance", "benefit": "coverage enrollment", "benefits": "coverage enrollment", "medical": "health insurance",
    "fired": "termination separation discipline", "terminated": "termination separation discipline",
    "quit": "separation resigned", "resign": "separation resigned", "resignation": "separation resigned",
    "laid": "separation", "leaving": "separation",
    "flight": "airfare travel", "flights": "airfare travel", "fly": "airfare travel", "flying": "airfare travel",
    "hotel": "lodging travel", "uber": "rideshare ground transportation", "lyft": "rideshare ground transportation",
    "taxi": "rideshare ground transportation", "meal": "meals travel", "food": "meals travel",
    "dinner": "meals travel", "lunch": "meals travel",
    "funeral": "bereavement", "death": "bereavement", "died": "bereavement",
    "probation": "introductory period", "probationary": "introductory period",
    "chatgpt": "ai public tools unapproved", "ai": "public tools unapproved", "llm": "ai public tools unapproved",
    "complaint": "report concern ethics line", "whistleblower": "report concern ethics line",
    "mentor": "buddy peer", "approvals": "approval approve", "approval": "approve approved",
    "approve": "approval approved",
    # country names -> the manual's "different state or country"
    **{c: "country state location different" for c in (
        "portugal", "spain", "france", "germany", "italy", "india", "mexico", "canada", "uk", "england",
        "japan", "china", "brazil", "ireland", "europe", "australia", "texas", "california", "florida")},
}
SYNONYMS = {stem(k): [stem(w) for w in v.split() if w not in STOPWORDS] for k, v in _SYNONYMS_RAW.items()}


def term_alternatives(raw_word: str) -> frozenset[str]:
    """All stems that count as a match for a raw query word (itself + synonyms)."""
    s = stem(raw_word)
    return frozenset({s, *SYNONYMS.get(s, [])})


def content_words(text: str) -> list[str]:
    """Raw, de-duplicated, stopword-free words of a query, in order."""
    seen, out = set(), []
    for w in raw_tokens(text):
        if w in STOPWORDS or stem(w) in seen:
            continue
        seen.add(stem(w))
        out.append(w)
    return out


def expanded_tokens(query: str) -> list[str]:
    """Stems of the query plus synonym expansions, used as the BM25 query."""
    out: list[str] = []
    for w in content_words(query):
        out.extend(sorted(term_alternatives(w)))
    return out


_SPLIT = re.compile(
    r"[?.!;]\s*"
    r"|,\s*(?:and\s+|or\s+)?"
    r"|\s+and\s+(?=(?:can|will|do|does|what|how|am|is|are|should|could|would|i)\b)",
    re.IGNORECASE,
)


def decompose(question: str) -> list[str]:
    """Split a compound question into focused sub-queries (clauses with >= 1 content word)."""
    parts = [p.strip() for p in _SPLIT.split(question) if p and p.strip()]
    out = []
    for p in parts:
        if len(content_words(p)) >= 1 and p.lower() != question.strip().lower() and p not in out:
            out.append(p)
    return out


# ------------------------------------------------------------------------------ index


@dataclass(frozen=True)
class Filters:
    """Metadata filters applied *before* scoring. None means 'no constraint'."""
    categories: Optional[frozenset[str]] = None     # e.g. {"Time off"}
    doc_ids: Optional[frozenset[str]] = None        # e.g. {"HRM-03", "HRM-08"}

    def allows(self, c: Chunk) -> bool:
        if self.categories and c.category.lower() not in {d.lower() for d in self.categories}:
            return False
        if self.doc_ids and c.doc_id.upper() not in {d.upper() for d in self.doc_ids}:
            return False
        return True


@dataclass
class QueryTerm:
    raw: str
    alts: frozenset[str]
    weight: float
    known: bool = True      # False when neither the word nor any synonym occurs in the corpus


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.tokens = [tokenize(f"{c.title} {c.section} {c.text}") for c in chunks]
        self.tf = [Counter(t) for t in self.tokens]
        self.len = [len(t) for t in self.tokens]
        self.avg_len = sum(self.len) / max(1, len(self.len))
        df: Counter = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        self.max_idf = math.log(1 + (n + 0.5) / 0.5)
        self.vocab_sets = [set(t) for t in self.tokens]

    def scores(self, query_tokens: Iterable[str], allowed: list[int]) -> dict[int, float]:
        qt = Counter(query_tokens)
        out: dict[int, float] = {}
        for i in allowed:
            s = 0.0
            for w, qf in qt.items():
                f = self.tf[i].get(w, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg_len)
                s += self.idf[w] * f * (self.k1 + 1) / denom
            if s > 0:
                out[i] = s
        return out

    def query_terms(self, query: str) -> list[QueryTerm]:
        """IDF-weighted query terms. Words with no known alternative get the max weight, so
        vocabulary the corpus has never seen lowers answerability (the out-of-corpus signal)."""
        terms = []
        for w in content_words(query):
            alts = term_alternatives(w)
            known = [self.idf[a] for a in alts if a in self.idf]
            weight = max(known) if known else self.max_idf
            terms.append(QueryTerm(w, alts, weight, bool(known)))
        return terms

    @staticmethod
    def coverage(terms: list[QueryTerm], token_set: set[str]) -> float:
        total = sum(t.weight for t in terms)
        if total == 0:
            return 0.0
        return sum(t.weight for t in terms if t.alts & token_set) / total


# --------------------------------------------------------------------------- retrieval


@dataclass
class Hit:
    chunk: Chunk
    score: float            # final reranked score (0..~1)
    rrf: float              # fused rank score
    coverage: float         # IDF-weighted query-term coverage of this chunk
    matched_queries: int    # how many query variants retrieved this chunk
    idx: int = -1           # position in the corpus
    guaranteed: bool = False  # kept because it is the best evidence for one sub-question


@dataclass
class RetrievalResult:
    question: str
    queries: list[str]
    hits: list[Hit]
    coverage: float                 # union coverage of the question by the returned chunks
    uncovered_terms: list[str]      # question words no returned chunk mentions (even via synonyms)
    filters: Optional[Filters] = None

    @property
    def chunks(self) -> list[Chunk]:
        return [h.chunk for h in self.hits]


class Retriever:
    # rerank weights: fused rank, whole-question coverage, best sub-question coverage, title/section match, phrase match
    weights = (0.40, 0.15, 0.25, 0.12, 0.08)

    def __init__(self, chunks: list[Chunk], rrf_k: int = 20, per_query_depth: int = 10, max_per_doc: int = 3, max_k: int = 12):
        self.index = BM25Index(chunks)
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.depth = per_query_depth
        self.max_per_doc = max_per_doc
        self.max_k = max_k

    def retrieve(
        self,
        question: str,
        k: int = 6,
        filters: Optional[Filters] = None,
        extra_queries: Iterable[str] = (),
    ) -> RetrievalResult:
        allowed = [i for i, c in enumerate(self.chunks) if filters is None or filters.allows(c)]
        sub = decompose(question)
        queries = [question, *sub, *extra_queries]
        queries = list(dict.fromkeys(q for q in queries if q.strip()))
        # Adaptive top-k: a compound question with N parts needs room for evidence for each part,
        # so k grows with the number of sub-questions (capped to keep the prompt small).
        k = min(max(k, 2 * len(sub)), self.max_k)

        # BM25 per query variant, then Reciprocal Rank Fusion.
        rrf: dict[int, float] = defaultdict(float)
        seen_in: dict[int, int] = defaultdict(int)
        per_query: dict[str, list[tuple[int, float]]] = {}
        for q in queries:
            ranked = sorted(self.index.scores(expanded_tokens(q), allowed).items(), key=lambda kv: -kv[1])
            per_query[q] = ranked
            for rank, (i, _) in enumerate(ranked[: self.depth]):
                rrf[i] += 1.0 / (self.rrf_k + rank + 1)
                seen_in[i] += 1

        # Sub-question quota: generic words shared by several clauses ("new", "start", "days") can let
        # one part of a compound question crowd out another part's evidence. So the best chunk (and close
        # runners-up) for each clause is reserved before the remaining slots are filled by score.
        must: list[int] = []
        if len(sub) >= 2:
            for q in sub:
                vt = [t for t in self.index.query_terms(q) if t.known]
                ranked = per_query.get(q) or []
                if not vt or not ranked:
                    continue
                for rank, (i, sc) in enumerate(ranked[:3]):
                    if rank > 0 and sc < 0.6 * ranked[0][1]:
                        break
                    if BM25Index.coverage(vt, self.index.vocab_sets[i]) >= (0.25 if rank == 0 else 0.3) and i not in must:
                        must.append(i)
            k = min(max(k, len(must)), self.max_k)

        terms = self.index.query_terms(question)
        hits = self._rerank(question, terms, queries, rrf, seen_in)
        for h in hits:
            h.guaranteed = h.idx in must
        hits = self._diversify(hits, k)
        # Drop weak tail hits. Simple questions use a strict cutoff; compound questions keep breadth.
        # Reserved (per-sub-question) evidence is never dropped.
        if hits:
            rel = 0.6 if len(sub) < 2 else 0.4
            hits = [h for h in hits if h.guaranteed or h.score >= rel * hits[0].score]

        union: set[str] = set()
        for h in hits:
            union |= self.index.vocab_sets[self.chunks.index(h.chunk)]
        coverage = BM25Index.coverage(terms, union) if hits else 0.0
        uncovered = [t.raw for t in terms if not (t.alts & union) and not t.raw.isdigit() and t.raw not in NUMBER_WORDS]
        return RetrievalResult(question, queries, hits, coverage, uncovered, filters)

    # ------------------------------------------------------------------ internals

    def _rerank(
        self,
        question: str,
        terms: list[QueryTerm],
        queries: list[str],
        rrf: dict[int, float],
        seen_in: dict[int, int],
    ) -> list[Hit]:
        """Blend of: fused rank, whole-question coverage, best *sub-question* coverage (a chunk that
        fully answers one part of a compound question should rank high even if it matches little of
        the rest), title/section match, and phrase match."""
        if not rrf:
            return []
        top = max(rrf.values())
        # Words the corpus has never seen say nothing about *which* chunk is best (they are handled by
        # the out-of-corpus gate), so they must not drag every chunk's score down equally.
        terms = [t for t in terms if t.known] or terms
        q_stems = [stem(w) for w in raw_tokens(question) if w not in STOPWORDS]
        q_bigrams = set(zip(q_stems, q_stems[1:]))
        variants = []
        for q in queries:
            vt = [t for t in self.index.query_terms(q) if t.known]
            if vt:
                variants.append((vt, min(1.0, len(vt) / 3)))   # tiny clauses count for less
        hits = []
        for i, r in rrf.items():
            c = self.chunks[i]
            toks = self.index.tokens[i]
            vocab = self.index.vocab_sets[i]
            cov = BM25Index.coverage(terms, vocab)
            best_part = max((BM25Index.coverage(vt, vocab) * conf for vt, conf in variants), default=0.0)
            head = set(tokenize(f"{c.title} {c.section}"))
            head_hit = BM25Index.coverage(terms, head)
            bigrams = set(zip(toks, toks[1:]))
            phrase = min(1.0, len(q_bigrams & bigrams) / 2)
            w = self.weights
            score = w[0] * (r / top) + w[1] * cov + w[2] * best_part + w[3] * head_hit + w[4] * phrase
            hits.append(Hit(c, score, r, cov, seen_in[i], i))
        return sorted(hits, key=lambda h: -h.score)

    def _diversify(self, hits: list[Hit], k: int) -> list[Hit]:
        per_doc: Counter = Counter()
        chosen = [h for h in hits if h.guaranteed]
        for h in chosen:
            per_doc[h.chunk.doc_id] += 1
        rest = []
        for h in hits:
            if h.guaranteed:
                continue
            if per_doc[h.chunk.doc_id] < self.max_per_doc and len(chosen) < k:
                chosen.append(h)
                per_doc[h.chunk.doc_id] += 1
            else:
                rest.append(h)
        for h in rest:
            if len(chosen) >= k:
                break
            chosen.append(h)
        return sorted(chosen, key=lambda h: -h.score)
