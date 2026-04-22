"""
engine.py — Youth Activity Recommender Engine v3.3
═══════════════════════════════════════════════════
Fixes applied on top of v3.2:
  A  Governorate normalizer extended: Qalyubia, Monufia, Sharqia, Asyut,
     Outside Egypt — all variants present in the actual dataset.
  B  _INTEREST_AFFINITY fully rebuilt to map dataset Interest vocab
     (18 categories) → actual dataset Activity labels (17 activities).
  C  resolve_interest_category now prefers exact matches from dataset vocab
     before falling back to substring passes.
  D  get_engine() no longer calls load_and_train() twice (double-load bug).
  E  Activity label stripping: leading/trailing spaces in raw data handled
     consistently (e.g. ' Parliament Simulation' → 'parliament simulation').
  F  MinMaxScaler clipping: age values outside training range clamped so
     transform() never raises.
  G  _build_batch_vectors handles edge-case where 'Age' col is absent from
     feature matrix (pure one-hot fallback).
"""
from __future__ import annotations

import json
import re
import textwrap
import threading
from dataclasses import dataclass, field

import faiss
import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

try:
    import ollama
    _OLLAMA_OK = True
except ImportError:
    _OLLAMA_OK = False

try:
    from deep_translator import GoogleTranslator
    _TRANS_OK = True
except ImportError:
    _TRANS_OK = False

# ── Pre-compiled regex ────────────────────────────────────────────────────────
_JSON_RE   = re.compile(r'\{(?:[^{}]|\{[^{}]*\})*\}', re.DOTALL)
_AGE_RE    = re.compile(r'\b(\d{1,2})\s*(?:years?|yrs?|سنة|سنوات|عام)?\s*(?:old)?\b')
_ARABIC_RE = re.compile(r'[\u0600-\u06FF]')

# FIX A: Extended governorate list to cover all variants found in the dataset
_GOVS_LOWER = [
    "cairo", "alexandria", "giza", "dakahlia", "red sea", "beheira", "fayoum",
    "gharbia", "ismailia", "menofia", "monufia", "minya", "qaliubiya", "qalyubia",
    "new valley", "suez", "aswan", "assiut", "asyut", "beni suef", "port said",
    "damietta", "sharkia", "sharqia", "south sinai", "kafr el sheikh", "matrouh",
    "luxor", "qena", "north sinai", "sohag", "outside egypt",
]

# Canonical display names matched to normalised forms (dataset spellings take priority)
_GOV_CANONICAL: dict[str, str] = {
    "qalyubia":     "Qalyubia",
    "qaliubiya":    "Qalyubia",
    "monufia":      "Monufia",
    "menofia":      "Monufia",
    "sharqia":      "Sharqia",
    "sharkia":      "Sharqia",
    "asyut":        "Asyut",
    "assiut":       "Asyut",
}

# Arabic → English governorate map (UTF-8 restored)
_AR_GOV: dict[str, str] = {
    "القاهرة":       "Cairo",
    "الإسكندرية":    "Alexandria",
    "الجيزة":        "Giza",
    "أسوان":         "Aswan",
    "الأقصر":        "Luxor",
    "السويس":        "Suez",
    "بورسعيد":       "Port Said",
    "دمياط":         "Damietta",
    "الشرقية":       "Sharqia",
    "الغربية":       "Gharbia",
    "المنوفية":      "Monufia",
    "البحيرة":       "Beheira",
    "كفر الشيخ":     "Kafr El Sheikh",
    "الفيوم":        "Fayoum",
    "بني سويف":      "Beni Suef",
    "المنيا":        "Minya",
    "أسيوط":         "Asyut",
    "سوهاج":         "Sohag",
    "قنا":           "Qena",
    "الإسماعيلية":   "Ismailia",
    "الدقهلية":      "Dakahlia",
    "القليوبية":     "Qalyubia",
    "مطروح":         "Matrouh",
    "الوادي الجديد": "New Valley",
    "شمال سيناء":    "North Sinai",
    "جنوب سيناء":    "South Sinai",
    "البحر الأحمر":  "Red Sea",
}

# FIX B: Interest affinity fully rebuilt for actual dataset
# Maps lowercase keywords found in Interest category names → actual Activity labels
_INTEREST_AFFINITY: dict[str, list[str]] = {
    # Aquatic Sports & Swimming
    "aquatic":          ["swimming"],
    "swim":             ["swimming"],
    # Civic Engagement & Political Simulation
    "civic engagement": ["youth parliament simulation", "parliament simulation", "senate simulation"],
    "political":        ["youth parliament simulation", "parliament simulation", "senate simulation"],
    "parliament":       ["youth parliament simulation", "parliament simulation", "senate simulation"],
    "senate":           ["senate simulation"],
    # Civic Leadership & Public Affairs
    "civic leadership": ["youth parliament simulation", "senate simulation", "parliament simulation"],
    "public affairs":   ["youth parliament simulation", "senate simulation"],
    "leadership":       ["youth parliament simulation", "development camps for young youth",
                         "meshwary for soft skills development"],
    # Community Activities & Engagement
    "community":        ["development camps for young youth", "meshwary for soft skills development"],
    # Cycling & Outdoor Adventure
    "cycling":          ["cycling"],
    "outdoor":          ["cycling", "marathon", "scout"],
    "adventure":        ["cycling", "scout"],
    # Fitness & Bodybuilding
    "bodybuilding":     ["strength sports"],
    "fitness":          ["strength sports", "marathon", "swimming"],
    # Fitness & Health Wellness
    "health":           ["swimming", "marathon", "strength sports"],
    "wellness":         ["swimming", "marathon"],
    # Football & Competitive Sports
    "football":         ["capitano masr - football", "team sports"],
    "competitive":      ["team sports", "capitano masr - football"],
    # Martial Arts & Combat Sports
    "martial":          ["karate"],
    "combat":           ["karate", "strength sports"],
    "karate":           ["karate"],
    # Racket Sports (Tennis / Squash / Padel)
    "racket":           ["racket"],
    "tennis":           ["racket"],
    "squash":           ["racket"],
    "padel":            ["racket"],
    # Religious Studies & Spiritual Development
    "religious":        ["religious competitions"],
    "spiritual":        ["religious competitions"],
    # Running & Endurance Sports
    "running":          ["marathon"],
    "endurance":        ["marathon", "cycling"],
    "marathon":         ["marathon"],
    # Scouting & Outdoor Leadership
    "scouting":         ["scout"],
    "scout":            ["scout"],
    # Soft Skills & Personal Development
    "soft skills":      ["meshwary for soft skills development",
                         "tawar w غayar for technical skills development"],
    "personal development": ["meshwary for soft skills development",
                             "development camps for young youth"],
    "meshwary":         ["meshwary for soft skills development"],
    # Strategic Thinking & Board Games
    "strategic":        ["chess"],
    "board games":      ["chess"],
    "chess":            ["chess"],
    # Team Sports & Group Athletics
    "team sports":      ["team sports", "capitano masr - football"],
    "group athletics":  ["team sports", "marathon"],
    "team":             ["team sports"],
    # Technical Skills & Vocational Training
    "technical":        ["tawar w غayar for technical skills development"],
    "vocational":       ["tawar w غayar for technical skills development"],
    "tawar":            ["tawar w غayar for technical skills development"],
    # Youth Development & Leadership Camps
    "youth development": ["development camps for young youth",
                          "meshwary for soft skills development"],
    "camps":            ["development camps for young youth"],
    # Arabic keywords
    "كرة":             ["capitano masr - football", "team sports"],
    "سباحة":           ["swimming"],
    "جري":             ["marathon"],
    "كاراتيه":         ["karate"],
    "شطرنج":           ["chess"],
    "دراجة":           ["cycling"],
    "كشافة":           ["scout"],
}

# LLM system prompt
_LLM_SYSTEM = textwrap.dedent("""
    You extract structured info for a Youth Activity Recommender system.
    Return ONLY valid JSON — no markdown, no extra text.

    Fields:
    - "age":              integer (teen≈16, young≈20, adult≈25, senior≈50)
    - "gender":           "male" | "female" | "unknown"
    - "governorate":      official English name of an Egyptian governorate, or "unknown"
    - "name":             first name if mentioned, else "unknown"
    - "interests":        list of up to 3 lowercase English keywords
                          e.g. ["team sports", "swimming", "leadership"]
    - "interest_category": single string — the user's PRIMARY interest category
                           as it might appear in a dataset column, or "unknown"
                           e.g. "Team Sports & Group Athletics"

    Output format (ONLY this, nothing else):
    {"age":18,"gender":"female","governorate":"Cairo","name":"Sara",
     "interests":["team sports","running"],"interest_category":"Team Sports & Group Athletics"}
""").strip()


# ── Typed return value ─────────────────────────────────────────────────────────
@dataclass
class RecommendResult:
    activities:        list[str]
    llm_narrative:     str
    features:          dict
    language:          str
    structured_reason: str
    scored:            list[tuple[str, float, list[str]]]


class YouthActivityEngine:
    """
    Hybrid recommender for the Youth Activity dataset.
    Features: Age, Gender, Governorate, Interest (all from training data).
    """

    def __init__(self, data_path: str = "activity.xlsx"):
        self.data_path        = data_path
        self._ready           = False
        self.metrics: dict    = {}
        self.train_df         = None
        self.test_df          = None
        self.train_features   = None
        self.feature_cols: list[str]   = []
        self.scaler           = None
        self.index            = None
        self.label_list: list[str]     = []
        self.interest_vocab: list[str] = []
        self._act_profiles: dict[str, dict] = {}
        self._pop_scores:   dict[str, float] = {}
        self._train_activities: np.ndarray | None = None
        self._age_min: float = 8.0
        self._age_max: float = 67.0

    # ─────────────────────────────────────────────────────────────────────────
    def load_and_train(self) -> tuple[bool, str]:
        try:
            df = pd.read_excel(self.data_path, engine="openpyxl")
            df.columns = df.columns.str.strip().str.replace(" ", "_")

            required = ["Age", "Gender", "Governorate", "Activity"]
            df = df.dropna(subset=required).drop_duplicates()

            df["Gender"]      = df["Gender"].astype(str).str.lower().str.strip()
            df["Governorate"] = df["Governorate"].astype(str).str.strip()
            # FIX E: strip leading/trailing spaces from Activity labels
            df["Activity"]    = df["Activity"].astype(str).str.lower().str.strip()

            if "Interest" in df.columns:
                df["Interest"] = (df["Interest"].astype(str).str.strip()
                                  .str.replace(r'\s*&amp;\s*', ' & ', regex=True))
                df = df.dropna(subset=["Interest"])
                has_interest = True
            else:
                df["Interest"] = "unknown"
                has_interest   = False

            # FIX F: store age range for clamping in batch vectors
            self._age_min = float(df["Age"].min())
            self._age_max = float(df["Age"].max())

            self.label_list     = sorted(df["Activity"].unique().tolist())
            self.interest_vocab = sorted(df["Interest"].unique().tolist())

            # Guard stratified split against rare classes
            counts = df["Activity"].value_counts()
            can_stratify = (df["Activity"].nunique() < 50
                            and counts.min() >= 2)
            train, test = train_test_split(
                df, test_size=0.3, random_state=42,
                stratify=df["Activity"] if can_stratify else None,
            )
            self.train_df = train.reset_index(drop=True)
            self.test_df  = test.reset_index(drop=True)

            feats = pd.get_dummies(
                self.train_df[["Age", "Gender", "Governorate", "Interest"]]
            )
            self.scaler = MinMaxScaler()
            feats[["Age"]] = self.scaler.fit_transform(feats[["Age"]])
            self.train_features = feats
            self.feature_cols   = feats.columns.tolist()
            self._col_idx = {col: i for i, col in enumerate(self.feature_cols)}

            self._train_activities = self.train_df["Activity"].to_numpy()

            X = np.ascontiguousarray(feats.values.astype("float32"))
            faiss.normalize_L2(X)
            self.index = faiss.IndexFlatIP(X.shape[1])
            self.index.add(X)

            self._build_activity_profiles()
            self._ready = True
            self._compute_metrics()
            return True, (
                f"✓ {len(df):,} records · {self.index.ntotal:,} vectors "
                f"· {len(self.label_list)} activities "
                f"· {len(self.interest_vocab)} interest categories"
                + (" (Interest column active)" if has_interest else " (no Interest col)")
            )
        except FileNotFoundError:
            self._ready = False
            return False, f"File '{self.data_path}' not found. Running in demo mode."
        except Exception as e:
            self._ready = False
            return False, f"Load error: {e}"

    # ─────────────────────────────────────────────────────────────────────────
    def _build_activity_profiles(self):
        total  = len(self.train_df)
        counts = self.train_df["Activity"].value_counts()
        self._pop_scores = (counts / total).to_dict()

        for act in self.label_list:
            sub = self.train_df[self.train_df["Activity"] == act]
            self._act_profiles[act] = {
                "count":         int(len(sub)),
                "avg_age":       round(float(sub["Age"].mean()), 1),
                "top_gender":    sub["Gender"].mode()[0] if not sub.empty else "unknown",
                "top_govs":      sub["Governorate"].value_counts().head(3).index.tolist(),
                "top_interests": sub["Interest"].value_counts().head(3).index.tolist(),
                "popularity":    round(float(self._pop_scores.get(act, 0)), 4),
            }

    # ─────────────────────────────────────────────────────────────────────────
    # METRICS
    # ─────────────────────────────────────────────────────────────────────────
    def _compute_metrics(self):
        test_rows = self.test_df[["Age", "Gender", "Governorate", "Interest", "Activity"]]
        query_dicts = [
            {"age": r.Age, "gender": r.Gender,
             "governorate": r.Governorate, "interest": r.Interest}
            for r in test_rows.itertuples(index=False)
        ]
        batch_vecs = self._build_batch_vectors(query_dicts)
        faiss.normalize_L2(batch_vecs)
        D, I = self.index.search(batch_vecs, 5)

        labels_u  = sorted(self.test_df["Activity"].unique())
        label_idx = {l: i for i, l in enumerate(labels_u)}

        y_true, y_pred = [], []
        y_true3, y_scores3 = [], []

        for row_i, row in enumerate(test_rows.itertuples(index=False)):
            if row.Activity not in label_idx:
                continue
            preds = self._votes_from_indices(I[row_i], D[row_i], top_k=3)
            y_pred.append(preds[0] if preds else "unknown")
            y_true.append(row.Activity)

            scores = np.zeros(len(labels_u))
            for rank, p in enumerate(preds[:3]):
                if p in label_idx:
                    scores[label_idx[p]] = 3 - rank
            y_true3.append(label_idx[row.Activity])
            y_scores3.append(scores)

        if not y_true:
            return

        acc  = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
        top3 = top_k_accuracy_score(
            y_true3, np.array(y_scores3), k=3,
            labels=list(range(len(labels_u))),
        )
        prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
        rec  = recall_score   (y_true, y_pred, average="macro", zero_division=0)
        f1   = f1_score       (y_true, y_pred, average="macro", zero_division=0)

        per_class = {}
        for act in self.label_list:
            yt = [1 if v == act else 0 for v in y_true]
            yp = [1 if v == act else 0 for v in y_pred]
            per_class[act] = {
                "precision": round(precision_score(yt, yp, zero_division=0), 4),
                "recall":    round(recall_score   (yt, yp, zero_division=0), 4),
                "f1":        round(f1_score       (yt, yp, zero_division=0), 4),
                "support":   int(sum(yt)),
            }

        self.metrics = {
            "acc1":          round(acc,  4),
            "acc3":          round(top3, 4),
            "prec":          round(prec, 4),
            "rec":           round(rec,  4),
            "f1":            round(f1,   4),
            "n_train":       len(self.train_df),
            "n_test":        len(self.test_df),
            "n_act":         len(self.label_list),
            "per_class":     per_class,
            "activity_dist": self.train_df["Activity"].value_counts().to_dict(),
            "gov_dist":      self.train_df["Governorate"].value_counts().head(12).to_dict(),
            "gender_dist":   self.train_df["Gender"].value_counts().to_dict(),
            "interest_dist": self.train_df["Interest"].value_counts().head(15).to_dict(),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # VECTOR HELPERS
    # ─────────────────────────────────────────────────────────────────────────
    def _build_batch_vectors(self, query_list: list[dict]) -> np.ndarray:
        """
        Convert a list of {age, gender, governorate, interest} dicts into a
        (N × D) float32 matrix aligned with self.feature_cols.
        Single vectorised scaler.transform call for the whole batch.
        """
        n   = len(query_list)
        d   = len(self.feature_cols)
        mat = np.zeros((n, d), dtype="float32")

        age_col = "Age"
        age_idx = (self.feature_cols.index(age_col)
                   if age_col in self.feature_cols else None)

        if age_idx is not None:
            # FIX F: clamp age to training range before scaling
            ages = np.array(
                [[max(self._age_min, min(self._age_max, q.get("age", 20)))]
                 for q in query_list],
                dtype=float,
            )
            scaled_ages = self.scaler.transform(ages).flatten()
            mat[:, age_idx] = scaled_ages.astype("float32")

        for i, q in enumerate(query_list):
            gender   = str(q.get("gender",      "")).lower().strip()
            gov      = str(q.get("governorate",  "")).strip()
            interest = str(q.get("interest",     "")).strip()
            for col_name in (
                f"Gender_{gender}",
                f"Governorate_{gov}",
                f"Interest_{interest}",
            ):
                if col_name in self._col_idx:
                    mat[i, self._col_idx[col_name]] = 1.0
        return mat

    def _votes_from_indices(
        self,
        indices:   np.ndarray,
        distances: np.ndarray,
        top_k:     int = 3,
    ) -> list[str]:
        # Use similarity scores directly (IndexFlatIP: higher = better).
        votes: dict[str, float] = {}
        for j, idx in enumerate(indices):
            if 0 <= idx < len(self._train_activities):
                act  = self._train_activities[idx]
                sim  = float(distances[j])
                votes[act] = votes.get(act, 0.0) + max(sim, 0.0)
        return [
            a for a, _ in
            sorted(votes.items(), key=lambda x: x[1], reverse=True)[:top_k]
        ]

    def _faiss_search(
        self, age, gender, gov, interest="unknown", top_k: int = 10
    ) -> list[str]:
        if not self._ready:
            return []
        vec = self._build_batch_vectors(
            [{"age": age, "gender": gender,
              "governorate": gov, "interest": interest}]
        )
        faiss.normalize_L2(vec)
        D, I = self.index.search(vec, top_k)
        return self._votes_from_indices(I[0], D[0], top_k=top_k)

    # ─────────────────────────────────────────────────────────────────────────
    # INTEREST RESOLUTION
    # ─────────────────────────────────────────────────────────────────────────
    def resolve_interest_category(self, keywords: list[str]) -> str:
        if not self.interest_vocab or not keywords:
            return "unknown"

        joined = " ".join(keywords).lower()

        # FIX C Pass 0: exact match against vocab
        for cat in self.interest_vocab:
            if cat.lower() == joined:
                return cat

        # Pass 1: vocab entry ↔ user text substring
        for cat in self.interest_vocab:
            cat_l = cat.lower()
            if cat_l in joined or joined in cat_l:
                return cat

        # Pass 2: individual keyword appears in a vocab entry
        for kw in keywords:
            kw_l = kw.lower().strip()
            if not kw_l or kw_l == "unknown":
                continue
            for cat in self.interest_vocab:
                if kw_l in cat.lower():
                    return cat

        # Pass 3: word-set intersection
        for kw in keywords:
            kw_parts  = set(kw.lower().split())
            for cat in self.interest_vocab:
                cat_parts = set(cat.lower().split())
                if kw_parts & cat_parts:
                    return cat

        return "unknown"

    # ─────────────────────────────────────────────────────────────────────────
    # HYBRID SCORER
    # ─────────────────────────────────────────────────────────────────────────
    def _hybrid_score(
        self,
        faiss_recs:        list[str],
        interests:         list[str],
        interest_category: str,
        age:               int,
        gender:            str,
        gov:               str,
    ) -> list[tuple[str, float, list[str]]]:
        scores:  dict[str, float]     = {}
        reasons: dict[str, list[str]] = {}

        # 1. FAISS / collaborative (0.50)
        n = max(len(faiss_recs), 1)
        for rank, act in enumerate(faiss_recs):
            s = (n - rank) / n
            scores[act]  = scores.get(act, 0.0) + 0.50 * s
            reasons.setdefault(act, []).append("similar_profiles")

        # 2. Interest affinity (0.35 total budget)
        # Category path gets 0.20, keyword path gets 0.15
        CAT_WEIGHT = 0.20
        KW_WEIGHT  = 0.15

        if interest_category and interest_category != "unknown":
            cat_l = interest_category.lower()
            for kw, acts in _INTEREST_AFFINITY.items():
                if kw in cat_l:
                    boost = CAT_WEIGHT / max(len(acts), 1)
                    for act in acts:
                        scores[act]  = scores.get(act, 0.0) + boost
                        reasons.setdefault(act, []).append(
                            f"interest:{interest_category}"
                        )

        for kw in interests:
            kw_l = kw.lower()
            for key, acts in _INTEREST_AFFINITY.items():
                if key in kw_l or kw_l in key:
                    boost = KW_WEIGHT / max(len(acts), 1)
                    for act in acts:
                        scores[act]  = scores.get(act, 0.0) + boost
                        reasons.setdefault(act, []).append(f"interest:{kw}")

        # 3. Popularity prior (0.15)
        for act, pop in self._pop_scores.items():
            scores[act] = scores.get(act, 0.0) + 0.15 * pop
            reasons.setdefault(act, [])
            if pop > 0.08:
                reasons[act].append("popular_activity")

        # 4. Demographic bonus
        for act, profile in self._act_profiles.items():
            bonus = 0.0
            if profile["top_gender"] == gender:
                bonus += 0.05
                reasons.setdefault(act, []).append("gender_match")
            if abs(age - profile["avg_age"]) <= 5:
                bonus += 0.05
                reasons.setdefault(act, []).append("age_match")
            if gov and gov != "unknown" and gov in profile["top_govs"]:
                bonus += 0.03
                reasons.setdefault(act, []).append("gov_match")
            if (interest_category and interest_category != "unknown"
                    and interest_category in profile.get("top_interests", [])):
                bonus += 0.05
                reasons.setdefault(act, []).append("interest_category_match")
            scores[act] = scores.get(act, 0.0) + bonus

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
        return [
            (act, round(score, 4), list(dict.fromkeys(reasons.get(act, []))))
            for act, score in ranked
        ]

    # ─────────────────────────────────────────────────────────────────────────
    # STRUCTURED REASONING
    # ─────────────────────────────────────────────────────────────────────────
    def _build_reasoning(
        self,
        scored: list[tuple[str, float, list[str]]],
        feats:  dict,
        lang:   str,
    ) -> str:
        name     = feats.get("name", "")
        age      = feats.get("age", "?")
        gov      = feats.get("governorate", "unknown")
        greeting = f"Hi {name}! " if name and name != "unknown" else ""

        reason_labels = {
            "similar_profiles":        "matches people with a similar demographic profile",
            "popular_activity":        "is widely practised in the dataset",
            "gender_match":            "aligns with your demographic group",
            "age_match":               f"is ideal for the {age}-year age range",
            "gov_match":               f"is particularly popular in {gov}",
            "interest_category_match": "aligns with your stated interest category",
        }

        def stars(s: float) -> str:
            return "★★★" if s > 0.60 else ("★★" if s > 0.30 else "★")

        lines: list[str] = [f"{greeting}Here's why these activities suit you:\n"]
        for rank, (act, score, rtokens) in enumerate(scored, 1):
            profile  = self._act_profiles.get(act, {})
            interest_reasons = [
                f"matches your interest in \"{t.split(':',1)[1]}\""
                for t in rtokens if t.startswith("interest:")
            ]
            stat_reasons = [
                reason_labels[t] for t in rtokens if t in reason_labels
            ]
            all_reasons = interest_reasons + stat_reasons
            reason_str  = "; ".join(all_reasons) if all_reasons else "general profile match"

            avg_age_note = (
                f"avg participant age {profile['avg_age']}"
                if profile.get("avg_age") else ""
            )
            top_int_note = (
                "popular with: " + ", ".join(profile["top_interests"][:2])
                if profile.get("top_interests") else ""
            )
            gov_note = (
                "popular in " + ", ".join(profile["top_govs"][:2])
                if profile.get("top_govs") else ""
            )
            stats_str = " | ".join(filter(None, [avg_age_note, top_int_note, gov_note]))

            lines.append(
                f"  {rank}. {act.title()}  {stars(score)}  (score: {score})\n"
                f"     → Why: {reason_str}\n"
                f"     → Stats: {stats_str}"
            )

        if gov and gov != "unknown":
            lines.append(f"\n📍 Recommendations tailored for: {gov}")

        return "\n".join(lines)

    # ─────────────────────────────────────────────────────────────────────────
    # FEATURE EXTRACTION
    # ─────────────────────────────────────────────────────────────────────────
    def extract_features(self, user_text: str) -> dict:
        translated = user_text
        if _TRANS_OK and _ARABIC_RE.search(user_text):
            try:
                translated = GoogleTranslator(source="ar", target="en").translate(user_text)
            except Exception:
                translated = self._rule_translate_gov(user_text)

        if _OLLAMA_OK:
            try:
                resp = ollama.chat(
                    model="llama3",
                    messages=[
                        {"role": "system", "content": _LLM_SYSTEM},
                        {"role": "user",   "content": translated},
                    ],
                )
                raw  = resp["message"]["content"]
                data = self._safe_json(raw)
                return self._validate(data, user_text)
            except Exception:
                pass

        return self._rule_extract(user_text)

    def explain(self, user_text: str, recs: list[str], feats: dict, lang="en") -> str:
        lang_instr = "Reply in Arabic." if lang == "ar" else "Reply in friendly English."
        prompt = (
            f"User profile: {json.dumps(feats)}\n"
            f'User said: "{user_text}"\n'
            f"Recommended activities: {recs}\n"
            f"{lang_instr} Write 2-3 enthusiastic sentences explaining why "
            f"these activities suit this specific person."
        )
        if _OLLAMA_OK:
            try:
                r = ollama.chat(
                    model="llama3",
                    messages=[{"role": "user", "content": prompt}],
                )
                return r["message"]["content"]
            except Exception:
                pass
        name   = feats.get("name", "")
        salute = f"Great news, {name}! " if name and name != "unknown" else ""
        return (
            f"{salute}Based on your profile, "
            f"**{', '.join(r.title() for r in recs)}** are excellent matches! 🎯"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC ENTRY POINT
    # ─────────────────────────────────────────────────────────────────────────
    def recommend(
        self,
        user_text: str,
        gov_hint:  str = "",
        age_hint:  int = 0,
    ) -> RecommendResult:
        lang  = "ar" if _ARABIC_RE.search(user_text) else "en"
        feats = self.extract_features(user_text)

        if not feats.get("age"):
            feats["age"] = age_hint or 20
        if feats.get("governorate", "unknown") == "unknown" and gov_hint:
            feats["governorate"] = gov_hint

        age       = feats.get("age",        20)
        gender    = feats.get("gender",      "unknown")
        gov       = feats.get("governorate", "unknown")
        interests = feats.get("interests",   [])

        interest_category = feats.get("interest_category", "unknown")
        if interest_category == "unknown" and interests:
            interest_category = self.resolve_interest_category(interests)
        feats["interest_category"] = interest_category

        faiss_recs = self._faiss_search(age, gender, gov,
                                        interest=interest_category, top_k=10)
        if not faiss_recs:
            faiss_recs = list(self.label_list[:3]) or ["team sports", "swimming"]

        scored = self._hybrid_score(
            faiss_recs, interests, interest_category, age, gender, gov
        )
        recs              = [act for act, _, _ in scored]
        structured_reason = self._build_reasoning(scored, feats, lang)
        llm_narrative     = self.explain(user_text, recs, feats, lang)

        return RecommendResult(
            activities=recs,
            llm_narrative=llm_narrative,
            features=feats,
            language=lang,
            structured_reason=structured_reason,
            scored=scored,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _safe_json(text: str) -> dict:
        m = _JSON_RE.search(text)
        if m:
            return json.loads(m.group())
        raise ValueError("No JSON found in LLM response")

    def _validate(self, data: dict, raw: str) -> dict:
        try:
            data["age"] = max(8, min(80, int(data.get("age", 20))))
        except Exception:
            data["age"] = 20
        if str(data.get("gender", "")).lower() not in ("male", "female"):
            data["gender"] = self._rule_gender(raw)
        data["governorate"]       = self._normalize_gov(str(data.get("governorate", "unknown")))
        data["name"]              = str(data.get("name", "unknown")).strip()
        data["interests"]         = [str(i).lower().strip() for i in data.get("interests", []) if i]
        data["interest_category"] = str(data.get("interest_category", "unknown")).strip()
        return data

    @staticmethod
    def _rule_gender(text: str) -> str:
        t = text.lower()
        female_clues = ["female", "woman", "girl", "she ", "her ",
                        "بنت", "فتاة", "أنثى", "هي", "بنتي"]
        male_clues   = ["male", "man", "boy", "he ", "his ",
                        "ولد", "شاب", "ذكر", "هو", "ابني"]
        for c in female_clues:
            if c in t: return "female"
        for c in male_clues:
            if c in t: return "male"
        return "unknown"

    @staticmethod
    def _normalize_gov(gov: str) -> str:
        # FIX A: check Arabic map first
        for ar, en in _AR_GOV.items():
            if ar in gov:
                return en
        g = gov.lower().strip()
        # Check canonical map for alternate spellings
        if g in _GOV_CANONICAL:
            return _GOV_CANONICAL[g]
        # Substring match against known list
        for c in _GOVS_LOWER:
            if c == g or c in g or g in c:
                return _GOV_CANONICAL.get(c, c.title())
        return gov.title() if gov else "unknown"

    @staticmethod
    def _rule_translate_gov(text: str) -> str:
        for ar, en in _AR_GOV.items():
            text = text.replace(ar, en)
        return text

    def _rule_extract(self, text: str) -> dict:
        """Fully rule-based fallback — no LLM required."""
        age = 20
        m = _AGE_RE.search(text)
        if m:
            age = int(m.group(1))

        gender = self._rule_gender(text)

        gov = "unknown"
        for ar, en in _AR_GOV.items():
            if ar in text:
                gov = en
                break
        if gov == "unknown":
            for c in _GOVS_LOWER:
                if c in text.lower():
                    gov = _GOV_CANONICAL.get(c, c.title())
                    break

        interests: list[str] = []
        text_l = text.lower()
        for kw in _INTEREST_AFFINITY:
            if kw in text_l and len(interests) < 4:
                interests.append(kw)

        interest_category = self.resolve_interest_category(interests)
        if interest_category == "unknown":
            for cat in self.interest_vocab:
                if cat.lower() in text_l or any(
                    w in text_l for w in cat.lower().split() if len(w) > 3
                ):
                    interest_category = cat
                    break

        name = "unknown"
        skip = set(_GOVS_LOWER) | {
            "i", "my", "me", "the", "a", "an", "is", "am", "are", "was", "were",
            "he", "she", "we", "they", "you", "it", "and", "or", "but", "in", "on", "at",
        }
        for word in text.split():
            w = word.strip(".,!?'\"")
            if w and w[0].isupper() and w.lower() not in skip and len(w) > 2:
                name = w
                break

        return {
            "age":               age,
            "gender":            gender,
            "governorate":       gov,
            "name":              name,
            "interests":         interests,
            "interest_category": interest_category,
        }

    @property
    def ready(self) -> bool:
        return self._ready


# ── Thread-safe singleton ──────────────────────────────────────────────────────
_engine_instance: YouthActivityEngine | None = None
_engine_lock: threading.Lock                 = threading.Lock()


def get_engine(path: str = "activity.xlsx") -> YouthActivityEngine:
    """Return (and lazily initialise) the singleton engine. FIX D: no double load."""
    global _engine_instance
    if _engine_instance is None:
        with _engine_lock:
            if _engine_instance is None:
                eng = YouthActivityEngine(path)
                eng.load_and_train()
                _engine_instance = eng
    return _engine_instance
