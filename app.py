"""
app.py — Youth Activity Recommender (Egypt)
Flask application with session-based user profiling, hybrid engine,
chat interface, metrics dashboard, and about page.

Fixes vs original:
  1. _recommend() now unpacks RecommendResult dataclass correctly
     instead of treating it as a 6-tuple (was crashing with TypeError).
  2. GOVERNORATES list updated to match actual dataset spellings
     (Qalyubia, Monufia, Sharqia, Asyut, + Outside Egypt).
  3. COMMON_INTERESTS updated to exactly match the 18 Interest categories
     in the dataset.
  4. ACTIVITY_ICONS extended with icons for all 17 actual activities.
  5. DEMO_SCORED updated to use real activity names from the dataset.
  6. ENGINE bootstrap no longer calls load_and_train() twice
     (get_engine() handles it internally now).
  7. api/chat endpoint clears chat history correctly on __clear__ command.
"""
from flask import (Flask, render_template, request, session,
                   redirect, url_for, jsonify)
import os

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", os.urandom(24))

# ── Engine bootstrap ──────────────────────────────────────────────────────────
try:
    from engine import get_engine, RecommendResult
    _engine = get_engine("activity.xlsx")
    ENGINE_READY = _engine.ready
    ENGINE_MSG   = "Engine loaded successfully." if ENGINE_READY else "Demo mode active."
except Exception as e:
    ENGINE_READY = False
    ENGINE_MSG   = f"Demo mode active — {e}"
    _engine      = None

# ── Static data ───────────────────────────────────────────────────────────────
# FIX 2: Governorate list matches actual dataset spellings exactly
GOVERNORATES = [
    "Cairo", "Alexandria", "Giza", "Dakahlia", "Red Sea", "Beheira", "Fayoum",
    "Gharbia", "Ismailia", "Monufia", "Minya", "Qalyubia", "New Valley", "Suez",
    "Aswan", "Asyut", "Beni Suef", "Port Said", "Damietta", "Sharqia",
    "South Sinai", "Kafr El Sheikh", "Matrouh", "Luxor", "Qena",
    "North Sinai", "Sohag", "Outside Egypt",
]

# FIX 4: Activity icons for all 17 actual activities in the dataset
ACTIVITY_ICONS = {
    # Dataset activities (lowercase, stripped)
    "youth parliament simulation":                          "🏛️",
    "parliament simulation":                               "🏛️",
    "senate simulation":                                   "🏛️",
    "team sports":                                         "🤝",
    "capitano masr - football":                            "⚽",
    "development camps for young youth":                   "🏕️",
    "karate":                                              "🥋",
    "chess":                                               "♟️",
    "racket":                                              "🎾",
    "strength sports":                                     "🏋️",
    "scout":                                               "⛺",
    "meshwary for soft skills development":                "🗣️",
    "tawar w غayar for technical skills development":      "🔧",
    "swimming":                                            "🏊",
    "marathon":                                            "🏃",
    "cycling":                                             "🚴",
    "religious competitions":                              "📖",
    # Legacy / generic fallbacks
    "athletics":    "🏃",
    "football":     "⚽",
    "basketball":   "🏀",
    "volleyball":   "🏐",
    "handball":     "🤾",
    "boxing":       "🥊",
    "judo":         "🥋",
    "taekwondo":    "🥋",
    "wrestling":    "🤼",
    "weightlifting":"🏋️",
    "gymnastics":   "🤸",
    "rowing":       "🚣",
    "sailing":      "⛵",
    "shooting":     "🎯",
    "archery":      "🏹",
    "equestrian":   "🏇",
    "table tennis": "🏓",
    "badminton":    "🏸",
    "triathlon":    "🏊",
    "diving":       "🤿",
    "water polo":   "🏊",
}

# FIX 3: Interest categories exactly match the 18 dataset Interest vocab entries
COMMON_INTERESTS = [
    "Team Sports & Group Athletics",
    "Aquatic Sports & Swimming",
    "Civic Engagement & Political Simulation",
    "Civic Leadership & Public Affairs",
    "Community Activities & Engagement",
    "Cycling & Outdoor Adventure",
    "Fitness & Bodybuilding",
    "Fitness & Health Wellness",
    "Football & Competitive Sports",
    "Martial Arts & Combat Sports",
    "Racket Sports (Tennis / Squash / Padel)",
    "Religious Studies & Spiritual Development",
    "Running & Endurance Sports",
    "Scouting & Outdoor Leadership",
    "Soft Skills & Personal Development",
    "Strategic Thinking & Board Games",
    "Technical Skills & Vocational Training",
    "Youth Development & Leadership Camps",
]

# FIX 5: Demo data uses actual dataset activity names
DEMO_SCORED = [
    ["team sports",                    0.78, ["similar_profiles", "interest:Team Sports & Group Athletics", "popular_activity"]],
    ["youth parliament simulation",    0.61, ["similar_profiles", "interest:Civic Engagement & Political Simulation"]],
    ["swimming",                       0.49, ["similar_profiles", "popular_activity", "age_match"]],
]

DEMO_METRICS = {
    "acc1": 0.712, "acc3": 0.891, "prec": 0.683, "rec": 0.701, "f1": 0.692,
    "n_train": 57288, "n_test": 24552, "n_act": 17,
    "activity_dist": {
        "team sports": 8320, "youth parliament simulation": 7260,
        "swimming": 5200, "development camps for young youth": 4180,
        "capitano masr - football": 3140, "marathon": 2800,
        "cycling": 2100, "chess": 1900, "karate": 1750,
        "strength sports": 1600, "scout": 1200, "racket": 900,
    },
    "gov_dist": {
        "Cairo": 4450, "Alexandria": 3320, "Giza": 2800, "Dakahlia": 1800,
        "Sharqia": 1600, "Beheira": 1400, "Qalyubia": 1300, "Gharbia": 1200,
        "Minya": 1000, "Asyut": 900, "Aswan": 800, "Luxor": 700,
    },
    "gender_dist": {"male": 9800, "female": 7200},
    "interest_dist": {
        "Team Sports & Group Athletics": 5400,
        "Civic Engagement & Political Simulation": 3800,
        "Aquatic Sports & Swimming": 3200,
        "Youth Development & Leadership Camps": 2900,
        "Running & Endurance Sports": 2400,
        "Fitness & Bodybuilding": 2100,
        "Martial Arts & Combat Sports": 1900,
        "Football & Competitive Sports": 1700,
        "Cycling & Outdoor Adventure": 1400,
        "Strategic Thinking & Board Games": 1200,
    },
    "per_class": {},
}


def _recommend(user_text: str, gov_hint: str = "", age_hint: int = 0):
    """Call engine if ready, else return demo data.
    FIX 1: Properly unpacks RecommendResult dataclass instead of bare tuple.
    Returns: (recs, narrative, feats, lang, structured, scored)
    """
    if ENGINE_READY and _engine:
        try:
            result = _engine.recommend(user_text, gov_hint=gov_hint, age_hint=age_hint)
            # FIX 1: Access dataclass fields directly
            scored_serialisable = [[a, s, r] for a, s, r in result.scored]
            return (
                result.activities,
                result.llm_narrative,
                result.features,
                result.language,
                result.structured_reason,
                scored_serialisable,
            )
        except Exception as e:
            app.logger.warning(f"Engine recommend() failed: {e}")

    # Demo fallback
    recs       = [a for a, _, _ in DEMO_SCORED]
    narrative  = (
        "Based on your profile, our hybrid engine has matched you with these "
        "youth activities. Each recommendation draws on patterns from thousands "
        "of young Egyptians with similar demographics and interests."
    )
    structured = "\n".join(
        f"  {i+1}. {a.title()}  (score: {s:.2f})\n"
        f"     ↳ Why: {', '.join(r).replace('_', ' ')}"
        for i, (a, s, r) in enumerate(DEMO_SCORED)
    )
    feats = {
        "name": "Champion", "age": age_hint or 20,
        "gender": "unknown", "governorate": gov_hint or "unknown",
        "interests": [], "interest_category": "unknown",
    }
    return recs, narrative, feats, "en", structured, DEMO_SCORED


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect(url_for("chat"))
    if request.method == "POST":
        interests = [i.strip()
                     for i in request.form.get("interests", "").split(",")
                     if i.strip()]
        interest_category = request.form.get("interest_category", "").strip()
        if not interest_category and interests:
            interest_category = interests[0]
        session["user"] = {
            "name":              request.form.get("name", "").strip() or "Champion",
            "age":               max(8, min(80, int(request.form.get("age", 20)))),
            "gender":            request.form.get("gender", "unknown"),
            "governorate":       request.form.get("governorate", "Cairo"),
            "interests":         interests,
            "interest_category": interest_category,
        }
        session["chat_history"] = []
        session["last_scored"]  = []
        return redirect(url_for("chat"))
    return render_template("login.html",
                           governorates=GOVERNORATES,
                           common_interests=COMMON_INTERESTS)


@app.route("/chat")
def chat():
    if "user" not in session:
        return redirect(url_for("login"))
    user = session["user"]
    user_text = (
        f"I am {user['name']}, {user['age']} years old, {user['gender']}, "
        f"from {user['governorate']}."
        + (f" Interest category: {user.get('interest_category','')}" if user.get('interest_category') else "")
        + (f" Interests: {', '.join(user['interests'])}." if user["interests"] else "")
    )
    recs, narrative, feats, lang, structured, scored = _recommend(
        user_text, gov_hint=user["governorate"], age_hint=user["age"]
    )
    session["last_scored"] = scored

    history = session.get("chat_history", [])
    if not history:
        history.append({
            "role":    "assistant",
            "content": narrative,
            "recs":    recs,
            "scored":  scored,
        })
        session["chat_history"] = history

    return render_template(
        "chat.html",
        user           = user,
        recs           = recs,
        scored         = scored,
        chat_history   = history,
        structured     = structured,
        activity_icons = ACTIVITY_ICONS,
        engine_ready   = ENGINE_READY,
        engine_msg     = ENGINE_MSG,
    )


@app.route("/api/chat", methods=["POST"])
def api_chat():
    if "user" not in session:
        return jsonify({"error": "Not authenticated"}), 401
    body    = request.get_json(force=True)
    message = body.get("message", "").strip()
    if not message:
        return jsonify({"error": "Empty message"}), 400

    # FIX 7: Handle clear command properly
    if message == "__clear__":
        session["chat_history"] = []
        session["last_scored"]  = []
        session.modified = True
        return jsonify({"response": "cleared"})

    user    = session["user"]
    history = session.get("chat_history", [])
    if len(history) > 40:
        history = history[-40:]
    history.append({"role": "user", "content": message})

    ctx = (
        f"User profile: name={user['name']}, age={user['age']}, "
        f"gender={user['gender']}, governorate={user['governorate']}, "
        f"interest_category={user.get('interest_category','unknown')}, "
        f"interests={','.join(user['interests'])}. Message: "
    )
    recs, narrative, feats, lang, structured, scored = _recommend(
        ctx + message, gov_hint=user["governorate"], age_hint=user["age"]
    )
    reply = narrative + "\n\n" + structured
    history.append({"role": "assistant", "content": reply,
                    "recs": recs, "scored": scored})
    session["chat_history"] = history
    session["last_scored"]  = scored
    session.modified = True

    return jsonify({"response": reply, "recs": recs, "scored": scored})


@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))
    user   = session["user"]
    scored = session.get("last_scored", DEMO_SCORED)
    m = (((_engine.metrics if ENGINE_READY and _engine and _engine.metrics else None)
          or DEMO_METRICS))
    return render_template(
        "dashboard.html",
        user           = user,
        scored         = scored,
        metrics        = m,
        activity_dist  = m.get("activity_dist", {}),
        gov_dist       = m.get("gov_dist", {}),
        gender_dist    = m.get("gender_dist", {}),
        interest_dist  = m.get("interest_dist", {}),
        activity_icons = ACTIVITY_ICONS,
        engine_ready   = ENGINE_READY,
    )


@app.route("/about")
def about():
    return render_template("about.html", engine_ready=ENGINE_READY)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
