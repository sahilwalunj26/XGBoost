"""
LoanLens AI - Flask web app for XGB.pkl (XGBClassifier)

Predicts the probability that a loan applicant will DEFAULT (class 1) from
16 applicant, finance and loan signals, and explains which factors push the
risk up or down (XGBoost per-prediction contributions).

Run locally:   python app.py          ->  http://127.0.0.1:5000
Production:    gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --timeout 120
Health check:  /health
"""

import math
import os
import pickle
import sys
import warnings

import numpy as np
from flask import Flask, jsonify, render_template_string, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = "XGB.pkl"

app = Flask(__name__)

# Feature order the model was trained with (replaced by the model's own order once loaded)
FEATURES = [
    "Age", "Income", "LoanAmount", "CreditScore", "MonthsEmployed", "NumCreditLines",
    "InterestRate", "LoanTerm", "DTIRatio", "Education", "EmploymentType",
    "MaritalStatus", "HasMortgage", "HasDependents", "LoanPurpose", "HasCoSigner",
]

# --------------------------------------------------------------------------
# Load the model (tolerant: the site still opens and /health explains problems)
# --------------------------------------------------------------------------
model = None
MODEL_ERROR = None
MODEL_TRIED = []


def candidate_paths():
    paths = []
    if os.environ.get("MODEL_PATH"):
        paths.append(os.environ["MODEL_PATH"])
    for folder in (BASE_DIR, os.getcwd(), "/var/task", os.path.join(BASE_DIR, "model")):
        for name in (MODEL_FILE, MODEL_FILE.lower()):
            p = os.path.join(folder, name)
            if p not in paths:
                paths.append(p)
    return paths


def get_model():
    """Load XGB.pkl once and cache it. Returns the model or None."""
    global model, MODEL_ERROR, FEATURES
    if model is not None:
        return model
    MODEL_TRIED.clear()
    MODEL_TRIED.extend(candidate_paths())
    path = next((p for p in MODEL_TRIED if os.path.isfile(p)), None)
    if path is None:
        MODEL_ERROR = f"{MODEL_FILE} was not found next to app.py (is it committed to the repo?)"
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with open(path, "rb") as f:
                loaded = pickle.load(f)
        if not hasattr(loaded, "predict_proba"):
            raise TypeError(f"{type(loaded).__name__} has no predict_proba")
        names = getattr(loaded, "feature_names_in_", None)
        if names is not None:
            FEATURES = [str(n) for n in names]
        model, MODEL_ERROR = loaded, None
    except Exception as exc:  # noqa: BLE001 - report any load failure on /health
        MODEL_ERROR = f"{type(exc).__name__}: {exc}"
    return model


get_model()

# --------------------------------------------------------------------------
# Form schema (drives the UI, so UI and model never drift apart)
# --------------------------------------------------------------------------
# Category codes are the alphabetical LabelEncoder codes the model was trained on
# (e.g. Education: Bachelor's=0, High School=1, Master's=2, PhD=3). Do not reorder.
def opts(*labels):
    return [{"value": i, "label": lab} for i, lab in enumerate(labels)]


YES_NO = opts("No", "Yes")

GROUPS = [
    {"id": "applicant", "title": "The applicant", "icon": "🧑‍💼", "blurb": "Who is asking for the loan"},
    {"id": "finances", "title": "Money & credit", "icon": "💳", "blurb": "How they handle finances today"},
    {"id": "loan", "title": "The loan", "icon": "🏦", "blurb": "What they want to borrow"},
]

FIELDS = [
    # ---- applicant
    {"key": "Age", "group": "applicant", "label": "Age", "kind": "slider",
     "min": 18, "max": 70, "step": 1, "default": 38, "unit": "yrs"},
    {"key": "Education", "group": "applicant", "label": "Education", "kind": "chips",
     "options": opts("Bachelor's", "High School", "Master's", "PhD"), "default": 0},
    {"key": "MaritalStatus", "group": "applicant", "label": "Marital status", "kind": "chips",
     "options": opts("Divorced", "Married", "Single"), "default": 1},
    {"key": "HasDependents", "group": "applicant", "label": "Has dependents", "kind": "toggle",
     "options": YES_NO, "default": 0},
    {"key": "EmploymentType", "group": "applicant", "label": "Employment type", "kind": "chips",
     "options": opts("Full-time", "Part-time", "Self-employed", "Unemployed"), "default": 0},
    {"key": "MonthsEmployed", "group": "applicant", "label": "Months employed", "kind": "slider",
     "min": 0, "max": 120, "step": 1, "default": 48, "unit": "months"},
    # ---- finances
    {"key": "Income", "group": "finances", "label": "Income", "kind": "slider",
     "min": 15000, "max": 150000, "step": 500, "default": 65000, "unit": ""},
    {"key": "CreditScore", "group": "finances", "label": "Credit score", "kind": "slider",
     "min": 300, "max": 850, "step": 1, "default": 680, "unit": "", "special": "score"},
    {"key": "NumCreditLines", "group": "finances", "label": "Open credit lines", "kind": "chips",
     "options": [{"value": i, "label": str(i)} for i in range(1, 5)], "default": 2},
    {"key": "DTIRatio", "group": "finances", "label": "Debt-to-income ratio", "kind": "slider",
     "min": 0.1, "max": 0.9, "step": 0.01, "default": 0.35, "unit": "", "decimals": 2},
    {"key": "HasMortgage", "group": "finances", "label": "Has a mortgage", "kind": "toggle",
     "options": YES_NO, "default": 0},
    # ---- loan
    {"key": "LoanAmount", "group": "loan", "label": "Loan amount", "kind": "slider",
     "min": 5000, "max": 250000, "step": 500, "default": 100000, "unit": ""},
    {"key": "LoanPurpose", "group": "loan", "label": "Loan purpose", "kind": "chips",
     "options": opts("Auto", "Business", "Education", "Home", "Other"), "default": 3},
    {"key": "InterestRate", "group": "loan", "label": "Interest rate", "kind": "slider",
     "min": 2, "max": 25, "step": 0.05, "default": 10, "unit": "%", "decimals": 2},
    {"key": "LoanTerm", "group": "loan", "label": "Loan term", "kind": "chips",
     "options": [{"value": m, "label": f"{m} mo"} for m in (12, 24, 36, 48, 60)], "default": 36,
     "hint": "This model does not use the term in its score; it is used for the EMI estimate below."},
    {"key": "HasCoSigner", "group": "loan", "label": "Has a co-signer", "kind": "toggle",
     "options": YES_NO, "default": 0},
]
FIELD_MAP = {f["key"]: f for f in FIELDS}
_missing = set(FEATURES) - set(FIELD_MAP)
assert not _missing, f"Form is missing model features: {_missing}"

# One-click example applicants (values are model inputs)
PRESETS = {
    "Strong applicant": {
        "Age": 46, "Income": 115000, "LoanAmount": 60000, "CreditScore": 770, "MonthsEmployed": 96,
        "NumCreditLines": 2, "InterestRate": 5.5, "LoanTerm": 36, "DTIRatio": 0.2, "Education": 2,
        "EmploymentType": 0, "MaritalStatus": 1, "HasMortgage": 1, "HasDependents": 1,
        "LoanPurpose": 3, "HasCoSigner": 1,
    },
    "Borderline": {
        "Age": 36, "Income": 60000, "LoanAmount": 110000, "CreditScore": 600, "MonthsEmployed": 36,
        "NumCreditLines": 3, "InterestRate": 12, "LoanTerm": 48, "DTIRatio": 0.55, "Education": 1,
        "EmploymentType": 1, "MaritalStatus": 2, "HasMortgage": 0, "HasDependents": 0,
        "LoanPurpose": 1, "HasCoSigner": 0,
    },
    "High risk": {
        "Age": 22, "Income": 21000, "LoanAmount": 210000, "CreditScore": 470, "MonthsEmployed": 2,
        "NumCreditLines": 4, "InterestRate": 22, "LoanTerm": 60, "DTIRatio": 0.82, "Education": 1,
        "EmploymentType": 3, "MaritalStatus": 0, "HasMortgage": 0, "HasDependents": 0,
        "LoanPurpose": 1, "HasCoSigner": 0,
    },
}

# Risk bands on the predicted default probability
BANDS = [
    (0.10, "low", "Low risk", "This profile looks comfortable for repayment."),
    (0.25, "mid", "Elevated risk", "Some warning signs. Worth a closer look."),
    (1.01, "high", "High risk", "Several strong default signals are present."),
]


def band_for(p):
    for limit, key, label, tag in BANDS:
        if p < limit:
            return key, label, tag
    return BANDS[-1][1:]


def fmt_value(field, v):
    if field["kind"] in ("chips", "toggle"):
        for o in field["options"]:
            if o["value"] == v:
                return o["label"]
    d = field.get("decimals", 0)
    s = f"{v:,.{d}f}"
    return f"{s} {field['unit']}".strip() if field.get("unit") else s


def emi(principal, annual_rate, months):
    r = annual_rate / 1200.0
    if r <= 0:
        pay = principal / months
    else:
        pay = principal * r * (1 + r) ** months / ((1 + r) ** months - 1)
    return pay, pay * months, pay * months - principal


def contributions(m, X):
    """Per-feature push on the default probability (percentage points), largest first."""
    try:
        import xgboost as xgb

        booster = m.get_booster()
        dm = xgb.DMatrix(X, feature_names=FEATURES)
        c = booster.predict(dm, pred_contribs=True)[0]
        margin = float(np.sum(c))
        p = 1 / (1 + math.exp(-margin))
        out = []
        for name, val in zip(FEATURES, c[:-1]):
            without = 1 / (1 + math.exp(-(margin - float(val))))
            out.append({"key": name, "delta": (p - without) * 100})
        out.sort(key=lambda d: abs(d["delta"]), reverse=True)
        return out
    except Exception:  # noqa: BLE001 - explanations are a bonus, never block the score
        return []


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.get("/")
def home():
    return render_template_string(PAGE)


@app.get("/api/meta")
def meta():
    m = get_model()
    imp = {}
    if m is not None:
        try:
            imp = dict(zip(FEATURES, [float(x) for x in m.feature_importances_]))
        except Exception:  # noqa: BLE001
            imp = {}
    top = sorted(imp.items(), key=lambda kv: kv[1], reverse=True)[:7]
    return jsonify({
        "model_ready": m is not None,
        "groups": GROUPS,
        "fields": FIELDS,
        "presets": PRESETS,
        "importances": [{"key": k, "label": FIELD_MAP[k]["label"], "value": v} for k, v in top if v > 0],
        "n_trees": int(getattr(m, "n_estimators", 0) or 0) if m is not None else 0,
    })


@app.post("/predict")
def predict():
    m = get_model()
    if m is None:
        return jsonify({"error": "The risk engine is not available right now. Please try again in a moment."}), 503

    payload = request.get_json(silent=True) or {}
    row = {}
    for name in FEATURES:
        f = FIELD_MAP[name]
        raw = payload.get(name)
        if raw in (None, ""):
            return jsonify({"error": f"Missing value for '{f['label']}'"}), 400
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return jsonify({"error": f"'{f['label']}' must be a number"}), 400
        if not math.isfinite(v):
            return jsonify({"error": f"'{f['label']}' must be a finite number"}), 400
        if f["kind"] == "slider" and not (f["min"] <= v <= f["max"]):
            return jsonify({"error": f"'{f['label']}' must be between {f['min']} and {f['max']}"}), 400
        if f["kind"] in ("chips", "toggle") and v not in [o["value"] for o in f["options"]]:
            return jsonify({"error": f"'{f['label']}' has an unknown option"}), 400
        row[name] = v

    X = np.array([[row[n] for n in FEATURES]], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = float(m.predict_proba(X)[0][1])

    band, band_label, tagline = band_for(p)
    pay, total, interest = emi(row["LoanAmount"], row["InterestRate"], int(row["LoanTerm"]))

    drivers = []
    for c in contributions(m, X)[:6]:
        f = FIELD_MAP[c["key"]]
        drivers.append({
            "label": f["label"],
            "value": fmt_value(f, row[c["key"]]),
            "delta": round(c["delta"], 2),
        })

    return jsonify({
        "probability": p,
        "band": band,
        "band_label": band_label,
        "tagline": tagline,
        "decision": "Likely to default" if p >= 0.5 else "Likely to repay",
        "emi": {"monthly": pay, "total": total, "interest": interest, "months": int(row["LoanTerm"])},
        "drivers": drivers,
    })


@app.get("/health")
def health():
    m = get_model()
    info = {
        "status": "ok" if m is not None else "error",
        "model_error": MODEL_ERROR,
        "model": type(m).__name__ if m is not None else None,
        "features": len(FEATURES),
        "python": sys.version.split()[0],
        "paths_tried": MODEL_TRIED,
        "app_dir_files": sorted(os.listdir(BASE_DIR))[:40],
    }
    for lib in ("xgboost", "sklearn", "numpy"):
        try:
            info[lib] = __import__(lib).__version__
        except Exception as exc:  # noqa: BLE001
            info[lib] = f"import failed: {exc}"
    return jsonify(info), (200 if m is not None else 500)


# --------------------------------------------------------------------------
# Frontend (single file: HTML + CSS + JS)
# --------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LoanLens AI · Loan default risk</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=DM+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#060a12; --panel:rgba(255,255,255,.045); --line:rgba(255,255,255,.09);
  --text:#e8eefc; --muted:#8a94b2; --teal:#2de2c0; --blue:#4da3ff;
  --low:#34d399; --mid:#fbbf24; --high:#fb7185; --band:#34d399;
}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'DM Sans',system-ui,sans-serif;background:var(--bg);color:var(--text);min-height:100vh;overflow-x:hidden;line-height:1.5}
h1,h2,h3,.display{font-family:'Sora','DM Sans',sans-serif}

.bg{position:fixed;inset:0;z-index:-1;overflow:hidden}
.blob{position:absolute;border-radius:50%;filter:blur(100px);opacity:.38;animation:drift 20s ease-in-out infinite}
.b1{width:520px;height:520px;background:#0e7c86;top:-180px;right:-120px}
.b2{width:480px;height:480px;background:#2748d6;bottom:-200px;left:-140px;animation-delay:-7s}
.b3{width:300px;height:300px;background:#12b886;top:45%;left:40%;opacity:.14;animation-delay:-12s}
@keyframes drift{0%,100%{transform:translate(0,0)}50%{transform:translate(-40px,50px)}}
.dots{position:absolute;inset:0;background-image:radial-gradient(rgba(255,255,255,.09) 1px,transparent 1px);background-size:26px 26px;
  mask-image:radial-gradient(ellipse at 30% 0%,#000 5%,transparent 65%)}

.wrap{max-width:1560px;margin:0 auto;padding:22px 26px 60px}
header{display:flex;align-items:center;justify-content:space-between;margin-bottom:22px;gap:12px;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:12px;font-family:'Sora','DM Sans',system-ui,sans-serif;font-weight:700;font-size:1.15rem}
.logo{width:40px;height:40px;border-radius:13px;display:grid;place-items:center;font-size:1.15rem;
  background:linear-gradient(135deg,var(--teal),var(--blue));box-shadow:0 8px 28px rgba(45,226,192,.35)}
.pill{font-size:.78rem;color:var(--muted);border:1px solid var(--line);padding:6px 12px;border-radius:99px;background:var(--panel);backdrop-filter:blur(8px);display:flex;gap:8px;align-items:center}
.live{width:8px;height:8px;border-radius:50%;background:var(--teal);box-shadow:0 0 0 0 rgba(45,226,192,.7);animation:ping 2s infinite}
@keyframes ping{70%{box-shadow:0 0 0 9px rgba(45,226,192,0)}100%{box-shadow:0 0 0 0 rgba(45,226,192,0)}}

/* compact hero: headline left, example chips right */
.hero{display:flex;align-items:flex-end;justify-content:space-between;gap:18px 40px;flex-wrap:wrap;margin-bottom:20px}
.hero h1{font-size:clamp(1.7rem,3.2vw,2.6rem);line-height:1.08;letter-spacing:-.03em}
.grad{background:linear-gradient(100deg,var(--teal),var(--blue) 70%);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{margin-top:8px;color:var(--muted);font-size:.98rem;max-width:600px}
.presets{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.presets>span{font-size:.8rem;color:var(--muted)}
.chip-btn{cursor:pointer;border:1px solid var(--line);background:var(--panel);color:var(--text);padding:8px 15px;border-radius:99px;
  font:inherit;font-size:.85rem;transition:.2s}
.chip-btn:hover{transform:translateY(-2px);border-color:var(--teal);box-shadow:0 8px 22px rgba(45,226,192,.18)}

/* horizontal bands: results row on top, inputs row underneath */
.band-row{display:grid;grid-template-columns:1.05fr .8fr 1.25fr .96fr;gap:18px;margin-bottom:18px;align-items:stretch}
@media(max-width:1239px){.band-row{grid-template-columns:1fr 1fr}}
@media(max-width:720px){.band-row{grid-template-columns:1fr}}
.form-row{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;align-items:stretch}
@media(max-width:1100px){.form-row{grid-template-columns:1fr 1fr}}
@media(max-width:720px){.form-row{grid-template-columns:1fr}}

.card{background:var(--panel);border:1px solid var(--line);border-radius:22px;padding:20px 22px;backdrop-filter:blur(16px);animation:rise .6s both}
.band-row .card:nth-child(2){animation-delay:.06s}.band-row .card:nth-child(3){animation-delay:.12s}.band-row .card:nth-child(4){animation-delay:.18s}
.form-row .card:nth-child(2){animation-delay:.08s}.form-row .card:nth-child(3){animation-delay:.16s}
@keyframes rise{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}
.card-head{display:flex;align-items:center;gap:12px;margin-bottom:18px}
.ico{width:42px;height:42px;border-radius:13px;display:grid;place-items:center;font-size:1.25rem;background:linear-gradient(135deg,rgba(45,226,192,.2),rgba(77,163,255,.18));border:1px solid var(--line)}
.card-head h3{font-size:1.05rem}.card-head small{color:var(--muted);font-size:.8rem}
.fields{display:grid;grid-template-columns:1fr;gap:18px}
.field>label{display:flex;justify-content:space-between;align-items:baseline;font-size:.8rem;color:var(--muted);margin-bottom:9px;font-weight:500}
.field>label output{color:var(--text);font-weight:600;font-variant-numeric:tabular-nums}
.hint{font-size:.74rem;color:var(--muted);margin-top:7px}
.scorebadge{font-size:.72rem;padding:2px 8px;border-radius:99px;margin-left:8px;background:rgba(255,255,255,.08);color:var(--text)}

input[type=range]{-webkit-appearance:none;width:100%;height:6px;border-radius:99px;outline:none;cursor:pointer;
  background:linear-gradient(90deg,var(--teal) var(--p,50%),rgba(255,255,255,.1) var(--p,50%))}
input[type=range].score{background:linear-gradient(90deg,#fb7185,#fbbf24 40%,#34d399 80%)}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:20px;height:20px;border-radius:50%;background:#fff;border:3px solid var(--teal);box-shadow:0 2px 10px rgba(0,0,0,.5);transition:.15s}
input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.2)}
input[type=range]::-moz-range-thumb{width:15px;height:15px;border-radius:50%;background:#fff;border:3px solid var(--teal)}

.chips{display:flex;flex-wrap:wrap;gap:8px}
.chips button,.seg button{cursor:pointer;font:inherit;font-size:.84rem;color:var(--muted);background:rgba(255,255,255,.04);border:1px solid var(--line);
  padding:8px 14px;border-radius:12px;transition:.18s}
.chips button:hover,.seg button:hover{color:var(--text);border-color:rgba(45,226,192,.5)}
.chips button.on{color:#04120f;font-weight:600;background:linear-gradient(135deg,var(--teal),#5fd0ff);border-color:transparent;box-shadow:0 6px 18px rgba(45,226,192,.28)}
.seg{display:inline-flex;padding:4px;gap:4px;border-radius:14px;background:rgba(255,255,255,.04);border:1px solid var(--line)}
.seg button{border:0;padding:8px 22px;border-radius:10px}
.seg button.on{color:#04120f;font-weight:600;background:linear-gradient(135deg,var(--teal),#5fd0ff)}

/* result card (gauge) */
.result{position:relative;overflow:hidden;text-align:center;padding:22px 20px 20px;transition:border-color .5s,box-shadow .5s;border-color:color-mix(in srgb,var(--band) 40%,transparent);
  box-shadow:0 0 70px color-mix(in srgb,var(--band) 12%,transparent)}
.result::before{content:"";position:absolute;inset:-35% -20% auto;height:65%;background:radial-gradient(circle,var(--band),transparent 65%);opacity:.18;transition:.6s;pointer-events:none}
.result.low{--band:var(--low)}.result.mid{--band:var(--mid)}.result.high{--band:var(--high)}
.eyebrow{font-size:.72rem;letter-spacing:.16em;text-transform:uppercase;color:var(--muted);position:relative}
.gauge{position:relative;width:min(250px,100%);margin:10px auto 0}
.gauge svg{display:block;width:100%;height:auto;overflow:visible}
.needle{transform-origin:120px 120px;transition:transform 1.1s cubic-bezier(.2,.9,.25,1.15);transform:rotate(0deg)}
.pct{font-family:'Sora','DM Sans',system-ui,sans-serif;font-size:2.4rem;font-weight:700;line-height:1;margin-top:-8px;font-variant-numeric:tabular-nums;position:relative}
.pct small{font-size:1rem;color:var(--muted);font-weight:500}
.sub{color:var(--muted);font-size:.8rem;margin-top:4px;position:relative}
.band{display:inline-block;margin-top:12px;padding:7px 16px;border-radius:99px;font-weight:600;font-size:.92rem;position:relative;
  color:var(--band);background:color-mix(in srgb,var(--band) 14%,transparent);border:1px solid color-mix(in srgb,var(--band) 40%,transparent)}
.tag{color:var(--muted);font-size:.86rem;margin:9px auto 0;max-width:300px;position:relative}
.decision{margin-top:8px;font-size:.78rem;color:var(--muted);position:relative}
.decision b{color:var(--text)}
.scale{display:flex;justify-content:space-between;font-size:.68rem;color:var(--muted);margin:2px 12px 0;position:relative}
.busy .pct{opacity:.55}

/* loan cost card */
.stack{display:grid;gap:10px;margin-top:14px}
.stat{display:flex;justify-content:space-between;align-items:center;background:rgba(255,255,255,.04);border:1px solid var(--line);border-radius:14px;padding:13px 15px}
.stat span{font-size:.7rem;color:var(--muted);letter-spacing:.06em}
.stat b{font-family:'Sora','DM Sans',system-ui,sans-serif;font-size:1.15rem;font-variant-numeric:tabular-nums}
.btns{display:flex;flex-direction:column;gap:10px;margin-top:14px}
.btns button{flex:1;cursor:pointer;padding:11px;border-radius:12px;border:1px solid var(--line);background:transparent;color:var(--text);font:inherit;font-size:.85rem;transition:.2s}
.btns button:hover{background:var(--panel);border-color:var(--teal)}
.err{color:var(--high);font-size:.84rem;margin-top:10px;min-height:1.2em}

.drivers h4,.global h4{font-size:.95rem}
.drivers p,.global p{font-size:.76rem;color:var(--muted);margin:3px 0 12px}
.drv{display:grid;grid-template-columns:118px 1fr 48px;gap:10px;align-items:center;font-size:.78rem;margin-top:11px}
.drv .name{line-height:1.25}.drv .name small{display:block;color:var(--muted);font-size:.7rem}
.dbar{position:relative;height:8px;border-radius:99px;background:rgba(255,255,255,.07)}
.dbar::after{content:"";position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:rgba(255,255,255,.25)}
.dbar i{position:absolute;top:0;height:100%;border-radius:99px;transition:width .8s cubic-bezier(.2,.8,.2,1)}
.dbar i.up{left:50%;background:var(--high)}.dbar i.down{right:50%;background:var(--low)}
.drv .val{text-align:right;font-variant-numeric:tabular-nums;font-weight:600}
.drv .val.up{color:var(--high)}.drv .val.down{color:var(--low)}
.legend{display:flex;justify-content:space-between;font-size:.68rem;color:var(--muted);margin:10px 48px 0 128px}
.grow{margin-top:10px}
.grow .row{display:flex;justify-content:space-between;font-size:.78rem;margin-bottom:5px}
.meter{height:6px;border-radius:99px;background:rgba(255,255,255,.08);overflow:hidden}
.meter i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--teal),var(--blue))}
footer{margin-top:30px;text-align:center;color:var(--muted);font-size:.76rem}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
</head>
<body>
<div class="bg"><div class="dots"></div><div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div></div>

<div class="wrap">
  <header>
    <div class="brand"><div class="logo">🔍</div> LoanLens AI</div>
    <div class="pill"><span class="live"></span> Live scoring · XGBoost · <b id="trees">100</b> trees</div>
  </header>

  <section class="hero">
    <div>
      <h1>See the <span class="grad">default risk</span> before the loan is signed.</h1>
      <p>Move any slider and the score updates instantly, with the factors behind it.</p>
    </div>
    <div class="presets" id="presets"><span>Try an example:</span></div>
  </section>

  <!-- Row 1: results -->
  <section class="band-row">
    <div class="card result low" id="result">
      <div class="eyebrow">Default probability</div>
      <div class="gauge"><svg viewBox="0 0 240 135" id="gsvg"></svg></div>
      <div class="scale"><span>0%</span><span>10%</span><span>25%</span><span>60%+</span></div>
      <div class="pct" id="pct">--<small>%</small></div>
      <div class="sub">chance of default</div>
      <div class="band" id="band">Scoring…</div>
      <div class="tag" id="tag">Adjust the application to see its risk.</div>
      <div class="decision" id="decision"></div>
    </div>

    <div class="card costs">
      <div class="eyebrow">Loan cost</div>
      <div class="stack">
        <div class="stat"><span>MONTHLY EMI</span><b id="emi">--</b></div>
        <div class="stat"><span>TOTAL INTEREST</span><b id="int">--</b></div>
        <div class="stat"><span>TOTAL REPAID</span><b id="tot">--</b></div>
      </div>
      <div class="btns">
        <button id="random">🎲 Surprise me</button>
        <button id="reset">↺ Reset</button>
      </div>
      <div class="err" id="err"></div>
    </div>

    <div class="card drivers">
      <h4>Why this score?</h4>
      <p>How much each factor pushes the default probability, in percentage points.</p>
      <div id="drivers"></div>
      <div class="legend"><span>← lowers risk</span><span>raises risk →</span></div>
    </div>

    <div class="card global">
      <h4>What the model weighs most</h4>
      <p>Feature importance across the whole trained model.</p>
      <div id="global"></div>
    </div>
  </section>

  <!-- Row 2: inputs side by side -->
  <main class="form-row" id="form"></main>

  <footer>Built with Flask + XGBoost · A statistical estimate, not a lending decision or financial advice.</footer>
</div>

<script>
let META = null, state = {}, timer = null, seq = 0, lastPct = 0;
const $ = (s, el = document) => el.querySelector(s);
const nf = (v, d = 0) => Number(v).toLocaleString(undefined, {minimumFractionDigits: d, maximumFractionDigits: d});

/* ---------- gauge ---------- */
const MAXP = 0.6, CX = 120, CY = 120, R = 92;
function pt(f){ const a = Math.PI * (1 - f); return [CX + R * Math.cos(a), CY - R * Math.sin(a)]; }
function arc(f0, f1){ const [x0,y0] = pt(f0), [x1,y1] = pt(f1); return `M${x0.toFixed(2)} ${y0.toFixed(2)} A${R} ${R} 0 0 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`; }
function drawGauge(){
  const g = 0.012, segs = [[0, .10/MAXP, 'var(--low)'], [.10/MAXP, .25/MAXP, 'var(--mid)'], [.25/MAXP, 1, 'var(--high)']];
  $('#gsvg').innerHTML =
    segs.map(([a,b,c]) => `<path d="${arc(a + g, b - g)}" stroke="${c}" stroke-width="16" fill="none" opacity=".9" stroke-linecap="round"/>`).join('') +
    `<g class="needle" id="needle"><line x1="120" y1="120" x2="40" y2="120" stroke="#fff" stroke-width="3.2" stroke-linecap="round"/>
     <circle cx="120" cy="120" r="9" fill="#0b1220" stroke="#fff" stroke-width="3"/></g>`;
}
function setNeedle(p){
  const f = Math.min(Math.max(p / MAXP, 0), 1);
  $('#needle').style.transform = `rotate(${(f * 180).toFixed(1)}deg)`;
}

/* ---------- form ---------- */
async function init(){
  META = await (await fetch('/api/meta')).json();
  $('#trees').textContent = META.n_trees || '—';
  META.fields.forEach(f => state[f.key] = f.default);
  drawGauge(); buildForm(); buildPresets(); buildGlobal();
  predict();
}
function scoreLabel(v){ return v < 580 ? 'Poor' : v < 670 ? 'Fair' : v < 740 ? 'Good' : v < 800 ? 'Very good' : 'Exceptional'; }

function buildForm(){
  const form = $('#form'); form.innerHTML = '';
  META.groups.forEach(g => {
    const card = document.createElement('section'); card.className = 'card';
    card.innerHTML = `<div class="card-head"><div class="ico">${g.icon}</div><div><h3>${g.title}</h3><small>${g.blurb}</small></div></div><div class="fields"></div>`;
    const box = $('.fields', card);
    META.fields.filter(f => f.group === g.id).forEach(f => box.appendChild(makeField(f)));
    form.appendChild(card);
  });
}
function makeField(f){
  const w = document.createElement('div'); w.className = 'field' + (f.kind === 'chips' && f.options.length > 3 ? ' wide' : '');
  w.dataset.key = f.key;
  if(f.kind === 'slider'){
    w.innerHTML = `<label for="${f.key}">${f.label}<span><output></output></span></label>
      <input type="range" id="${f.key}" class="${f.special === 'score' ? 'score' : ''}" min="${f.min}" max="${f.max}" step="${f.step}" value="${f.default}">`;
    $('input', w).addEventListener('input', e => { state[f.key] = Number(e.target.value); paint(f); schedule(); });
  } else if(f.kind === 'chips'){
    w.innerHTML = `<label>${f.label}</label><div class="chips">` +
      f.options.map(o => `<button type="button" data-v="${o.value}">${o.label}</button>`).join('') + `</div>` +
      (f.hint ? `<div class="hint">${f.hint}</div>` : '');
    $('.chips', w).addEventListener('click', e => { const b = e.target.closest('button'); if(!b) return; state[f.key] = Number(b.dataset.v); paint(f); schedule(); });
  } else {
    w.innerHTML = `<label>${f.label}</label><div class="seg">` +
      f.options.map(o => `<button type="button" data-v="${o.value}">${o.label}</button>`).join('') + `</div>`;
    $('.seg', w).addEventListener('click', e => { const b = e.target.closest('button'); if(!b) return; state[f.key] = Number(b.dataset.v); paint(f); schedule(); });
  }
  setTimeout(() => paint(f), 0);
  return w;
}
function paint(f){
  const w = $(`.field[data-key="${f.key}"]`); if(!w) return;
  const v = state[f.key];
  if(f.kind === 'slider'){
    const r = $('input', w);
    r.value = v; r.style.setProperty('--p', ((v - f.min) / (f.max - f.min) * 100) + '%');
    let t = nf(v, f.decimals || 0) + (f.unit ? ' ' + f.unit : '');
    $('output', w).innerHTML = t + (f.special === 'score' ? `<span class="scorebadge">${scoreLabel(v)}</span>` : '');
  } else {
    w.querySelectorAll('button').forEach(b => b.classList.toggle('on', Number(b.dataset.v) === Number(v)));
  }
}
function setValue(key, val){ state[key] = Number(val); paint(META.fields.find(f => f.key === key)); }

function buildPresets(){
  const box = $('#presets');
  Object.keys(META.presets).forEach(name => {
    const b = document.createElement('button'); b.className = 'chip-btn'; b.textContent = name;
    b.onclick = () => { Object.entries(META.presets[name]).forEach(([k,v]) => setValue(k, v)); predict(); };
    box.appendChild(b);
  });
}
function buildGlobal(){
  if(!META.importances.length){ $('#global').innerHTML = ''; return; }
  const max = Math.max(...META.importances.map(i => i.value));
  $('#global').innerHTML = META.importances.map(i => `
    <div class="grow"><div class="row"><span>${i.label}</span><span>${(i.value*100).toFixed(1)}%</span></div>
    <div class="meter"><i style="width:${i.value/max*100}%"></i></div></div>`).join('');
}

/* ---------- predict ---------- */
function schedule(){ clearTimeout(timer); $('#result').classList.add('busy'); timer = setTimeout(predict, 280); }
async function predict(){
  const my = ++seq, err = $('#err'); err.textContent = '';
  try{
    const res = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(state)});
    const d = await res.json();
    if(my !== seq) return;
    if(!res.ok) throw new Error(d.error || 'Prediction failed');
    show(d);
  }catch(e){ if(my === seq) err.textContent = e.message; }
  if(my === seq) $('#result').classList.remove('busy');
}
function show(d){
  const box = $('#result');
  box.classList.remove('low','mid','high'); box.classList.add(d.band);
  setNeedle(d.probability);
  countTo($('#pct'), lastPct, d.probability * 100); lastPct = d.probability * 100;
  $('#band').textContent = d.band_label;
  $('#tag').textContent = d.tagline;
  $('#decision').innerHTML = `Model call at the 50% cutoff: <b>${d.decision}</b>`;
  $('#emi').textContent = nf(d.emi.monthly);
  $('#int').textContent = nf(d.emi.interest);
  $('#tot').textContent = nf(d.emi.total);
  renderDrivers(d.drivers);
}
function countTo(el, from, to){
  const t0 = performance.now();
  (function tick(t){
    const k = Math.min(1, (t - t0) / 550), e = 1 - Math.pow(1 - k, 3);
    el.innerHTML = (from + (to - from) * e).toFixed(1) + '<small>%</small>';
    if(k < 1) requestAnimationFrame(tick);
  })(t0);
}
function renderDrivers(list){
  if(!list.length){ $('#drivers').innerHTML = '<div class="hint">Explanations are not available right now.</div>'; return; }
  const max = Math.max(...list.map(x => Math.abs(x.delta)), 0.5);
  $('#drivers').innerHTML = list.map(x => {
    const up = x.delta >= 0, w = Math.min(Math.abs(x.delta) / max, 1) * 50;
    return `<div class="drv"><div class="name">${x.label}<small>${x.value}</small></div>
      <div class="dbar"><i class="${up ? 'up' : 'down'}" style="width:${w}%"></i></div>
      <div class="val ${up ? 'up' : 'down'}">${up ? '+' : '−'}${Math.abs(x.delta).toFixed(1)}</div></div>`;
  }).join('');
}

/* ---------- extras ---------- */
function randomize(){
  META.fields.forEach(f => {
    if(f.kind === 'slider'){
      const n = f.min + Math.random() * (f.max - f.min);
      setValue(f.key, (Math.round(n / f.step) * f.step).toFixed(f.decimals || 0));
    } else setValue(f.key, f.options[Math.floor(Math.random() * f.options.length)].value);
  });
  predict();
}
function resetAll(){ META.fields.forEach(f => setValue(f.key, f.default)); predict(); }
$('#random').onclick = randomize; $('#reset').onclick = resetAll;
init();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
