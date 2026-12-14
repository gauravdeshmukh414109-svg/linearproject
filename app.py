import json
import os
import pickle

import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "linear.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURES = list(model.feature_names_in_)
CURRENCY = "$"  # इथे ₹ वगैरे बदलू शकता

# प्रत्येक input साठी slider ची माहिती (min, max, step, default)
FIELDS = {
    "Square_Footage":       {"label": "Square Footage",       "icon": "📐", "min": 500,  "max": 6000, "step": 50,  "default": 1800, "unit": "sq ft"},
    "Num_Bedrooms":         {"label": "Bedrooms",             "icon": "🛏️", "min": 1,    "max": 8,    "step": 1,   "default": 3,    "unit": ""},
    "Num_Bathrooms":        {"label": "Bathrooms",            "icon": "🛁", "min": 1,    "max": 6,    "step": 1,   "default": 2,    "unit": ""},
    "Year_Built":           {"label": "Year Built",           "icon": "🏗️", "min": 1900, "max": 2025, "step": 1,   "default": 2000, "unit": ""},
    "Lot_Size":             {"label": "Lot Size",             "icon": "🌳", "min": 0.1,  "max": 10,   "step": 0.1, "default": 1.5,  "unit": ""},
    "Garage_Size":          {"label": "Garage Size",          "icon": "🚗", "min": 0,    "max": 4,    "step": 1,   "default": 1,    "unit": "cars"},
    "Neighborhood_Quality": {"label": "Neighborhood Quality", "icon": "🏙️", "min": 1,    "max": 10,   "step": 1,   "default": 5,    "unit": "/ 10"},
}

# model मधील feature क्रमानुसार fields (model मध्ये नसलेला असेल तर generic slider)
UI_FIELDS = []
for name in FEATURES:
    cfg = FIELDS.get(
        name,
        {"label": name.replace("_", " "), "icon": "🔹", "min": 0, "max": 100, "step": 1, "default": 10, "unit": ""},
    )
    UI_FIELDS.append({"name": name, **cfg})

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House Price Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap" rel="stylesheet">
<style>
  :root{
    --bg1:#0f0c29; --bg2:#302b63; --bg3:#24243e;
    --accent1:#00f5d4; --accent2:#9b5de5; --accent3:#f15bb5;
    --glass:rgba(255,255,255,.08); --glass-border:rgba(255,255,255,.18);
    --text:#f4f4ff; --muted:#b9b6d9;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{
    font-family:'Poppins',system-ui,sans-serif; color:var(--text); min-height:100vh;
    background:linear-gradient(135deg,var(--bg1),var(--bg2),var(--bg3));
    background-size:300% 300%; animation:bgShift 18s ease infinite;
    overflow-x:hidden; padding:32px 16px;
  }
  @keyframes bgShift{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}

  /* तरंगणारे blobs */
  .blob{position:fixed;border-radius:50%;filter:blur(70px);opacity:.45;z-index:0;animation:float 14s ease-in-out infinite}
  .b1{width:380px;height:380px;background:var(--accent2);top:-100px;left:-100px}
  .b2{width:320px;height:320px;background:var(--accent1);bottom:-80px;right:-60px;animation-delay:-5s}
  .b3{width:260px;height:260px;background:var(--accent3);top:45%;left:60%;animation-delay:-9s}
  @keyframes float{0%,100%{transform:translate(0,0) scale(1)}33%{transform:translate(40px,-50px) scale(1.1)}66%{transform:translate(-40px,30px) scale(.95)}}

  .wrap{position:relative;z-index:1;max-width:980px;margin:0 auto}
  header{text-align:center;margin-bottom:28px;animation:fadeDown .9s ease both}
  header h1{
    font-size:clamp(2rem,5vw,3.2rem);font-weight:700;
    background:linear-gradient(90deg,var(--accent1),var(--accent2),var(--accent3),var(--accent1));
    background-size:300% auto;-webkit-background-clip:text;background-clip:text;color:transparent;
    animation:shine 6s linear infinite;
  }
  header p{color:var(--muted);margin-top:8px;font-weight:300}
  @keyframes shine{to{background-position:300% center}}
  @keyframes fadeDown{from{opacity:0;transform:translateY(-24px)}to{opacity:1;transform:none}}
  @keyframes fadeUp{from{opacity:0;transform:translateY(28px)}to{opacity:1;transform:none}}

  .card{
    background:var(--glass);border:1px solid var(--glass-border);border-radius:24px;
    backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);
    padding:28px;box-shadow:0 20px 60px rgba(0,0,0,.35);animation:fadeUp .9s ease .15s both;
  }
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:18px}
  .field{
    background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.1);border-radius:18px;padding:16px 18px;
    transition:transform .25s ease,border-color .25s ease,box-shadow .25s ease;
    opacity:0;animation:fadeUp .7s ease forwards;
  }
  .field:hover{transform:translateY(-4px);border-color:var(--accent1);box-shadow:0 10px 30px rgba(0,245,212,.15)}
  .field .top{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}
  .field .name{display:flex;align-items:center;gap:10px;font-weight:600;font-size:.95rem}
  .field .icon{font-size:1.4rem;display:inline-block;transition:transform .3s}
  .field:hover .icon{transform:scale(1.25) rotate(-8deg)}
  .field .val{
    font-weight:700;color:var(--accent1);background:rgba(0,245,212,.1);
    padding:4px 12px;border-radius:999px;font-size:.9rem;min-width:70px;text-align:center;
  }
  input[type=range]{
    -webkit-appearance:none;appearance:none;width:100%;height:8px;border-radius:99px;outline:none;cursor:pointer;
    background:linear-gradient(90deg,var(--accent1) var(--p,50%),rgba(255,255,255,.15) var(--p,50%));
  }
  input[type=range]::-webkit-slider-thumb{
    -webkit-appearance:none;width:22px;height:22px;border-radius:50%;border:3px solid #fff;
    background:linear-gradient(135deg,var(--accent2),var(--accent3));box-shadow:0 0 14px var(--accent2);transition:transform .15s;
  }
  input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.25)}
  input[type=range]::-moz-range-thumb{
    width:20px;height:20px;border-radius:50%;border:3px solid #fff;
    background:linear-gradient(135deg,var(--accent2),var(--accent3));box-shadow:0 0 14px var(--accent2);
  }
  .range-labels{display:flex;justify-content:space-between;color:var(--muted);font-size:.72rem;margin-top:6px}

  .actions{display:flex;justify-content:center;margin-top:28px}
  button{
    position:relative;overflow:hidden;border:none;cursor:pointer;color:#10101e;font-family:inherit;
    font-size:1.1rem;font-weight:700;padding:16px 48px;border-radius:999px;
    background:linear-gradient(90deg,var(--accent1),var(--accent2),var(--accent3));background-size:200% auto;
    transition:transform .2s,box-shadow .3s,background-position .6s;
    box-shadow:0 10px 30px rgba(155,93,229,.45);animation:pulse 2.4s ease-in-out infinite;
  }
  button:hover{transform:translateY(-3px) scale(1.04);background-position:right center;box-shadow:0 16px 40px rgba(241,91,181,.5)}
  button:active{transform:scale(.97)}
  button:disabled{opacity:.7;cursor:wait;animation:none}
  @keyframes pulse{0%,100%{box-shadow:0 10px 30px rgba(155,93,229,.45)}50%{box-shadow:0 10px 46px rgba(0,245,212,.55)}}
  .ripple{position:absolute;border-radius:50%;background:rgba(255,255,255,.6);transform:scale(0);animation:rip .6s linear;pointer-events:none}
  @keyframes rip{to{transform:scale(4);opacity:0}}

  .result{
    margin-top:28px;text-align:center;padding:28px;border-radius:22px;display:none;
    background:linear-gradient(135deg,rgba(0,245,212,.14),rgba(155,93,229,.18),rgba(241,91,181,.14));
    border:1px solid var(--glass-border);
  }
  .result.show{display:block;animation:pop .7s cubic-bezier(.2,1.4,.4,1) both}
  @keyframes pop{from{opacity:0;transform:scale(.6)}to{opacity:1;transform:scale(1)}}
  .result .label{color:var(--muted);letter-spacing:.2em;text-transform:uppercase;font-size:.8rem}
  .result .price{
    font-size:clamp(2.2rem,7vw,4rem);font-weight:700;margin-top:6px;
    background:linear-gradient(90deg,var(--accent1),#fff,var(--accent3));-webkit-background-clip:text;background-clip:text;color:transparent;
  }
  .error{color:#ff8fa3;margin-top:18px;text-align:center;display:none}
  .spinner{display:inline-block;width:18px;height:18px;border:3px solid rgba(0,0,0,.25);border-top-color:#10101e;border-radius:50%;animation:spin .7s linear infinite;vertical-align:-3px;margin-right:8px}
  @keyframes spin{to{transform:rotate(360deg)}}
  footer{text-align:center;color:var(--muted);font-size:.8rem;margin-top:22px;font-weight:300}
</style>
</head>
<body>
<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>

<div class="wrap">
  <header>
    <h1>🏠 House Price Predictor</h1>
    <p>Slider हलवा आणि Linear Regression model कडून लगेच अंदाजे किंमत मिळवा</p>
  </header>

  <div class="card">
    <div class="grid" id="grid"></div>
    <div class="actions"><button id="btn" type="button">✨ Predict Price</button></div>
    <div class="error" id="err"></div>
    <div class="result" id="result">
      <div class="label">Estimated Price</div>
      <div class="price" id="price">0</div>
    </div>
  </div>
  <footer>Powered by scikit-learn · Linear Regression · Flask on Render</footer>
</div>

<script>
const FIELDS = __FIELDS__;
const CURRENCY = "__CURRENCY__";
const grid = document.getElementById('grid');

function fmt(v, step){ return step < 1 ? Number(v).toFixed(1) : Number(v).toLocaleString(); }

FIELDS.forEach((f, i) => {
  const el = document.createElement('div');
  el.className = 'field';
  el.style.animationDelay = (0.25 + i * 0.09) + 's';
  el.innerHTML = `
    <div class="top">
      <div class="name"><span class="icon">${f.icon}</span>${f.label}</div>
      <div class="val" id="v_${f.name}"></div>
    </div>
    <input type="range" id="${f.name}" min="${f.min}" max="${f.max}" step="${f.step}" value="${f.default}">
    <div class="range-labels"><span>${fmt(f.min, f.step)}</span><span>${fmt(f.max, f.step)}</span></div>`;
  grid.appendChild(el);

  const input = el.querySelector('input');
  const val = el.querySelector('.val');
  const update = () => {
    val.textContent = fmt(input.value, f.step) + (f.unit ? ' ' + f.unit : '');
    input.style.setProperty('--p', ((input.value - f.min) / (f.max - f.min) * 100) + '%');
    val.animate([{transform:'scale(1.2)'},{transform:'scale(1)'}], {duration:180});
  };
  input.addEventListener('input', update);
  update();
});

function countUp(el, target, duration = 1400){
  const start = performance.now();
  const ease = t => 1 - Math.pow(1 - t, 4);
  function frame(now){
    const t = Math.min((now - start) / duration, 1);
    const v = target * ease(t);
    el.textContent = CURRENCY + Math.round(v).toLocaleString();
    if (t < 1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

const btn = document.getElementById('btn');
btn.addEventListener('click', async (e) => {
  // ripple effect
  const r = document.createElement('span');
  const rect = btn.getBoundingClientRect();
  const size = Math.max(rect.width, rect.height);
  r.className = 'ripple';
  r.style.width = r.style.height = size + 'px';
  r.style.left = (e.clientX - rect.left - size / 2) + 'px';
  r.style.top = (e.clientY - rect.top - size / 2) + 'px';
  btn.appendChild(r);
  setTimeout(() => r.remove(), 600);

  const payload = {};
  FIELDS.forEach(f => payload[f.name] = parseFloat(document.getElementById(f.name).value));

  const err = document.getElementById('err');
  const res = document.getElementById('result');
  err.style.display = 'none';
  btn.disabled = true;
  const old = btn.innerHTML;
  btn.innerHTML = '<span class="spinner"></span>Predicting...';

  try {
    const resp = await fetch('/predict', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Something went wrong');
    res.classList.remove('show'); void res.offsetWidth; res.classList.add('show');
    countUp(document.getElementById('price'), data.prediction);
    res.scrollIntoView({behavior: 'smooth', block: 'center'});
  } catch (ex) {
    err.textContent = '⚠️ ' + ex.message;
    err.style.display = 'block';
  } finally {
    btn.disabled = false;
    btn.innerHTML = old;
  }
});
</script>
</body>
</html>
"""


@app.route("/")
def index():
    html = PAGE.replace("__FIELDS__", json.dumps(UI_FIELDS)).replace("__CURRENCY__", CURRENCY)
    return html


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    try:
        row = {name: float(data[name]) for name in FEATURES}
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid or missing input: {exc}"}), 400

    df = pd.DataFrame([row], columns=FEATURES)
    prediction = float(model.predict(df)[0])
    return jsonify({"prediction": prediction})


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
