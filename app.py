import os
import pickle

import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "linear.pkl"), "rb") as f:
    model = pickle.load(f)

# name, label, min, max, step, default
FIELDS = [
    ("Square_Footage", "Area (sq ft)", 500, 5000, 1, 2000),
    ("Num_Bedrooms", "Bedrooms", 1, 5, 1, 3),
    ("Num_Bathrooms", "Bathrooms", 1, 3, 1, 2),
    ("Year_Built", "Year built", 1950, 2026, 1, 2000),
    ("Lot_Size", "Lot size", 0.5, 5, 0.01, 2.5),
    ("Garage_Size", "Garage (cars)", 0, 2, 1, 1),
    ("Neighborhood_Quality", "Neighbourhood quality (1-10)", 1, 10, 1, 5),
]


@app.route("/", methods=["GET", "POST"])
def home():
    values = {f[0]: f[5] for f in FIELDS}
    price = error = None

    if request.method == "POST":
        try:
            for name, label, low, high, _, _ in FIELDS:
                value = float(request.form[name])
                if not low <= value <= high:
                    raise ValueError(f"{label} must be between {low} and {high}.")
                values[name] = int(value) if value.is_integer() else value

            row = pd.DataFrame([values], columns=model.feature_names_in_)
            result = float(model.predict(row)[0])
            if result < 0:
                error = "These values are outside what the model can estimate."
            else:
                price = f"{result:,.0f}"
        except KeyError:
            error = "Please fill in every field."
        except ValueError as exc:
            error = str(exc)

    return render_template("index.html", fields=FIELDS, values=values,
                           price=price, error=error)


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
