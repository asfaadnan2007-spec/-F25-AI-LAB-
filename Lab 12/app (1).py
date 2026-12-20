import os
import joblib
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_svr.pkl")
model = joblib.load(MODEL_PATH)          # load the saved Lab 11 model once       # load the saved Lab 11 model once

# Dropdown options. The position in each list = the LabelEncoder number
# (alphabetical order), so the form sends the same numbers the model was trained on.
CHOICES = [
    ("gender", "Gender", ["female", "male"]),
    ("race", "Race/ethnicity", ["group A", "group B", "group C", "group D", "group E"]),
    ("edu", "Parental education", ["associate's degree", "bachelor's degree", "high school",
                                   "master's degree", "some college", "some high school"]),
    ("lunch", "Lunch", ["free/reduced", "standard"]),
    ("prep", "Test preparation course", ["completed", "none"]),
]

PAGE = """
<h2>Math Score Predictor</h2>
<form method="post">
  {% for name, label, options in choices %}
    <p>{{ label }}:
      <select name="{{ name }}">
        {% for o in options %}<option value="{{ loop.index0 }}">{{ o }}</option>{% endfor %}
      </select></p>
  {% endfor %}
  <p>Reading score (0-100): <input name="reading" value="{{ request.form.reading }}"></p>
  <p>Writing score (0-100): <input name="writing" value="{{ request.form.writing }}"></p>
  <button>Predict</button>
</form>
{% if error %}<p style="color:red">{{ error }}</p>{% endif %}
{% if result is not none %}
  <h3>Predicted math score: {{ result }}</h3>
  <p><small>This is a model estimate, not a guaranteed result.</small></p>
{% endif %}
"""


@app.route("/", methods=["GET", "POST"])
def home():
    result, error = None, None
    if request.method == "POST":
        try:
            # order must match X_train: gender, race, edu, lunch, prep, reading, writing
            features = []
            for name, label, options in CHOICES:
                code = int(request.form[name])
                if not 0 <= code < len(options):
                    raise ValueError(f"Invalid choice for {label}.")
                features.append(code)
            for name in ("reading", "writing"):
                score = float(request.form[name])
                if not 0 <= score <= 100:
                    raise ValueError(f"{name.capitalize()} score must be between 0 and 100.")
                features.append(score)
            result = round(float(model.predict(np.array([features]))[0]), 1)
        except (ValueError, KeyError):
            error = "Invalid input: scores must be numbers between 0 and 100."
    return render_template_string(PAGE, choices=CHOICES, result=result, error=error)


if __name__ == "__main__":
    app.run()
