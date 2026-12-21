import os
import joblib
import pandas as pd
from flask import Flask, request, render_template_string

app = Flask(__name__)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "titanic_pipeline.pkl")
model = joblib.load(MODEL_PATH)          # load the saved pipeline once

# Dropdown options (the pipeline does the encoding)
SEX = ["female", "male"]
EMBARKED = ["C", "Q", "S"]

PAGE = """
<h2>Titanic Survival Predictor</h2>
<form method="post">
  <p>Passenger class:
    <select name="pclass">
      {% for p in [1, 2, 3] %}<option value="{{ p }}">{{ p }}</option>{% endfor %}
    </select></p>
  <p>Sex:
    <select name="sex">
      {% for s in sex %}<option value="{{ s }}">{{ s }}</option>{% endfor %}
    </select></p>
  <p>Age (0-100): <input name="age" value="{{ request.form.age }}"></p>
  <p>Siblings/spouses aboard (SibSp): <input name="sibsp" value="{{ request.form.sibsp }}"></p>
  <p>Parents/children aboard (Parch): <input name="parch" value="{{ request.form.parch }}"></p>
  <p>Fare: <input name="fare" value="{{ request.form.fare }}"></p>
  <p>Port of embarkation:
    <select name="embarked">
      {% for e in embarked %}<option value="{{ e }}">{{ e }}</option>{% endfor %}
    </select></p>
  <button>Predict</button>
</form>
{% if error %}<p style="color:red">{{ error }}</p>{% endif %}
{% if result %}
  <h3>Prediction: {{ result }}</h3>
  <p><small>This is a model estimate, not a guaranteed outcome.</small></p>
{% endif %}
"""


def number(name, low, high):
    """Read a form value as a number and check it is inside the allowed range."""
    value = float(request.form[name])
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}.")
    return value


@app.route("/", methods=["GET", "POST"])
def home():
    result, error = None, None
    if request.method == "POST":
        try:
            pclass = int(request.form["pclass"])
            sex = request.form["sex"]
            embarked = request.form["embarked"]
            if pclass not in (1, 2, 3) or sex not in SEX or embarked not in EMBARKED:
                raise ValueError("Invalid dropdown choice.")
            row = {"Pclass": pclass, "Sex": sex, "Age": number("age", 0, 100),
                   "SibSp": number("sibsp", 0, 10), "Parch": number("parch", 0, 10),
                   "Fare": number("fare", 0, 600), "Embarked": embarked}
            pred = int(model.predict(pd.DataFrame([row]))[0])
            result = "Passenger Survived" if pred == 1 else "Passenger Did Not Survive"
        except (ValueError, KeyError):
            error = ("Invalid input: age 0-100, SibSp and Parch 0-10, "
                     "and fare 0-600 must be numbers.")
    return render_template_string(PAGE, sex=SEX, embarked=EMBARKED, result=result, error=error)


if __name__ == "__main__":
        app.run(port=5001)
