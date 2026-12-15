"""Offline CareerCompass demo. Run with python app.py."""
import json

import joblib
import pandas as pd
from flask import Flask, render_template, request

from predict import ACTIVITIES, DATA, MODEL, recommend

app = Flask(__name__)
model = joblib.load(MODEL / "career_model.pkl")
features = list(model.feature_names_in_)
questions = ACTIVITIES + features[len(ACTIVITIES):]
metrics = json.loads((MODEL / "metrics.json").read_text())
comparison = pd.read_csv(MODEL / "comparison.csv")
descriptions = pd.read_csv(DATA / "occupation_data.csv").set_index("Title")["Description"].to_dict()
projects = {
    "Computing and maths": "Use a spreadsheet or Python to analyse a public dataset. Make a chart and explain one pattern you found.",
    "Business and finance": "Build a budget for a campus event. Estimate costs, set a ticket price and calculate the break-even point.",
    "Education and libraries": "Teach a friend a new concept in five minutes. Ask what was unclear and revise the lesson.",
    "Healthcare": "Interview a healthcare professional about their day and compare the training routes for two roles.",
    "Natural and social sciences": "Choose a question about your surroundings, collect observations for a week and plot the results.",
    "Architecture and engineering": "Sketch a room to scale, then redesign it to improve accessibility within the same space.",
    "Arts, media and sports": "Create a short photo story about a local event and ask two viewers for feedback.",
    "Sales": "Interview three potential users about a product, then write a short pitch based on their needs.",
}


@app.get("/")
def home():
    return render_template("home.html")


@app.get("/assessment")
def assessment():
    return render_template("assessment.html", questions=questions)


@app.post("/results")
def results():
    answers = [request.form.getlist(str(i)) for i in range(len(features))]
    if any(len(a) != 1 or a[0] not in ("1", "2", "3", "4", "5") for a in answers):
        return render_template("assessment.html", questions=questions,
                               error="Please complete all 20 ratings before submitting."), 400
    field, titles = recommend([int(a[0]) for a in answers], model)
    return render_template("results.html", field=field, project=projects[field],
                           jobs=[(title, descriptions[title]) for title in titles])


@app.get("/insights")
def insights():
    return render_template("insights.html", m=metrics,
                           rows=comparison[comparison.inputs == 20].sort_values(
                               "cv_accuracy", ascending=False).to_dict("records"))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5055)


