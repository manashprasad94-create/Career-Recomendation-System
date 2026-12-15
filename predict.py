"""Run a sample profile or an assessment using the selected model."""
import argparse

import joblib
import pandas as pd

from train_model import DATA, MODEL

ACTIVITIES = [
    "Building or fixing things", "Investigating complex problems",
    "Creating art or original ideas", "Teaching or helping people",
    "Leading or persuading others", "Organising records and details",
]
DEMO = [2, 5, 2, 2, 2, 4, 5, 2, 1, 1, 2, 1, 1, 2, 1, 5, 2, 1, 1, 2]


def recommend(scores, model=None):
    if model is None:
        model = joblib.load(MODEL / "career_model.pkl")
    features = list(model.feature_names_in_)
    if len(scores) != len(features) or not all(1 <= x <= 5 for x in scores):
        raise ValueError(f"Provide {len(features)} ratings from 1 to 5.")
    profile = pd.DataFrame([scores], columns=features)
    field = model.predict(profile)[0]
    # Rank example occupations within the predicted field by squared distance.
    data = pd.read_csv(DATA / "career_dataset.csv")
    candidates = data[data["Career"] == field]
    distances = (candidates[features] - profile.iloc[0]).pow(2).sum(axis=1)
    return field, candidates.loc[distances.nsmallest(3).index, "Title"].tolist()


def assess(features):
    scores = []
    for i, label in enumerate(ACTIVITIES + features[6:]):
        if i == 0:
            print("How much would you enjoy each activity? (1 = very little, 5 = very much)")
        if i == 6:
            print("How important should each subject be in your work? (1 = low, 5 = high)")
        while True:
            answer = input(f"{i+1}/{len(features)} {label} [1-5] ").strip()
            if answer in ("1", "2", "3", "4", "5"):
                scores.append(int(answer))
                break
            print("Please enter a whole number from 1 to 5.")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Use a sample profile")
    args = parser.parse_args()
    model = joblib.load(MODEL / "career_model.pkl")
    features = list(model.feature_names_in_)
    field, examples = recommend(DEMO[:len(features)] if args.demo else assess(features), model)
    print("Field to explore:", field)
    for title in examples:
        print("-", title)
