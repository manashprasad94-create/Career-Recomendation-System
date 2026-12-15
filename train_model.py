"""Build a quiz-ready dataset and evaluate a career field classifier."""
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
from sklearn.tree import DecisionTreeClassifier, plot_tree

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
MODEL = ROOT / "model"
GRAPHS = ROOT / "static" / "graphs"
CODE = "O*NET-SOC Code"
FIELDS = {
    "13": "Business and finance", "15": "Computing and maths",
    "17": "Architecture and engineering", "19": "Natural and social sciences",
    "25": "Education and libraries", "27": "Arts, media and sports",
    "29": "Healthcare", "31": "Healthcare", "41": "Sales",
}
INTERESTS = ["Realistic", "Investigative", "Artistic", "Social",
             "Enterprising", "Conventional"]
SUBJECTS = ["Computers and Electronics", "Engineering and Technology",
            "Biology", "Economics and Accounting", "Education and Training",
            "Medicine and Dentistry"]
BASE = INTERESTS + SUBJECTS
EXTRA = ["Sales and Marketing", "Communications and Media", "Fine Arts",
         "Mathematics", "Physics", "Chemistry", "Psychology", "Design"]
FEATURES = BASE + EXTRA


def ratings(filename, scale, columns):
    rows = pd.read_csv(DATA / filename)
    rows = rows[rows["Scale ID"] == scale]
    return rows.pivot(index=CODE, columns="Element Name", values="Data Value")[columns]


def prepare_data():
    interests = ratings("career_interest_types.csv", "OI", INTERESTS)
    # Convert 1–7 interest ratings to the same 1–5 scale as knowledge importance.
    interests = 1 + (interests - 1) * 4 / 6
    knowledge = ratings("knowledge.csv", "IM", SUBJECTS + EXTRA)
    titles = pd.read_csv(DATA / "occupation_data.csv", index_col=CODE)[["Title"]]
    data = titles.join(interests).join(knowledge)
    data["Career"] = data.index.str[:2].map(FIELDS)
    data = data.dropna().sort_index()
    if not data.index.is_unique or not data[FEATURES].apply(lambda s: s.between(1, 5)).all().all():
        raise ValueError("Check occupation codes and input scales")
    data[FEATURES] = data[FEATURES].round(3)
    data.to_csv(DATA / "career_dataset.csv")
    return data


def charts(tree, actual, predicted, importance, comparison, winner):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    GRAPHS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(actual, predicted, ax=ax, cmap="Blues",
                                             xticks_rotation=40, colorbar=False)
    ax.set_title("Held-out occupations by career field")
    fig.savefig(GRAPHS / "confusion_matrix.png", dpi=150)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    importance.sort_values().plot.barh(
        ax=ax, color="#5746bf", title=f"{winner} | Permutation importance")
    ax.set_xlabel("Mean drop in test accuracy when shuffled (20 repeats)")
    fig.savefig(GRAPHS / "feature_importance.png", dpi=150)
    fig, ax = plt.subplots(figsize=(20, 8), layout="constrained")
    plot_tree(tree, feature_names=list(tree.feature_names_in_), class_names=list(tree.classes_),
              max_depth=2, filled=True, rounded=True, fontsize=9, ax=ax)
    ax.set_title("Original Decision Tree baseline | First three levels")
    fig.savefig(GRAPHS / "decision_tree.png", dpi=150)
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    scores = comparison.pivot(index="model", columns="inputs", values="cv_accuracy")
    (100 * scores).plot.barh(ax=ax, color=["#998bea", "#206864"], width=.8)
    ax.set(xlabel="Mean validation accuracy (%)", ylabel="", xlim=(0, 100),
           title="Career field classification | Five-fold training comparison")
    ax.legend(title="Questions", loc="lower left", bbox_to_anchor=(1, 0))
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f", padding=3)
    fig.savefig(GRAPHS / "comparison.png", dpi=150)
    plt.close("all")


def compare(X, y):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "Original tree": (DecisionTreeClassifier(max_depth=8, min_samples_leaf=5,
                                                  random_state=42), {}),
        "Tuned tree": (DecisionTreeClassifier(random_state=42), {
            "max_depth": [5, 8, None], "min_samples_leaf": [2, 5],
            "min_samples_split": [2, 10], "criterion": ["gini", "entropy"],
            "class_weight": [None, "balanced"], "ccp_alpha": [0, .01]}),
        "Random forest": (RandomForestClassifier(n_estimators=200, random_state=42),
                          {"min_samples_leaf": [1, 3], "max_features": ["sqrt", .5]}),
        "KNN": (KNeighborsClassifier(), {"n_neighbors": [3, 7, 13],
                                        "weights": ["uniform", "distance"]}),
        "SVM": (SVC(), {"C": [.5, 2, 10, 50], "kernel": ["linear", "rbf"]}),
        "Gradient boosting": (GradientBoostingClassifier(n_estimators=60, random_state=42),
                              {"max_depth": [1, 2]}),
    }
    rows, fitted = [], []
    for columns in (BASE, FEATURES):
        for name, (model, params) in candidates.items():
            if name in ("KNN", "SVM"):
                model = Pipeline([("scale", StandardScaler()), ("model", model)])
                params = {"model__" + k: v for k, v in params.items()}
                params["scale"] = ["passthrough", StandardScaler()]
            search = GridSearchCV(model, params, cv=folds, scoring=["accuracy", "f1_macro"],
                                  refit="accuracy", error_score="raise")
            search.fit(X[columns], y)
            rows.append(dict(model=name, inputs=len(columns), cv_accuracy=search.best_score_,
                             cv_macro_f1=search.cv_results_["mean_test_f1_macro"][search.best_index_],
                             settings=str(search.best_params_)))
            print(name, len(columns), round(search.best_score_, 4), flush=True)
            best_model = search.best_estimator_
            if search.best_params_.get("scale") == "passthrough":
                best_model = best_model.named_steps["model"]
            fitted.append(best_model)
    results = pd.DataFrame(rows)
    best = results.cv_accuracy.idxmax()
    return results, fitted[0], fitted[best], rows[best]["model"]


@threadpool_limits.wrap(limits=1)
def train():
    data = prepare_data()
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data["Career"], stratify=data["Career"],
        test_size=0.2, random_state=42)
    comparison, tree, model, winner = compare(X_train, y_train)
    test = X_test[model.feature_names_in_]
    predicted = model.predict(test)
    report = classification_report(y_test, predicted, output_dict=True, zero_division=0)
    report.update(train_size=len(y_train), test_size=len(y_test), model=winner,
                  features=list(test), original_accuracy=tree.score(X_test[BASE], y_test),
                  rounded_accuracy=model.score(test.round(), y_test),
                  majority_baseline=float((y_test == y_train.mode()[0]).mean()),
                  class_counts=data["Career"].value_counts().to_dict())
    print(json.dumps(report, indent=2))
    MODEL.mkdir(exist_ok=True)
    joblib.dump(model, MODEL / "career_model.pkl", compress=3)
    joblib.dump(tree, MODEL / "baseline_tree.pkl")
    comparison.to_csv(MODEL / "comparison.csv", index=False)
    (MODEL / "metrics.json").write_text(json.dumps(report, indent=2))
    drops = permutation_importance(model, test, y_test, n_repeats=20, random_state=42)
    charts(tree, y_test, predicted, pd.Series(drops.importances_mean, index=test.columns),
           comparison, winner)


if __name__ == "__main__":
    train()
