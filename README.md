# CareerCompass

CareerCompass is a Flask app for exploring careers. Rate 20 activities and subjects, then see a suggested field, three related occupations and a practical project to try. The **Model insights** page shows how five classifiers performed on the same data.

The app includes a trained scikit-learn model and 422 O*NET occupation profiles. It runs locally without an API key or database and does not save assessment responses. The evaluation measures occupation classification. Personal career suitability has not been validated.

## Quick start

Install Python 3.12 and Git. Clone the repository or download and extract its ZIP. If using the ZIP, skip the clone command and open a terminal in the extracted folder.

```sh
git clone https://github.com/manashprasad94-create/Career-Recomendation-System.git
cd Career-Recomendation-System
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

### macOS and Linux

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Open [CareerCompass](http://127.0.0.1:5055/) in your browser. Keep the terminal open and press Ctrl+C to stop Flask. After setup, you can run the last command offline. The bundled server is intended for local demonstrations.

## Try a sample profile

Select **Start assessment** and enter the following ratings in order.

| Questions | Ratings |
|---|---|
| Work interests 1–6 | 2, 5, 2, 2, 2, 4 |
| Subjects 7–13 | 5, 2, 1, 1, 2, 1, 1 |
| Subjects 14–20 | 2, 1, 5, 2, 1, 1, 2 |

The bundled model suggests **Computing and maths**, with Data Scientists, Computer Systems Analysts and Statisticians as example occupations. Choose **Print / Save PDF** to keep a copy of the results.

## Project guide

| File or directory | Purpose |
|---|---|
| [app.py](app.py) | Flask routes and input validation |
| [predict.py](predict.py) | Field prediction, occupation ranking and command-line demo |
| [train_model.py](train_model.py) | Data preparation, comparison, training and charts |
| [templates](templates) and [static](static) | Pages, quiz controls, styles and local artwork |
| [dataset](dataset) and [model](model) | Source data, processed profiles, saved models and evaluation results |
| [test_app.py](test_app.py) | Tests for routes, invalid inputs and all eight career fields |

## Tests and retraining

Run these commands from the project folder in PowerShell. On macOS or Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

```powershell
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe predict.py --demo
.\.venv\Scripts\python.exe train_model.py
```

Retraining is optional. It replaces the processed dataset, model files and charts. Restart Flask afterward. Only load trusted joblib model files.

## Model evaluation

![Validation accuracy by classifier and question count](static/graphs/comparison.png)

We classify occupations into eight career fields using six work interests and 14 subject importance ratings. Titles and codes are excluded from training. The demo uses a linear support vector machine (SVM). It learns a boundary for each pair of fields and uses votes to choose the field. The selected model uses C = 0.5 with the original 1–5 scale.

We kept the same stratified split (seed 42) of 337 training and 85 test occupations. GridSearchCV compared two question sets and five algorithms using identical stratified five-fold splits within the training data. The best mean validation accuracy was 86.37% with 20 questions versus 84.87% for the best 12-question model. These are selection scores. See model/comparison.csv for settings and static/graphs/comparison.png for the chart.

| Model or check | Correct on the same 85 test occupations | Accuracy |
|---|---:|---:|
| Always choose healthcare | 21 | 24.71% |
| Original 12-input Decision Tree | 60 | 70.59% |
| Selected 20-input SVM | 75 | 88.24% |
| Same SVM with test ratings rounded to whole numbers | 71 | 83.53% |

Macro F1 rose from 0.635 to 0.856. Sales had only four test examples and two correct predictions. The original split was previously examined, so a fresh dataset would be useful for independent confirmation. See model/metrics.json for all fields. The decision tree diagram illustrates the baseline only. The confusion matrix and permutation importance chart describe the selected SVM. Permutation importance measures the accuracy drop after shuffling one input at a time.

The quiz asks for whole numbers. Rounding occupational ratings approximates the quiz scale. We have no student outcomes to validate personal fit. These profiles describe US occupations and the classifier always chooses one of eight fields. Within that field the demo shows the three occupations with the smallest sum of squared differences from the answers across all 20 ratings. This ranking uses the full catalogue and has not been evaluated separately.

## Sources and transformations

This project adapts the [O*NET 31.1 Database](https://www.onetcenter.org/database.html) by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). O*NET® is a trademark of USDOL/ETA. CareerCompass modified the data as described below. USDOL/ETA has not approved, endorsed, or tested these modifications.

Original files in dataset/ come from https://www.onetcenter.org/dl_files/database/db_31_1_csv/ (career_interest_types.csv, knowledge.csv and occupation_data.csv). train_model.py pivots the OI and IM scales, rescales interests from 1–7 to 1–5, joins by occupation code, selects complete profiles and rounds to three decimals. The FIELDS mapping derives labels from nine major occupation groups, combining health practitioners and support. The resulting 422 profiles are in dataset/career_dataset.csv.
