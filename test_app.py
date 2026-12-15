import unittest
import pandas as pd
from app import app, model, features, projects, descriptions, DATA
from predict import DEMO, recommend


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.answers = {str(i): str(v) for i, v in enumerate(DEMO)}

    def test_pages(self):
        for url in ("/", "/assessment", "/insights"):
            self.assertEqual(self.client.get(url).status_code, 200)
        self.assertEqual(self.client.get("/assessment").data.count(b"<fieldset"), 20)

    def test_invalid(self):
        for data in ({}, {**self.answers, "1": "6"}, {**self.answers, "3": ["1", "2"]}):
            self.assertEqual(self.client.post("/results", data=data).status_code, 400)

    def test_saved_model(self):
        result = self.client.post("/results", data=self.answers)
        self.assertEqual(result.status_code, 200)
        field, roles = recommend(DEMO)
        self.assertEqual(field, "Computing and maths")
        for text in [field, *roles]:
            self.assertIn(text, result.get_data(as_text=True))

    def test_catalogue(self):
        self.assertEqual(set(model.classes_), set(projects))
        table = pd.read_csv(DATA / "career_dataset.csv")
        self.assertTrue(set(table.Title) <= descriptions.keys())
        profiles = table[features].round().astype(int)
        predictions = model.predict(profiles)
        for field in model.classes_:
            profile = profiles[predictions == field].iloc[0]
            response = self.client.post("/results", data={
                str(i): str(v) for i, v in enumerate(profile)})
            self.assertEqual(response.data.count(b"<article>"), 3)
            self.assertIn(field, response.get_data(as_text=True))

