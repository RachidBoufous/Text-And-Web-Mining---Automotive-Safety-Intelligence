import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
PAGES = ("Dataset Overview", "Complaint Explorer", "Topic Explorer",
         "Component Classifier", "Similar Complaints", "Research & Evaluation")


class DashboardTests(unittest.TestCase):
    def assert_rendered(self, app):
        self.assertFalse([e.message for e in app.exception])
        self.assertFalse([e.value for e in app.error])
        self.assertTrue(list(app.main.title))

    def test_routes_and_models(self):
        app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"),
                                default_timeout=120).run()
        self.assertEqual(tuple(app.sidebar.radio(key="main_navigation").options), PAGES)
        for page in PAGES:
            with self.subTest(page=page):
                app.sidebar.radio(key="main_navigation").set_value(page).run()
                self.assert_rendered(app)
                if page in ("Component Classifier", "Similar Complaints"):
                    label, expected = (
                        ("Analyze Complaint", "Predicted component categories")
                        if page == "Component Classifier"
                        else ("Find Similar Complaints", "Search results")
                    )
                    next(b for b in app.button if b.label == label).click().run()
                    self.assert_rendered(app)
                    self.assertIn(expected, [h.value for h in app.subheader])
