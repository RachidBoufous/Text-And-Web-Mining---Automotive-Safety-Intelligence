import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class ArtifactTests(unittest.TestCase):
    def test_complaint_mappings(self):
        def ids(relative_path):
            frame = pd.read_parquet(ROOT / relative_path, columns=["complaint_id"])
            return frame.complaint_id.astype(str).reset_index(drop=True)

        prepared = ids("data/processed/vehicle_complaints_70k_prepared.parquet")
        self.assertEqual(len(prepared), 70_000)
        self.assertTrue(prepared.is_unique)
        for mapping in ("data/results/nmf/document_topic_assignments.parquet",
                        "models/retrieval/retrieval_full_row_mapping.parquet"):
            with self.subTest(mapping=mapping):
                pd.testing.assert_series_equal(prepared, ids(mapping))
