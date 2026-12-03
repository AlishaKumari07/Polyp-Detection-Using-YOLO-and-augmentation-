from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from prediction_history import (
    delete_prediction,
    get_prediction,
    list_predictions,
    prediction_count,
    save_prediction,
)


class PredictionHistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "history.sqlite3"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def save(self, filename: str) -> str:
        return save_prediction(
            source_filename=filename,
            checkpoint="weights/best.pt",
            confidence=0.25,
            detections=[{"class": "polyp", "confidence": 0.91}],
            annotated_image=b"annotated image bytes",
            database_path=self.database_path,
        )

    def test_prediction_round_trips_and_is_listed_without_image_blob(self) -> None:
        prediction_id = self.save("sample.jpg")

        saved = get_prediction(prediction_id, database_path=self.database_path)
        listed = list_predictions(database_path=self.database_path)

        self.assertIsNotNone(saved)
        self.assertEqual(saved["source_filename"], "sample.jpg")
        self.assertEqual(saved["annotated_image"], b"annotated image bytes")
        self.assertEqual(saved["detections"], [{"class": "polyp", "confidence": 0.91}])
        self.assertEqual(listed[0]["id"], prediction_id)
        self.assertNotIn("annotated_image", listed[0])
        self.assertEqual(prediction_count(database_path=self.database_path), 1)

    def test_history_paginates_newest_first_and_deletes_selected_item(self) -> None:
        first_id = self.save("first.jpg")
        second_id = self.save("second.jpg")

        self.assertEqual(
            [row["source_filename"] for row in list_predictions(
                limit=1, database_path=self.database_path
            )],
            ["second.jpg"],
        )
        delete_prediction(second_id, database_path=self.database_path)

        self.assertIsNone(get_prediction(second_id, database_path=self.database_path))
        self.assertEqual(prediction_count(database_path=self.database_path), 1)
        self.assertEqual(
            list_predictions(database_path=self.database_path)[0]["id"],
            first_id,
        )


if __name__ == "__main__":
    unittest.main()
