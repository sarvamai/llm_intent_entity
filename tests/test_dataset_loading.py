import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from llm_intent_entity.main import load_and_validate_dataset


class DatasetLoadingTest(unittest.TestCase):
    def test_numeric_transcripts_remain_distinct(self):
        samples = {
            "csv": 'ref,hyp,duration\n"00123","123",3.5\n',
            "jsonl": '{"ref":"00123","hyp":"123","duration":3.5}\n',
        }
        with TemporaryDirectory() as directory:
            for extension, data in samples.items():
                with self.subTest(extension=extension):
                    path = Path(directory) / f"sample.{extension}"
                    path.write_text(data, encoding="utf-8")
                    df = load_and_validate_dataset(str(path), {"ref", "hyp"})
                    self.assertEqual(df.at[0, "ref"], "00123")
                    self.assertEqual(df.at[0, "hyp"], "123")
                    self.assertEqual(df.at[0, "duration"], 3.5)

    def test_missing_column_still_raises(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "missing.csv"
            path.write_text("ref\n00123\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing columns.*hyp"):
                load_and_validate_dataset(str(path), {"ref", "hyp"})
