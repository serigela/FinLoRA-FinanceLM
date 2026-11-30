import os
import tempfile
import unittest
from pathlib import Path
from scripts.utils import load_config, load_jsonl, save_config, save_jsonl


class DatasetTests(unittest.TestCase):
    def test_blank_lines_and_unicode(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "data.jsonl"
            path.write_text('{"text":"€"}\n \n{"text":"円"}', encoding="utf-8")
            self.assertEqual(load_jsonl(path), [{"text":"€"}, {"text":"円"}])

    def test_bad_rows_have_source_locations(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "data.jsonl"
            for invalid in ("{", "[]"):
                with self.subTest(invalid=invalid):
                    path.write_text("{}\n\n" + invalid)
                    with self.assertRaisesRegex(ValueError, r"data\.jsonl:3:"):
                        load_jsonl(path)
