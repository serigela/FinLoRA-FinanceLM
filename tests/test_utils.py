import os
import tempfile
import unittest
from pathlib import Path
from scripts.utils import (load_config, load_jsonl, save_config, save_jsonl,
                           format_instruction_template, parse_instruction_template)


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

    def test_save_to_basename_and_nested_paths(self):
        with tempfile.TemporaryDirectory() as root:
            previous = Path.cwd()
            try:
                os.chdir(root)
                for folder in (Path("."), Path("nested/output")):
                    with self.subTest(folder=folder):
                        config = folder / "config.yaml"
                        dataset = folder / "data.jsonl"
                        data = {"currency": "€"}
                        save_config(data, str(config))
                        save_jsonl([data], str(dataset))
                        self.assertEqual(load_config(str(config)), data)
                        self.assertEqual(load_jsonl(str(dataset)), [data])
            finally:
                os.chdir(previous)

    def test_config_requires_mapping(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "config.yaml"
            for contents in ("", "[]", "42", "null"):
                with self.subTest(contents=contents):
                    path.write_text(contents)
                    with self.assertRaisesRegex(ValueError, "expected a YAML mapping"):
                        load_config(str(path))
            path.write_text("{}")
            self.assertEqual(load_config(str(path)), {})

    def test_multiline_instruction_roundtrip(self):
        fields = ("Summarize\nfaithfully", "Context: earnings\nQuestion: why?",
                  "First line\nResponse: quoted text\nThird line")
        self.assertEqual(parse_instruction_template(format_instruction_template(*fields)),
                         dict(zip(("instruction", "input", "response"), fields)))
        self.assertEqual(parse_instruction_template("incomplete"), {})

    def test_failed_serialization_preserves_dataset(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "data.jsonl"
            save_jsonl([{"existing": True}], str(path))
            original = path.read_bytes()
            with self.assertRaises(TypeError):
                save_jsonl([{"new": True}, {"invalid": object()}], str(path))
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(root).iterdir()), [path])

    def test_failed_config_save_preserves_previous_file(self):
        import yaml
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "config.yaml"
            save_config({"learning_rate": 0.01}, str(path))
            original = path.read_bytes()
            with self.assertRaises(yaml.representer.RepresenterError):
                save_config({"invalid": object()}, str(path))
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(root).iterdir()), [path])
            self.assertEqual(load_config(str(path)), {"learning_rate": 0.01})
