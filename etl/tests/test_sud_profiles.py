import json
import sqlite3
import sys
import unittest
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from etl.stages.s08_sud_profiles import INDEX_DATE, build_charts, build_patient_jsonl, main
from etl.stages.sud_note_vllm import VllmVisitNotes


class SudProfilesTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.source = Path(directory) / "split.json"
        self.db = Path(directory) / "charts.db"
        self.index_date = date(2024, 1, 31)
        self.record = {
            "synthetic_id": "SYN-1",
            "target_substance": "hallucinogens",
            "substance_subclass": "classic hallucinogens",
            "substance_name": "psilocybin",
            "other_substances_used": ["alcohol"],
            "profile": {
                "demographics": {"Age": 30, "Race": "Example race", "Sex": "Female"},
                "dsm5_criteria": {f"C{i} - Criterion {i}": "No" for i in range(11, 0, -1)},
            },
            "visit_months": [1, 3],
            "trajectory": [[True] + [False] * 9 + [None], [False, True] + [False] * 8 + [None]],
        }

    def test_chart_uses_only_the_current_visit_and_numeric_criterion_order(self):
        self.source.write_text(json.dumps([self.record]), encoding="utf-8")
        self.assertEqual(build_charts(self.source, self.db, self.index_date), (1, 2))
        with closing(sqlite3.connect(self.db)) as conn:
            profile, age, sex, diagnoses, count = conn.execute(
                "SELECT profile, age, sex, primary_diagnoses, num_encounters FROM longitudinal_patients"
            ).fetchone()
            self.assertEqual((age, sex, diagnoses, count), (30, "F", None, 2))
            self.assertEqual(json.loads(profile)["trajectory"], self.record["trajectory"])

            first, second = conn.execute(
                "SELECT encounter_date, encounter_type, note_text FROM longitudinal_encounters "
                "ORDER BY encounter_order"
            ).fetchall()
            self.assertEqual(first[:2], ("2024-02-29", "outpatient"))
            self.assertEqual(second[:2], ("2024-04-30", "follow_up"))
            self.assertIn("\nEndorsed: C1 - Criterion 1.\n", first[2])
            self.assertIn("\nEndorsed: C2 - Criterion 2.\n", second[2])
            self.assertIn("Not assessed: C11 - Criterion 11.", second[2])
            self.assertIn("months 2–3", second[2])
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM encounter_ehr_sections").fetchone(), (4,))

        original = self.db.read_bytes()
        with self.assertRaises(FileExistsError):
            build_charts(self.source, self.db, self.index_date)
        self.assertEqual(self.db.read_bytes(), original)

    def test_invalid_second_row_rolls_back_the_database(self):
        invalid = {**self.record, "synthetic_id": "SYN-2", "visit_months": [3, 1]}
        self.source.write_text(json.dumps([self.record, invalid]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Profile 2: visit_months"):
            build_charts(self.source, self.db, self.index_date)
        self.assertFalse(self.db.exists())

    def test_jsonl_retains_repeated_ids_and_keeps_annual_labels_out_of_history(self):
        second = {**self.record, "profile": {**self.record["profile"]}}
        annual = self.record["profile"]["dsm5_criteria"]
        second["profile"]["dsm5_criteria"] = {
            key: "Yes" if 3 <= int(key.split()[0][1:]) <= 8 else "No" for key in annual
        }
        output = self.db.with_suffix(".jsonl")
        self.source.write_text(json.dumps([self.record, second]), encoding="utf-8-sig")
        self.assertEqual(build_patient_jsonl(self.source, output, INDEX_DATE), (2, 4))
        first, second = map(json.loads, output.read_text(encoding="utf-8").splitlines())

        self.assertEqual(first["patient_id"], second["patient_id"])
        self.assertEqual(first["history"], second["history"])
        self.assertTrue(first["history"].startswith("Visit 1:\nVisit time: 2026-01-01 09:00:00\nVisit note 1:\n"))
        self.assertIn("Visit 2:\nVisit time: 2026-03-01 09:00:00\nVisit note 2:\n", first["history"])
        self.assertEqual(first["label"], {"sud_substance": None, "severity": "none"})
        self.assertEqual(second["label"], {"sud_substance": "hallucinogens", "severity": "severe"})
        self.assertEqual(json.loads(second["target_text"]), second["label"])
        self.assertEqual(second["target_visit_time"], "2027-01-01 00:00:00")
        self.assertEqual(second["accepted_visit_count"], 2)
        self.assertEqual(second["success_flag"], "FS")

        original = output.read_bytes()
        with self.assertRaises(FileExistsError):
            build_patient_jsonl(self.source, output, INDEX_DATE)
        self.assertEqual(output.read_bytes(), original)

    def test_invalid_annual_response_leaves_no_jsonl_output(self):
        invalid = {**self.record, "profile": {**self.record["profile"]}}
        invalid["profile"]["dsm5_criteria"] = {
            **self.record["profile"]["dsm5_criteria"], "C1 - Criterion 1": None
        }
        output = self.db.with_suffix(".jsonl")
        self.source.write_text(json.dumps([self.record, invalid]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Profile 2: Annual dsm5_criteria"):
            build_patient_jsonl(self.source, output, INDEX_DATE)
        self.assertFalse(output.exists())

    def test_jsonl_cli_defaults_to_one_batched_qwen_engine(self):
        self.source.write_text(json.dumps([self.record] * 33), encoding="utf-8")
        output = self.db.with_suffix(".jsonl")
        engines = []
        batches = []

        class FakeLLM:
            def __init__(self, **kwargs):
                engines.append(kwargs)

            def chat(self, messages, **kwargs):
                batches.append((messages, kwargs))
                return [SimpleNamespace(outputs=[SimpleNamespace(
                    text=f"Batch {len(batches)}, visit {number}.", finish_reason="stop",
                )]) for number, _ in enumerate(messages, 1)]

        vllm = ModuleType("vllm")
        vllm.LLM = FakeLLM
        vllm.SamplingParams = SimpleNamespace
        torch = ModuleType("torch")
        torch.cuda = ModuleType("torch.cuda")
        torch.cuda.device_count = lambda: 8
        args = ["s08_sud_profiles", "--profiles", str(self.source), "--jsonl", str(output)]
        with patch.dict(sys.modules, {"vllm": vllm, "torch": torch, "torch.cuda": torch.cuda}), \
             patch.dict("os.environ", {}, clear=True), patch.object(sys, "argv", args):
            main()

        self.assertEqual(len(engines), 1)
        self.assertEqual(engines[0]["model"], "Qwen/Qwen3.5-27B")
        self.assertEqual(engines[0]["dtype"], "bfloat16")
        self.assertEqual(engines[0]["tensor_parallel_size"], 8)
        self.assertEqual(engines[0]["gpu_memory_utilization"], 0.75)
        self.assertEqual([len(messages) for messages, _ in batches], [64, 2])
        messages, options = batches[0]
        self.assertEqual(options["chat_template_kwargs"], {"enable_thinking": False})
        self.assertIn("Endorsed: C1 - Criterion 1.", messages[0][0]["content"])
        self.assertIn("Endorsed: C2 - Criterion 2.", messages[1][0]["content"])
        self.assertNotIn("2027-01-01", messages[0][0]["content"])

        examples = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(examples), 33)
        self.assertIn("Visit note 2:\nBatch 1, visit 64.", examples[31]["history"])
        self.assertIn("Visit note 1:\nBatch 2, visit 1.", examples[32]["history"])
        self.assertEqual(examples[32]["label"], {"sud_substance": None, "severity": "none"})

    def test_incomplete_vllm_note_fails_export(self):
        self.source.write_text(json.dumps([self.record]), encoding="utf-8")
        output = self.db.with_suffix(".jsonl")
        renderer = VllmVisitNotes("Qwen/Qwen3.5-27B")
        renderer.sampling_params = None
        incomplete = SimpleNamespace(outputs=[SimpleNamespace(text="Incomplete", finish_reason="length")])
        renderer.engine = SimpleNamespace(chat=lambda *args, **kwargs: [incomplete, incomplete])
        with self.assertRaisesRegex(RuntimeError, "did not contain a complete visit note"):
            build_patient_jsonl(self.source, output, INDEX_DATE, render_notes=renderer)
        self.assertFalse(output.exists())
