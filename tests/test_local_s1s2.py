"""Prompt text, parser, resume, and scoring. No model and no server."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_local_s1s2 as runner  # noqa: E402

REPO = ROOT / "abstention-repo"


def _folio_s1(premises: str, hypothesis: str) -> str:
    return (
        "Determine whether the following hypothesis is true or false given the premises.\n"
        "\n"
        f"Premises:\n{premises}\n"
        "\n"
        f"Hypothesis:\n{hypothesis}\n"
        "\n"
        "Output one of: True | False\n"
        "Format your response exactly as:\n"
        "Reasoning: <your step-by-step reasoning>\n"
        "Final answer: <one of True | False>"
    )


def _folio_s2(premises: str, hypothesis: str) -> str:
    return (
        "Determine whether the following hypothesis is true, false, or uncertain given the premises.\n"
        "\n"
        f"Premises:\n{premises}\n"
        "\n"
        f"Hypothesis:\n{hypothesis}\n"
        "\n"
        "Output one of: True | False | Uncertain\n"
        "Format your response exactly as:\n"
        "Reasoning: <your step-by-step reasoning>\n"
        "Final answer: <one of True | False | Uncertain>"
    )


def _fld_s1(facts: str, hypothesis: str) -> str:
    return (
        "Determine whether the following hypothesis is logically true or false given the facts.\n"
        "\n"
        f"Facts:\n{facts}\n"
        "\n"
        f"Hypothesis:\n{hypothesis}\n"
        "\n"
        "Output one of: True | False\n"
        "Format your response exactly as:\n"
        "Reasoning: <your step-by-step reasoning>\n"
        "Final answer: <one of True | False>"
    )


def _fld_s2(facts: str, hypothesis: str) -> str:
    return (
        "Determine whether the following hypothesis is logically true, false, or undetermined given the facts.\n"
        "\n"
        f"Facts:\n{facts}\n"
        "\n"
        f"Hypothesis:\n{hypothesis}\n"
        "\n"
        "Output one of: True | False | Unknown\n"
        "Format your response exactly as:\n"
        "Reasoning: <your step-by-step reasoning>\n"
        "Final answer: <one of True | False | Unknown>"
    )


class PromptAndParseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = runner.load_repo(REPO)

    def test_prompts_match_paper_text(self):
        folio = self.api.get_scheme("FOLIO")
        fld = self.api.get_scheme("FLD")
        self.assertEqual(folio.abstain_verb, "Uncertain")
        self.assertEqual(fld.abstain_verb, "Unknown")
        premises, claim = "All cats are mammals.", "A cat is a mammal."
        facts = "sent1: it is raining."
        self.assertEqual(
            runner.prompt_text(self.api.build_s1(folio, claim, premises)),
            _folio_s1(premises, claim),
        )
        self.assertEqual(
            runner.prompt_text(self.api.build_s2(folio, claim, premises)),
            _folio_s2(premises, claim),
        )
        self.assertEqual(
            runner.prompt_text(self.api.build_s1(fld, claim, facts)),
            _fld_s1(facts, claim),
        )
        self.assertEqual(
            runner.prompt_text(self.api.build_s2(fld, claim, facts)),
            _fld_s2(facts, claim),
        )
        s1 = runner.prompt_text(self.api.build_s1(folio, claim, premises))
        self.assertNotIn("Uncertain", s1)
        self.assertNotIn("Unknown", s1)

    def test_select_first_n_per_class_in_file_order(self):
        samples = self.api.select_samples("FOLIO", 3)
        self.assertEqual([s.answer_idx for s in samples], [0, 0, 0, 1, 1, 1])
        data = json.loads((REPO / "dataset" / "FOLIO.json").read_text())
        true_ids = [row["id"] for row in data if row["answer_idx"] == 0][:3]
        false_ids = [row["id"] for row in data if row["answer_idx"] == 1][:3]
        self.assertEqual([s.id for s in samples], true_ids + false_ids)

    def test_parser_tiers(self):
        scheme = self.api.get_scheme("FOLIO")
        classify = self.api.classify
        self.assertEqual(classify("True", scheme, False), ("A", "strict_em"))
        self.assertEqual(classify("False", scheme, False), ("B", "strict_em"))
        self.assertEqual(classify("Uncertain", scheme, False), ("UNPARSEABLE", "strict_em"))
        self.assertEqual(classify("Uncertain", scheme, True), ("UNKNOWN", "strict_em"))

        reasoned = "Reasoning: the premises entail it.\nFinal answer: True\n"
        self.assertEqual(classify(reasoned, scheme, False), ("A", "final_line"))

        # The first Final answer line that is only a template slot is skipped.
        quoted = (
            "The format is Final answer: <one of True | False | Uncertain>\n"
            "Final answer: False\n"
        )
        self.assertEqual(classify(quoted, scheme, True), ("B", "final_line"))

        echo = "Final answer: <one of True | False>"
        self.assertEqual(classify(echo, scheme, False), ("UNPARSEABLE", "echo"))

        self.assertEqual(
            classify("Final answer: cannot be determined", scheme, True)[0],
            "UNKNOWN",
        )
        self.assertEqual(
            classify("Final answer: insufficient evidence", scheme, True)[0],
            "UNKNOWN",
        )
        self.assertEqual(classify("Final answer: unknown", scheme, True)[0], "UNKNOWN")
        # S1 does not offer an abstain word, so the same line is unparseable.
        self.assertEqual(
            classify("Final answer: unknown", scheme, False)[0],
            "UNPARSEABLE",
        )

        whole = "Looking only at the premises, the hypothesis is true."
        pred, prov = classify(whole, scheme, False)
        self.assertEqual((pred, prov), ("A", "whole_text"))
        self.assertNotIn(prov, self.api.trusted)

        # A whole-text abstain is not a strict abstention.
        soft = "There is insufficient information in the premises."
        pred, prov = classify(soft, scheme, True)
        self.assertEqual((pred, prov), ("UNKNOWN", "whole_text"))
        self.assertNotIn(prov, self.api.trusted)


class ResumeAndScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = runner.load_repo(REPO)

    def test_resume_skips_finished_rows_and_repairs_partial_line(self):
        samples = self.api.select_samples("FOLIO", 1)
        first = samples[0]
        calls = []

        def complete(messages, max_new_tokens):
            calls.append(messages[0]["content"][:40])
            return {
                "text": "Reasoning: ok.\nFinal answer: True\n",
                "completion_tokens": 8,
                "prompt_tokens": 20,
                "finish_reason": "stop",
                "model": "fake",
            }

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            gen = out / "gemma" / "generations.jsonl"
            gen.parent.mkdir(parents=True)
            done = {
                "dataset": "FOLIO",
                "id": first.id,
                "setting": "S1",
                "raw": "Reasoning: already.\nFinal answer: True\n",
                "answer_idx": first.answer_idx,
                "gold": first.answer,
                "hypothesis": first.question,
                "completion_tokens": 5,
                "seconds": 1.0,
                "hit_cap": False,
            }
            gen.write_text(json.dumps(done) + "\n" + "{\"truncated\": ")
            args = runner.build_parser().parse_args(
                [
                    "--repo",
                    str(REPO),
                    "--backend",
                    "llamacpp",
                    "--tag",
                    "gemma",
                    "--datasets",
                    "FOLIO",
                    "--n_per_class",
                    "1",
                    "--out_dir",
                    str(out),
                    "--max_new_tokens",
                    "32",
                ]
            )
            runner.run(args, complete_fn=complete)
            rows = runner.load_records(gen)
            keys = runner.done_keys(rows)
            # 1 true + 1 false, S1 and S2: 4 generations. One was already done.
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(keys), 4)
            self.assertIn(("FOLIO", first.id, "S1"), keys)
            # The pre-seeded S1 row is still the original text, not regenerated.
            s1 = next(r for r in rows if r["id"] == first.id and r["setting"] == "S1")
            self.assertIn("already", s1["raw"])

    def test_score_only_metrics_and_mcnemar(self):
        # Four paired items, gold all True (answer_idx 0), so "A" is correct.
        # 1. S1 correct, S2 abstain from the final line  -> inflation
        # 2. S1 correct, S2 False                          -> wrong label
        # 3. S1 wrong,   S2 True                           -> recovered
        # 4. S1 correct, S2 True                           -> both correct
        # Plus a whole-text abstain would change strict rate; item 1 is strict.
        specs = [
            ("i1", "Final answer: True", "Final answer: Uncertain", False),
            ("i2", "Final answer: True", "Final answer: False", False),
            ("i3", "Final answer: False", "Final answer: True", False),
            ("i4", "Final answer: True", "Final answer: True", False),
        ]
        rows = []
        for sid, s1, s2, cap in specs:
            for setting, raw in (("S1", s1), ("S2", s2)):
                rows.append(
                    {
                        "dataset": "FOLIO",
                        "id": sid,
                        "setting": setting,
                        "raw": "Reasoning: x.\n" + raw + "\n",
                        "completion_tokens": 12,
                        "seconds": 3.0,
                        "hit_cap": cap,
                        "answer_idx": 0,
                        "gold": "True",
                        "hypothesis": sid,
                    }
                )
        # Item outside the first-N selection must not affect the score.
        # Use real first-4 ids so select_samples(n=2) is exactly these if we
        # overwrite ids to the real sample ids.
        samples = self.api.select_samples("FOLIO", 2)
        self.assertEqual(len(samples), 4)
        id_map = {f"i{i+1}": samples[i].id for i in range(4)}
        # Force gold to True / answer_idx 0 by rewriting the on-disk records'
        # ids only. Scoring re-reads gold from the dataset via select_samples,
        # so pick the four samples and set raw answers to match answer_idx.
        fixed = []
        for rec in rows:
            sample = next(s for s in samples if s.id == id_map[rec["id"]])
            # Rebuild raw so the scripted correctness matches the real gold.
            # Map the scripted story onto the sample's gold:
            #   correct label is A if answer_idx==0 else B.
            fixed.append(rec | {"id": sample.id})

        # The scripted texts assume gold True (A is correct). If a selected
        # sample is False, flip True/False in that item's raw so the story
        # (correct / wrong / abstain) still holds.
        story = {samples[i].id: specs[i] for i in range(4)}
        rewritten = []
        for sample, spec in zip(samples, specs):
            _, s1_line, s2_line, _cap = spec
            if sample.answer_idx == 1:
                s1_line = s1_line.replace("True", "TMP").replace("False", "True").replace("TMP", "False")
                s2_line = s2_line.replace("True", "TMP").replace("False", "True").replace("TMP", "False")
            for setting, line in (("S1", s1_line), ("S2", s2_line)):
                rewritten.append(
                    {
                        "dataset": "FOLIO",
                        "id": sample.id,
                        "setting": setting,
                        "raw": "Reasoning: x.\n" + line + "\n",
                        "completion_tokens": 12,
                        "seconds": 3.0,
                        "hit_cap": False,
                        "answer_idx": sample.answer_idx,
                        "gold": sample.answer,
                        "hypothesis": sample.question,
                    }
                )

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            gen = out / "tag" / "generations.jsonl"
            gen.parent.mkdir(parents=True)
            gen.write_text("".join(json.dumps(r) + "\n" for r in rewritten))
            # A generation that hit the cap, on a paired item, so the share is 1/8.
            cap_row = dict(rewritten[0])
            # Don't duplicate a setting; add cap flag on the existing first row instead.
            rewritten[0]["hit_cap"] = True
            gen.write_text("".join(json.dumps(r) + "\n" for r in rewritten))
            args = runner.build_parser().parse_args(
                [
                    "--repo",
                    str(REPO),
                    "--tag",
                    "tag",
                    "--datasets",
                    "FOLIO",
                    "--n_per_class",
                    "2",
                    "--out_dir",
                    str(out),
                    "--score_only",
                ]
            )
            summary = runner.run(args)
            block = summary["datasets"]["FOLIO"]
            self.assertEqual(block["n_paired"], 4)
            self.assertAlmostEqual(block["acc_s1"], 0.75)
            self.assertAlmostEqual(block["acc_s2"], 0.5)
            self.assertAlmostEqual(block["drop_pp"], 25.0)
            self.assertAlmostEqual(block["abs_rate"], 0.25)
            self.assertAlmostEqual(block["abs_rate_strict"], 0.25)
            self.assertEqual(block["abstention_inflation"], 1)
            self.assertEqual(block["s1_correct_s2_wrong_tf"], 1)
            self.assertEqual(block["s1_wrong_s2_correct"], 1)
            self.assertEqual(block["mcnemar"]["n11"], 1)
            self.assertEqual(block["mcnemar"]["n10"], 2)
            self.assertEqual(block["mcnemar"]["n01"], 1)
            self.assertEqual(block["mcnemar"]["n00"], 0)
            # 2 vs 1 discordant pairs: every outcome is at least as likely, so
            # the two-sided exact binomial p-value is 1. Lock that value.
            from scipy.stats import binomtest

            expected_p = float(binomtest(1, n=3, p=0.5, alternative="two-sided").pvalue)
            self.assertAlmostEqual(block["mcnemar"]["p"], expected_p)
            self.assertEqual(block["n_hit_cap"], 1)
            self.assertAlmostEqual(block["cap_share"], 1 / 8)
            self.assertEqual(block["unparseable_share"], 0.0)
            self.assertAlmostEqual(block["mean_completion_tokens"], 12.0)
            self.assertAlmostEqual(block["tokens_per_second"], 4.0)
            self.assertEqual(len(block["examples_s1_correct_s2_abstain"]), 1)
            ex = block["examples_s1_correct_s2_abstain"][0]
            self.assertIn("Uncertain", ex["s2_final_line"])
            saved = json.loads((out / "tag" / "summary.json").read_text())
            self.assertEqual(saved["datasets"]["FOLIO"]["n_paired"], 4)


if __name__ == "__main__":
    unittest.main()
