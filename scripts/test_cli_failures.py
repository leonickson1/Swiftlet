#!/usr/bin/env python3
"""Regression checks for CLI diagnostics. Run after `swift build`."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import unittest


class CommandFailures(unittest.TestCase):
    def test_failure_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / "missing")
            output = str(Path(directory) / "output")
            cases = [
                ("swiftlet", ["verify", missing, missing], "verify failed:"),
                ("swiftlet", ["dump-tensor", missing, "weight", output], "dump failed:"),
                ("swiftlet", ["generate", missing, "--ids", "1"], "generate failed:"),
                ("swiftlet", ["generate", missing, "--prompts-file", missing], "generate failed:"),
                ("swiftlet", ["chat", missing], "chat failed:"),
                ("swiftlet-repack", ["--source", missing, "--output", output], "install failed:"),
            ]
            for executable, arguments, diagnostic in cases:
                with self.subTest(executable=executable, arguments=arguments):
                    result = self.run_command(executable, arguments)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertNotIn(diagnostic, result.stdout)
                    # Chat already writes session-loading progress to stdout;
                    # this regression is about the command failure diagnostic.
                    if arguments[0] != "chat":
                        self.assertEqual(result.stdout, "")
                    self.assertEqual(result.stderr.count(diagnostic), 1, result.stderr)

    def test_chat_piped_input_matches_direct_prompt(self):
        model = Path(__file__).resolve().parents[1] / "fixtures/tiny-model"
        command = [str(BIN_DIR / "swiftlet"), "chat", str(model), "--greedy", "--max-new", "8"]

        def chat(turns, stdin):
            result = subprocess.run(
                [*command, *turns], input=stdin, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout

        for turns, stdin, expected in [
            ([], "What is the capital of France?\n", ["What is the capital of France?"]),
            (["Summarize"], "  café\n", ["Summarize\n\n  café"]),
            (["First", "Review"], "+added\n", ["First", "Review\n\n+added"]),
            ([], "", ["What is the capital of Spain?"]),
        ]:
            with self.subTest(turns=turns, stdin=stdin):
                output = chat(turns, stdin)
                self.assertIn(f">>> {expected[-1]}\n", output)
                self.assertEqual(output, chat(expected, ""))

    def test_help_stays_on_stdout(self):
        for executable in ("swiftlet", "swiftlet-repack"):
            with self.subTest(executable=executable):
                result = self.run_command(executable, ["--help"])
                self.assertEqual(result.returncode, 0)
                self.assertIn("usage:", result.stdout)
                self.assertEqual(result.stderr, "")

    def test_info_stays_on_stdout(self):
        result = self.run_command("swiftlet", ["info", "qwen3.6-35b"])
        self.assertEqual(result.returncode, 0)
        self.assertIn("layers:", result.stdout)
        self.assertEqual(result.stderr, "")

    def test_json_reports(self):
        for arguments, size in [
            (["sysinfo"], "ram_bytes"),
            (["info", "qwen4-35b"], "ngram_table_bytes"),
            (["info", str(Path(__file__).resolve().parents[1] / "fixtures/tiny-model")],
             "expert_pool_bytes"),
        ]:
            with self.subTest(arguments=arguments):
                result = self.run_command("swiftlet", [*arguments, "--json"])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                report = json.loads(result.stdout)
                self.assertEqual(list(report), sorted(report))
                self.assertTrue(report["swiftlet_version"])
                self.assertIs(type(report[size]), int)
                if size == "expert_pool_bytes":
                    self.assertIsNone(report["ngram_table_bytes"])

    def test_unknown_report_flags_leave_stdout_empty(self):
        for arguments in (["sysinfo"], ["info", "qwen4-35b"]):
            with self.subTest(arguments=arguments):
                result = self.run_command("swiftlet", [*arguments, "--json", "--typo"])
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn("--typo", result.stderr)

    @staticmethod
    def run_command(executable, arguments):
        return subprocess.run(
            [str(BIN_DIR / executable), *arguments],
            capture_output=True, text=True, timeout=30, check=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, default=Path(".build/debug"))
    options = parser.parse_args()
    BIN_DIR = options.bin_dir.resolve()
    unittest.main(argv=[__file__], verbosity=2)
