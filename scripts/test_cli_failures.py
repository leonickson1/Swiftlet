#!/usr/bin/env python3
"""Regression checks for CLI diagnostics. Run after `swift build`."""
import argparse
import codecs
import json
import os
from pathlib import Path
import pty
import select
import shutil
import signal
import subprocess
import tempfile
import termios
import time
import unittest


TINY_MODEL = Path(__file__).resolve().parents[1] / "fixtures/tiny-model"


class TerminalChat:
    """`swiftlet chat` on a pseudo-terminal, so that it sees an interactive stdin."""

    def __init__(self, *flags):
        self.flags = flags
        self.output = ""
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.seen = 0

    def __enter__(self):
        self.terminal, child = pty.openpty()
        self.process = subprocess.Popen(
            [str(BIN_DIR / "swiftlet"), "chat", str(TINY_MODEL), "--greedy", *self.flags],
            stdin=child, stdout=child, stderr=child,
            # libedit passes a signal on to the whole process group.
            start_new_session=True,
            env={**os.environ, "LC_ALL": "C"},
        )
        os.close(child)
        return self

    def __exit__(self, *_):
        self.process.kill()
        self.process.wait()
        os.close(self.terminal)

    def read(self, deadline):
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out; output so far: {self.output[-2000:]!r}")
        if select.select([self.terminal], [], [], 0.1)[0]:
            self.output += self.decoder.decode(os.read(self.terminal, 4096))

    def expect(self, text):
        deadline = time.monotonic() + 30
        while (found := self.output.find(text, self.seen)) < 0:
            self.read(deadline)
        self.seen = found + len(text)

    def editing(self):
        """Whether libedit has the terminal, rather than its normal line mode."""
        return not termios.tcgetattr(self.terminal)[3] & termios.ICANON

    def expect_prompt(self):
        self.expect(">>> ")
        deadline = time.monotonic() + 30
        while not self.editing():
            self.read(deadline)

    def expect_more(self):
        """Wait until the reply has started to stream."""
        deadline = time.monotonic() + 30
        while len(self.output) <= self.seen:
            self.read(deadline)

    def send(self, text):
        os.write(self.terminal, text.encode())

    def wait(self):
        # Keep draining: a full terminal buffer would block the child.
        deadline = time.monotonic() + 30
        while self.process.poll() is None:
            if select.select([self.terminal], [], [], 0.1)[0]:
                try:
                    self.output += self.decoder.decode(os.read(self.terminal, 4096))
                except OSError:
                    break
            if time.monotonic() > deadline:
                break
        return self.process.wait(timeout=5)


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

    def test_think_pipe_is_empty_until_the_block_closes(self):
        command = [str(BIN_DIR / "swiftlet"), "chat"]
        flags = ["--think", "--greedy", "--max-new", "1"]
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            shutil.copytree(TINY_MODEL, model)
            path = model / "tokenizer_config.json"
            config = json.loads(path.read_text())
            config["chat_template"] += "{% if enable_thinking is not false %}<think>{% endif %}"
            path.write_text(json.dumps(config))
            result = subprocess.run(
                [*command, str(model), *flags], input="hi", capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertIn("[turn] prefill", result.stderr)

        unsupported = subprocess.run(
            [*command, str(TINY_MODEL), *flags], input="hi", capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(unsupported.returncode, 0)
        self.assertEqual(unsupported.stdout, "")
        self.assertIn("does not support thinking", unsupported.stderr)

    def test_chat_piped_input_matches_direct_prompt(self):
        command = [str(BIN_DIR / "swiftlet"), "chat", str(TINY_MODEL), "--greedy", "--max-new", "8"]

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
        ]:
            with self.subTest(turns=turns, stdin=stdin):
                output = chat(turns, stdin)
                self.assertIn(f">>> {expected[-1]}\n", output)
                self.assertEqual(output, chat(expected, ""))

    def test_bad_sampling_flags_are_usage_errors(self):
        cases = [
            (["--temperature", "warm"], 'invalid value "warm" for --temperature'),
            (["--temperature", "nan"], 'invalid value "nan" for --temperature'),
            (["--top-p", "inf"], 'invalid value "inf" for --top-p'),
            (["--seed", "1.5"], 'invalid value "1.5" for --seed'),
            (["--seed", "9223372036854775808"], 'invalid value "9223372036854775808" for --seed'),
            (["--seed"], "missing value for --seed"),
            (["--greedy", "--temperature", "0.5"], "--greedy cannot be used with --temperature"),
            (["--top-p", "0.5", "--greedy"], "--greedy cannot be used with --top-p"),
        ]
        for command in ("chat", "generate"):
            for flags, diagnostic in cases:
                with self.subTest(command=command, flags=flags):
                    result = self.run_command("swiftlet", [command, str(TINY_MODEL), *flags])
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertEqual(result.stderr, diagnostic + "\n")
        suite = self.run_command(
            "swiftlet", ["generate", str(TINY_MODEL), "--prompts-file", "suite.jsonl", "--seed", "1"])
        self.assertEqual(suite.returncode, 2, suite.stderr)
        self.assertEqual(suite.stderr, "--prompts-file cannot be used with --seed\n")

    def test_same_seed_gives_the_same_tokens(self):
        for command in (["chat", str(TINY_MODEL), "hi"], ["generate", str(TINY_MODEL), "--ids", "40,41"]):
            def run(*flags):
                result = subprocess.run(
                    [str(BIN_DIR / "swiftlet"), *command, "--max-new", "24", *flags],
                    stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                return result.stdout

            with self.subTest(command=command[0]):
                sampling = ["--temperature", "1.5", "--top-p", "1"]
                first = run(*sampling, "--seed", "7")
                self.assertEqual(first, run(*sampling, "--seed", "7"))
                self.assertNotEqual(first, run(*sampling, "--seed", "8"))

    def test_chat_empty_piped_input_asks_nothing(self):
        for stdin in ("", " \n\t\n"):
            with self.subTest(stdin=stdin):
                result = subprocess.run(
                    [str(BIN_DIR / "swiftlet"), "chat", str(TINY_MODEL)],
                    input=stdin, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn(">>>", result.stdout)
                self.assertNotIn("[turn]", result.stderr)

    def test_chat_terminal_loop(self):
        with TerminalChat("--max-new", "8") as chat:
            chat.expect(">>> ")
            chat.send("\n")
            chat.expect(">>> ")
            for line in ("hi\n", "again\n"):
                chat.send(line)
                chat.expect("[turn] prefill")
                chat.expect(">>> ")
            chat.send("/reset\n")
            chat.expect(">>> ")
            chat.send("/exit\n")
            self.assertEqual(chat.wait(), 0)
            self.assertNotIn("capital of Spain", chat.output)
            self.assertEqual(chat.output.count("[turn] prefill"), 2)

    def test_chat_terminal_up_arrow_recalls_the_last_turn(self):
        with TerminalChat("--max-new", "8") as chat:
            chat.expect_prompt()
            # The backspace has to remove a character, not one of its bytes.
            chat.send("naïve caféé\x7f\n")
            chat.expect("[turn] prefill")
            chat.expect_prompt()
            chat.send("\x1b[A\n")
            chat.expect("naïve café\r\n")
            chat.expect("[turn] prefill")
            chat.expect_prompt()
            chat.send("/exit\n")
            self.assertEqual(chat.wait(), 0)

    def test_chat_terminal_quoted_block_is_one_turn(self):
        with TerminalChat("--max-new", "8") as chat:
            chat.expect_prompt()
            chat.send('"""\nfirst line\n    """\n/usr/bi\tsecond line\n"""\n')
            chat.expect("second line")
            chat.expect("[turn] prefill")
            chat.expect_prompt()
            chat.send("/exit\n")
            self.assertEqual(chat.wait(), 0)
            self.assertEqual(chat.output.count("[turn] prefill"), 1)
            self.assertNotIn("/usr/bin", chat.output)  # Tab must not complete.

    def test_chat_terminal_end_of_input_exits_cleanly(self):
        with TerminalChat() as chat:
            chat.expect(">>> ")
            chat.send("\x04")
            self.assertEqual(chat.wait(), 0)

    def test_chat_terminal_interrupt(self):
        with TerminalChat("--max-new", "100000") as chat:
            chat.expect_prompt()
            for _ in range(2):
                chat.send("hi\n")
                chat.expect("hi\r\n")
                chat.expect_more()
                chat.process.send_signal(signal.SIGINT)
                chat.expect("stop: cancelled")
                chat.expect_prompt()
            chat.process.send_signal(signal.SIGINT)
            self.assertEqual(chat.wait(), -signal.SIGINT)
            self.assertFalse(chat.editing())

    def test_chat_terminal_interrupt_at_the_first_prompt(self):
        with TerminalChat() as chat:
            chat.expect_prompt()
            chat.process.send_signal(signal.SIGINT)
            self.assertEqual(chat.wait(), -signal.SIGINT)
            self.assertFalse(chat.editing())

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
