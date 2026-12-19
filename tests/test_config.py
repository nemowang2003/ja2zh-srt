import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner

from ja2zh_srt import main
from ja2zh_srt.translate import SakuraConfig


class ConfigTests(unittest.TestCase):
    def test_environment_matches_cli_and_explicit_parameters_win(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                SakuraConfig.from_env(),
                SakuraConfig("http://127.0.0.1:4000/v1", "not-needed", "sakura"),
            )
            os.environ.update(
                JA2ZH_SRT_LLM_MODEL="remote",
                JA2ZH_SRT_LLM_URL="http://test/v1",
                JA2ZH_SRT_API_KEY="key",
            )
            self.assertEqual(
                SakuraConfig.from_env(), SakuraConfig("http://test/v1", "key", "remote")
            )
            self.assertEqual(SakuraConfig.from_env(model="custom").model, "custom")

    def test_glossary_is_opt_in(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("ja2zh_srt.translate._complete_chat", return_value="[1] 汐") as complete,
        ):
            source = Path(folder) / "demo.ja.srt"
            source.write_text("1\n00:00:01,000 --> 00:00:02,000\nしお\n\n")
            glossary = Path(folder) / "terms.txt"
            glossary.write_text("しお->汐 #人名\n")
            runner = CliRunner()
            result = runner.invoke(main, [str(source)])
            self.assertEqual(result.exit_code, 0, result.output)
            prompt = complete.call_args.kwargs["messages"][1]["content"]
            self.assertNotIn("アオイちゃん", prompt)
            self.assertNotIn("しお->汐", prompt)
            result = runner.invoke(main, [str(source), "-f", "--glossary", str(glossary)])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("しお->汐 #人名", complete.call_args.kwargs["messages"][1]["content"])
