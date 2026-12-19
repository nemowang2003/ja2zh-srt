import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from click.testing import CliRunner

from ja2zh_srt import main
from ja2zh_srt.subtitles import SubtitleSegment
from ja2zh_srt.translate import SakuraConfig, TranslationError, translate_segments


class TranslationTests(unittest.TestCase):
    def test_blank_translation_retries_smaller_batches(self):
        segments = [SubtitleSegment(7, 1, 2, "朝"), SubtitleSegment(12, 2, 3, "夜")]
        replies = iter(["[1] 早上\n[2]  ", "[1] 早上", "[1] 晚上"])
        translated = translate_segments(
            segments,
            config=SakuraConfig("http://test", "key", "model"),
            complete=lambda _: next(replies),
        )
        self.assertEqual([s.text for s in translated], ["早上", "晚上"])
        with self.assertRaises(TranslationError):
            translate_segments(
                segments[:1],
                config=SakuraConfig("http://test", "key", "model"),
                complete=lambda _: "[1]\n ",
            )

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "demo.ja.srt"
        self.output = Path(tmp.name) / "demo.zh.srt"
        self.source.write_text("7\n00:00:01,250 --> 00:00:02,500\nこんにちは\n\n")

    def translate(self, *responses):
        with patch.object(httpx.HTTPTransport, "handle_request", side_effect=responses):
            return CliRunner().invoke(
                main, [str(self.source), "-f", "--api-key", "test", "--llm-url", "http://test/v1"]
            )

    def test_api_failure_is_a_cli_error(self):
        result = self.translate(httpx.Response(503, json={"error": {"message": "unavailable"}}))
        self.assertEqual(result.exit_code, 1)
        self.assertIn("Error:", result.output)
        self.assertIn("503", result.output)
        self.assertFalse(self.output.exists())

    def test_malformed_choices_are_cli_errors(self):
        for choices in ([], [None], [{"finish_reason": "stop", "message": "broken"}]):
            with self.subTest(choices=choices):
                result = self.translate(httpx.Response(200, json={"choices": choices}))
                self.assertEqual(result.exit_code, 1)
                self.assertIn("Error:", result.output)
                self.assertFalse(self.output.exists())

    def test_truncated_translation_does_not_overwrite(self):
        self.output.write_text("previous")
        result = self.translate(completion("[1] 你", "length"))
        self.assertEqual(result.exit_code, 1)
        self.assertIn("length", result.output)
        self.assertEqual(self.output.read_text(), "previous")

    def test_written_srt_preserves_ids_order_and_times_after_split(self):
        second = "12\n00:00:00,000 --> 00:00:01,000\nはい\n\n"
        self.source.write_text(self.source.read_text() + second)
        result = self.translate(
            completion("[1] 你\n[2] 好", "length"), completion("[1] 你好"), completion("[1] 好的")
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(
            self.output.read_text(),
            self.source.read_text().replace("こんにちは", "你好").replace("はい", "好的"),
        )


def completion(content, reason="stop"):
    return httpx.Response(
        200,
        json={
            "id": "test",
            "object": "chat.completion",
            "created": 1,
            "model": "sakura",
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "index": 0,
                    "finish_reason": reason,
                }
            ],
        },
    )
