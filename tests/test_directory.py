import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from audio_transcribe import Segment, Transcript
from click.testing import CliRunner

from ja2zh_srt import main


class DirectoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.transcript = Transcript((Segment(1, 2, "はい"),), "ja")

    def test_mixed_case_files_are_found_and_share_output_names(self):
        (self.root / "new.MP3").touch()
        audio = self.root / "old.Mp3"
        audio.touch()
        subtitle = self.root / "old.JA.SRT"
        subtitle.write_text("7\n00:00:01,000 --> 00:00:02,000\nはい\n\n")
        with (
            patch("ja2zh_srt.Transcriber") as engine,
            patch("ja2zh_srt.translate._complete_chat", return_value="[1] 好"),
        ):
            transcribe = engine.return_value.__enter__.return_value.transcribe
            transcribe.return_value = self.transcript
            result = CliRunner().invoke(main, [str(self.root)])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertTrue((self.root / "new.zh.srt").exists())
            self.assertTrue((self.root / "old.zh.srt").read_text().startswith("7\n"))
            self.assertEqual(transcribe.call_count, 1)
            self.assertEqual(CliRunner().invoke(main, [str(subtitle)]).exit_code, 0)
            self.assertFalse((self.root / "old.JA.zh.SRT").exists())

    def test_failed_transcription_skips_stale_source_but_others_continue(self):
        (self.root / "bad.mp3").touch()
        (self.root / "good.mp3").touch()
        (self.root / "bad.ja.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\n古い\n\n")
        with (
            patch("ja2zh_srt.Transcriber") as engine,
            patch("ja2zh_srt.translate._complete_chat", return_value="[1] 好"),
        ):
            engine.return_value.__enter__.return_value.transcribe.side_effect = [
                RuntimeError("invalid audio"),
                self.transcript,
            ]
            result = CliRunner().invoke(main, [str(self.root), "-f"])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("bad.mp3", result.output)
        self.assertIn("invalid audio", result.output)
        self.assertFalse((self.root / "bad.zh.srt").exists())
        self.assertTrue((self.root / "good.zh.srt").exists())

    def test_bad_srt_does_not_prevent_other_translations(self):
        (self.root / "bad.ja.srt").write_text("broken")
        (self.root / "good.ja.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nはい\n\n")
        with patch("ja2zh_srt.translate._complete_chat", return_value="[1] 好"):
            result = CliRunner().invoke(main, [str(self.root)])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("bad.ja.srt", result.output)
        self.assertTrue((self.root / "good.zh.srt").exists())

    def test_existing_uppercase_output_is_skipped_even_for_single_mp3(self):
        audio = self.root / "demo.MP3"
        audio.touch()
        (self.root / "demo.JA.SRT").touch()
        (self.root / "demo.ZH.SRT").touch()
        with (
            patch("ja2zh_srt.Transcriber") as engine,
            patch("ja2zh_srt.translate_file") as translate,
        ):
            result = CliRunner().invoke(main, [str(audio)])
        self.assertEqual(result.exit_code, 0, result.output)
        engine.assert_not_called()
        translate.assert_not_called()

    def test_unavailable_model_still_translates_independent_srt(self):
        (self.root / "bad.mp3").touch()
        (self.root / "other.ja.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nはい\n\n")
        with (
            patch("ja2zh_srt.Transcriber", side_effect=ImportError("no library")),
            patch("ja2zh_srt.translate._complete_chat", return_value="[1] 好"),
        ):
            result = CliRunner().invoke(main, [str(self.root)])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("no library", result.output)
        self.assertTrue((self.root / "other.zh.srt").exists())
