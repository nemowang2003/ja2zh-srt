import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ja2zh_srt.subtitles import SubtitleSegment, read_srt, write_srt


class SubtitleTests(unittest.TestCase):
    def test_failed_replace_preserves_old_file_and_removes_temporary_file(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "test.zh.srt"
            target.write_text("previous")
            with patch("os.replace", side_effect=OSError("busy")), self.assertRaises(OSError):
                write_srt([SubtitleSegment(1, 0, 1, "你好")], target)
            self.assertEqual(target.read_text(), "previous")
            self.assertEqual(list(Path(folder).iterdir()), [target])

    def test_no_empty_output(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "test.ja.srt"
            for segments in ([], [SubtitleSegment(1, 0, 1, " ")]):
                with self.assertRaises(ValueError):
                    write_srt(segments, target)
                self.assertFalse(target.exists())

    def test_invalid_or_missing_cues_report_file(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "bad.ja.srt"
            for text in (
                "",
                "bad input",
                "00:00:01,000 --> 00:00:02,000\nx\n\n",
                "1\n00:00:01,000 --> 00:00:02,000\n \n\n",
            ):
                source.write_text(text)
                with self.subTest(text=text), self.assertRaisesRegex(ValueError, "bad.ja.srt"):
                    read_srt(source)
