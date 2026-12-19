import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from alfred.session_logging import open_session_log


class SessionLoggingTests(unittest.TestCase):
    def test_each_session_gets_a_separate_log_file(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch("alfred.session_logging.os.getpid", return_value=42):
                first_path, first_log = open_session_log(temporary_directory)
                second_path, second_log = open_session_log(temporary_directory)

            first_log.write("first session\n")
            second_log.write("second session\n")
            first_log.close()
            second_log.close()

            self.assertNotEqual(first_path, second_path)
            self.assertEqual(first_path.parent, Path(temporary_directory).resolve())
            self.assertEqual(first_path.read_text(encoding="utf-8"), "first session\n")
            self.assertEqual(second_path.read_text(encoding="utf-8"), "second session\n")


if __name__ == "__main__":
    unittest.main()
