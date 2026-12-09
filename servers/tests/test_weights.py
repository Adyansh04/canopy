"""Fetching pinned model weights on first use, checked against their SHA-256."""

import contextlib
import hashlib
import io
import shutil
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

# The semantic package sits beside this folder; hence E402 below.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic import weights  # noqa: E402


class WeightsTest(unittest.TestCase):
    """The server fetches a pinned file only when it is missing, and loads only the pinned bytes."""

    PAYLOAD = b"pretend weights"

    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix="canopy_weights_test_"))
        self.fetched = []
        digest = hashlib.sha256(self.PAYLOAD).hexdigest()
        patches = [
            unittest.mock.patch.dict(weights.PINNED, {"model.pt": digest}, clear=True),
            unittest.mock.patch.object(weights.urllib.request, "urlopen", self._urlopen),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.served = self.PAYLOAD

    def tearDown(self):
        shutil.rmtree(self.directory)

    def _urlopen(self, url, timeout):
        self.fetched.append(url)
        return contextlib.closing(io.BytesIO(self.served))

    def test_a_missing_file_is_fetched_once(self):
        weights.ensure(self.directory, ["model.pt"])
        weights.ensure(self.directory, ["model.pt"])
        self.assertEqual((self.directory / "model.pt").read_bytes(), self.PAYLOAD)
        self.assertEqual(self.fetched, [f"{weights.RELEASE}/model.pt"])

    def test_a_download_that_differs_from_its_pin_is_refused_and_removed(self):
        self.served = b"something else"
        with self.assertRaises(RuntimeError):
            weights.ensure(self.directory, ["model.pt"])
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_a_present_file_that_differs_is_refused(self):
        (self.directory / "model.pt").write_bytes(b"tampered")
        with self.assertRaises(RuntimeError):
            weights.ensure(self.directory, ["model.pt"])
        self.assertEqual(self.fetched, [])

    def test_an_unpinned_file_must_already_be_there(self):
        with self.assertRaises(FileNotFoundError):
            weights.ensure(self.directory, ["custom.pt"])
        (self.directory / "custom.pt").write_bytes(b"mine")
        weights.ensure(self.directory, ["custom.pt"])
        self.assertEqual(self.fetched, [])
