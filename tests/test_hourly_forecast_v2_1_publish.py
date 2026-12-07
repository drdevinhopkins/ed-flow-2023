import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dropbox.exceptions import ApiError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import hourly_forecast_v2_1 as forecast


class ForecastPublicationTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "forecast-v2.1.csv"
        self.path.write_text("target_name,forecast\nTotal_TBS,48\n")
        self.enterContext(patch.dict(os.environ, {
            "DROPBOX_APP_KEY": "test-key",
            "DROPBOX_APP_SECRET": "test-secret",
            "DROPBOX_REFRESH_TOKEN": "test-refresh-token",
        }))
        post = self.enterContext(patch.object(forecast.requests, "post"))
        post.return_value.json.return_value = {"access_token": "test-access-token"}
        self.client = self.enterContext(patch.object(forecast.dropbox, "Dropbox")).return_value

    def test_confirmed_upload_succeeds(self):
        self.client.files_upload.return_value = SimpleNamespace(name=self.path.name)

        forecast._upload_to_dropbox(self.path)

        self.client.files_upload.assert_called_once()
        self.assertEqual(self.client.files_upload.call_args.args[1], "/forecast-v2.1.csv")

    def test_rejected_upload_fails_publication(self):
        self.client.files_upload.side_effect = ApiError("test-request", "rejected", None, None)

        with self.assertRaisesRegex(RuntimeError, r"Failed to publish forecast-v2\.1\.csv to Dropbox"):
            forecast._upload_to_dropbox(self.path)
