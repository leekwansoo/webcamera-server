import asyncio
import importlib.util
from html.parser import HTMLParser
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.responses import StreamingResponse
from jinja2 import Environment, FileSystemLoader

from utils import functions


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("webcam_server", ROOT / "webcam-server.py")
webcam_server = importlib.util.module_from_spec(spec)
with patch.object(functions, "get_camera", return_value=None), \
     patch.object(functions, "open_camera_with_fallback", return_value=None):
    spec.loader.exec_module(webcam_server)


class ImageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.video_image = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img" and attrs.get("id") == "videoImg":
            self.video_image = attrs


class WebcamFeedTests(unittest.TestCase):
    def test_initial_page_does_not_request_a_literal_template_expression(self):
        template = Environment(loader=FileSystemLoader(ROOT / "templates")).get_template("webcam_index.html")
        parser = ImageParser()
        parser.feed(template.render(cameras=["WEBCAM1", "WEBCAM2"]))
        self.assertIsNotNone(parser.video_image)
        self.assertNotIn("src", parser.video_image)

    def test_invalid_camera_names_are_rejected_before_streaming(self):
        for names in ("${selectedCameras.join(',')}", "WEBCAM1,INVALID", "WEBCAM1,"):
            with self.subTest(names=names):
                response = asyncio.run(webcam_server.video_feed(names))
                self.assertEqual(response.status_code, 400)

    def test_selected_cameras_produce_a_stream(self):
        response = asyncio.run(webcam_server.video_feed("WEBCAM2,WEBCAM3"))
        self.assertIsInstance(response, StreamingResponse)
        with patch.object(webcam_server.combined_source, "wait_until_ready_sync", return_value=True), \
             patch.object(webcam_server, "get_synced_split_frame", return_value=np.zeros((10, 10, 3), dtype=np.uint8)) as frame:
            chunk = next(webcam_server.generate_frames("WEBCAM2,WEBCAM3"))
        frame.assert_called_once_with(mode="portrait_wide", cam_names="WEBCAM2,WEBCAM3")
        self.assertTrue(chunk.startswith(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n\xff\xd8"))


if __name__ == "__main__":
    unittest.main()
