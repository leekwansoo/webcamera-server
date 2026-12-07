import asyncio
import importlib.util
import tempfile
from html.parser import HTMLParser
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import cv2
from fastapi.responses import StreamingResponse
from jinja2 import Environment, FileSystemLoader

from utils import functions


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("webcam_server", ROOT / "webcam-server.py")
webcam_server = importlib.util.module_from_spec(spec)
with patch.object(functions, "get_camera", return_value=None), \
     patch.object(functions, "open_camera_with_fallback", return_value=None):
    spec.loader.exec_module(webcam_server)
from utils import webcam_functions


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
        webcam_server.recording_state.update(active=False, state="passive", error=None)
        webcam_server.recording_thread = None
        with patch.object(webcam_functions.combined_source, "set_cameras", wraps=webcam_functions.combined_source.set_cameras) as select, \
             patch.object(webcam_functions.combined_source, "wait_until_ready_sync", return_value=True), \
             patch.object(webcam_functions.combined_source, "get_frame", return_value=np.zeros((10, 10, 3), dtype=np.uint8)) as frame:
            response = asyncio.run(webcam_server.video_feed("WEBCAM2,WEBCAM3"))
            self.assertIsInstance(response, StreamingResponse)
            chunk = next(webcam_server.generate_frames("WEBCAM2,WEBCAM3"))
        select.assert_called_once_with("WEBCAM2,WEBCAM3")
        frame.assert_called_once_with("WEBCAM2,WEBCAM3")
        self.assertTrue(chunk.startswith(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n\xff\xd8"))

    def test_source_discards_old_frames_when_selection_changes(self):
        source = webcam_functions.CombinedFrameSource()
        source._frame = np.zeros((2, 2, 3), dtype=np.uint8)
        source._ready.set()
        source.set_cameras("WEBCAM2,WEBCAM3")
        self.assertIsNone(source._frame)
        self.assertFalse(source._ready.is_set())
        source._running = True
        calls = []

        def capture(mode, cam_names):
            calls.append(cam_names)
            if len(calls) == 1:
                source.set_cameras("WEBCAM4")
                return np.full((2, 2, 3), 1, dtype=np.uint8)
            source._running = False
            return np.full((2, 2, 3), 2, dtype=np.uint8)

        with patch.object(webcam_functions, "get_synced_split_frame", side_effect=capture), \
             patch.object(webcam_functions.time, "sleep"):
            source._capture_loop()
        self.assertEqual(calls, ["WEBCAM2,WEBCAM3", "WEBCAM4"])
        self.assertTrue(np.all(source._frame == 2))
        self.assertTrue(source._ready.is_set())

    def test_feed_cannot_switch_cameras_during_recording(self):
        webcam_server.recording_state.update(active=True, state="preparing", error=None)
        try:
            webcam_functions.combined_source.set_cameras("WEBCAM2,WEBCAM3")
            response = asyncio.run(webcam_server.video_feed("WEBCAM4"))
            self.assertEqual(response.status_code, 409)
        finally:
            webcam_server.recording_state.update(active=False, state="passive")

    def test_feed_cannot_switch_cameras_while_recording_stops(self):
        webcam_server.recording_state.update(active=False, state="passive", error=None)
        webcam_functions.combined_source.set_cameras("WEBCAM2,WEBCAM3")
        webcam_server.recording_thread = unittest.mock.Mock()
        webcam_server.recording_thread.is_alive.return_value = True
        try:
            response = asyncio.run(webcam_server.video_feed("WEBCAM4"))
            self.assertEqual(response.status_code, 409)
        finally:
            webcam_server.recording_thread = None


class WebcamRecordingTests(unittest.TestCase):
    def setUp(self):
        webcam_server.recording_state.update(active=False, state="passive", error=None)
        webcam_server.recording_thread = None

    def tearDown(self):
        webcam_server.recording_state.update(active=False, state="passive", error=None)

    def test_start_and_worker_use_same_state_and_write_a_frame(self):
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        states = []

        class Writer:
            def isOpened(self):
                return True

            def write(self, frame):
                states.append(webcam_server.recording_state["state"])

            def release(self):
                pass

        class ImmediateThread:
            def __init__(self, target, daemon):
                self.target = target

            def start(self):
                self.target()

            def is_alive(self):
                return False

        def stop_after_first_frame(_):
            states.append(webcam_server.recording_state["state"])
            webcam_server.recording_state["active"] = False

        with patch.object(webcam_server.threading, "Thread", ImmediateThread), \
             patch.object(webcam_functions.combined_source, "wait_until_ready_sync", return_value=True), \
             patch.object(webcam_functions.combined_source, "get_frame", return_value=frame), \
             patch.object(webcam_functions.cv2, "VideoWriter", return_value=Writer()), \
             patch.object(webcam_functions.time, "sleep", side_effect=stop_after_first_frame):
            asyncio.run(webcam_server.start_recording())

        self.assertEqual(states, ["preparing", "active"])
        self.assertIs(webcam_server.recording_state, webcam_functions.recording_state)

    def test_source_timeout_reports_failure(self):
        webcam_server.recording_state.update(active=True, state="preparing")
        with patch.object(webcam_functions.combined_source, "wait_until_ready_sync", return_value=False):
            webcam_functions.webcam_recording_loop()
        self.assertFalse(webcam_server.recording_state["active"])
        self.assertEqual(webcam_server.recording_state["state"], "passive")
        self.assertIsNotNone(webcam_server.recording_state["error"])

    def test_recorded_file_contains_frames(self):
        frame = np.full((32, 32, 3), 127, dtype=np.uint8)
        calls = 0

        def get_frame():
            nonlocal calls
            calls += 1
            if calls == 3:
                webcam_server.recording_state["active"] = False
            return frame

        webcam_server.recording_state.update(active=True, state="preparing")
        with tempfile.TemporaryDirectory() as output:
            with patch.object(webcam_functions, "OUTPUT_DIR", Path(output)), \
                 patch.object(webcam_functions.combined_source, "wait_until_ready_sync", return_value=True), \
                 patch.object(webcam_functions.combined_source, "get_frame", side_effect=get_frame):
                webcam_functions.webcam_recording_loop()
            self.assertIsNone(webcam_server.recording_state["error"])
            files = list(Path(output).glob("*.mp4"))
            self.assertEqual(len(files), 1)
            capture = cv2.VideoCapture(str(files[0]))
            try:
                ok, recorded_frame = capture.read()
                self.assertTrue(ok)
                self.assertEqual(recorded_frame.shape, frame.shape)
            finally:
                capture.release()

    def test_selected_feed_and_recording_share_captured_frames(self):
        source = webcam_functions.CombinedFrameSource()
        frame = np.full((32, 32, 3), 180, dtype=np.uint8)
        calls = 0

        def capture_frame(mode, cam_names):
            self.assertEqual(cam_names, "WEBCAM3,WEBCAM4")
            source._running = False
            return frame

        with patch.object(webcam_server, "combined_source", source), \
             patch.object(webcam_functions, "combined_source", source), \
             patch.object(webcam_functions, "get_synced_split_frame", side_effect=capture_frame) as capture:
            asyncio.run(webcam_server.video_feed("WEBCAM3,WEBCAM4"))
            source._running = True
            source._capture_loop()
            source._running = True
            chunk = next(webcam_functions.generate_frames("WEBCAM3,WEBCAM4"))
            jpeg = chunk.split(b"\r\n\r\n", 1)[1][:-2]
            displayed = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)

            get_frame = source.get_frame

            def stop_after_frames():
                nonlocal calls
                calls += 1
                if calls == 3:
                    webcam_server.recording_state["active"] = False
                return get_frame()

            webcam_server.recording_state.update(active=True, state="preparing")
            with tempfile.TemporaryDirectory() as output:
                with patch.object(webcam_functions, "OUTPUT_DIR", Path(output)), \
                     patch.object(source, "get_frame", side_effect=stop_after_frames):
                    webcam_functions.webcam_recording_loop()
                self.assertIsNone(webcam_server.recording_state["error"])
                files = list(Path(output).glob("*.mp4"))
                self.assertEqual(len(files), 1)
                video = cv2.VideoCapture(str(files[0]))
                try:
                    ok, recorded = video.read()
                    self.assertTrue(ok)
                    self.assertEqual(recorded.shape, displayed.shape)
                    self.assertLess(np.abs(recorded.astype(int) - displayed.astype(int)).mean(), 8)
                finally:
                    video.release()
            self.assertEqual(capture.call_count, 1)
            source._running = False

    def test_failed_writers_report_failure(self):
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        writer = unittest.mock.Mock()
        writer.isOpened.return_value = False
        webcam_server.recording_state.update(active=True, state="preparing")
        with patch.object(webcam_functions.combined_source, "wait_until_ready_sync", return_value=True), \
             patch.object(webcam_functions.combined_source, "get_frame", return_value=frame), \
             patch.object(webcam_functions.cv2, "VideoWriter", return_value=writer):
            webcam_functions.webcam_recording_loop()
        self.assertFalse(webcam_server.recording_state["active"])
        self.assertEqual(webcam_server.recording_state["state"], "passive")
        self.assertIsNotNone(webcam_server.recording_state["error"])
        self.assertEqual(writer.release.call_count, 2)

    def test_restart_is_rejected_while_previous_worker_is_stopping(self):
        webcam_server.recording_thread = unittest.mock.Mock()
        webcam_server.recording_thread.is_alive.return_value = True
        response = asyncio.run(webcam_server.start_recording())
        self.assertEqual(response.status_code, 409)
        self.assertFalse(webcam_server.recording_state["active"])

    def test_start_selects_cameras_from_the_displayed_feed(self):
        thread = unittest.mock.Mock()
        with patch.object(webcam_server.threading, "Thread", return_value=thread), \
             patch.object(webcam_functions.combined_source, "set_cameras") as select:
            asyncio.run(webcam_server.start_recording("WEBCAM3,WEBCAM4"))
        select.assert_called_once_with("WEBCAM3,WEBCAM4")
        thread.start.assert_called_once()

    def test_start_rejects_invalid_cameras(self):
        response = asyncio.run(webcam_server.start_recording("WEBCAM1,INVALID"))
        self.assertEqual(response.status_code, 400)
        self.assertFalse(webcam_server.recording_state["active"])


if __name__ == "__main__":
    unittest.main()
