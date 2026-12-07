
from threading import Lock, Event, Thread
from pathlib import Path
import time
import logging

import cv2

from utils.functions import CAMERA_CONFIG, OUTPUT_DIR, get_camera, open_camera_with_fallback
from utils.frame_handler import get_synced_split_frame, recording_loop
from utils.draw_skeleton import draw_skeleton
_cameras = {name: get_camera(name) for name in CAMERA_CONFIG}
for name, cam in _cameras.items():
    if cam is None:
        _cameras[name] = open_camera_with_fallback(name)
    print(_cameras[name])

class CombinedFrameSource:
    def __init__(self, mode="portrait_wide"):
        self.mode = mode
        self._frame = None
        self._lock = Lock()
        self._running = False
        self._ready = Event()
        self._camera_names = "WEBCAM1,WEBCAM2"
        self._generation = 0

    @property
    def camera_names(self):
        with self._lock:
            return self._camera_names

    def set_cameras(self, cam_names):
        with self._lock:
            if cam_names != self._camera_names:
                self._camera_names = cam_names
                self._generation += 1
                self._frame = None
                self._ready.clear()

    def start(self):
        with self._lock:
            if self._running:
                return
            self._running = True
        Thread(target=self._capture_loop, daemon=True).start()
        print("[COMBINED] Source started - _capture_loop should start now")

    def _capture_loop(self):
        print("[COMBINED] _capture_loop STARTED - now making frames")
        loop_count = 0
        while self._running:
            with self._lock:
                cam_names = self._camera_names
                generation = self._generation
            combined = get_synced_split_frame(mode=self.mode, cam_names=cam_names)
            loop_count += 1
            if combined is None:
                time.sleep(0.05)
                continue

            with self._lock:
                if generation != self._generation:
                    continue
                self._frame = combined.copy()
                if loop_count == 1 or not self._ready.is_set():
                    print(f"[COMBINED] first frame -> {combined.shape}")
                    self._ready.set()

            time.sleep(0.033)

    def get_frame(self, cam_names=None):
        # ✅ Auto-start - if no one started me, I start myself
        if not self._running:
            print("[COMBINED] get_frame() called but not running - AUTO STARTING")
            self.start()
        with self._lock:
            if cam_names is not None and cam_names != self._camera_names:
                return None
            return self._frame.copy() if self._frame is not None else None

    def wait_until_ready_sync(self, timeout=15):
        # ✅ Recording is a sync thread, use this - not async version
        if not self._running:
            print("[COMBINED] wait_until_ready_sync() - AUTO STARTING")
            self.start()
        print(f"[COMBINED] wait_until_ready_sync() waiting... _running={self._running}")
        ok = self._ready.wait(timeout=timeout)
        print(f"[COMBINED] wait done ok={ok} _frame exists={self._frame is not None}")
        return ok

   
# 전역으로 하나만 생성
combined_source = CombinedFrameSource(mode="portrait_wide")
recording_state = {"active": False, "state": "passive", "error": None}

# 1. Viewer - combined source에서만 읽음
def generate_frames(cam_names):
    print("[VIDEO_FEED] waiting for cameras...")
    # ✅ 카메라가 준비될 때까지 기다림 - 바로 yield 안 함
    if not combined_source.wait_until_ready_sync(timeout=10):
        print("[VIDEO_FEED] cameras not ready, still trying...")

    while combined_source.camera_names == cam_names:
        frame = combined_source.get_frame(cam_names)
        if frame is None:
            time.sleep(0.05)
            continue
        ret, jpeg = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ret:
            continue
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
        time.sleep(0.04)
        
# 2. Recording - combined source에서만 읽음
def webcam_recording_loop():
    writer = None
    frames_written = 0
    start_time = time.time()
    TARGET_FPS = 30.0  # ✅ Source is 30fps, writer must be 30fps
    frame_interval = 1.0 / TARGET_FPS
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        filepath = OUTPUT_DIR / f"dual_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        if not combined_source.wait_until_ready_sync(timeout=15):
            if recording_state["active"]:
                raise RuntimeError("Camera frames were not ready within 15 seconds")
            return
        next_frame_time = time.time()

        while recording_state["active"]:
            frame = combined_source.get_frame()
            if frame is None:
                time.sleep(0.005)
                continue

            if writer is None:
                h, w = frame.shape[:2]
                print(f"[REC] Writer {w}x{h} @ {TARGET_FPS}fps -> {filepath}")
                for fourcc_str in ['avc1', 'mp4v']:
                    writer = cv2.VideoWriter(str(filepath), cv2.VideoWriter_fourcc(*fourcc_str), TARGET_FPS, (w, h))
                    if writer.isOpened():
                        break
                    writer.release()
                    writer = None
                if writer is None:
                    raise RuntimeError("Unable to open a video writer")

            now = time.time()
            if now < next_frame_time:
                time.sleep(next_frame_time - now)
                continue

            writer.write(frame)
            frames_written += 1
            if recording_state["active"]:
                recording_state["state"] = "active"
            next_frame_time += frame_interval
            if time.time() > next_frame_time + 0.2:
                next_frame_time = time.time()
    except Exception as exc:
        logging.exception("[REC] Recording failed")
        recording_state["error"] = str(exc)
    finally:
        if writer is not None:
            writer.release()
        recording_state["active"] = False
        recording_state["state"] = "passive"
        if frames_written:
            elapsed = time.time() - start_time
            real_fps = frames_written / elapsed if elapsed > 0 else 0
            print(f"[REC] SAVED: {filepath} frames={frames_written} elapsed={elapsed:.1f}s real_fps={real_fps:.1f} writer_fps={TARGET_FPS}")

# 3. Skeleton - 녹화 파일이 아니라 실시간 combined source에서도 가능
def generate_live_skeleton_frames():
    # 실시간 combined frame에 스켈레톤을 그려서 스트리밍
    while True:
        frame = combined_source.synced_get_frame()
        if frame is None:
            time.sleep(0.01)
            continue
        # ... draw_skeleton(frame, ...) ...
        draw_skeleton(frame)
        ret, jpeg = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ret:
            continue
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
        time.sleep(0.033)