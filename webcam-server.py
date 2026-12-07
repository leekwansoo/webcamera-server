import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import datetime, threading, asyncio
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from pathlib import Path
from contextlib import asynccontextmanager
from utils.functions import CAMERA_CONFIG, get_camera
from utils.frame_handler import mjpeg_generator, dummy_mjpeg_generator
from utils.webcam_functions import combined_source, generate_frames, _cameras, recording_state, webcam_recording_loop

   
# 전역으로 하나만 생성
# combined_source = CombinedFrameSource(mode="portrait_wide")  # Already imported from utils.webcam_functions

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Server starting...")
    yield
    print("Server shutting down...")
    for name, cam in _cameras.items():
        try: cam.release()
        except: pass
    _cameras.clear()

app = FastAPI(lifespan=lifespan)

templates = Jinja2Templates(directory="templates")

# --- NEW: Portrait frame adjust (same as Tapo IP version) ---

# --- Camera open (same as yours) ---
              
# FastAPI routes for webcam server
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    cameras = sorted(CAMERA_CONFIG.keys())  # ["WEBCAM1", "WEBCAM2", ...]
    print(f"Webcam available, cameras: {cameras}")
    return templates.TemplateResponse(
        request,
        "webcam_index.html",
        {"now": datetime.datetime.now(), "cameras": cameras}
    )

@app.get("/webcam", response_class=HTMLResponse)
async def webcam(request: Request):
    # CAMERA_CONFIG = {"WEBCAM1": 0, "WEBCAM2": 1, "WEBCAM3": 2, ...}
    # Add a new camera in CAMERA_CONFIG -> it appears on /webcam automatically, no HTML edit
    cameras = sorted(CAMERA_CONFIG.keys())  # ["WEBCAM1", "WEBCAM2", ...]
    print(f"Webcam page requested, cameras: {cameras}")
    return templates.TemplateResponse(
        request,
        "webcam-viewer.html",
        {"now": datetime.datetime.now(), "cameras": cameras}
    )
@app.get("/api/webcam/{cam_name}/stream")
async def api_named_stream(cam_name: str):
    cam_name = cam_name.upper()
    print(f"Webcam stream requested: {cam_name}")
    if cam_name not in CAMERA_CONFIG:
        #return JSONResponse({"error": "Use WEBCAM1 or WEBCAM2"}, status_code=404)
        return StreamingResponse(dummy_mjpeg_generator(cam_name), media_type="multipart/x-mixed-replace; boundary=frame")
    cam = get_camera(cam_name)
    if cam is None or not cam.isOpened():
        #return JSONResponse({"error": f"{cam_name} failed"}, status_code=404)
        return StreamingResponse(dummy_mjpeg_generator(cam_name), media_type="multipart/x-mixed-replace; boundary=frame")
    return StreamingResponse(mjpeg_generator(cam_name), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/video_feed/{cam_names}")
async def video_feed(cam_names: str):
    """feeding video stream from the synced cameras in portrait_wide mode"""
    invalid_names = [name for name in cam_names.split(",") if name not in CAMERA_CONFIG]
    if invalid_names:
        return JSONResponse({"error": f"Invalid camera names: {', '.join(invalid_names)}"}, status_code=400)
    if (recording_state["active"] or (recording_thread is not None and recording_thread.is_alive())) and cam_names != combined_source.camera_names:
        return JSONResponse({"error": "Cannot change cameras while recording is active or stopping"}, status_code=409)
    combined_source.set_cameras(cam_names)
    print(f"Webcam video feed requested: {cam_names}")
    return StreamingResponse(generate_frames(cam_names), media_type="multipart/x-mixed-replace; boundary=frame")

recording_thread = None

@app.post("/webcam/start_recording")
async def start_recording(cam_names: str | None = None):
    global recording_thread
    if cam_names is not None:
        invalid_names = [name for name in cam_names.split(",") if name not in CAMERA_CONFIG]
        if invalid_names:
            return JSONResponse({"error": f"Invalid camera names: {', '.join(invalid_names)}"}, status_code=400)
    if not recording_state["active"]:
        if recording_thread is not None and recording_thread.is_alive():
            return JSONResponse({"error": "Previous recording is still stopping"}, status_code=409)
        if cam_names is not None:
            combined_source.set_cameras(cam_names)
        recording_state["active"] = True
        recording_state["state"] = "preparing"
        recording_state["error"] = None
        recording_thread = threading.Thread(target=webcam_recording_loop, daemon=True)
        try:
            recording_thread.start()
        except RuntimeError:
            recording_state.update(active=False, state="passive", error="Unable to start recording thread")
            raise

    elif cam_names is not None and cam_names != combined_source.camera_names:
        return JSONResponse({"error": "A different camera selection is already recording"}, status_code=409)
    return {"status": "recording", "state": recording_state["state"]}

@app.post("/webcam/stop_recording")
async def stop_recording():
    recording_state["active"] = False
    recording_state["state"] = "passive"  # <-- added
    # NOTE: don't call Thread._stop() - it doesn't stop the loop safely.
    # Just setting active=False lets webcam_recording_loop exit by itself.
    return {"status": "stopped", "state": recording_state["state"]}

@app.get("/webcam/recording_state")
async def get_recording_state():
    return {"state": recording_state["state"], "active": recording_state["active"], "error": recording_state["error"]}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("webcam-server:app", host="0.0.0.0", port=8000, reload=False)