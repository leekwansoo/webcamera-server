import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import datetime, threading, asyncio
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from contextlib import asynccontextmanager
from utils.functions import CAMERA_CONFIG, get_camera
from utils.frame_handler import mjpeg_generator, dummy_mjpeg_generator
from utils.webcam_functions import combined_source, generate_frames, _cameras, recording_state, webcam_recording_loop
from utils.video_functions import save_skeleton_video, generate_skeleton_image_frames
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
# ✅ Fix templates path when frozen by PyInstaller
templates = Jinja2Templates(directory=Path(__file__).resolve().parent / "templates")

# recordings 폴더 마운트 (한번만)
try:
    app.mount("/recordings_files", StaticFiles(directory="recordings"), name="recordings_files")
except:
    pass # 이미 마운트 되어있으면 패스
            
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
        "webcam_viewer.html",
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

# Add Video-Server functions

VIDEO_DIR = Path("recordings")
VIDEO_DIR.mkdir(exist_ok=True)

@app.get("/recordings", response_class=HTMLResponse)
async def recordings_viewer(request: Request):
    rec_dir = Path("recordings")
    rec_dir.mkdir(exist_ok=True)
    files = sorted(rec_dir.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True)
    
    # JS에서 안전하게 쓰기 위해 파일명 리스트를 JSON으로
    file_list_json = [f.name for f in files]
    print(file_list_json)

    return templates.TemplateResponse(request,"record_viewer.html", {"files": file_list_json})

# 2. API - JSON list for JS - THIS IS MISSING NOW
@app.get("/api/recordings")
async def api_list_recordings():
    files = sorted(
        [f.name for f in VIDEO_DIR.glob("*.mp4")],
        reverse=True  # newest first
    )
    return files  # -> ["dual_20261103_222147.mp4", ...]

# 3. Actual video file - for <video src>
@app.get("/api/recordings/{file_name:path}")
async def api_get_recording(file_name: str):
    video_path = VIDEO_DIR / file_name
    if not video_path.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return StreamingResponse(
        open(video_path, "rb"),
        media_type="video/mp4"
    )    

@app.get("/recordings/{file_name:path}")
async def serve_video(file_name: str):
    video_path = VIDEO_DIR / file_name
    if not video_path.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    # ✅ FileResponse는 Range를 자동으로 처리하지만, 헤더를 주면 재요청이 빨라짐
    return FileResponse(
        video_path,
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes", "Cache-Control": "public, max-age=3600"}
    )
    
# 2. Endpoint - save + return new filename
@app.post("/api/save_skeleton/{file_name:path}")
async def api_save_skeleton(file_name: str):
    input_path = VIDEO_DIR / file_name
    if not input_path.exists():
        return JSONResponse({"error": "not found"}, status_code=404)

    # skeleton_ + original name
    output_name = f"skeleton_{file_name}"
    output_path = VIDEO_DIR / output_name

    # 이미 저장된 파일이 있으면 다시 만들지 않고 바로 반환
    if output_path.exists():
        return {"status": "already_exists", "saved_file": output_name}

    ok = save_skeleton_video(input_path, output_path)
    if not ok:
        return JSONResponse({"error": "save failed"}, status_code=500)
    return {"status": "saved", "saved_file": output_name}

@app.get("/skeleton/{file_name:path}")
async def play_skeleton(file_name: str):
    # 이미 skeleton_ 파일이면 재추적 없이 원본 스트리밍만
    if file_name.startswith("skeleton_"):
        # 그냥 일반 파일로 취급 - 스켈레톤 재검출 안 함
        video_path = VIDEO_DIR / file_name
        return FileResponse(video_path, media_type="video/mp4")
    video_path = VIDEO_DIR / file_name
    return StreamingResponse(
        generate_skeleton_image_frames(video_path),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )
    
# 4. Delete - for 🗑 button
@app.delete("/api/recordings/{file_name:path}")
async def api_delete_recording(file_name: str):
    video_path = VIDEO_DIR / file_name
    if video_path.exists():
        video_path.unlink()
        return {"status": "deleted", "file": file_name}
    return JSONResponse({"error": "not found"}, status_code=404)

@app.get("/skeleton/{file_name:path}")
async def generate_skeleton_frames(file_name: str):
    return StreamingResponse(
        generate_skeleton_image_frames(VIDEO_DIR / file_name),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("webcam_server:app", host="0.0.0.0", port=8000, reload=False)
