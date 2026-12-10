# main.py - Entry point for .exe
import os, sys, webbrowser, threading, time

# ✅ Fix templates path when frozen by PyInstaller
#    In .exe, files are in sys._MEIPASS, not in current folder
def get_base_path():
    if getattr(sys, 'frozen', False):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))

BASE = get_base_path()
os.chdir(os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else BASE)

# Import your server AFTER path fix
import webcam_server  # <- rename webcam-server.py to webcam_server.py (no dash, Python can't import dash)
# If you keep dash name, use: import importlib.util ...

def open_browser():
    time.sleep(2)  # Wait for server to start
    webbrowser.open("http://127.0.0.1:8000/webcam")

if __name__ == "__main__":
    import uvicorn
    threading.Thread(target=open_browser, daemon=True).start()
    # ✅ host 0.0.0.0 = accessible from phone / other PC, 127.0.0.1 = only this PC
    uvicorn.run("webcam_server:app", host="0.0.0.0", port=8000, log_level="info")