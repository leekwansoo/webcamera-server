# procedures to create .exe file

prepare the requirements.txt and pyinstaller 

```text
cd C:\Users\user2\Desktop\webcamera-server
pip install pyinstaller
pip install -r requirements.txt
```

Build Exe

# --onefile = single .exe, --noconsole = no black console window (use --console for debug first)
# --add-data = include HTML templates + DLL in exe
```text
pyinstaller --onefile --console --name "GolfCameraServer" `
  --add-data "templates;templates" `
  --add-data "openh264-2.5.0-win64.dll;." `
  --collect-all cv2 `
  --collect-all mediapipe `
  main.py

```text

Result

dist\
  GolfCameraServer.exe   <- ~250-400MB (OpenCV + MediaPipe are big)