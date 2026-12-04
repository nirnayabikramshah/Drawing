import cv2
import mediapipe as mp
import pyautogui
import time
import sys
import os
from mediapipe.tasks import python
from mediapipe.tasks.python import vision 
import numpy as np


model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")



options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.1,
    min_tracking_confidence=0.1
)
detector = vision.HandLandmarker.create_from_options(options)
min_hand_detection_confidence=0.3,
min_tracking_confidence=0.3,
dark_color = (1, 1, 1)


class latestcamera :
    
     def __init__(self, index=0, width=1280 , height= 720, fps=60):
       
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_DSHOW
        self.capture = cv2.VideoCapture(index, backend)
        
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.capture.set(cv2.CAP_PROP_FPS, fps)
         

     def read(self):
            return self.capture.read()
    
cam=latestcamera()
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True  # Slam mouse to top-left corner to force-stop if needed

screen_w, screen_h = pyautogui.size()
prev_x, prev_y = 0, 0
smooth = 5 
canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
prev_x, prev_y = 0, 0
lost_frames = 0
while True:
    success, frame = cam.read()
    frame = cv2.flip(frame, -1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect_for_video(mp_image, int(time.time() * 1000))

    if result.hand_landmarks:
        h, w, _ = frame.shape
        hand = result.hand_landmarks[0]
        lost_frames = 0

        # 1. Draw skeleton dots on live frame
        for landmark in hand:
            cx = int(landmark.x * w)
            cy = int(landmark.y * h)
            cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

        # 2. Check finger states & draw on canvas (MUST be inside 'if result.hand_landmarks:')
        ix = int(hand[8].x * w)
        iy = int(hand[8].y * h)
        index_up = hand[8].y < hand[6].y
        middle_up = hand[12].y < hand[10].y

        if index_up and middle_up:
            prev_x, prev_y = 0, 0
            cv2.circle(canvas, (ix, iy), 8, (0, 0, 255), -1)
        elif index_up:
            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = ix, iy
            cv2.line(canvas, (prev_x, prev_y), (ix, iy), (0, 255, 0), 5)
            prev_x, prev_y = ix, iy
        else:
            prev_x, prev_y = 0, 0
    else:
          lost_frames += 1
          if lost_frames > 4:
           prev_x, prev_y = 0, 0
       

    # 3. Combine canvas + webcam feed LAST
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray_canvas, 0, 255, cv2.THRESH_BINARY)
    frame[mask > 0] = canvas[mask > 0]
    cv2.imshow("Camera", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

      
cam.capture.release()
cv2.destroyAllWindows()
