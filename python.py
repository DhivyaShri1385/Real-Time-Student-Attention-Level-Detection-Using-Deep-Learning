import os
# Suppress TensorFlow logging (Must be done before importing TF)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

import cv2
import numpy as np
import collections
import time
from model_builder import get_attention_model 

# Initialize AI and Detector
model = get_attention_model()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Memory for tracking multiple students
student_data = {} # { "id_0": {"buffer": [], "drowsy_start": None, "state": "..."} }

def get_state_color(label):
    colors = {"ATTENTIVE": (0, 255, 0), "DISTRACTED": (0, 165, 255), 
              "DROWSY": (0, 255, 255), "SLEEPING": (0, 0, 255)}
    return colors.get(label, (255, 255, 255))

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break
    H, W, _ = frame.shape
    faces = face_cascade.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.1, 5)

    current_ids = []
    for i, (x, y, w, h) in enumerate(faces):
        s_id = f"Student_{i}"
        current_ids.append(s_id)
        
        if s_id not in student_data:
            student_data[s_id] = {"buffer": collections.deque(maxlen=10), "sleep_timer": None}

        # 1. Spatial Analysis (Crop & Normalize)
        face_roi = cv2.resize(frame[y:y+h, x:x+w], (224, 224)) / 255.0
        student_data[s_id]["buffer"].append(face_roi)

        # 2. Heuristic Logic for 4 States
        state = "ATTENTIVE"
        
        # Distracted: Head turned away from screen center
        if abs((x + w//2) - W//2) > W//4:
            state = "DISTRACTED"
        
        # Drowsy/Sleeping: Head tilted down or eyes closed (Simulated by Y-position)
        elif (y + h) > H * 0.75:
            if student_data[s_id]["sleep_timer"] is None:
                student_data[s_id]["sleep_timer"] = time.time()
            
            # If head stays down for more than 3 seconds -> SLEEPING
            if time.time() - student_data[s_id]["sleep_timer"] > 3:
                state = "SLEEPING"
            else:
                state = "DROWSY"
        else:
            student_data[s_id]["sleep_timer"] = None # Reset if they look up
            state = "ATTENTIVE"

        # 3. Visual UI
        color = get_state_color(state)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.rectangle(frame, (x, y-30), (x+w, y), color, -1)
        cv2.putText(frame, state, (x+5, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)

    # 4. Global Classroom Stats
    total = len(faces)
    cv2.putText(frame, f"CLASS SIZE: {total}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("EduVision: DSP Lecture Hall 402", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()