#!/usr/bin/env python3
"""
optimized_recognition_relay.py

Optimized face recognition on Raspberry Pi (Picamera2 + face_recognition)
with GPIO relay control for known (GPIO 23) and unknown (GPIO 24) faces.

Requirements:
  - picamera2
  - opencv-python
  - face_recognition
  - numpy
  - RPi.GPIO

Run from project root where `known_faces/` folder exists:
  python3 optimized_recognition_relay.py
"""

import os
import time
import threading
import queue
import numpy as np
import cv2
import face_recognition
from picamera2 import Picamera2
import RPi.GPIO as GPIO

KNOWN_DIR = "known_faces"
PROCESS_INTERVAL = 0.5        
SCALE_FACTOR = 0.25          
TOLERANCE = 0.45              
RELAY_VALID = 23            
RELAY_INVALID = 24            
PULSE_DURATION = 2.0          
HOLD_WHEN_PRESENT = True      
HOLD_TIMEOUT = 1.5         


GPIO.setmode(GPIO.BCM)
GPIO.setup(RELAY_VALID, GPIO.OUT, initial=GPIO.LOW)
GPIO.setup(RELAY_INVALID, GPIO.OUT, initial=GPIO.LOW)

known_names = []
known_encodings = []

print("Loading known faces from:", KNOWN_DIR)
if not os.path.exists(KNOWN_DIR):
    raise SystemExit(f"Known faces folder not found: {KNOWN_DIR}")

for person in os.listdir(KNOWN_DIR):
    person_dir = os.path.join(KNOWN_DIR, person)
    if not os.path.isdir(person_dir):
        continue
    for img_file in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_file)
        try:
            img = face_recognition.load_image_file(img_path)
            encs = face_recognition.face_encodings(img)
            if encs:
                known_encodings.append(encs[0])
                known_names.append(person)
                print(f"  loaded: {person}/{img_file}")
            else:
                print(f"  no face found in {person}/{img_file} (skip)")
        except Exception as e:
            print("  error loading", img_path, e)

print(f"Total known faces loaded: {len(known_names)}")

frame_queue = queue.Queue(maxsize=1)   
results_lock = threading.Lock()
last_results = {
    "timestamp": 0.0,
    "face_locations": [],  
    "face_names": []
}


def recognition_worker():
    global last_results
    while True:
        try:
            item = frame_queue.get(timeout=1.0)
        except queue.Empty:
            if stop_event.is_set():
                return
            continue

        small_rgb, scale_to_full = item 
        face_locations_small = face_recognition.face_locations(small_rgb, model="hog")
        face_encodings_small = face_recognition.face_encodings(small_rgb, face_locations_small)

        face_names = []
        for enc in face_encodings_small:
            if len(known_encodings) == 0:
                face_names.append("Unknown")
                continue
            distances = face_recognition.face_distance(known_encodings, enc)
            best_idx = np.argmin(distances)
            if distances[best_idx] <= TOLERANCE:
                face_names.append(known_names[best_idx])
            else:
                face_names.append("Unknown")

       
        face_locations_full = []
        for (top, right, bottom, left) in face_locations_small:
            top_f = int(top / scale_to_full)
            right_f = int(right / scale_to_full)
            bottom_f = int(bottom / scale_to_full)
            left_f = int(left / scale_to_full)
            face_locations_full.append((top_f, right_f, bottom_f, left_f))

        with results_lock:
            last_results["timestamp"] = time.time()
            last_results["face_locations"] = face_locations_full
            last_results["face_names"] = face_names

        frame_queue.task_done()

relay_state = {
    "valid": False,
    "invalid": False,
    "valid_since": 0.0,
    "invalid_since": 0.0,
    "last_seen_valid": 0.0,
    "last_seen_invalid": 0.0
}

def pulse_relay(pin, duration):
    GPIO.output(pin, GPIO.HIGH)
    time.sleep(duration)
    GPIO.output(pin, GPIO.LOW)

def set_relay(pin, on):
    GPIO.output(pin, GPIO.HIGH if on else GPIO.LOW)

# thread
stop_event = threading.Event()
worker_thread = threading.Thread(target=recognition_worker, daemon=True)
worker_thread.start()

# Camera setup (Picamera2)
picam2 = Picamera2()
preview_config = picam2.preview_configuration
picam2.preview_configuration.main.size = (640, 480)  
picam2.preview_configuration.main.format = "RGB888"
picam2.configure("preview")
picam2.start()

print("Camera started. Press 'q' to quit.")

last_process_time = 0.0
fps_time = time.time()
frame_count = 0
display_fps = 0.0

try:
    while True:
        frame = picam2.capture_array()  
        frame_count += 1

        if time.time() - fps_time >= 1.0:
            display_fps = frame_count / (time.time() - fps_time)
            fps_time = time.time()
            frame_count = 0

        now = time.time()
        if now - last_process_time >= PROCESS_INTERVAL:
            small = cv2.resize(frame, (0,0), fx=SCALE_FACTOR, fy=SCALE_FACTOR)
            small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            try:
                if frame_queue.full():
                    try:
                        frame_queue.get_nowait()
                        frame_queue.task_done()
                    except queue.Empty:
                        pass
                frame_queue.put_nowait((small_rgb, SCALE_FACTOR))
            except queue.Full:
                pass
            last_process_time = now

        # Read last recognition 
        with results_lock:
            r_ts = last_results["timestamp"]
            r_locs = list(last_results["face_locations"])
            r_names = list(last_results["face_names"])

        # Draw rectangles + names
        for (top, right, bottom, left), name in zip(r_locs, r_names):
            color = (0,255,0) if name != "Unknown" else (0,0,255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2)

        # Relay logic 
        has_known = any(n != "Unknown" for n in r_names)
        has_unknown = any(n == "Unknown" for n in r_names)

        now = time.time()
        if has_known:
            relay_state["last_seen_valid"] = now
            if not relay_state["valid"]:
                # either pulse or hold
                if HOLD_WHEN_PRESENT:
                    set_relay(RELAY_VALID, True)
                    relay_state["valid"] = True
                    relay_state["valid_since"] = now
                else:
                    threading.Thread(target=pulse_relay, args=(RELAY_VALID, PULSE_DURATION), daemon=True).start()
                    relay_state["valid"] = False
        else:
            # no known present
            if relay_state["valid"]:
                if now - relay_state["last_seen_valid"] >= HOLD_TIMEOUT:
                    set_relay(RELAY_VALID, False)
                    relay_state["valid"] = False

        if has_unknown and not has_known:
            relay_state["last_seen_invalid"] = now
            if not relay_state["invalid"]:
                if HOLD_WHEN_PRESENT:
                    set_relay(RELAY_INVALID, True)
                    relay_state["invalid"] = True
                    relay_state["invalid_since"] = now
                else:
                    threading.Thread(target=pulse_relay, args=(RELAY_INVALID, PULSE_DURATION), daemon=True).start()
                    relay_state["invalid"] = False
        else:
            if relay_state["invalid"]:
                if now - relay_state["last_seen_invalid"] >= HOLD_TIMEOUT:
                    set_relay(RELAY_INVALID, False)
                    relay_state["invalid"] = False

        # Overlay FPS and status
        status_text = f"FPS:{display_fps:.1f} | Known:{'Y' if has_known else 'N'} | Unknown:{'Y' if has_unknown else 'N'}"
        cv2.putText(frame, status_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1)

        cv2.imshow("Access Control (optimized)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

except KeyboardInterrupt:
    print("\nInterrupted by user.")

finally:
    print("Shutting down...")
    stop_event.set()
    worker_thread.join(timeout=1.0)
    cv2.destroyAllWindows()
    picam2.close()
    # Relay control
    set_relay(RELAY_VALID, False)
    set_relay(RELAY_INVALID, False)
    GPIO.cleanup()
    print("Clean exit.")
