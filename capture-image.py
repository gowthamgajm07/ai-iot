from picamera2 import Picamera2
import cv2
import time
import csv
import os

# -------------------- Setup --------------------
SAVE_INTERVAL = 10  # seconds between image saves
SAVE_DIR = "captures"
LOG_FILE = "capture_log.csv"

os.makedirs(SAVE_DIR, exist_ok=True)

# Create CSV header if not exists
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Filename", "FPS"])

picam2 = Picamera2()
picam2.preview_configuration.main.size = (640, 480)
picam2.preview_configuration.main.format = "RGB888"
picam2.configure("preview")
picam2.start()

print("Camera started successfully! Press 'q' to quit.")

# -------------------- Main Loop --------------------
last_save_time = time.time()
last_fps_time = time.time()
frame_count = 0
fps = 0.0

try:
    while True:
        frame = picam2.capture_array()
        frame_count += 1
        now = time.time()

        # Calculate FPS every second
        if now - last_fps_time >= 1.0:
            fps = frame_count / (now - last_fps_time)
            print(f"FPS: {fps:.2f}")
            frame_count = 0
            last_fps_time = now

        # Show frame
        cv2.imshow("Live Feed", frame)

        # Save frame periodically
        if now - last_save_time >= SAVE_INTERVAL:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"{SAVE_DIR}/frame_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Saved {filename}")

            with open(LOG_FILE, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([timestamp, filename, f"{fps:.2f}"])

            last_save_time = now

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\nStopped by user.")

finally:
    cv2.destroyAllWindows()
    picam2.close()
    print("Camera closed. Log saved to capture_log.csv")
