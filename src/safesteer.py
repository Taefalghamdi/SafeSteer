"""
SafeSteer - real-time driver drowsiness detection.

Reads frames from a camera, runs a custom-trained YOLOv5 model that detects
four states (open_eye, close_eye, yawn, no_yawn), counts sleep and yawn
events, and optionally:
  * sounds a buzzer on a Raspberry Pi (--buzzer)
  * syncs the counters to Firebase Realtime Database so the mobile app can
    show them (set FIREBASE_CREDENTIALS and FIREBASE_DB_URL)

Usage:
    python src/safesteer.py                      # laptop / desktop webcam
    python src/safesteer.py --buzzer             # Raspberry Pi with buzzer on GPIO 18
    python src/safesteer.py --source video.mp4   # run on a video file
"""

import argparse
import os
import time

import cv2
import torch

# A state must be seen in this many consecutive detections before it counts
# as an event (filters out normal blinks and talking).
CONSECUTIVE_FRAMES = 4
FIREBASE_SYNC_SECONDS = 2.0
BUZZER_PIN = 18


def parse_args():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(description="SafeSteer drowsiness detection")
    p.add_argument("--weights", default=os.path.join(root, "model", "safesteer_yolov5s.pt"))
    p.add_argument("--source", default="0", help="camera index or path to a video file")
    p.add_argument("--img-size", type=int, default=416)
    p.add_argument("--conf", type=float, default=0.5, help="confidence threshold")
    p.add_argument("--buzzer", action="store_true", help="use the Raspberry Pi buzzer")
    p.add_argument("--no-window", action="store_true", help="do not show the video window")
    return p.parse_args()


class Buzzer:
    """Buzzer on a Raspberry Pi GPIO pin. Does nothing when disabled."""

    def __init__(self, enabled):
        self.gpio = None
        if enabled:
            import RPi.GPIO as GPIO  # only available on a Raspberry Pi
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(BUZZER_PIN, GPIO.OUT)
            self.gpio = GPIO

    def beep(self, seconds=1.0):
        if self.gpio is None:
            print("ALERT!")
            return
        self.gpio.output(BUZZER_PIN, self.gpio.HIGH)
        time.sleep(seconds)
        self.gpio.output(BUZZER_PIN, self.gpio.LOW)

    def cleanup(self):
        if self.gpio is not None:
            self.gpio.cleanup()


class FirebaseSync:
    """Pushes the yawn / sleep counters to Firebase Realtime Database.

    Credentials are never stored in the code. Set:
      FIREBASE_CREDENTIALS = path to the service-account JSON file
      FIREBASE_DB_URL      = https://<project>-default-rtdb.firebaseio.com
    If they are not set, the detector runs without cloud sync.
    """

    def __init__(self):
        self.ref = None
        self.last_sync = 0.0
        cred_path = os.environ.get("FIREBASE_CREDENTIALS")
        db_url = os.environ.get("FIREBASE_DB_URL")
        if not (cred_path and db_url):
            print("Firebase not configured - running offline.")
            return
        import firebase_admin
        from firebase_admin import credentials, db
        firebase_admin.initialize_app(credentials.Certificate(cred_path), {"databaseURL": db_url})
        self.ref = db.reference("model")

    def update(self, yawns, sleeps, force=False):
        if self.ref is None:
            return
        now = time.time()
        if force or now - self.last_sync >= FIREBASE_SYNC_SECONDS:
            self.ref.update({"yawn": yawns, "sleep": sleeps})
            self.last_sync = now


def main():
    args = parse_args()
    model = torch.hub.load("ultralytics/yolov5", "custom", path=args.weights)
    model.conf = args.conf

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    buzzer = Buzzer(args.buzzer)
    cloud = FirebaseSync()

    yawns = sleeps = 0
    yawn_streak = sleep_streak = 0
    cloud.update(yawns, sleeps, force=True)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detections = model(rgb, size=args.img_size).pandas().xyxy[0]

            for _, d in detections.iterrows():
                label = d["name"]

                if label == "yawn":
                    yawn_streak += 1
                    if yawn_streak == CONSECUTIVE_FRAMES:
                        yawns += 1
                        buzzer.beep()
                elif label == "no_yawn":
                    yawn_streak = 0
                elif label == "close_eye":
                    sleep_streak += 1
                    if sleep_streak == CONSECUTIVE_FRAMES:
                        sleeps += 1
                        buzzer.beep()
                elif label == "open_eye":
                    sleep_streak = 0

                x1, y1, x2, y2 = int(d["xmin"]), int(d["ymin"]), int(d["xmax"]), int(d["ymax"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)
                cv2.putText(frame, f"{label} {d['confidence']:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            cloud.update(yawns, sleeps)

            if not args.no_window:
                cv2.putText(frame, f"Yawns: {yawns}  Sleep alerts: {sleeps}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("SafeSteer", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cloud.update(yawns, sleeps, force=True)
        cap.release()
        cv2.destroyAllWindows()
        buzzer.cleanup()


if __name__ == "__main__":
    main()
