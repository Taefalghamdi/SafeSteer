"""
Early experiment (before switching to YOLOv5): drowsiness detection with
dlib facial landmarks, using the Eye Aspect Ratio (EAR) for closed eyes and
the Mouth Aspect Ratio (MAR) for yawning.

Needs dlib's 68-point landmark model (not included in this repo because of its
size). Download shape_predictor_68_face_landmarks.dat from
http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2 and place it
next to this file.
"""

import os

import cv2
import dlib
from scipy.spatial import distance as dist

EYE_AR_THRESH = 0.3   # below this the eye is treated as closed
YAWN_THRESH = 0.5     # above this the mouth is treated as yawning
YAWN_FRAMES = 3       # consecutive frames needed to count a yawn

HERE = os.path.dirname(os.path.abspath(__file__))
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(os.path.join(HERE, "shape_predictor_68_face_landmarks.dat"))


def eye_aspect_ratio(eye):
    a = dist.euclidean(eye[1], eye[5])
    b = dist.euclidean(eye[2], eye[4])
    c = dist.euclidean(eye[0], eye[3])
    return (a + b) / (2.0 * c)


def mouth_aspect_ratio(mouth):
    vertical = dist.euclidean(mouth[14], mouth[18])
    horizontal = dist.euclidean(mouth[12], mouth[16])
    return vertical / horizontal


def main():
    cap = cv2.VideoCapture(0)
    yawn_frames = 0
    yawns = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        for face in detector(gray, 0):
            shape = predictor(gray, face)
            pts = [(shape.part(i).x, shape.part(i).y) for i in range(68)]
            left_eye, right_eye, mouth = pts[36:42], pts[42:48], pts[48:68]

            if eye_aspect_ratio(left_eye) < EYE_AR_THRESH and eye_aspect_ratio(right_eye) < EYE_AR_THRESH:
                print("Drowsiness detected!")

            if mouth_aspect_ratio(mouth) > YAWN_THRESH:
                yawn_frames += 1
                if yawn_frames >= YAWN_FRAMES:
                    yawns += 1
                    yawn_frames = 0
                    print(f"Yawning detected! (total: {yawns})")
            else:
                yawn_frames = 0

        cv2.imshow("Landmarks experiment", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
