# SafeSteer – Real-Time Driver Drowsiness Detection

**Graduation project – Taif University, College of Computers and Information Technology (2024)**
🏆 Awarded **2nd Place** at the College of Computers and IT level.

SafeSteer watches the driver through a camera, detects closed eyes and yawning in real time with a deep learning model, and sounds an alarm before drowsiness turns into an accident. Detection counts are synced to the cloud so the driver can review them in a mobile app. The project supports the road-safety goals of Saudi Vision 2030.

![Detections on validation images](results/val_batch0_pred.jpg)

## How it works

```
Camera ──► Raspberry Pi 4 ──► YOLOv5 model ──► open_eye / close_eye / yawn / no_yawn
                                   │
                                   ├──► Buzzer alarm (eyes closed or yawning for several frames)
                                   └──► Firebase Realtime Database ──► Flutter mobile app
```

1. The camera captures frames of the driver's face.
2. A custom-trained **YOLOv5s** model detects four states: `open_eye`, `close_eye`, `yawn`, `no_yawn`.
3. A state must appear in **4 consecutive detections** to count as an event, which filters out normal blinks and talking.
4. On a sleep or yawn event the **buzzer** on the Raspberry Pi alerts the driver.
5. Counters are pushed to **Firebase Realtime Database**, and the **Flutter** app shows them with the driver's session history.

## Hardware

| Component | Role |
|---|---|
| Raspberry Pi 4 | Runs the detection model on the device |
| Raspberry Pi HQ Camera | Captures the driver's face |
| 7-inch LCD display | Shows the live video and detections |
| Buzzer (GPIO 18) | Audible alarm |

## Model and results

YOLOv5s fine-tuned with transfer learning on a public Roboflow eye-and-mouth dataset.

- **Training:** 150 epochs, image size 416, batch size 16, Google Colab (Tesla T4)
- **Saved model (best epoch), validation set:**

| Precision | Recall | mAP@0.5 |
|---|---|---|
| 0.90 | 0.91 | 0.91 |

**Per-class accuracy (confusion matrix):** close_eye 89% · no_yawn 96% · open_eye 90% · yawn 98%

<p>
  <img src="results/confusion_matrix.png" width="48%">
  <img src="results/PR_curve.png" width="48%">
</p>

Full training curves are in [`results/`](results/).

## Repository structure

```
SafeSteer/
├── src/safesteer.py                  # Real-time detection (desktop or Raspberry Pi)
├── model/safesteer_yolov5s.pt        # Trained YOLOv5s weights
├── notebooks/yolov5_training.ipynb   # Training notebook (Google Colab)
├── experiments/landmarks_ear_mar.py  # Earlier approach: dlib landmarks (EAR / MAR)
├── results/                          # Confusion matrix, PR/F1 curves, training log
└── docs/SafeSteer_poster.pdf         # Project poster
```

## Run it

```bash
pip install -r requirements.txt

# Webcam on a laptop
python src/safesteer.py

# On the Raspberry Pi with the buzzer
pip install RPi.GPIO
python src/safesteer.py --buzzer

# On a video file
python src/safesteer.py --source path/to/video.mp4
```

**Optional cloud sync:** create a Firebase project with Realtime Database, download a service-account key, and set:

```bash
export FIREBASE_CREDENTIALS=/path/to/service-account.json
export FIREBASE_DB_URL=https://<your-project>-default-rtdb.firebaseio.com
```

Keys are read from environment variables and are never stored in the code.

## Approaches we tried

1. **Facial landmarks (dlib):** Eye Aspect Ratio and Mouth Aspect Ratio thresholds ([`experiments/`](experiments/)). Simple, but sensitive to lighting and head angle.
2. **CNN classifier (TensorFlow/Keras):** classified face images into the four states using a Kaggle dataset.
3. **YOLOv5 object detection (final):** detects eyes and mouth state in one pass, fast enough for real time, and the most accurate in our tests.

## Tools

Python · PyTorch · YOLOv5 · OpenCV · Roboflow · Google Colab · Raspberry Pi · Firebase · Flutter

## My Role – Taif Saad Alghamdi

- **Hardware (full ownership):** set up the Raspberry Pi 4 (OS installation and configuration), connected the HQ camera, 7-inch display, and GPIO buzzer, and deployed the detection model to run on the device.
- **Model training:** trained and tested the YOLOv5 detection model (with Ruba Alghamdi).
- **Research:** literature review of related work and selection of the training dataset.
- **Documentation:** wrote the project report (with Ruba Alghamdi) and the methodology (with Raghad Alshareef), and built the user survey.

## Team

Ruba Hashim Alghamdi · Taif Saad Alghamdi · Raghad Hussain Alshareef · Noura Ali Alghamdi · Taif Mansour Alharthi · Shatha Hamad Alsufyani

**Supervisor:** Dr. Mashael Mohammad Alsulami

## Notes

- The code in this repository is a cleaned-up version of the original prototype scripts.
- YOLOv5 is developed by [Ultralytics](https://github.com/ultralytics/yolov5) and is licensed under AGPL-3.0.
- The Flutter mobile app is not included in this repository.
