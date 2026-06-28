#! /usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright 2021 Imperial College London (Pingchuan Ma)
# Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

import os
import urllib.request
import cv2
import mediapipe as mp
import numpy as np

_MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
_MODEL_PATH = os.path.join(_MODEL_DIR, "blaze_face_short_range.tflite")
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)


def _ensure_model():
    if not os.path.exists(_MODEL_PATH):
        os.makedirs(_MODEL_DIR, exist_ok=True)
        print(f"Downloading face detector model to {_MODEL_PATH}...")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)


class LandmarksDetector:
    def __init__(self):
        _ensure_model()
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=_MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            min_detection_confidence=0.5,
        )
        self.detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    def __call__(self, filename):
        cap = cv2.VideoCapture(filename)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        video_frames = np.array(frames)
        landmarks = self.detect(video_frames)
        assert any(l is not None for l in landmarks), "Cannot detect any frames in the video"
        return landmarks

    def detect(self, video_frames):
        landmarks = []
        for frame in video_frames:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            result = self.detector.detect(mp_image)
            if not result.detections:
                landmarks.append(None)
                continue
            ih, iw = frame.shape[:2]
            max_id, max_size = 0, 0
            for idx, detection in enumerate(result.detections):
                bbox = detection.bounding_box
                bbox_size = (bbox.width - bbox.origin_x) + (bbox.height - bbox.origin_y)
                if bbox_size > max_size:
                    max_id, max_size = idx, bbox_size
            kps = result.detections[max_id].keypoints
            lmx = [
                [int(kps[0].x * iw), int(kps[0].y * ih)],
                [int(kps[1].x * iw), int(kps[1].y * ih)],
                [int(kps[2].x * iw), int(kps[2].y * ih)],
                [int(kps[3].x * iw), int(kps[3].y * ih)],
            ]
            landmarks.append(np.array(lmx))
        return landmarks
