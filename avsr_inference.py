
import os
import sys
import argparse

import cv2
import torch
import torchaudio
import torchvision
import numpy as np

# Project paths
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

AVSR_DIR = os.path.join(
    PROJECT_DIR,
    "auto_avsr-main",
    "auto_avsr-main"
)

MODEL_PATH = os.path.join(
    AVSR_DIR,
    "tutorials",
    "vsr_trlrs3_base.pth"
)

# Add Auto-AVSR repository to Python path
if AVSR_DIR not in sys.path:
    sys.path.insert(0, AVSR_DIR)

from lightning import ModelModule
from datamodule.transforms import VideoTransform


class InferencePipeline(torch.nn.Module):

    def __init__(self, ckpt_path):
        super().__init__()

        args = argparse.Namespace()
        args.modality = "video"

        from preparation.detectors.mediapipe.detector import LandmarksDetector
        from preparation.detectors.mediapipe.video_process import VideoProcess

        self.landmarks_detector = LandmarksDetector()
        self.video_process = VideoProcess(convert_gray=False)

        self.video_transform = VideoTransform(subset="test")

        checkpoint = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=False
        )

        self.modelmodule = ModelModule(args)
        self.modelmodule.model.load_state_dict(checkpoint)

        self.modelmodule.eval()
        self.modelmodule.cpu()

    def predict_frames(self, frames_rgb):

        if len(frames_rgb) == 0:
            return ""

        video = np.asarray(frames_rgb, dtype=np.uint8)

        landmarks = self.landmarks_detector(video)

        video = self.video_process(video, landmarks)

        video = torch.tensor(video)
        video = video.permute((0, 3, 1, 2))

        video = self.video_transform(video)

        with torch.no_grad():
            transcript = self.modelmodule(video)

        return transcript


def load_pipeline():

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            "Model checkpoint not found: " + MODEL_PATH
        )

    print("Loading Auto-AVSR model...")

    pipeline = InferencePipeline(MODEL_PATH)

    print("Auto-AVSR model loaded successfully!")

    return pipeline
