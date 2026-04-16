"""
ActionSense — Constants & Action Class Definitions.

Central registry of action classes, model architectures, and dataset metadata.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List


# ─── Supported Model Architectures ─────────────────────────
class Architecture(str, Enum):
    CNN_LSTM = "cnn_lstm"
    RESNET3D = "resnet3d"
    SLOWFAST = "slowfast"
    VIDEO_TRANSFORMER = "video_transformer"
    TIMESFORMER = "timesformer"


# ─── Supported Backbone Networks ───────────────────────────
class Backbone(str, Enum):
    RESNET18 = "resnet18"
    RESNET34 = "resnet34"
    RESNET50 = "resnet50"
    RESNET101 = "resnet101"
    EFFICIENTNET_B0 = "efficientnet_b0"
    EFFICIENTNET_B3 = "efficientnet_b3"
    EFFICIENTNET_B5 = "efficientnet_b5"
    VIT_BASE = "vit_base_patch16_224"
    VIT_LARGE = "vit_large_patch16_224"
    SWIN_TINY = "swin_tiny_patch4_window7_224"
    SWIN_BASE = "swin_base_patch4_window7_224"


# ─── Dataset Metadata ──────────────────────────────────────
DATASET_REGISTRY: Dict[str, Dict] = {
    "ucf101": {
        "name": "UCF-101",
        "num_classes": 101,
        "total_clips": 13320,
        "url": "https://www.crcv.ucf.edu/data/UCF101/UCF101.rar",
        "splits_url": "https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip",
        "md5": "a]cbbc8d6a1c23a90e3a8e5f5e6c76e49",
        "size_gb": 6.5,
        "fps": 25,
        "resolution": "320x240",
    },
    "hmdb51": {
        "name": "HMDB-51",
        "num_classes": 51,
        "total_clips": 6766,
        "url": "http://serre-lab.clps.brown.edu/wp-content/uploads/2013/10/hmdb51_org.rar",
        "splits_url": "http://serre-lab.clps.brown.edu/wp-content/uploads/2013/10/test_train_splits.rar",
        "size_gb": 2.1,
        "fps": 30,
        "resolution": "varies",
    },
    "kinetics400": {
        "name": "Kinetics-400",
        "num_classes": 400,
        "total_clips": 240000,
        "size_gb": 450,
        "fps": 30,
        "resolution": "varies",
    },
}


# ─── UCF-101 Action Classes ────────────────────────────────
UCF101_CLASSES: List[str] = [
    "ApplyEyeMakeup", "ApplyLipstick", "Archery", "BabyCrawling", "BalanceBeam",
    "BandMarching", "BaseballPitch", "Basketball", "BasketballDunk", "BenchPress",
    "Biking", "Billiards", "BlowDryHair", "BlowingCandles", "BodyWeightSquats",
    "Bowling", "BoxingPunchingBag", "BoxingSpeedBag", "BreastStroke", "BrushingTeeth",
    "CleanAndJerk", "CliffDiving", "CricketBowling", "CricketShot", "CuttingInKitchen",
    "Diving", "Drumming", "Fencing", "FieldHockeyPenalty", "FloorGymnastics",
    "FrisbeeCatch", "FrontCrawl", "GolfSwing", "Haircut", "Hammering",
    "HammerThrow", "HandstandPushups", "HandstandWalking", "HeadMassage", "HighJump",
    "HorseRace", "HorseRiding", "HulaHoop", "IceDancing", "JavelinThrow",
    "JugglingBalls", "JumpingJack", "JumpRope", "Kayaking", "Knitting",
    "LongJump", "Lunges", "MilitaryParade", "Mixing", "MoppingFloor",
    "Nunchucks", "ParallelBars", "PizzaTossing", "PlayingCello", "PlayingDaf",
    "PlayingDhol", "PlayingFlute", "PlayingGuitar", "PlayingPiano", "PlayingSitar",
    "PlayingTabla", "PlayingViolin", "PoleVault", "PommelHorse", "PullUps",
    "Punch", "PushUps", "Rafting", "RockClimbingIndoor", "RopeClimbing",
    "Rowing", "SalsaSpin", "ShavingBeard", "Shotput", "SkateBoarding",
    "Skiing", "Skijet", "SkyDiving", "SoccerJuggling", "SoccerPenalty",
    "StillRings", "SumoWrestling", "Surfing", "Swing", "TableTennisShot",
    "TaiChi", "TennisSwing", "ThrowDiscus", "TrampolineJumping", "Typing",
    "UnevenBars", "VolleyballSpiking", "WalkingWithDog", "WallPushups", "WritingOnBoard",
    "YoYo",
]


# ─── HMDB-51 Action Classes ────────────────────────────────
HMDB51_CLASSES: List[str] = [
    "brush_hair", "cartwheel", "catch", "chew", "clap",
    "climb", "climb_stairs", "dive", "draw_sword", "dribble",
    "drink", "eat", "fall_floor", "fencing", "flic_flac",
    "golf", "handstand", "hit", "hug", "jump",
    "kick", "kick_ball", "kiss", "laugh", "pick",
    "pour", "pullup", "punch", "push", "pushup",
    "ride_bike", "ride_horse", "run", "shake_hands", "shoot_ball",
    "shoot_bow", "shoot_gun", "sit", "situp", "smile",
    "smoke", "somersault", "stand", "swing_baseball", "sword",
    "sword_exercise", "talk", "throw", "turn", "walk",
    "wave",
]


# ─── Normalization Constants ───────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

KINETICS_MEAN = [0.43216, 0.394666, 0.37645]
KINETICS_STD = [0.22803, 0.22145, 0.216989]


# ─── Video Processing Constants ────────────────────────────
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}
MAX_CLIP_LENGTH = 64
MIN_CLIP_LENGTH = 8
DEFAULT_CLIP_LENGTH = 16
DEFAULT_STRIDE = 1
DEFAULT_FPS = 30
DEFAULT_RESOLUTION = 224


# ─── API Constants ─────────────────────────────────────────
API_V1_PREFIX = "/api/v1"
MAX_UPLOAD_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB
ALLOWED_CONTENT_TYPES = {
    "video/mp4", "video/avi", "video/x-msvideo",
    "video/quicktime", "video/x-matroska", "video/webm",
}


# ─── Alert Action Classes (default triggers) ──────────────
SAFETY_ALERT_ACTIONS = [
    "fall_floor", "punch", "kick", "shoot_gun",
    "FallFloor", "Punch", "Kick",
]
