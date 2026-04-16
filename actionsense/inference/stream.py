"""
ActionSense — Real-Time Stream Inference.

RTSP / webcam stream processing with sliding window action recognition.
Thread-safe results queue for async consumption.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from actionsense.data.preprocessing import FrameBuffer
from actionsense.inference.engine import InferenceEngine, PredictionResult

logger = logging.getLogger(__name__)


@dataclass
class StreamStatus:
    """Status of an active stream inference session."""
    stream_id: str
    source: str
    is_active: bool = True
    frames_processed: int = 0
    predictions_made: int = 0
    fps: float = 0.0
    last_prediction: Optional[PredictionResult] = None
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "stream_id": self.stream_id,
            "source": self.source,
            "is_active": self.is_active,
            "frames_processed": self.frames_processed,
            "predictions_made": self.predictions_made,
            "fps": round(self.fps, 1),
            "last_prediction": self.last_prediction.to_dict() if self.last_prediction else None,
        }


class StreamInference:
    """
    Real-time action recognition on video streams.

    Runs a background thread that:
    1. Captures frames from RTSP/webcam source
    2. Maintains a sliding window frame buffer
    3. Predicts actions at configurable intervals
    4. Pushes results to a thread-safe queue
    """

    def __init__(
        self,
        engine: InferenceEngine,
        clip_length: int = 16,
        stride: int = 8,
        resolution: int = 224,
        max_queue_size: int = 100,
    ):
        self.engine = engine
        self.clip_length = clip_length
        self.stride = stride
        self.resolution = resolution

        self.active_streams: Dict[str, StreamStatus] = {}
        self._threads: Dict[str, threading.Thread] = {}
        self._stop_events: Dict[str, threading.Event] = {}
        self.results_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)

    def start_stream(
        self,
        source: str | int,
        stream_id: Optional[str] = None,
        callback: Optional[Callable[[PredictionResult], None]] = None,
    ) -> str:
        """
        Start inference on a video stream.

        Args:
            source: RTSP URL, file path, or camera index (0, 1, ...)
            stream_id: Unique stream identifier (auto-generated if None)
            callback: Optional callback function for each prediction

        Returns:
            Stream ID
        """
        if stream_id is None:
            stream_id = f"stream_{len(self.active_streams)}_{int(time.time())}"

        if stream_id in self.active_streams:
            raise ValueError(f"Stream already active: {stream_id}")

        status = StreamStatus(stream_id=stream_id, source=str(source))
        self.active_streams[stream_id] = status

        stop_event = threading.Event()
        self._stop_events[stream_id] = stop_event

        thread = threading.Thread(
            target=self._inference_loop,
            args=(source, stream_id, stop_event, callback),
            daemon=True,
            name=f"ActionSense-{stream_id}",
        )
        self._threads[stream_id] = thread
        thread.start()

        logger.info(f"🎥 Stream started: {stream_id} ({source})")
        return stream_id

    def stop_stream(self, stream_id: str) -> None:
        """Stop an active stream."""
        if stream_id not in self.active_streams:
            raise ValueError(f"Stream not found: {stream_id}")

        self._stop_events[stream_id].set()

        # Wait for thread to finish
        thread = self._threads.get(stream_id)
        if thread and thread.is_alive():
            thread.join(timeout=5)

        self.active_streams[stream_id].is_active = False
        logger.info(f"⏹️  Stream stopped: {stream_id}")

    def stop_all(self) -> None:
        """Stop all active streams."""
        for stream_id in list(self.active_streams.keys()):
            if self.active_streams[stream_id].is_active:
                self.stop_stream(stream_id)

    def get_status(self, stream_id: str) -> StreamStatus:
        """Get status of a stream."""
        if stream_id not in self.active_streams:
            raise ValueError(f"Stream not found: {stream_id}")
        return self.active_streams[stream_id]

    def get_latest_result(self, timeout: float = 1.0) -> Optional[Dict]:
        """Get the latest prediction result from any stream."""
        try:
            return self.results_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _inference_loop(
        self,
        source: str | int,
        stream_id: str,
        stop_event: threading.Event,
        callback: Optional[Callable],
    ) -> None:
        """Main inference loop running in background thread."""
        status = self.active_streams[stream_id]
        buffer = FrameBuffer(
            clip_length=self.clip_length,
            stride=self.stride,
            resolution=self.resolution,
        )

        cap = cv2.VideoCapture(source if isinstance(source, str) else int(source))
        if not cap.isOpened():
            status.errors.append(f"Cannot open source: {source}")
            status.is_active = False
            return

        fps_counter = time.time()
        frame_count = 0

        try:
            while not stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    if isinstance(source, str) and not source.startswith("rtsp"):
                        break  # End of video file
                    continue  # RTSP: try to reconnect

                # Convert BGR → RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Add to buffer
                clip = buffer.add_frame(rgb_frame)
                frame_count += 1
                status.frames_processed = frame_count

                # Calculate FPS
                elapsed = time.time() - fps_counter
                if elapsed > 1.0:
                    status.fps = frame_count / elapsed
                    frame_count = 0
                    fps_counter = time.time()

                # Predict when we have a complete clip
                if clip is not None:
                    try:
                        result = self.engine.predict_frames(clip)
                        status.last_prediction = result
                        status.predictions_made += 1

                        # Push to queue
                        event = {
                            "stream_id": stream_id,
                            "prediction": result.to_dict(),
                            "timestamp": time.time(),
                        }

                        try:
                            self.results_queue.put_nowait(event)
                        except queue.Full:
                            self.results_queue.get_nowait()
                            self.results_queue.put_nowait(event)

                        # Callback
                        if callback:
                            callback(result)

                    except Exception as e:
                        error_msg = f"Prediction error: {e}"
                        status.errors.append(error_msg)
                        logger.error(f"[{stream_id}] {error_msg}")

        except Exception as e:
            status.errors.append(str(e))
            logger.error(f"[{stream_id}] Stream error: {e}")
        finally:
            cap.release()
            status.is_active = False
            logger.info(
                f"[{stream_id}] Stream ended | "
                f"Frames: {status.frames_processed} | "
                f"Predictions: {status.predictions_made}"
            )
