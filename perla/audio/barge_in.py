"""Adaptive voice barge-in detector supporting both headphones and MacBook speakers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BargeInSettings:
    enabled: bool = True
    speaker_mode: str = "adaptive"  # "adaptive" | "off" | "always"
    headphone_rms_threshold: float = 0.030
    headphone_vad_threshold: float = 0.65
    speaker_min_rms: float = 0.045
    speaker_vad_threshold: float = 0.72
    speaker_spike_ratio: float = 1.9
    gap_tts_rms: float = 0.015
    gap_mic_rms: float = 0.015
    required_frames: int = 3
    grace_seconds: float = 0.45


class AdaptiveBargeInDetector:
    """
    Detects genuine human speech interrupting TTS playback without self-echo loops.

    - On headphones/earbuds: triggers sensitively on sustained human speech.
    - On MacBook speakers (`speaker_mode="adaptive"`):
      1. Calibrates a rolling baseline of speaker-to-mic echo during the initial grace window
         and while Perla is actively vocalizing.
      2. Triggers cleanly during inter-word/inter-sentence pauses (`tts_rms < gap_tts_rms`)
         at normal speaking volume, OR during active playback when the user speaks noticeably
         louder than the calibrated echo floor (`mic_rms >= max(min_rms, echo_ema * ratio)`).
    """

    def __init__(self, settings: BargeInSettings) -> None:
        self.settings = settings
        self.echo_rms_ema: float = 0.0
        self.consecutive_frames: int = 0

    def reset(self) -> None:
        self.echo_rms_ema = 0.0
        self.consecutive_frames = 0

    def _update_echo_baseline(self, mic_rms: float) -> None:
        if self.echo_rms_ema <= 0.0:
            self.echo_rms_ema = mic_rms
        else:
            self.echo_rms_ema = self.echo_rms_ema * 0.80 + mic_rms * 0.20

    def evaluate(
        self,
        *,
        mic_rms: float,
        vad_prob: float,
        tts_rms: float,
        elapsed_since_speak: float,
        using_speakers: bool,
        audio_started: bool = True,
    ) -> bool:
        """Evaluate one audio chunk; return True when sustained user barge-in is confirmed."""
        s = self.settings
        if not s.enabled:
            self.consecutive_frames = 0
            return False

        # Never trigger phantom pre-speech barge-in before TTS audio actually starts playing
        if not audio_started or elapsed_since_speak < 0.0:
            self.consecutive_frames = 0
            return False

        mode = (s.speaker_mode or "adaptive").strip().lower()
        if using_speakers and mode == "off":
            self.consecutive_frames = 0
            return False

        # Initial grace window: calibrate speaker bleed into mic, never trigger early
        if elapsed_since_speak < s.grace_seconds:
            if using_speakers and tts_rms >= s.gap_tts_rms and mic_rms > 0.0:
                self._update_echo_baseline(mic_rms)
            self.consecutive_frames = 0
            return False

        is_user_speech = False
        if not using_speakers or mode == "always":
            is_user_speech = (
                mic_rms >= s.headphone_rms_threshold
                and vad_prob >= s.headphone_vad_threshold
            )
        else:
            # Adaptive MacBook Speakers mode
            if tts_rms < s.gap_tts_rms:
                # Inter-word / inter-sentence quiet gap: speaker is silent, normal voice interrupts
                is_user_speech = (
                    mic_rms >= s.gap_mic_rms
                    and vad_prob >= s.headphone_vad_threshold
                )
            else:
                # Active speaker output: require energy spike above calibrated echo baseline
                dynamic_floor = max(s.speaker_min_rms, self.echo_rms_ema * s.speaker_spike_ratio)
                if mic_rms >= dynamic_floor and vad_prob >= s.speaker_vad_threshold:
                    is_user_speech = True
                else:
                    # Steady speaker bleed — keep updating baseline slowly
                    self._update_echo_baseline(mic_rms)

        if is_user_speech:
            self.consecutive_frames += 1
            if self.consecutive_frames >= max(1, s.required_frames):
                return True
        else:
            self.consecutive_frames = 0

        return False
