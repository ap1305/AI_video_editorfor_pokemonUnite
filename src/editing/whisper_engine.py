import os
import sys


def _register_cuda_dll_dirs() -> None:
    """Windows only: make the pip-installed CUDA runtime DLLs (cuBLAS / cuDNN /
    nvrtc) discoverable so CTranslate2 (faster-whisper's backend) can use the GPU.
    They ship in site-packages/nvidia/*/bin, but Windows does not add those to the
    loader search path automatically. No-op if they aren't installed. MUST run
    before faster_whisper / ctranslate2 is imported."""
    if not sys.platform.startswith("win"):
        return
    for base in sys.path:
        nvidia_dir = os.path.join(base, "nvidia")
        if not os.path.isdir(nvidia_dir):
            continue
        for sub in os.listdir(nvidia_dir):
            bindir = os.path.join(nvidia_dir, sub, "bin")
            if os.path.isdir(bindir):
                try:
                    os.add_dll_directory(bindir)
                except (OSError, AttributeError):
                    pass
                os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
        break


_register_cuda_dll_dirs()
from faster_whisper import WhisperModel


def _select_whisper_device():
    """Use the GPU (CUDA) when CTranslate2 reports one, else CPU. GPU is ~40x
    faster for transcription; CPU is the safe fallback."""
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


class WhisperEngine:
    def __init__(self, model_size: str = "base"):
        """
        Initializes the local Whisper model for dynamic subtitling.
        'base' provides excellent accuracy for English commentary. Runs on the
        GPU (CUDA, float16) when one is available -- ~40x faster than CPU -- and
        falls back to CPU (int8) automatically. Output is identical either way.
        """
        device, compute_type = _select_whisper_device()
        print(f"[Whisper] Booting local transcription model: {model_size} on {device.upper()} ({compute_type})...")
        try:
            self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
            if device == "cuda":
                # Pay the one-time CUDA/cuDNN init now (so the first real clip isn't
                # penalised) and prove the CUDA DLLs actually load -- if not, fall
                # back to CPU instead of crashing mid-render.
                import numpy as np
                list(self.model.transcribe(np.zeros(16000, dtype=np.float32))[0])
        except Exception as e:
            if device == "cuda":
                print(f"[Whisper] GPU init failed ({type(e).__name__}: {e}); falling back to CPU.")
                device, compute_type = "cpu", "int8"
                self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
            else:
                raise
        self.device = device

    def generate_viral_subtitles(self, audio_path: str, output_ass_path: str) -> str:
        """
        Transcribes an audio file and generates an Advanced SubStation Alpha (.ass) 
        file formatted specifically for high-retention vertical Shorts.
        
        Args:
            audio_path: Path to the extracted temporary audio file.
            output_ass_path: Where to save the generated .ass file.
            
        Returns:
            The absolute path to the generated subtitle file.
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found for transcription: {audio_path}")

        print(f"[Whisper] Transcribing audio and extracting word-level timestamps...")
        
        # word_timestamps=True is the critical parameter for the "karaoke" effect
        segments, info = self.model.transcribe(audio_path, word_timestamps=True)
        
        # The ASS Header defines the viral visual style (Bold, White Text, Thick Black Outline, Centered)
        ass_header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: ViralStyle,Arial,90,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,8,0,5,10,10,800,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
        
        with open(output_ass_path, "w", encoding="utf-8") as f:
            f.write(ass_header)
            
            for segment in segments:
                for word in segment.words:
                    start_time = self._format_ass_time(word.start)
                    end_time = self._format_ass_time(word.end)
                    clean_word = word.word.strip().upper() 
                    
                    if clean_word:
                        f.write(f"Dialogue: 0,{start_time},{end_time},ViralStyle,,0,0,0,,{clean_word}\n")

        print(f"[Whisper] Karaoke subtitles generated at: {output_ass_path}")
        return output_ass_path

    def _format_ass_time(self, seconds: float) -> str:
        """Converts float seconds into the strict ASS timestamp format (H:MM:SS.cs)."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}:{minutes:02d}:{secs:05.2f}"


if __name__ == "__main__":
    # Local module test
    engine = WhisperEngine()
    # engine.generate_viral_subtitles("temp_audio.wav", "output_subs.ass")