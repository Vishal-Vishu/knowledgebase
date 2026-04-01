from faster_whisper import WhisperModel
from PIL import Image
import pytesseract
from pydub import AudioSegment


# Load once
whisper_model = WhisperModel("base")


def process_audio(path):
    audio = AudioSegment.from_file(path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export("temp.wav", format="wav")

    segments, _ = whisper_model.transcribe("temp.wav")
    return " ".join([s.text for s in segments])


def process_image(path):
    img = Image.open(path).convert("L")  # grayscale
    return pytesseract.image_to_string(img)


def process_text(text):
    return " ".join(text.split())


def chunk(text, size=300):
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, len(words), size)]