import cv2
import re
import time
from concurrent.futures import ThreadPoolExecutor
import os
from pynput import keyboard
import asyncio
import sounddevice as sd
from kokoro import KPipeline
from ollama import AsyncClient as OllamaClient


# Common contractions that appear as merged lowercase words in VSR output
_CONTRACTIONS = {
    "dont": "don't", "cant": "can't", "wont": "won't", "didnt": "didn't",
    "isnt": "isn't", "arent": "aren't", "wasnt": "wasn't", "werent": "weren't",
    "hasnt": "hasn't", "havent": "haven't", "hadnt": "hadn't",
    "wouldnt": "wouldn't", "couldnt": "couldn't", "shouldnt": "shouldn't",
    "mustnt": "mustn't", "neednt": "needn't",
    "im": "I'm", "ive": "I've", "id": "I'd",
    "youre": "you're", "youve": "you've", "youll": "you'll", "youd": "you'd",
    "hes": "he's", "shes": "she's", "theyre": "they're",
    "theyve": "they've", "theyll": "they'll", "theyd": "they'd",
    "were": "we're", "weve": "we've", "well": "we'll", "wed": "we'd",
    "thats": "that's", "whats": "what's", "whos": "who's", "wont": "won't",
    "theres": "there's", "heres": "here's", "wheres": "where's",
    "its": "it's", "lets": "let's",
}


def _rule_based(raw: str) -> str:
    """Lowercase + contractions + trailing punctuation. Fast pre-clean before LLM."""
    text = raw.lower().strip()

    def fix_word(m):
        word = m.group(0)
        return _CONTRACTIONS.get(word, word)
    text = re.sub(r"\b[a-z']+\b", fix_word, text)

    if text and text[-1] not in '.!?':
        text += '.'

    return text


class Chaplin:
    def __init__(self):
        self.vsr_model = None

        # flag to toggle recording
        self.recording = False

        # thread stuff
        self.executor = ThreadPoolExecutor(max_workers=1)

        # video params
        self.output_prefix = "webcam"
        self.res_factor = 3
        self.fps = 16
        self.frame_interval = 1 / self.fps
        self.frame_compression = 25

        # TTS pipeline (American English)
        self.tts_pipeline = KPipeline(lang_code='a')
        self.tts_voice = 'af_heart'

        # ollama client for contextual correction
        self.ollama_client = OllamaClient()
        self.llm_model = 'llama3.2:3b'
        self.llm_timeout = 8.0  # seconds before falling back to rule-based

        # setup asyncio event loop in background thread
        self.loop = asyncio.new_event_loop()
        self.async_thread = ThreadPoolExecutor(max_workers=1)
        self.async_thread.submit(self._run_event_loop)

        # sequence tracking to ensure outputs are spoken in order
        self.next_sequence_to_speak = 0
        self.current_sequence = 0
        self.speaking_lock = None
        self._init_async_resources()

        # setup global hotkey for toggling recording with alt key
        self.hotkey = keyboard.GlobalHotKeys({
            '<alt>': self.toggle_recording
        })
        self.hotkey.start()

    def _run_event_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def _init_async_resources(self):
        future = asyncio.run_coroutine_threadsafe(
            self._create_async_lock(), self.loop)
        future.result()

    async def _create_async_lock(self):
        self.speaking_lock = asyncio.Lock()
        self.speaking_condition = asyncio.Condition(self.speaking_lock)

    def toggle_recording(self):
        self.recording = not self.recording

    def _speak(self, text):
        """Blocking TTS playback — runs in executor to avoid blocking event loop."""
        for _, _, audio in self.tts_pipeline(text, voice=self.tts_voice):
            sd.play(audio, samplerate=24000)
            sd.wait()

    async def _llm_correct(self, pre_cleaned: str) -> str:
        """Contextual word correction + comma insertion. Input is already lowercased/cleaned."""
        try:
            response = await asyncio.wait_for(
                self.ollama_client.chat(
                    model=self.llm_model,
                    think=False,
                    options={"temperature": 0.1},
                    messages=[
                        {
                            'role': 'system',
                            'content': (
                                "You receive lowercase lipreading output that may have mistranscribed words. "
                                "Do two things only: (1) fix words that don't fit the context, "
                                "(2) add commas where they improve natural reading. "
                                "Do not change capitalization or add/remove other words. "
                                "Return only the corrected sentence, nothing else."
                            )
                        },
                        {'role': 'user', 'content': pre_cleaned}
                    ]
                ),
                timeout=self.llm_timeout
            )
            return response['message']['content'].strip()
        except asyncio.TimeoutError:
            print("\033[33mLLM timeout — skipping contextual correction\033[0m")
            return pre_cleaned
        except Exception as e:
            print(f"\033[33mLLM error ({e}) — skipping contextual correction\033[0m")
            return pre_cleaned

    async def speak_async(self, output, sequence_num):
        pre_cleaned = _rule_based(output)
        corrected = await self._llm_correct(pre_cleaned)

        print(f"\n\033[48;5;22m\033[97m\033[1m CORRECTED \033[0m: {corrected}\n")

        async with self.speaking_condition:
            while self.next_sequence_to_speak != sequence_num:
                await self.speaking_condition.wait()

            await self.loop.run_in_executor(None, self._speak, corrected)

            self.next_sequence_to_speak += 1
            self.speaking_condition.notify_all()

        return corrected

    def perform_inference(self, video_path):
        output = self.vsr_model(video_path)

        print(f"\n\033[48;5;21m\033[97m\033[1m RAW OUTPUT \033[0m: {output}\n")

        sequence_num = self.current_sequence
        self.current_sequence += 1

        asyncio.run_coroutine_threadsafe(
            self.speak_async(output, sequence_num),
            self.loop
        )

        return {
            "output": output,
            "video_path": video_path
        }

    def start_webcam(self):
        cap = cv2.VideoCapture(0)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640 // self.res_factor)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480 // self.res_factor)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        last_frame_time = time.time()

        futures = []
        output_path = ""
        out = None
        frame_count = 0

        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                for file in os.listdir():
                    if file.startswith(self.output_prefix) and file.endswith('.mp4'):
                        os.remove(file)
                break

            current_time = time.time()

            if current_time - last_frame_time >= self.frame_interval:
                ret, frame = cap.read()
                if ret:
                    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.frame_compression]
                    _, buffer = cv2.imencode('.jpg', frame, encode_param)
                    compressed_frame = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)

                    if self.recording:
                        if out is None:
                            output_path = self.output_prefix + str(time.time_ns() // 1_000_000) + '.mp4'
                            out = cv2.VideoWriter(
                                output_path,
                                cv2.VideoWriter_fourcc(*'mp4v'),
                                self.fps,
                                (frame_width, frame_height),
                                False
                            )

                        out.write(compressed_frame)
                        last_frame_time = current_time

                        cv2.circle(compressed_frame, (frame_width - 20, 20), 10, (0, 0, 0), -1)
                        frame_count += 1

                    elif not self.recording and frame_count > 0:
                        if out is not None:
                            out.release()

                        if frame_count >= self.fps * 2:
                            futures.append(self.executor.submit(
                                self.perform_inference, output_path))
                        else:
                            os.remove(output_path)

                        output_path = self.output_prefix + str(time.time_ns() // 1_000_000) + '.mp4'
                        out = cv2.VideoWriter(
                            output_path,
                            cv2.VideoWriter_fourcc(*'mp4v'),
                            self.fps,
                            (frame_width, frame_height),
                            False
                        )

                        frame_count = 0

                    cv2.imshow('Chaplin', cv2.flip(compressed_frame, 1))

            for fut in futures:
                if fut.done():
                    result = fut.result()
                    os.remove(result["video_path"])
                    futures.remove(fut)
                else:
                    break

        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()

        self.hotkey.stop()
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.async_thread.shutdown(wait=True)
        self.executor.shutdown(wait=True)
