import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from openai import OpenAI

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import voice_to_vla_json as vtv

COMMAND_JSON_PATH = SCRIPT_DIR / "command.json"
LOCATION_NAMES_ZH = {"bed": "床邊", "sofa": "沙發", "desk": "書桌"}
# Keep the short JSON labels for downstream matching and use food names in speech.
SPOKEN_ITEM_NAMES = {
    "bone biscuit": "bone biscuits",
    "chocolate ball": "chocolate balls", "無尾熊": "無尾熊餅乾", "骨頭": "骨頭餅乾",
}

# 自動偵測目前是否為 Windows 系統
IS_WINDOWS = platform.system() == "Windows"
MIC_DEVICE = "1" if IS_WINDOWS else "36"  # 把1換成你自己筆電的麥克風編號，36是MIRA的麥克風編號，請用 arecord -l 查詢
PLAY_CMD = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"] if IS_WINDOWS else ["paplay"]

# 語音持續聆聽與自動結束偵測參數
LISTEN_MODE = "auto"         # "auto": 持續開麥直到講完靜音 / 達上限時間 / 按 Enter 或空白鍵結束；"fixed": 固定秒數錄音
FIXED_SECONDS = 5.0          # LISTEN_MODE == "fixed" 時的固定錄音秒數
SILENCE_SECONDS = 1.5        # 講完話後靜音幾秒自動結束偵測
MIN_SPEECH_SECONDS = 0.3     # 最短有效語音秒數（過濾短暫雜音/敲擊聲）
MAX_SPEECH_SECONDS = 15.0    # 講話超過幾秒後強制結束收音（吵雜環境保底用，0 代表不限制）
MAX_LISTEN_SECONDS = 0.0     # 總聆聽等待上限秒數（0 代表不限制，等使用者開口）
ALLOW_KEY_STOP = True        # 允許在終端機按 Enter 或空白鍵手動停止收音
ENABLE_LIVE_TRANSCRIPT = True      # 錄音途中即時印出 buffer 區目前的辨識文字（像 Siri）
LIVE_TRANSCRIPT_INTERVAL_SEC = 1.2 # 即時辨識更新間隔（秒）
VAD_THRESHOLD = 0.0          # 語音音量觸發門檻（0 = 啟動時自動校準環境背景音，可手動設如 0.02）
POST_SPEAK_DELAY_SEC = 0.3   # 機器人講完話後隔幾秒開始收音（0.3 秒避免收到喇叭尾音又不會等太久）
PLAY_START_CHIME = False     # 互動模式講完話直接開麥不播開場叮咚，縮短等待時間
PLAY_END_CHIME = True        # 偵測到講完話停止收音時播「咚叮」提示

def detect_language(text: str) -> str:
    """檢查文字中是否包含中文字元（Unicode 範圍 4E00-9FFF），有則回傳 'zh'，否則回傳 'en'"""
    if text and re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    return "en"

def speak(text: str, lang: str = "zh"):
    """根據指定語言（'zh' 或 'en'），將文字轉成語音並透過 MIRA 喇叭播放"""
    if not text:
        return

    # 根據偵測到的語言選擇對應的語音模型
    voice_model = "zh-TW-HsiaoChenNeural" if lang == "zh" else "en-US-AriaNeural"
    print(f"[MIRA 語音回應 ({lang})]: {text}")

    mp3_file = str(SCRIPT_DIR / "mira_reply.mp3")
    wav_file = str(SCRIPT_DIR / "mira_reply.wav")

    # 1. 產生對應語言的 MP3 語音檔
    subprocess.run([
        "edge-tts",
        "--voice", voice_model,
        "--text", text,
        "--write-media", mp3_file
    ], check=True)

    # 2. 轉檔成 WAV 格式
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "quiet", "-i", mp3_file, wav_file
    ], check=True)

    # 3. 透過已驗證的 paplay 播放
    # 3. 播放 WAV（自動套用對應系統的播放器）
    subprocess.run(PLAY_CMD + [wav_file], check=True)
    #subprocess.run(["paplay", wav_file], check=True) # MIRA
    #subprocess.run(["ffplay", "-nodisp", "-autoexit", mp3_file], check=True) # windows


def speak_completion(lang: str = "zh"):
    """根據一開始聽到的語言，在任務完成遞杯後播報結束語。"""
    if lang == "zh":
        speak("請慢用。", lang="zh")
    else:
        speak("Enjoy your food.", lang="en")

def run_voice_command_loop():
    if not os.environ.get("OPENAI_API_KEY"):
        print(
            "OPENAI_API_KEY is not set. Export it before running this program.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    client = OpenAI()

    # 啟動時先量測一次環境背景音量，講完話即可直接開始收音，不用每輪重複等待校準
    ambient_rms: float | None = None
    if LISTEN_MODE == "auto" and VAD_THRESHOLD <= 0:
        ambient_rms = vtv.calibrate_ambient_rms(MIC_DEVICE, duration_seconds=0.3)
        print(f"[初始化] 環境背景音量校準完成（RMS={ambient_rms:.4f}）")

    # 開場白（曉臻模型本身支援中英夾雜發音，讓使用者知道中英文都能講）
    speak("Hello, I am MIRA. How can I help you?", lang="zh")
    time.sleep(POST_SPEAK_DELAY_SEC)

    pending = None
    request_text = ""
    while True:
        with tempfile.TemporaryDirectory(prefix="mira_voice_") as temp_dir:
            audio_path = Path(temp_dir) / "command.wav"
            if LISTEN_MODE == "fixed":
                vtv.record_wav(audio_path, FIXED_SECONDS, MIC_DEVICE)
            else:
                vtv.record_wav_until_silence(
                    audio_path,
                    MIC_DEVICE,
                    silence_seconds=SILENCE_SECONDS,
                    min_speech_seconds=MIN_SPEECH_SECONDS,
                    max_speech_seconds=MAX_SPEECH_SECONDS,
                    vad_threshold=VAD_THRESHOLD,
                    ambient_calibration_seconds=0.0 if ambient_rms is not None else 0.3,
                    initial_ambient_rms=ambient_rms,
                    play_start_chime=PLAY_START_CHIME,
                    play_end_chime=PLAY_END_CHIME,
                    max_listen_seconds=MAX_LISTEN_SECONDS,
                    allow_key_stop=ALLOW_KEY_STOP,
                    live_transcript_client=client if ENABLE_LIVE_TRANSCRIPT else None,
                    live_transcript_language=None,
                    live_transcript_interval=LIVE_TRANSCRIPT_INTERVAL_SEC,
                )

            try:
                transcript = vtv.transcribe(client, audio_path, language=None)
                parsed = vtv.parse_request(client, transcript, pending=pending)
            except vtv.EmptyTranscriptError:
                print(
                    "[提示] Whisper 未辨識到文字，請靠近麥克風或確認音量後再說一次。",
                    file=sys.stderr,
                )
                if pending:
                    speak(pending["clarification"], lang=pending["language"])
                else:
                    speak("抱歉我沒聽清楚，請再說一次物品、份量和地點。", lang="zh")
                time.sleep(POST_SPEAK_DELAY_SEC)
                continue
            except Exception as exc:
                print(
                    f"[錯誤] 語音辨識或解析發生錯誤：{exc}",
                    file=sys.stderr,
                )
                raise SystemExit(1) from exc

        # Only the latest reply is checked for a destination. Keep the initial
        # request in the JSON so the item and amount are still traceable.
        if pending and all(
            parsed[key] == pending[key] for key in ("item", "amount", "amount_ratio")
        ):
            transcript = request_text + "\n" + transcript
        else:
            request_text = transcript
        data = vtv.build_extraction_json(transcript, parsed)
        user_lang = data.get("language") or detect_language(transcript)
        data["language"] = user_lang
        COMMAND_JSON_PATH.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        status = data.get("status")
        item = data.get("item")
        amount = data.get("amount")
        amount_ratio = data.get("amount_ratio")
        location = data["location"]
        clarification = data.get("clarification", "")

        print("-" * 50)
        print(f"[接收到文字 (transcript)]: {transcript}")
        print(
            f"[解析結果] status={status} | item={item} | "
            f"amount={amount} (ratio={amount_ratio}) | location={location}"
        )
        if clarification:
            print(f"[追問內容 (clarification)]: {clarification}")
        print("-" * 50)

        # 情況 A：指令不完整或不支援 -> 用同語言唸出 clarification 並重新錄音
        if (status != "extracted" or not item or not amount
                or location not in vtv.LOCATION_ALIASES):
            pending = parsed if item and amount and location is None else None
            if clarification:
                reply = clarification
            else:
                reply = (
                    "抱歉我沒聽清楚，請再說一次物品、份量和地點。"
                    if user_lang == "zh"
                    else "Sorry, please specify the item, portion and delivery location."
                )
            # 確保語音模型與實際要唸的文字語言一致
            speak(reply, lang=detect_language(reply))
            time.sleep(POST_SPEAK_DELAY_SEC)
            continue

        # 情況 B：指令完整（status == "extracted"）-> 用同語言複誦確認並結束迴圈
        spoken_item = SPOKEN_ITEM_NAMES.get(item, item)
        if user_lang == "zh":
            confirm_msg = f"好的，我會把{amount}的{spoken_item}送到{LOCATION_NAMES_ZH[location]}。"
        else:
            # "some popcorn" and "a few nuts" do not need an extra "of".
            joiner = " of " if amount.casefold().endswith(("cup", "portion", "lot", "bit", "couple")) else " "
            confirm_msg = f"Got it. I'll bring {amount}{joiner}{spoken_item} to the {location}."

        speak(confirm_msg, lang=user_lang)
        return data

if __name__ == "__main__":
    try:
        final_command = run_voice_command_loop()
        print("最終確認指令，準備傳給 ROS 2 狀態機：", final_command)
    except KeyboardInterrupt:
        print("\n已停止語音互動。")
