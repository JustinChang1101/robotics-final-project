import json
import platform
import re
import subprocess
import time

# 自動偵測目前是否為 Windows 系統
IS_WINDOWS = platform.system() == "Windows"
MIC_DEVICE = "1" if IS_WINDOWS else "36"  # 把1換成你自己筆電的麥克風編號，36是MIRA的麥克風編號，請用 arecord -l 查詢
PLAY_CMD = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"] if IS_WINDOWS else ["paplay"]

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

    mp3_file = "mira_reply.mp3"
    wav_file = "mira_reply.wav"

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

def run_voice_command_loop():
    # 開場白（曉臻模型本身支援中英夾雜發音，讓使用者知道中英文都能講）
    speak("Hello, I am MIRA. 請問需要拿什麼東西？", lang="zh")

    while True:
        # 呼叫錄音轉 JSON 腳本
        subprocess.run([
            "python", "voice_to_vla_json.py",
            "--seconds", "5",
            "--device", MIC_DEVICE,
            "--language", "",
            "--output", "command.json"
        ], check=True)

        # 讀取剛生成的 command.json
        with open("command.json", "r", encoding="utf-8") as f:
            data = json.load(f)

        transcript = data.get("transcript", "")
        status = data.get("status")
        item = data.get("item")
        amount = data.get("amount")
        clarification = data.get("clarification", "")

        # 自動判斷使用者剛剛講的是中文還是英文
        user_lang = detect_language(transcript)

        # 情況 A：指令不完整或不支援 -> 用同語言唸出 clarification 並重新錄音
        if status == "needs_clarification" or not item or not amount:
            if clarification:
                reply = clarification
            else:
                reply = (
                    "抱歉我沒聽清楚，請再說一次物品和份量。"
                    if user_lang == "zh"
                    else "Sorry, I did not catch that. Please specify the item and portion."
                )
            # 確保語音模型與實際要唸的文字語言一致
            speak(reply, lang=detect_language(reply))
            time.sleep(0.5)
            continue

        # 情況 B：指令完整（status == "extracted"）-> 用同語言複誦確認並結束迴圈
        if status == "extracted":
            if user_lang == "zh":
                confirm_msg = f"好的，確認一下，你要的是{amount}的{item}，我現在過去幫你拿。"
            else:
                confirm_msg = f"Got it. You asked for {amount} of {item}. I will get it for you now."

            speak(confirm_msg, lang=user_lang)
            return data

if __name__ == "__main__":
    final_command = run_voice_command_loop()
    print("最終確認指令，準備傳給 ROS 2 狀態機：", final_command)
    