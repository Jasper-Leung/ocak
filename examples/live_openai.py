#!/usr/bin/env python3
"""Talk with MiniCPM-o 5.5 through ocakd with OpenAI's Python SDK, and let it use a tool while it speaks.

    pip install "openai[realtime]" sounddevice numpy
    python examples/live_openai.py                      # microphone and speakers; use headphones
    python examples/live_openai.py --file question.wav  # a 16-bit WAV file at 24 kHz; the answer goes to answer.wav

Ask it for the time. Without headphones the model hears itself and answers that.
"""
import argparse
import asyncio
import base64
import json
import time
import wave

from openai import AsyncOpenAI

RATE = 24000  # samples per second in both directions, 16 bits

TOOLS = [{
    "type": "function",
    "name": "current_time",
    "description": "Get the current date and time.",
    "parameters": {"type": "object", "properties": {}},
}]


def use_tool(name, arguments):
    if name == "current_time":
        return {"now": time.strftime("%A, %d %B %Y, %H:%M")}
    return {"error": f"there is no tool {name}"}


async def microphone():
    import sounddevice as sd

    loop, pieces = asyncio.get_running_loop(), asyncio.Queue()

    def heard(data, *_):
        loop.call_soon_threadsafe(pieces.put_nowait, bytes(data))

    with sd.RawInputStream(RATE, RATE // 10, channels=1, dtype="int16", callback=heard):
        while True:
            yield await pieces.get()


async def file(path):
    """The file as a microphone would give it, and ten seconds of silence for the answer."""
    with wave.open(path) as w:
        assert (w.getsampwidth(), w.getnchannels(), w.getframerate()) == (2, 1, RATE), "16 bits, 1 channel, 24 kHz only"
        sound = w.readframes(w.getnframes()) + bytes(2 * 10 * RATE)
    start, step = time.monotonic(), 2 * RATE // 10
    for i in range(0, len(sound), step):
        await asyncio.sleep(max(0, start + (i + step) / 2 / RATE - time.monotonic()))
        yield sound[i : i + step]


async def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8090/v1")
    p.add_argument("--api-key", default="none")
    p.add_argument("--file", help="a WAV file instead of the microphone")
    p.add_argument("--instructions", default="You are a friendly assistant.")
    a = p.parse_args()

    spoken, speaker, fresh = [], None, True
    if not a.file:
        import sounddevice as sd

        speaker = sd.RawOutputStream(RATE, channels=1, dtype="int16")
        speaker.start()
    to_play = asyncio.Queue()

    async def play():
        while True:
            await asyncio.to_thread(speaker.write, await to_play.get())

    async def send(live):
        async for sound in file(a.file) if a.file else microphone():
            await live.input_audio_buffer.append(audio=base64.b64encode(sound).decode())
        await live.close()

    # Whatever the name is: without a model of this name ocakd takes the MiniCPM-o that it has.
    async with AsyncOpenAI(base_url=a.url, api_key=a.api_key).realtime.connect(model="MiniCPM-o-5.5") as live:
        jobs = []
        async for e in live:
            if e.type == "session.created":
                await live.session.update(session={"type": "realtime", "instructions": a.instructions, "tools": TOOLS})
            elif e.type == "session.updated":
                print("Go ahead and talk. Ctrl+C ends the conversation.")
                jobs = [asyncio.create_task(send(live))] + ([asyncio.create_task(play())] if speaker else [])
            elif e.type == "error":
                print("Error:", e.error.message)
            elif e.type == "response.output_audio_transcript.delta":
                print(e.delta, end="", flush=True)
            elif e.type == "response.output_audio.delta":
                sound = base64.b64decode(e.delta)
                spoken.append(sound)
                if speaker:
                    # The next piece comes in a second: a short first one waits for it, or there would be a gap.
                    if fresh:
                        to_play.put_nowait(bytes(2 * int(RATE * max(0, 1.2 - len(sound) / 2 / RATE))))
                    to_play.put_nowait(sound)
                fresh = False
            elif e.type == "response.function_call_arguments.done":
                result = use_tool(e.name, json.loads(e.arguments))
                print(f"\n[{e.name}: {result}]")
                item = {"type": "function_call_output", "call_id": e.call_id, "output": json.dumps(result)}
                await live.conversation.item.create(item=item)
            elif e.type == "response.done":
                fresh = True
                print()
        for j in jobs:
            j.cancel()
    if a.file:
        with wave.open("answer.wav", "wb") as w:
            w.setparams((1, 2, RATE, 0, "NONE", ""))
            w.writeframes(b"".join(spoken))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
