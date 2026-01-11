import asyncio
import websockets
import numpy as np

async def main():
    uri = "ws://localhost:8000/ws"
    async with websockets.connect(uri) as ws:
        print("Connected")

        # Receive hello
        hello = await ws.recv()
        print("←", hello)

        sr = 16000

        # Send 5 x 1-second chunks (different frequencies just to vary signal)
        freqs = [440, 554, 659, 880, 990]

        for k, f0 in enumerate(freqs, start=1):
            t = np.arange(sr) / sr
            x = 0.2 * np.sin(2 * np.pi * f0 * t)

            pcm16 = (x * 32767).astype(np.int16)
            await ws.send(pcm16.tobytes())
            print(f"→ sent chunk {k}: {len(pcm16)} samples @ {f0}Hz")

            ack = await ws.recv()
            print("←", ack)

asyncio.run(main())
