# Clairo

Play 1v1 Catan locally in your browser against **Clairo** — trained purely from self-play with zero human games on a single GPU (~$90).

### Benchmarks (1v1 Colonist.io Ranked Rules — 15 VP)
* **80%** vs. the 2025 Catan World Champion (`20–5`)
* **74%** vs. OversizedPig (`296–104`), #1 on the Colonist.io 1v1 ranked ladder
* **67%** vs. the previous #1 open Catan AI model (`67–33`, 100 strictly paired games)

---

## Play Locally (Mac / Linux / Windows)

Requires **Python 3.11+**, **CMake**, and a **C++20 compiler** (Xcode Command Line Tools on Mac, `build-essential` on Linux).

```bash
git clone https://github.com/jho925/clairo.git
cd clairo
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch numpy ./simulator
python -m catanbot.web.server --open
```

This opens the interactive board at **`http://127.0.0.1:8778/`** and automatically uses **Apple Silicon GPU (`mps`)**, **NVIDIA GPU (`cuda`)**, or **CPU**.

### Play Modes
* **Clairo (Full Plan + Reply)** — full benchmark strength (3-ply whole-turn search + 64 gated 5-turn playouts)
* **Clairo Fast (Plan + Reply)** — snappier search for laptops / Apple Silicon
* **Clairo Instant (No Search)** — pure neural network policy, instant on any CPU

---

## Included Weights
* `weights/ema_12000.pt` — 2.0M-parameter main board graph-attention network (`8.0 MB`)
* `weights/ema_opener_12000.pt` — 1.3M-parameter opening placement network (`5.2 MB`)

## License
Engine and runtime licensed under [GPL-3.0](LICENSE).
