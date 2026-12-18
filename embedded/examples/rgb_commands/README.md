# Example A — Offline Language-Controlled RGB Device

Control the **Pimoroni Tiny 2350** onboard RGB LED (`GP18/GP19/GP20`) using natural short English phrases over USB serial — completely offline, with zero cloud dependency.

## Bounded Command Schema & Safety Gate

Firmware never executes generated code. Every model prediction passes through an independent C schema & range validator before touching PWM registers:
- **Intents (6):** `POWER_OFF`, `POWER_ON`, `SET_COLOR`, `SET_BRIGHTNESS`, `SET_MODE`, `UNKNOWN`
- **Colors (12):** `red`, `green`, `blue`, `white`, `warm_white`, `cool_white`, `teal`, `cyan`, `purple`, `amber`, `orange`, `pink`
- **Brightness (11 validated steps):** `0%, 10%, ..., 100%` (any out-of-range request like `150%` or `-15%` is rejected as `UNKNOWN`)
- **Animations (5):** `solid`, `breathe`, `pulse`, `rainbow`, `candle`
- **Abstention Gate:** Any non-`UNKNOWN` intent whose top-1 vs. top-2 logit margin falls below the validation-calibrated `threshold_q12` is downgraded to `UNKNOWN` (zero LED state change).

## Quickstart (Flash & Run)
1. Flash `embedded/release/loomnano_rgb_commands.uf2` (or `loomnano_starter_demo.uf2`).
2. Run:
   ```sh
   python embedded/tools/serial_cli.py --port COM8
   ```
3. Try:
   - `"turn the light teal"`
   - `"dim to 20 percent"`
   - `"make it warm white"`
   - `"start breathe mode"`
   - `"set brightness to 150 percent"` *(safely rejected)*

## Baseline Comparison & Responsible Limitations
- **Deterministic command grammar** is ultra-fast (~20 µs) and exact on clean structured syntax, with zero false activations on known reject rules — but brittle to typos (`"make the led bleu"`, `"brighness 60"`, `"ranbow mode"`) and unseen paraphrases.
- **LoomNano 100K (INT4/INT8)** handles character-level typos and paraphrase variations directly from raw characters while keeping firmware validation strictly bounded.
- **Limitations:** Trained on a bounded English LED command domain; not a general-purpose assistant or chatbot. Complex multi-clause commands ("turn teal and dim to 30% then breathe") are intentionally out of scope.
