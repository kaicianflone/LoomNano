# LoomNano

LoomNano is a set of three tiny, open-source transformers to run, train and take apart at home. All three use the Llama architecture and were trained from scratch. The smallest works with digits in a browser. The other two learned to predict text from Sherlock Holmes stories, one character at a time.

[Website](https://loomnano.kaicianflone.com/) · [Download the offline demo (ZIP, 42 MB)](https://github.com/kaicianflone/LoomNano/archive/refs/heads/main.zip) · [Start tinkering](#start-tinkering) · [Benchmarks](#benchmarks) · [Downloads](#downloads) · [Embedded starter kit](#embedded-starter-kit-rp2350) · [Who it helps](#who-loomnano-can-help)

## What you can do with it

Give the smallest model eight digits. Change just the first character of the prompt and the same model solves a different problem.

```text
S40138491=   →   01134489    Sort the digits
+40138491=   →   12504       Add 4013 and 8491
```

The demo runs offline in a browser. The [website](https://loomnano.kaicianflone.com/#results) has the benchmark charts.

1. [Download the repository ZIP](https://github.com/kaicianflone/LoomNano/archive/refs/heads/main.zip) and extract it.
2. Open `LoomNano-main/index.html` in a browser. Select **Try the demo** and click **Run model**.
3. Switch from **Sort ascending** to **Add two numbers** and run it again. Then try `99999999`. Can the model carry a digit all the way across?

- **[Train your own](#train-your-own)** digit model from scratch and test it on 114,597 prompts.
- **[Use your own data](#use-your-own-data)** to try a writing prompt or adapt the text trainer for a collection of project notes.
- **[Run it on your own board](#run-it-on-your-own-board)** and check that it gives the same answers as a laptop.

## Why build models this small?

When debugging an inference engine, it helps to have a small model with a known answer. LoomNano-100K has just 98,112 parameters. A missing zero in `01134489` gives a developer a specific prediction to investigate.

Small models also make it easy to change something and train again. The training loop for LoomNano-1M took about 44 seconds on a single RTX 3060 Ti.

One experiment gave two models the same ten Sherlock Holmes stories. Would ten times as many parameters help?

With the same number of training steps, the two models scored almost identically on a story neither had seen. The larger model pulled ahead after a longer run with eight more books by Arthur Conan Doyle.

## Start tinkering

### Train your own

Start with LoomNano-100K. The training script generates its own practice problems, so there’s no dataset to download.

Open the [`training/` folder](./training/README.md) in a fresh Python 3.12 environment and run these commands.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_checks
python train_model.py 100K --out digits
python evaluate_digits.py digits/model --out digit-results.json
```

The trained model is in `digits/model/`. Open `digit-results.json` to see the score and any prompts it missed. For another run, choose a new output folder and results file.

### Use your own data

**Try a prompt.** Replace the opening words in the [1M Python example](https://huggingface.co/kfrancesco1/LoomNano-1M) with a line from a project log. The model continues the line without changing its weights.

**Train on your own text.** The [1M trainer](./training/text/train_text.py) expects a specific edition of Sherlock Holmes. To train on project logs, adapt `corpus()` and the source checks in a copy of the trainer. Use printable ASCII and newlines. Keep whole entries together when splitting the logs into training, validation and test sets.

Run the adapted trainer directly. The standard 1M command runs a separate [book check](./training/prepare_books.py) before training starts.

### Run it on your own board

**Try the offline demo first.** On a board with a desktop browser, download the repository using **Code → Download ZIP**. Extract the archive, open `index.html`, select **Try the demo** and click **Run model**. Sorting `40138491` should return `01134489`.

**Run your own model.** The browser demo uses the bundled weights. To try a model trained at home, copy the entire `digits/model/` folder to a Linux board that supports the [required packages](./training/requirements.txt). Install the dependencies and run the [100K Python example](https://huggingface.co/kfrancesco1/LoomNano-100K) from that folder. Use `from_pretrained(".")` for both the tokenizer and the model.

For a bare-metal microcontroller port, see the **[Embedded starter kit (RP2350)](#embedded-starter-kit-rp2350)** below (verified on Pimoroni Tiny 2350). Other microcontrollers and FPGAs require a separate port.

## Benchmarks

### How close does LoomNano get to larger models?

GPT-2 has about **12 times as many parameters** as LoomNano-10M. On Sherlock Holmes, GPT-2 led by **0.11 bits per character**. On Wikipedia excerpts, that lead grew to **1.54**.

**Lower is better.** A model that predicts the text well needs fewer bits to describe each character.

| Model | Parameters | Sherlock Holmes ↓ | WikiText-2 sample ↓ |
| --- | ---: | ---: | ---: |
| **LoomNano-1M** | 1.1M | 1.9837 | 3.8611 |
| **LoomNano-10M** | 10.0M | 1.6283 | 3.3096 |
| GPT-2 | 124M | 1.5155 | 1.7691 |
| SmolLM2-135M | 135M | **1.4485** | 1.7177 |
| Qwen2.5-0.5B | 494M | 1.5681 | **1.6842** |

### Why these tests?

“The Copper Beeches” gave LoomNano a new story by a familiar author. The 415 Wikipedia excerpts changed both the subject and the writing style. All three larger models led on both tests, with a much wider gap on Wikipedia.

Each test covered 53,030 characters in short passages. The models use different tokenizers, and their training histories matter when reading the scores.

[Explore the charts](https://loomnano.kaicianflone.com/#results) · [See all six models and raw scores](./training/published.json) · [Repeat the comparison](./training/README.md#compare-predictions)

### What makes LoomNano a glass box?

Did LoomNano train on “The Copper Beeches”? **No, and the split is easy to check.** The first ten stories in *The Adventures of Sherlock Holmes* went into training. The eleventh helped select the checkpoint. The twelfth, “The Copper Beeches,” was reserved for testing.

Both text models trained entirely on Arthur Conan Doyle works in the US public domain. The [source list](./training/sources.json) identifies the Project Gutenberg editions and their checksums. With those books, the [training code](./training/README.md#prepare-the-books) lets anyone check the split, train from scratch and rerun the comparison.

The larger models also have public weights and training documentation. OpenAI described [GPT-2’s WebText corpus](https://huggingface.co/openai-community/gpt2#training-data) without releasing it. [Qwen2.5’s technical report](https://arxiv.org/html/2412.15115v1#S3) explains how the team filtered data without listing every document. [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) names several datasets in its training mix. Those descriptions alone can’t settle whether a particular test passage appeared in training.

### What happens at the same size?

Four models with about 10 million parameters each trained on the same passages in the same order. A two-layer GRU scored best on Holmes. A GPT-style transformer narrowly led on WikiText-2. Each model ran once, so a second run could change the ranking.

[Run the four-model experiment](./training/README.md#train-four-models-near-10m-parameters)

### How did the digit model do?

LoomNano-100K got **114,597 out of 114,597** test prompts right, including when to stop. The tests included long carries, borrows and tricky sorting problems. They cover a sample of possible inputs. Other training runs made mistakes.

## Downloads

[Packaging release v1.1.1](https://github.com/kaicianflone/LoomNano/releases/tag/v1.1.1) adds the author copyright notice to each model card. Weights, tokenizers, configuration and license text are unchanged. Verify downloads with [SHA-256 checksums](./downloads/SHA256SUMS).

All three models run on a CPU. Each ZIP includes FP32 weights in SafeTensors format, a tokenizer and a model card with a Python example. After installing the dependencies, the models run offline with Hugging Face Transformers.

| Model ZIP | What it does | Hugging Face |
| --- | --- | --- |
| [100K](./downloads/LoomNano-100K.zip) | Sorts, reverses or copies eight digits. Adds or subtracts two four-digit numbers. | [100K model card](https://huggingface.co/kfrancesco1/LoomNano-100K) |
| [1M](./downloads/LoomNano-1M.zip) | Predicts the next character after training on ten Sherlock Holmes stories. | [1M model card](https://huggingface.co/kfrancesco1/LoomNano-1M) |
| [10M](./downloads/LoomNano-10M.zip) | Predicts the next character after a longer run with eight more books by Arthur Conan Doyle. | [10M model card](https://huggingface.co/kfrancesco1/LoomNano-10M) |

Both text models continue short passages one character at a time. Neither is a chatbot.

## Embedded starter kit (RP2350)

The [`embedded/`](./embedded/README.md) starter kit adds a shared, zero-allocation Apache-2.0 C11 runtime (ARM Cortex-M33 SIMD + dual-core execution), a Python training and INT4/INT8 export workflow, and three ~100K-parameter reference projects benchmarked on a physical **Pimoroni Tiny 2350** (RP2350A, stock 150 MHz, 520 KB SRAM, 4 MB flash).

| Example | Hardware evidence | Model (INT4) | 150 MHz p50 | 10-min stress | vs. Classical baseline |
| --- | --- | --- | ---: | --- | --- |
| [RGB Commands](./embedded/examples/rgb_commands/README.md) | Live onboard RGB LED | 101K · 65.9 KB | 60.6 ms | 9,080 cmds · 0 err | 98.85% vs 72.41% C grammar (3.03% vs 0% FAR) |
| [Sensor Anomaly](./embedded/examples/sensor_anomaly/README.md) | Silicon USB replay | 96K · 56.2 KB | 104.0 ms | 5,772 wins · 0 err | 0.964 AUROC · 24/24 events vs 18/24 EWMA |
| [Gesture Controller](./embedded/examples/gesture_controller/README.md) | Silicon USB replay + Android IMU bridge | 96K · 56.4 KB | 122.3 ms | 4,915 wins · 0 err | Rules tie on base 5; adds `+WAVE` in 37.7 s |

- **Bit-exact parity & memory:** All 360 silicon replays matched the desktop fixed-point reference bit for bit (`0` heap allocations; all three INT4 models fit together in `328 KB` flash and `109 KB` SRAM with `>415 KB` free).
- **Warm iteration speed:** About 28 seconds median (`26.9–30.8 s`) from data prep and 25-epoch CPU training through INT4 export, Pico SDK Ninja build, UF2 flash, and first verified decision on the board.
- **Prebuilt UF2 binaries:** Stock-150 MHz `.uf2` images (`experimental OC disabled by default`), checksums, and verbatim third-party library notices (Raspberry Pi Pico SDK BSD-3-Clause, TinyUSB MIT, Newlib, GCC Runtime Library Exception) are in [`embedded/release/`](./embedded/release/README.md) and attached to [release v1.2.0](https://github.com/kaicianflone/LoomNano/releases/tag/v1.2.0).
- **Hardware boundaries & safety:** RGB Commands drove the Tiny 2350 LED live; Sensor Anomaly and Gesture Controller ran on real RP2350 silicon over USB sensor replay (plus a zero-install Android USB accelerometer bridge); direct on-board I2C IMU bench capture remains pending an external breakout. Power draw is not measured. Educational developer kit only—not for safety-critical monitoring. Building quantized INT4/INT8 models for production CI pipelines with formal integer-overflow checks and zero-dependency C99 safety guards? See `lctverify.kaicianflone.com` *(coming soon)*.

[Embedded Starter Kit overview](./embedded/README.md) · [Five-minute quickstart](./embedded/QUICKSTART.md) · [Hardware scorecard](./embedded/benchmarks/SCORECARD.md) · [Baseline comparison](./embedded/benchmarks/COMPARISON_REPORT.md)

## Who LoomNano can help

- **Inference runtime and compiler developers** can run the same digit prompt through two implementations and compare the output one token at a time. Check the leading zero in `01134489` and where generation stops.
- **Quantization researchers** can start with the FP32 weights, reduce the precision and count how many digit answers change. The text models offer a second check through bits per character.
- **Hardware designers and chip simulator developers** can trace a single prediction through a small Llama model and compare intermediate values with a CPU run.
- **Teachers and students** can open the digit demo offline, change one character in a prompt and follow the [training code](./training/data.py) to see how the examples were made.
- **Anyone experimenting with character-level language models** can load the 1M and 10M checkpoints, give both the same opening line and compare the continuations without training a baseline first.

[Full training guide](./training/README.md) · [Embedded starter kit](./embedded/README.md) · [Book sources](./training/sources.json) · [Credits and third-party terms](./training/README.md#license-and-acknowledgments)

Copyright 2026 Kai Cianflone, to the extent of rights held. The source was prepared with AI assistance.

The original code, models and demo are available under [Apache 2.0](./LICENSE). Compiled RP2350 `.uf2` binaries additionally link third-party libraries documented in [`embedded/release/THIRD_PARTY_NOTICES.txt`](./embedded/release/THIRD_PARTY_NOTICES.txt).
