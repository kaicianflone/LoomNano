# Train and test LoomNano

Try changing how much text a small model sees. With ten stories and 2,200 updates, our 1M and 10M transformers scored 1.9837 and 1.9904 bits per character on a held-out Sherlock Holmes story. With eight more books and 5,200 updates, the 10M model scored 1.6283. The last run changes two things at once, so it cannot tell us how much each change helped.

## Set up

Start in this directory with Python 3.12 in a fresh virtual environment. Run `python -m pip install -r requirements.txt` and then `python -m unittest -v test_checks`. Use `requirements-bench.txt` for the optional WikiText test. Keep Python assertions enabled. Choose a new output directory or result file for each run.

Training uses CUDA when available and otherwise runs on CPU. Our training runs used PyTorch 2.6.0 with CUDA 12.4 on an RTX 3060 Ti. They kept weights in FP32 and used BF16 autocast where supported. Seeds fix the intended random streams. Devices, libraries and kernels can change the results.

## Generate digit tasks

```sh
python train_model.py 100K --out digits
python evaluate_digits.py digits/model --out digit-results.json
```

The generator supplies the prompts and answers. For example, `S40138491=` asks for `01134489`. Each of three seeds trains for 7,000 steps and continues for 2,500 more with extra practice on difficult cases. Validation loss selects the checkpoint. The test checks every output digit and when the model stops. The released model passed all 114,597 prompts. Other seeds can make mistakes.

You can also pass an extracted v1.0 model directory to the evaluator. It should contain `config.json`, the tokenizer and `model.safetensors`.

## Prepare the books

We include links and checksums in [sources.json](sources.json). Supply your own Project Gutenberg plain-text editions as `books/pg1661.txt` and the eight other numbered files. Run `python prepare_books.py books` to verify the bytes and processed splits. This utility only reads local files; it does not download books. For the 1M model alone, add `--primary-only`. An updated edition can have a different checksum. If that happens, use the recorded edition to reproduce the run.

The primary text is Arthur Conan Doyle’s [The Adventures of Sherlock Holmes](https://www.gutenberg.org/ebooks/1661). We train on stories I through X, select checkpoints on XI and test on XII, “The Copper Beeches.” The expanded corpus adds eight other Doyle works to training. See the source manifest for each edition. Check the source terms and the rules where you live before downloading or reusing the texts.

```sh
python train_model.py 1M --books books --out small
python train_model.py 10M --books books --out expanded
python -m ten.train books/pg1661.txt --out limited
python train_gru.py books/pg1661.txt --out recurrent
```

The first two commands export Transformers models in `small/model` and `expanded/model`. The third trains the 10M transformer on the same ten stories as the 1M model. The fourth trains the 1M recurrent baseline. These last two commands leave native checkpoints for evaluation.

## Compare predictions

```sh
python compare.py books/pg1661.txt --run LoomNano-1M small/training --run LoomNano-10M expanded/training --run GRU-1M recurrent --out story.json
python compare.py books/pg1661.txt --run LoomNano-10M limited --out limited.json
```

The score is the total surprise in bits divided by 53,030 target characters. A lower score means the model gave the observed text more probability. Each of 415 windows starts with one character of context and has up to 128 targets. The model starts fresh in every window. Use `--bpc-only` to skip the generation tests. Use `--device cuda` for GPU scoring.

For a second test, add `--wiki path/to/test.parquet` with the raw [WikiText-2 test split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1). An Arrow stream with the same rows also works. We sample 415 windows across the normalized test text. The evaluator checks the window hashes. The books and WikiText data are separate from this package. WikiText only enters evaluation.

[Published results](published.json) lists the six original comparisons and the revisions for GPT-2, SmolLM2-135M and Qwen2.5-0.5B. Supply each model’s own local snapshot, for example `--run GPT-2 path/to/snapshot`. The evaluator checks the external weight file against the recorded digest. Use the tokenizer from the same revision. Different tokenizers and training histories limit what you can conclude from these scores.

## Train four models near 10M parameters

```sh
python -m ten.train books/pg1661.txt --extra books --model LoomNano-10M --out runs/LoomNano-10M
python -m ten.train books/pg1661.txt --extra books --model GPT-style --out runs/GPT-style
python -m ten.train books/pg1661.txt --extra books --model Parallel-RoPE --out runs/Parallel-RoPE
python -m ten.train books/pg1661.txt --extra books --model GRU-10M --out runs/GRU-10M
python matched.py books/pg1661.txt runs --out results.json
```

The first command repeats the expanded training run. Each model uses seed 7451, AdamW and the same sequence of 32 training windows per step. Through step 4,200, each batch draws four windows from the ten stories and 28 from the other books. The last 1,000 steps split the batch evenly. We check validation loss at step one and every 100 steps. The lowest validation score wins within each run.

The scorer checks that the four logs agree on the training offsets and verifies each chosen checkpoint before testing. Add the same `--wiki` option for the second test. This experiment holds the examples and update count fixed. The models can take different amounts of computation per step. One seed tells us how these four runs compared.


## License and acknowledgments

Copyright 2026 Kai Cianflone, to the extent of rights held. Original software in this directory is distributed under the repository's [Apache License 2.0](../LICENSE). Separately supplied books, evaluation data, external models and dependencies retain their own terms. This license does not relicense those materials. The source was prepared with AI assistance.

The book sources are Arthur Conan Doyle's [The Adventures of Sherlock Holmes](https://www.gutenberg.org/ebooks/1661), [A Study in Scarlet](https://www.gutenberg.org/ebooks/244), [The Sign of the Four](https://www.gutenberg.org/ebooks/2097), [The Hound of the Baskervilles](https://www.gutenberg.org/ebooks/2852), [The Valley of Fear](https://www.gutenberg.org/ebooks/3289), [The Memoirs of Sherlock Holmes](https://www.gutenberg.org/ebooks/834), [The Return of Sherlock Holmes](https://www.gutenberg.org/ebooks/108), [His Last Bow](https://www.gutenberg.org/ebooks/2350) and [The Lost World](https://www.gutenberg.org/ebooks/139), from Project Gutenberg. The exact edition identifiers and checksums are in `sources.json`. No books are included. US public-domain status does not establish their status in every country; check the source terms and applicable local rules.

The optional evaluation uses WikiText-2 raw test data, curated from Wikipedia by Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher; see [Pointer Sentinel Mixture Models (2016)](https://arxiv.org/abs/1609.07843) and the [pinned dataset card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md). Credit also belongs to the underlying Wikipedia contributors. The card's metadata lists [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and [GFDL](https://www.gnu.org/licenses/fdl.html); its prose instead links [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We preserve this discrepancy rather than certify a single upstream license version. Consult the upstream terms for the data you supply. The evaluator joins rows, normalizes line endings, converts Unicode to ASCII, drops other control characters while retaining newlines, and samples 415 windows. No WikiText text or processed window dataset is distributed here, and WikiText is not used for training. Published hashes and aggregate measurements identify our evaluation; they do not grant rights in the underlying text.

Comparison models are OpenAI's [GPT-2](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/README.md) (card: MIT), Hugging Face's [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/README.md) (card: Apache-2.0), and the Qwen team's [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/060db6499f32faf8b98477b0a26969ef7d8b9987/README.md) (card: Apache-2.0). Their pinned revisions are in `published.json`. No external weights or tokenizers are included. These references identify the comparisons and imply no endorsement.

PyTorch, Transformers, Tokenizers, Hugging Face Hub, NumPy, Safetensors and optional PyArrow are installed separately from the dependency lists and remain under their own licenses. No dependency source or binaries are included.
