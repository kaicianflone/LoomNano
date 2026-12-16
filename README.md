# LoomNano v1.1

**[Training guide](./training/README.md)** · [Model ZIPs](https://github.com/kaicianflone/LoomNano/releases/tag/v1.0.0) · [Benchmarks](#what-the-tests-show) · [Website](https://loomnano.kaicianflone.com/) · [Hugging Face](#hugging-face)

Give LoomNano-100K the prompt `S40138491=` and it sorts the digits into `01134489`. Change the first character to `+` and it adds 4013 and 8491 to get `12504`. You can try both in a browser with no internet connection.

LoomNano also includes two small transformers that predict English one character at a time. We trained all three models from scratch. They use standard Llama layers, FP32 weights and the Transformers library. A CPU is enough to run them.

## Train a model

Version 1.1 adds the code we used to generate digit problems, prepare the books, train the models and run the comparisons. The three v1.0 models are unchanged.

Start with [the training guide](./training/README.md) or get the [training code ZIP](https://github.com/kaicianflone/LoomNano/releases/download/v1.1.0/LoomNano-v1.1.0-training.zip). To try a run without preparing any books, open the `training` directory in a fresh Python 3.12 environment and run the following commands.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_checks
python train_model.py 100K --out digits
python evaluate_digits.py digits/model --out digit-results.json
```

For the text models, supply local copies of the listed books. The preparation script checks the editions against the training hashes. See [Training methodology](https://loomnano.kaicianflone.com/#training) for the data splits and how we selected each model.

## Try the digit model

Choose **Code → Download ZIP** on GitHub, extract the archive and open `index.html` in a browser. Click **Try the demo**, leave the eight digits in place and switch from sorting to addition. The page runs the 100K model locally. Keep the `downloads` folder beside it to use the model links.

## Choose a model

| Model ZIP | Parameters | What it does |
| --- | ---: | --- |
| [LoomNano-100K](./downloads/LoomNano-100K.zip) | 98,112 | Sorts, copies or reverses eight digits, or adds or subtracts two four-digit numbers |
| [LoomNano-1M](./downloads/LoomNano-1M.zip) | 1,057,120 | Predicts the next character after training on ten Sherlock Holmes stories |
| [LoomNano-10M](./downloads/LoomNano-10M.zip) | 10,034,304 | Learns the same task with eight more works by Arthur Conan Doyle |

Each download includes the checkpoint, tokenizer and model card.

## What the tests show

**Digits.** The 100K model got all 114,597 test prompts right, including when to stop. The suite includes long carries, borrows and difficult sorts. It covers a sample of the possible inputs. Other training runs made mistakes.

**Text.** We tested each model on two sets of 53,030 target characters each. One covers “The Copper Beeches,” a Sherlock Holmes story we held out of training. The other samples 415 excerpts from the WikiText-2 test set. We reset the context after at most 128 target characters. A lower score in bits per character (BPC) means the model gave the observed text more probability.

### How does LoomNano compare at 10M parameters?

The recurrent model (GRU) scored best on Holmes. The GPT-style transformer edged out LoomNano on WikiText by about 0.004 BPC. We ran each model once, so we don’t know whether that small gap would persist with another seed.

| Model | Parameters | Holmes BPC ↓ | WikiText sample BPC ↓ |
| --- | ---: | ---: | ---: |
| LoomNano-10M | 10,034,304 | 1.6283 | 3.3096 |
| GPT-style transformer | 10,034,496 | 1.6156 | **3.3057** |
| Parallel rotary transformer | 10,132,992 | 1.6532 | 3.3351 |
| Two-layer GRU | 10,032,687 | **1.5850** | 3.3604 |

We trained all four from scratch on the same nine Doyle works. They saw the same batches in the same order for 5,200 updates, with the same learning rate schedule. We chose each checkpoint on a separate validation story. The architectures can use different amounts of compute per update.

### What changed when we added more books?

With ten stories and 2,200 updates, the 10M model scored slightly worse than the 1M model on Holmes. The 10M model we released trained longer on more text. That run improved the score to 1.6283. The experiment leaves open how much the extra text and extra training each helped.

| Training run | Training characters | Updates | Selected step | Loop time | Holmes BPC ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| LoomNano-1M | 457,397 | 2,200 | 1,300 | 43.61 s | 1.9837 |
| 10M on the same ten stories | 457,397 | 2,200 | 600 | 66.75 s | 1.9904 |
| LoomNano-10M | 3,429,203 | 5,200 | 4,300 | 161.67 s | 1.6283 |

The original runs used one RTX 3060 Ti. Times cover the full training loop through the last validation check, including earlier checkpoint saves. They exclude setup, final testing and export. The 1M and 10M runs used different learning rates.

### How do the downloadable models compare with other checkpoints?

| Model | Parameters | Holmes BPC ↓ | WikiText sample BPC ↓ |
| --- | ---: | ---: | ---: |
| LoomNano-1M | 1,057,120 | 1.9837 | 3.8611 |
| GRU-1M | 1,055,565 | 1.8862 | 3.7532 |
| LoomNano-10M | 10,034,304 | 1.6283 | 3.3096 |
| GPT-2 | 124,439,808 | 1.5155 | 1.7691 |
| SmolLM2-135M | 134,515,008 | **1.4485** | 1.7177 |
| Qwen2.5-0.5B | 494,032,768 | 1.5681 | **1.6842** |

GRU-1M beat LoomNano-1M on both tests with the same ten stories and update count. The GRU trained in FP32 and the transformer used BF16 autocast.

The three larger models use different tokenizers and may have seen these passages during pretraining. Their scores give context for these short tests. Open **Benchmarks** in the offline demo for the original six-model comparison and a CSV with model revisions. Neither LoomNano text model is tuned for conversation.

## Run the 100K model in Python

Extract the [100K ZIP](./downloads/LoomNano-100K.zip) into its own folder. In a Python 3.12 virtual environment, run `python -m pip install -r requirements.txt` from that folder. Then run the example there. Once the dependencies are installed, inference works offline.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(".", trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(".", trust_remote_code=False).eval()
inputs = tokenizer("S40138491=", return_tensors="pt")
tokens = model.generate(**inputs, do_sample=False, max_new_tokens=9)
print(tokenizer.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

The output should be `01134489`. Each ZIP contains a model card with more examples, training sources and limitations. To check a download, compare its SHA-256 with the value in the model details on the offline page. The `SHA256SUMS` file inside each ZIP lists the hashes of the extracted files.

## Website

[Compare the models online](https://loomnano.kaicianflone.com/). Open a model’s details to visit its Hugging Face page, or switch between Sherlock Holmes and WikiText-2 to see how the rankings change.

## Hugging Face

[**LoomNano-100K**](https://huggingface.co/kfrancesco1/LoomNano-100K) · [**LoomNano-1M**](https://huggingface.co/kfrancesco1/LoomNano-1M) · [**LoomNano-10M**](https://huggingface.co/kfrancesco1/LoomNano-10M)

Each model page includes a Python example, training sources and test results. The files match the [v1.0 ZIPs](#choose-a-model).

## Sources and license

The text model cards link to the Project Gutenberg editions used for training. We used [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) only for evaluation. The downloads exclude the source books, evaluation passages and third-party models.

The original training and evaluation code, LoomNano weights, tokenizers, browser demo and documentation are available under the [Apache License 2.0](./LICENSE). Separately supplied datasets, external models and dependencies retain their own terms. See [credits and license details](./training/README.md#license-and-acknowledgments).
