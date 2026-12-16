# LoomNano v1.0

**[Download v1.0](https://github.com/kaicianflone/LoomNano/releases/tag/v1.0.0)** · [Website (coming soon)](#website) · [Hugging Face (coming soon)](#hugging-face)

Give LoomNano-100K the prompt `S40138491=` and it sorts the digits into `01134489`. Change the first character to `+` and it adds 4013 and 8491 to get `12504`. You can try both in a browser with no internet connection.

LoomNano also includes two small transformers that predict English one character at a time. We trained all three models from scratch. They use standard Llama layers, FP32 weights and the Transformers library. A CPU is enough to run them.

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

**Text.** We held back “The Copper Beeches” and asked both models to predict the same 53,030 characters. The 1M model scored 1.9837 bits per character and the 10M model scored 1.6283. Lower scores mean the model assigned more probability to the actual text. The 10M model also trained longer on more books, so this comparison cannot isolate the effect of size.

Open **Benchmarks** in the offline page to compare the text models with a GRU, GPT-2, SmolLM2-135M and Qwen2.5-0.5B. Switch between Sherlock Holmes and WikiText-2 to see how the rankings change. The CSV includes the counts and model revisions. These short tests measure prediction on specific passages. Neither LoomNano text model is tuned for conversation.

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

The interactive benchmark comparison is coming soon to `loomnano.kaicianflone.com`. You can [explore the same results offline](#try-the-digit-model) today.

## Hugging Face

Model pages for LoomNano-100K, LoomNano-1M and LoomNano-10M are coming soon. In the meantime, [choose a model ZIP](#choose-a-model) to get the weights, tokenizer and model card.

## Sources and license

The text model cards link to the Project Gutenberg editions used for training. We used [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) only for evaluation. The downloads exclude the source books, evaluation passages and third-party models.

The weights, tokenizers, browser demo and documentation are available under the [Apache License 2.0](./LICENSE).
