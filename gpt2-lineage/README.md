# GPT-2 XL · The last generation

How many rounds of learning only from the previous generation can a tiny transformer survive? This CPU experiment follows two lines of descendants and checks each one on text it never trained on.

[Open the experiment and its two downloadable artifacts](https://github.com/Minuteandone/Github-actions-public/actions/runs/50902092797) · [See the workflow](../.github/workflows/gpt2-lineage.yml)

## What the code does

1. **Start with real XL output.** Download the [OpenAI GPT-2 output dataset](https://github.com/openai/gpt-2-output-dataset), using its GPT-2 XL top-40 test split and WebText test split. Check the SHA-256 of each file. The runner uses existing XL samples, so it never needs to load the 1.5B-parameter ancestor.
2. **Keep generation zero fixed.** Shuffle the eligible XL documents with seed 1842. Use 512 documents for G0 and a disjoint 64 for testing. Reserve 64 more WebText examples for evaluation. A fixed byte-level BPE vocabulary of 1,024 tokens, including the start marker, is fitted to prefixes of G0 text. Each document contributes 96 tokens. The descendants pass the exact token IDs to the next student.
3. **Train one fresh G1.** Initialize a two-layer causal transformer with width 96, three heads, tied embeddings and 293,568 parameters. It trains for 16 passes over 49,152 parent tokens using AdamW, batch size 16 and a peak learning rate of 0.003. The only conditioning for generating the new training corpus is the start marker.
4. **Fork the sampler.** Sample G1 at temperatures 1.0 and 0.8, always using the top 40 tokens after excluding the start marker. Cooler sampling gives the most likely options more weight. Every later student starts with new weights and a fresh optimizer. It trains exclusively on the preceding output from its own line. The two lines use matched seeds for each generation.
5. **Test and save.** Each generation records its loss on held-out XL and WebText, training loss, unique token count, five-token sequence variety, repetition, exact output IDs, decoded rows and weights. Five fixed prompts are used for inspection only. No probe continuation is put into training. The SHA-256 fields identify the exact parent and child token matrices as row-major little-endian int32.

## How a line stops

- If both evaluation losses reach or exceed the uniform baseline of ln(1,024) ≈ 6.931 nats per token for ten consecutive generations, the line has lost its advantage over that simple predictor on these tests.
- Severe repetition for two consecutive generations stops the line independently. A generation qualifies when one token accounts for at least 30% of the output, when at most 10% of its five-token windows are distinct, or when at least half the rows have as many repeated five-token windows as unique ones. Windows never cross a row boundary.
- The job has a shared 25-minute training budget and a 100-generation maximum per line. A time or generation limit is reported separately from either kind of failure.

Token variety describes the generated texts. Loss describes how well the raw model predicts the next token on an independent test. A model can write a wide variety of gibberish and perform poorly on that test. The first move from GPT-2 XL to this tiny model introduces a large capacity and data bottleneck. Compare later generations to G1 to study additional drift. This is one paired run with a fixed vocabulary, short contexts and top-40 sampling. It cannot establish a universal collapse generation or isolate every cause of failure.

## Read the saved run

The small **gpt2-lineage-report** artifact contains the scorecard, CSV, settings and a JSON file with probes and five unprompted examples per generation. The **gpt2-lineage-checkpoints** artifact contains every trained student's weights, complete output, shared tokenizer and settings. GitHub retains these artifacts for 30 and 14 days respectively. Generated text is unfiltered and can be incoherent or offensive.

To try a checkpoint, extract the checkpoints ZIP to a directory called lineage. From the repository root, use Python 3.12 and run the following commands on Linux.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r gpt2-lineage/requirements.txt
python gpt2-lineage/replay.py lineage T0.8 3 "The frog" --count 3
```

The replay script uses local safetensors files and makes no network requests. Sampling can differ slightly across machines. The saved JSONL files preserve the original decoded output.

## Reproduce the experiment

The workflow runs when its Python source, dependency file or workflow changes on the experiment branch. To reproduce locally with the dependencies above, use a new output directory.

```sh
python -m unittest discover -s gpt2-lineage -v
TOKENIZERS_PARALLELISM=false python gpt2-lineage/run.py --out output
```

For a quick pipeline test, add `--epochs 1 --rows 128 --generations 2`. For unrestricted sampling, pass `--top-k 0`. The time limit is checked before starting each generation. File hashes, software versions, seeds and per-epoch training losses are recorded for comparison.
