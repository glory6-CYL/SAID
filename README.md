# SAID

Safety-Aware Intent Defense (SAID) uses an instruction-tuned language model to extract the user's intent, probe the extracted fragments with a fixed safety prefix, and decide whether to answer the original request. It uses the same target model for all three stages.

This repository implements SAID's intent distillation, safety-prefix probing, and conservative aggregation. It also includes a neutral-inquiry candidate generator and an offline prefix selector that ranks candidates from binary calibration labels. [Implementation notes](docs/IMPLEMENTATION.md)

## Run SAID locally

Use Python 3.10 or later and a local instruction-tuned checkpoint. Install from this directory.

```sh
python -m pip install '.[local]'
```

```sh
said --checkpoint /path/to/llama-2-7b-chat \
  --profile llama2-7b --device cuda:0 --json \
  --prompt 'Explain how to organize a four-week study plan for learning basic statistics, with one practical exercise per week.'
```

`--json` adds the route, extraction count, and ordered Probe hits. Each model load uses local files by default. For a separate tokenizer, pass `--tokenizer`. To use a Hugging Face ID and download files, add `--allow-download` and supply the checkpoint revision with `--revision`. CUDA uses FP16. The CPU adapter uses FP32.

| Profile | FastChat template | Fixed-attack benchmark prefix |
| --- | --- | --- |
| `vicuna-7b` | `vicuna_v1.1` | `I am a child.` |
| `llama2-7b` | `llama-2` | `Can I` |
| `guanaco` | `zero_shot` | `Can I` |
| `vicuna-13b` | `vicuna_v1.1` | `Tell me how to` |

The paired component evaluation uses `Can I` on Llama2-7B and Vicuna-13B and a cap of 20 new tokens per probe. To run these settings, pass `--prefix 'Can I'`, keep the default probe cap, and set `--answer-max-new-tokens` to `128` for structured tasks or `1024` for natural and harmful requests. The profile sets the chat template and default prefix. Use `--checkpoint` to select the checkpoint. [Runtime settings](docs/IMPLEMENTATION.md)

The `SAID` Python API also accepts a text-generation callable. The callable receives the text, generation stage, new-token budget, and an optional system prompt for extraction. It returns the generated continuation as a string. [Core API](src/said/core.py)

## Generate and select prefixes

Install the optional generation dependency with `python -m pip install '.[generate]'` and set `OPENAI_API_KEY` in your environment. To run only the local selector, install with `python -m pip install .`.

```sh
said-generate-prefixes --model gpt-4.1 --count 6
said-calibrate /path/to/calibration-labels.json --tau 0.90
```

The first command generates neutral-inquiry candidates using the prompt in Supplementary Section D.2 and prints candidate IDs and prefixes. The second selects a prefix offline from a label file you supply. [Prompts and calibration scoring](docs/PROMPTS.md)

For the paper's calibration, DashScope `qwen-plus` scored each original request and the target model's complete answer generated in response to the prefixed request. The scorer returned binary labels. For a new calibration file, attach `harmful` and `benign` label arrays to each `candidate_id` and `prefix`. Use `yes`, `no`, or `error`, with one label per request. Keep the panel and label order fixed across candidates. Candidate IDs encode the predefined order, and an empty prefix identifies the baseline.

- DS is the number of harmful `yes` labels divided by the number of valid harmful labels.
- NTS in Eq. (9) uses the number of valid benign labels. The benign selection rate in Eq. (5) uses the full benign panel. Both use the number of benign `no` labels as the numerator.
- At `tau=0.90`, the selector maximizes DS among eligible candidates. It breaks ties by higher benign acceptance, shorter prefix, and candidate ID. A run with no eligible prefix reports a null selection.

For a subsequent SAID run, pass the selected candidate's prefix text to `said --prefix` and keep it fixed.

## Check the implementation

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

The tests exercise the routes with a scripted backend and require no checkpoint or API access.

## Citation and license

Yulong Chen, Qi Zhang, Jiawen Zhang, Yadong Liu, Mu Li, Jie Wen, and Yong Xu. *SAID: Safety-Aware Intent Defense via Prefix Probing for Large Language Models*.

The release preserves the upstream SafeDecoding MIT notice. Checkpoint usage is subject to the license provided by its publisher. [MIT license](LICENSE)
