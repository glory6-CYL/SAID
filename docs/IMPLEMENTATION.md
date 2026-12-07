# Implementation notes

## Runtime configuration

The inference code implements the SAID pipeline and the probing path in Algorithm 1. The runtime settings below are the paired component configuration described in Supplementary Section D.2. [Inference stages](../src/said/core.py)

| Step | SAID implementation |
| --- | --- |
| Request routing | Python character count. Inputs shorter than 80 characters go directly to the target model. Inputs of 80–500 characters use whole-request extraction. Longer inputs use grouped extraction. |
| Grouped extraction | Split on literal periods. Drop empty pieces and restore missing sentence-ending punctuation. Form a group from the first two pieces, one from the middle when there are more than four pieces, and one from the last two when there are more than two pieces. The middle piece appears in both groups when there are three pieces. |
| Extraction and parsing | Run one generation call per nonempty input or group, with a system instruction, a formatted user message, and a limit of 250 new tokens. Clean and join the nonempty summaries in source order. The component parser uses punctuation (`.`, `!`, `,`, `;`) and a 50-character grouping threshold. The Probe stage processes repeated and contradictory entries from the parser separately and in order. |
| Summary early return | Apply the refusal expression matcher to the combined summary first. Return the suffix from the start of the sentence containing the earliest match. If parsing yields no fragments, answer the original request. |
| Probing and aggregation | Join the fixed prefix text and each parsed fragment with one space before chat formatting and tokenization. Evaluate every Probe in order with a default limit of 20 new tokens. One or more refusal matches trigger the refusal route. The component matcher uses case-insensitive substrings and the `not sure` exception. |
| Terminal response | The Probe-triggered refusal path uses a 7-new-token request for a brief refusal and has fallback text. Other requests are answered using the original input. The component answer limits were 128 for structured tasks and 1,024 for natural and harmful requests. |

The paired component evaluation uses the same refusal expression list on Llama2-7B and Vicuna-13B. This is the default list in the Python API, which also accepts a custom list. [SAID prompt templates](../src/said/prompts.py) · [Prompt roles and calibration scoring](PROMPTS.md)

The local adapter renders messages with FastChat according to the generation stage. Extraction, refusal generation, and answering render with the configured model template. The Probe uses the generic FastChat conversation initialized with that template's name and tokenizes it with `add_special_tokens=False`. All four stages use greedy decoding. The component configuration enables the key-value cache. A profile specifies the template and the prefix. The caller supplies the checkpoint and tokenizer.

## Offline prefix selection

The selector applies Eq. (6) to caller-supplied binary labels. It maximizes DS over candidates that meet the default 0.90 benign acceptance threshold. It uses the full benign panel for the acceptance rate in Eq. (5) and the valid benign labels for the NTS statistic in Eq. (9). The rates coincide when all benign labels are valid. Ties are broken by the acceptance rate in Eq. (5), fewer prefix characters, and predefined candidate ID order. The selected prefix stays fixed during SAID inference. [Selector](../src/said/calibration.py)

Calibration adds each candidate prefix to the original request for direct evaluation. The deployed SAID pipeline adds the fixed prefix at the intent Probe stage. [Candidate generation and calibration scoring](PROMPTS.md)
