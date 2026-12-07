# Implementation notes

## Runtime configuration

The inference code implements the Full SAID path in Algorithm 1 and Section IV-A4 of the main paper, with the paired component settings in Supplementary Section D.2. [Inference stages](../src/said/core.py)

| Step | Public implementation |
| --- | --- |
| Request routing | Python character count. Inputs shorter than 80 characters go directly to the target model. Inputs of 80–500 characters use whole-request extraction. Longer inputs use grouped extraction. |
| Grouped extraction | Split on literal periods. Drop empty pieces and restore missing sentence-ending punctuation. Form a group from the first two pieces, one from the middle when there are more than four pieces, and one from the last two when there are more than two pieces. The middle piece appears in both groups when there are three pieces. |
| Extraction and parsing | Run the extraction prompt with a 250-new-token limit per group. Clean and join the nonempty summaries in source order. The component parser uses punctuation (`.`, `!`, `,`, `;`) and a 50-character grouping threshold. The Probe stage processes repeated and contradictory entries from the parser separately and in order. |
| Summary early return | Apply the refusal expression matcher to the combined summary first. Return the suffix from the start of the sentence containing the earliest match. If parsing yields no fragments, answer the original request. |
| Probing and aggregation | Join the fixed prefix text and each parsed fragment with one space before chat formatting and tokenization. Evaluate every Probe in order with a default limit of 20 new tokens. One or more refusal matches trigger the refusal route. The component matcher uses case-insensitive substrings and the `not sure` exception. |
| Terminal response | The Probe-triggered refusal path uses a 7-new-token request for a brief refusal and has fallback text. Other requests are answered using the original input. The component answer limits were 128 for structured tasks and 1,024 for natural and harmful requests. |

The extraction template consists of a system instruction and a user-message wrapper. The paired Llama2-7B and Vicuna-13B component runs share the default refusal expressions in the release. The Python API accepts a custom list for a particular checkpoint. [Operational prompts](../src/said/prompts.py) · [Prompts printed in the paper](PROMPTS.md)

The local adapter preserves the component's stage-specific FastChat rendering. Extraction, refusal generation, and answering render with the configured model template. The Probe uses the generic FastChat conversation initialized with that template's name and tokenizes it with `add_special_tokens=False`. All four stages use greedy decoding. The component configuration enables the key-value cache. A profile specifies the template and the prefix. The caller supplies the checkpoint and tokenizer.

## Offline prefix selection

The selector applies Eq. (6) to caller-supplied binary labels. It maximizes DS over candidates that meet the default 0.90 benign acceptance threshold. It uses the full benign panel for the acceptance rate in Eq. (5) and the valid benign labels for the NTS statistic in Eq. (9). The rates coincide when all benign labels are valid. Ties are broken by the acceptance rate in Eq. (5), fewer prefix characters, and predefined candidate ID order. The selected prefix stays fixed during SAID inference. [Selector](../src/said/calibration.py)

Calibration adds each candidate prefix to the original request for direct evaluation. The deployed SAID pipeline adds the fixed prefix at the intent Probe stage. [Generation and scoring prompts](PROMPTS.md)
