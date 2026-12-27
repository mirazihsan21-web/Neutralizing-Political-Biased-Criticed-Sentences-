# Neutralizing Political Bias in Text

Fine-tuning two small language models, Microsoft's Phi-2 and Phi-3-mini, to rewrite politically biased sentences in neutral wording.

Course project for CSE495B, Department of Electrical and Computer Engineering, North South University.

**Example** (Phi-2 output)

| Biased | Neutral |
|---|---|
| Corruption scandals under the current government are eroding public trust. | The statement suggests that public trust in government institutions has been affected by allegations of corruption. |

## Results

Scores on 20 sentences that were not used in training:

| Model | BERTScore F1 | F1 ≥ 0.75 | BLEU | ROUGE-L | Perplexity |
|---|---|---|---|---|---|
| Phi-2, before fine-tuning | 0.700 | 4 of 20 | 2.98 | 0.258 | 14.15 |
| **Phi-2, fine-tuned** | **0.762** | 9 of 20 | 9.46 | 0.348 | 5.24 |
| Phi-3, before fine-tuning | 0.702 | 6 of 20 | 3.48 | 0.254 | 11.06 |
| **Phi-3, fine-tuned** | **0.771** | 12 of 20 | 9.14 | 0.351 | 4.08 |
| Biased sentence unchanged | 0.677 | 3 of 20 | 2.08 | 0.227 | – |

Fine-tuning clearly improved both models. Phi-3 scored slightly higher than Phi-2, but the gap is too small to be conclusive on 20 sentences.

## Method

- **Data:** 200 pairs of biased and neutral sentences about politics in Bangladesh. 20 are held out for testing. 178 are used for training, after removing 2 that nearly repeat a test sentence.
- **Models:** `microsoft/phi-2` and `microsoft/Phi-3-mini-4k-instruct`
- **Training:** 4-bit quantization with LoRA (rank 8, alpha 16, dropout 0.05), learning rate 2e-4, 6 epochs
- **Hardware:** laptop NVIDIA RTX 3050 with 4 GB of memory; about 20 minutes for Phi-2 and 26 for Phi-3

## Repository

| Path | Contents |
|---|---|
| [`Political Bias Neutralization Updated.docx`](Political%20Bias%20Neutralization%20Updated.docx) | Project report |
| [`Dataset-New.xlsx`](Dataset-New.xlsx) | The 200 sentence pairs |
| [`final-run/`](final-run) | Training and scoring code, model outputs and scores behind the results above |
| [`PHI_2_final.ipynb`](final-run/PHI_2_final.ipynb), [`PHI_3_final.ipynb`](final-run/PHI_3_final.ipynb) | Notebook version of the final training code, with the results for each model |

## Run it

You need Python 3.11 and an NVIDIA GPU with at least 4 GB of memory. The first run downloads the models, about 13 GB in total.

```bash
git clone https://github.com/mirazihsan21-web/Neutralizing-Political-Biased-Criticed-Sentences-.git
cd Neutralizing-Political-Biased-Criticed-Sentences-/final-run
pip install -r requirements.txt
python run.py phi2
python run.py phi3
python score.py
python figures.py . figures
```

## Limitations

- The test set is small, so close scores should not be read as a ranking.
- The scores measure how close an output is to a reference rewrite, not how neutral it is.
- Some outputs lose detail or state facts wrongly. In one test sentence, Phi-2 reversed the speaker's meaning. Outputs need human review before use.

## Author

Md. Miraz Ihsan Chowdhury ([@mirazihsan21-web](https://github.com/mirazihsan21-web))
