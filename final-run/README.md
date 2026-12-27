# Final training and evaluation run

Code and results behind the scores in `Political Bias Neutralization Updated.docx`.

## Run it

Python 3.11 and an NVIDIA GPU with 4 GB of memory. Run from this folder:

```
pip install -r requirements.txt
python run.py phi2
python run.py phi3
python score.py
python intervals.py
python figures.py . figures
```

Training took 19.6 minutes for Phi-2 and 25.7 minutes for Phi-3 on a laptop RTX 3050.

## Files

- `PHI_2_final.ipynb`, `PHI_3_final.ipynb`: the same training code as notebooks, with the saved results shown. Training itself was run with `run.py`.
- `run.py`: trains one model on 178 sentence pairs and writes its outputs for 20 held-out sentences
- `score.py`: BERTScore, BLEU and ROUGE
- `intervals.py`: 95% intervals for the score differences
- `figures.py`: report figures
- `phi2.json`, `phi3.json`: training log and outputs
- `scores.json`: all scores
- `samples.json`: the 10 sample sentences in the report

The trained adapters are not included.
