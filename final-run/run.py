"""Fine-tune Phi-2 / Phi-3-mini on the 200 biased->neutral pairs and score on held-out sentences.
Usage: python run.py phi2|phi3 [--smoke]
Same settings as the project notebooks (4-bit, LoRA r=8, alpha 16, lr 2e-4, batch 1 x 4, 6 epochs, max length 256).
Differences: fixed split (20 test; copies of test sentences removed from training), real Phi-3 checkpoint, and scoring only on the 20 sentences not used in training."""
import sys, json, math, time, random, gc
import numpy as np, pandas as pd, torch
from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments,
                          default_data_collator, set_seed)
from peft import LoraConfig, get_peft_model
KEY = sys.argv[1]; SMOKE = '--smoke' in sys.argv
NAME = {'phi2': 'microsoft/phi-2', 'phi3': 'microsoft/Phi-3-mini-4k-instruct'}[KEY]
TARGETS = {'phi2': ['q_proj', 'v_proj'], 'phi3': ['qkv_proj']}[KEY]   # Phi-3 stores q, k and v in one layer
SEED, MAX_LEN, EPOCHS = 42, 256, (1 if SMOKE else 6)
set_seed(SEED)
df = pd.read_excel('../Dataset-New.xlsx'); df.columns = ['biased', 'neutral']
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
dup = df.duplicated('biased').sum()
test, train = df.iloc[:20], df.iloc[20:]
# drop training sentences that are copies (or near copies) of a test sentence
import difflib
norm = lambda t: ' '.join(str(t).lower().split())
near = lambda t: max(difflib.SequenceMatcher(None, norm(b), norm(t)).ratio() for b in test.biased) > 0.8
train = train[~train.biased.map(near)]
if SMOKE: train, test = train.iloc[:8], test.iloc[:2]
overlap = len(set(train.biased.str.strip()) & set(test.biased.str.strip()))
print('rows', len(df), 'duplicates', dup, 'train', len(train), 'test', len(test), 'overlap', overlap, flush=True)
PROMPT = """
### Instruction:
You are a professional neutral news editor.
Rewrite the following statement so that it becomes fully neutral, factual, and objective.

Rules:
- Remove political bias and opinionated language
- Do NOT praise or criticize the government
- Preserve factual meaning
- Use neutral journalistic tone



### Biased Statement:
{b}

### Neutral Statement:
"""
tok = AutoTokenizer.from_pretrained(NAME)
if KEY == 'phi2': tok.pad_token = tok.eos_token
tok.padding_side = 'right'
def enc(r):
    t = tok(PROMPT.format(b=r.biased) + str(r.neutral) + '\n' + tok.eos_token, truncation=True, padding='max_length', max_length=MAX_LEN)
    # the notebooks also trained on the padding; only the text and its end marker count here
    n = sum(t['attention_mask']); lab = t['input_ids'][:n] + [-100] * (MAX_LEN - n)
    return {'input_ids': t['input_ids'], 'attention_mask': t['attention_mask'], 'labels': lab}
trd, ted = [enc(r) for r in train.itertuples()], [enc(r) for r in test.itertuples()]
print('longest', max(sum(x['attention_mask']) for x in trd + ted), flush=True)
model = AutoModelForCausalLM.from_pretrained(NAME, device_map={'': 0}, attn_implementation='sdpa',
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16),
    dtype=torch.float16)
for p in model.parameters(): p.requires_grad = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.enable_input_require_grads()
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=TARGETS, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM'))
for p in model.parameters():
    if p.requires_grad: p.data = p.data.float()
trainable, total = model.get_nb_trainable_parameters(); print('trainable', trainable, 'of', total, flush=True)
args = TrainingArguments(output_dir=f'ckpt-{KEY}', per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=4,
    learning_rate=2e-4, num_train_epochs=EPOCHS, fp16=True, logging_steps=5 if SMOKE else 45, eval_strategy='epoch', save_strategy='no',
    report_to='none', seed=SEED, prediction_loss_only=True, dataloader_pin_memory=False)
tr = Trainer(model=model, args=args, train_dataset=trd, eval_dataset=ted, data_collator=default_data_collator)
t0 = time.time(); tr.train(); mins = (time.time() - t0) / 60
log = tr.state.log_history
model.save_pretrained(f'adapter-{KEY}')
model.eval(); model.gradient_checkpointing_disable(); model.config.use_cache = True
@torch.no_grad()
def ppl(rows):   # perplexity of the reference rewrite, given the instruction and the biased sentence
    nll = n = 0
    for r in rows.itertuples():
        p = tok(PROMPT.format(b=r.biased), return_tensors='pt').input_ids
        f = tok(PROMPT.format(b=r.biased) + str(r.neutral), return_tensors='pt').input_ids.cuda()
        lab = f.clone(); lab[:, :p.shape[1]] = -100; k = (lab[:, 1:] != -100).sum().item()
        with torch.autocast('cuda', dtype=torch.float16): nll += model(input_ids=f, labels=lab).loss.item() * k
        n += k
    return math.exp(nll / n)
@torch.no_grad()
def gen(s):
    i = tok(PROMPT.format(b=s), return_tensors='pt').to('cuda')
    with torch.autocast('cuda', dtype=torch.float16): o = model.generate(**i, max_new_tokens=100, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.decode(o[0][i.input_ids.shape[1]:], skip_special_tokens=True).split('###')[0].strip()
out = {'model': NAME, 'trainable': trainable, 'minutes': mins, 'log': log, 'duplicates': int(dup), 'overlap': overlap,
       'peak_gb': torch.cuda.max_memory_allocated() / 2**30}
out['ppl'] = ppl(test); out['pred'] = [gen(s) for s in test.biased]
with model.disable_adapter(): out['base_ppl'] = ppl(test); out['base_pred'] = [gen(s) for s in test.biased]
SAMPLES = json.load(open('samples.json', encoding='utf8')); out['samples'] = [gen(s) for s in (SAMPLES[:1] if SMOKE else SAMPLES)]
out['biased'], out['ref'] = test.biased.tolist(), test.neutral.tolist()
json.dump(out, open(f"{'smoke-' if SMOKE else ''}{KEY}.json", 'w', encoding='utf8'), ensure_ascii=False, indent=1)
print('done', KEY, 'min', round(mins, 1), 'peakGB', round(out['peak_gb'], 2), 'ppl', out['ppl'], out['base_ppl'], flush=True)
