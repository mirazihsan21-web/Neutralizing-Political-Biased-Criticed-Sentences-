import json,re,numpy as np,torch
from bert_score import score
from rouge_score import rouge_scorer
import sacrebleu
sc=rouge_scorer.RougeScorer(['rouge1','rouge2','rougeL'],use_stemmer=True); R={}
for k in('phi2','phi3'):
    d=json.load(open(k+'.json',encoding='utf8'))
    for tag,pk,pp in((k,'pred','ppl'),(k+'_base','base_pred','base_ppl')):
        P,Rc,F=score(d[pk],d['ref'],model_type='microsoft/deberta-base-mnli',device='cuda' if torch.cuda.is_available() else 'cpu',batch_size=8)
        g=[sc.score(r,p) for r,p in zip(d['ref'],d[pk])]
        R[tag]=dict(ppl=d[pp],P=P.mean().item(),R=Rc.mean().item(),F1=F.mean().item(),F=F.tolist(),passed=int((F>=.75).sum()),n=len(F),
          bleu=sacrebleu.corpus_bleu(d[pk],[d['ref']]).score,**{m:float(np.mean([q[m].fmeasure for q in g])) for m in('rouge1','rouge2','rougeL')},
          words=float(np.mean([len(p.split()) for p in d[pk]])),refwords=float(np.mean([len(p.split()) for p in d['ref']])))
    # copying the biased sentence unchanged, as a reference point
    if k=='phi2':
        P,Rc,F=score(d['biased'],d['ref'],model_type='microsoft/deberta-base-mnli',device='cuda' if torch.cuda.is_available() else 'cpu',batch_size=8)
        g=[sc.score(r,p) for r,p in zip(d['ref'],d['biased'])]
        R['copy']=dict(P=P.mean().item(),R=Rc.mean().item(),F1=F.mean().item(),passed=int((F>=.75).sum()),n=len(F),bleu=sacrebleu.corpus_bleu(d['biased'],[d['ref']]).score,**{m:float(np.mean([q[m].fmeasure for q in g])) for m in('rouge1','rouge2','rougeL')})
json.dump(R,open('scores.json','w'),indent=1)
for k,v in R.items(): print(k,{a:(round(b,4) if isinstance(b,float) else b) for a,b in v.items() if a!='F'})
