"""Draw the report figures. Usage: python figures.py . figures"""
import json,sys,os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
src,out=sys.argv[1:3]; os.makedirs(out,exist_ok=True)
S=json.load(open(f'{src}/scores.json'))
B,O,G,K='#2a6fbb','#d9772b','#9aa3ad','#222222'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#888','text.color':K})
def hist(k):
    L=json.load(open(f'{src}/{k}.json',encoding='utf8'))['log']
    ev=[(round(l['epoch']),l['eval_loss']) for l in L if 'eval_loss' in l]; tr={round(l['epoch']):l['loss'] for l in L if 'loss' in l}
    return [(e,tr[e],v) for e,v in ev]
def save(f,n): f.savefig(f'{out}/{n}',dpi=220,facecolor='white'); plt.close(f)
def table(k,name,n,size):
    f,a=plt.subplots(figsize=size,layout='constrained'); a.axis('off'); a.set_title(f'{name}: loss per epoch',fontsize=11,fontweight='bold')
    t=a.table([[str(e),f'{x:.3f}',f'{v:.3f}'] for e,x,v in hist(k)],colLabels=['Epoch','Training loss','Validation loss'],loc='center',cellLoc='center',bbox=[0.03,0,.94,.97])
    t.auto_set_font_size(False); t.set_fontsize(10)
    for (r,c),q in t.get_celld().items():
        q.set_edgecolor('#cccccc'); q.set_facecolor('#e8eef5' if r==0 else 'white')
        if r==0: q.set_text_props(fontweight='bold')
    save(f,n)
def curve(k,name,n,size):
    h=hist(k); e=[r[0] for r in h]; f,a=plt.subplots(figsize=size,layout='constrained')
    a.plot(e,[r[1] for r in h],'-o',color=B,lw=2,label='Training loss'); a.plot(e,[r[2] for r in h],'-s',color=O,lw=2,label='Validation loss (20 held-out sentences)')
    a.set(xlabel='Epoch',ylabel='Loss',xticks=e); a.set_ylim(0); a.grid(axis='y',color='#e5e5e5'); a.legend(frameon=False); a.set_title(f'{name} training and validation loss',fontsize=11,fontweight='bold'); save(f,n)
def bars(n,size):
    m=[('F1','BERTScore F1',100),('rouge1','ROUGE-1',100),('rouge2','ROUGE-2',100),('rougeL','ROUGE-L',100),('bleu','BLEU',1)]
    f,a=plt.subplots(figsize=size,layout='constrained')
    for j,(k,l,c) in enumerate((('phi2','Phi-2 fine-tuned',B),('phi3','Phi-3 fine-tuned',O),('copy','Biased input unchanged',G))):
        x=[i+(j-1)*.27 for i in range(5)]; v=[S[k][q]*s for q,_,s in m]; a.bar(x,v,.25,color=c,label=l)
        for p,y in zip(x,v): a.text(p,y+1.5,f'{y:.0f}',ha='center',fontsize=7)
    a.set(xticks=range(5),xticklabels=[q[1] for q in m],ylim=(0,112),ylabel='Score (0-100)'); a.legend(frameon=False,fontsize=7.5,loc='upper right'); save(f,n)
def sent(k,name,n,size):
    F=S[k]['F']; c=[B if v>=.75 else G for v in F]; f,a=plt.subplots(figsize=size,layout='constrained')
    a.bar(range(1,len(F)+1),F,color=c); a.axhline(.75,color=K,ls='--',lw=1); a.set_title(f'{name}: {S[k]["passed"]} of {len(F)} outputs reach F1 0.75',fontsize=10.5,fontweight='bold')
    a.set(xlabel='Test sentence',ylabel='BERTScore F1',ylim=(0,1),xticks=[1,5,10,15,20]); save(f,n)
table('phi2','Phi-2','image3.png',(4.38,3.33)); table('phi3','Phi-3','image4.png',(4.38,2.62)); bars('image6.png',(5.57,2.36))
sent('phi2','Phi-2','image7.png',(4.27,3.21)); curve('phi2','Phi-2','image8.png',(5.51,3.8)); sent('phi3','Phi-3','image9.jpeg',(4.38,3.45)); curve('phi3','Phi-3','image10.png',(4.3,2.0))
