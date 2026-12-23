# Match the previous local WAXAL scoring policy; not claimed to reproduce Ethio-ASR exactly.
import re, unicodedata
HOMOPHONES=str.maketrans({chr(ord(src)+i):chr(ord(dst)+i) for src,dst in [('ሐ','ሀ'),('ኀ','ሀ'),('ሠ','ሰ'),('ዐ','አ'),('ፀ','ጸ')] for i in range(7)})
VERSION='waxal-local-v1'
def clean(s,normalized=False):
    s=re.sub(r'\[(?:AMH|TIR|ORM|SID|WAL|PAD)\]|</?s>', '', s)
    if normalized:
        s=s.translate(HOMOPHONES)
        s=''.join(' ' if c=='፡' else '' if unicodedata.category(c).startswith('P') else c for c in s)
    return ' '.join(unicodedata.normalize('NFC',s).split())
def edit_counts(ref,hyp):
    # Return total errors and reference units; fast C-backed jiwer used by evaluator for detailed counts.
    a=list(ref); b=list(hyp); prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1): cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1],len(a)
def score_row(r):
    from jiwer import process_words,process_characters
    for label,norm in [('raw',False),('norm',True)]:
        a,b=clean(r['reference'],norm),clean(r['hypothesis'],norm)
        if not a: raise ValueError('Empty reference after normalization: '+r['id'])
        r[label+'_reference']=a; r[label+'_hypothesis']=b
        for key,fn in [('word',process_words),('char',process_characters)]:
            if not b: counts=dict(s=0,d=len(a.split()) if key=='word' else len(a),i=0,n=len(a.split()) if key=='word' else len(a))
            else:
                o=fn(a,b); counts=dict(s=o.substitutions,d=o.deletions,i=o.insertions,n=o.hits+o.substitutions+o.deletions)
            r[label+'_'+key]=counts
    return r
def rate(rows,label,key):
    counts=[r[label+'_'+key] for r in rows]; return 100*sum(c['s']+c['d']+c['i'] for c in counts)/sum(c['n'] for c in counts)
