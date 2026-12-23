from scoring import clean,edit_counts
from summarize import frontier,bootstrap
assert clean('ሐሎ፡ዓለም።',True)=='ሀሎ ኣለም'
assert edit_counts(['a','b'],['a','c'])==(1,2)
a=[dict(id='a',parameters=10,normalized_wer=20),dict(id='b',parameters=20,normalized_wer=21),dict(id='c',parameters=30,normalized_wer=10)]
assert frontier(a,'normalized_wer')=={'a','c'}
x=[dict(sentence_id='a',norm_word=dict(s=1,i=0,d=0,n=10)),dict(sentence_id='b',norm_word=dict(s=2,i=0,d=0,n=10))]
r=bootstrap(x,x,'word',100); assert r['difference_pp']==0 and r['ci95_pp']==[0,0]
print('LOCAL MATH PASS')
