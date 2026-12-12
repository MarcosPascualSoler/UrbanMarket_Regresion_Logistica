import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score

def validar(m):
    assert 0 < float(m['cutoff']) < 1
    assert np.isfinite(float(m['intercept']))
    names=[v['name'] for v in m['variables']]
    assert names and len(names)==len(set(names))
    for v in m['variables']:
        if v['type']=='numeric':
            assert np.isfinite(float(v['coef'])) and v['min']<=v['default']<=v['max'] and v['step']>0
        else:
            assert v['type']=='category' and str(v['default']) in v['levels'] and all(np.isfinite(float(x)) for x in v['levels'].values())
    return m

def predecir(m, df):
    z=np.full(len(df),float(m['intercept']))
    for v in m['variables']:
        s=df[v['name']]
        if v['type']=='numeric':
            x=pd.to_numeric(s,errors='raise').to_numpy(float)*float(v['coef'])
        else:
            x=s.astype(str).str.replace(r'\.0$','',regex=True).map(v['levels']).to_numpy(float)
        if not np.isfinite(x).all(): raise ValueError('Valores ausentes o inválidos: '+v['name'])
        z+=x
    return np.exp(-np.logaddexp(0,-z))

def evaluar(y,p,c):
    y=np.asarray(y); p=np.asarray(p); h=p>=c
    tn=int(((y==0)&~h).sum()); fp=int(((y==0)&h).sum()); fn=int(((y==1)&~h).sum()); tp=int(((y==1)&h).sum())
    s=tp/(tp+fn); e=tn/(tn+fp)
    return dict(VN=tn,FP=fp,FN=fn,VP=tp,Exactitud=(tn+tp)/len(y),Sensibilidad=s,Especificidad=e,Youden=s+e-1,VPP=tp/(tp+fp) if tp+fp else None,F1=2*tp/(2*tp+fp+fn),Equilibrada=(s+e)/2)

def curva(y,p):
    y=np.asarray(y); p=np.asarray(p,float)
    if set(y)!={0,1} or not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('Se requieren ambas clases 0/1 y probabilidades válidas.')
    f,t,c=roc_curve(y,p,drop_intermediate=False)
    ok=np.isfinite(c); f,t,c=f[ok],t[ok],c[ok]
    return pd.DataFrame({'Corte':c,'Sensibilidad':t,'Especificidad':1-f,'Youden':t-f,'FPR':f}),roc_auc_score(y,p)
