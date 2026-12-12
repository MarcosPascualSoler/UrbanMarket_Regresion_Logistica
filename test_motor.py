import json
import pandas as pd
from motor import validar,predecir,evaluar,curva
m=validar(json.load(open('modelo.json'))); d=pd.read_csv('evaluacion.csv',float_precision='round_trip'); r=evaluar(d.observado,d.probabilidad,.5); assert [r[k] for k in ['VN','FP','FN','VP']]==[531,91,204,174]; roc,auc=curva(d.observado,d.probabilidad); assert abs(auc-.7413872301332108)<1e-10; assert abs(roc.Youden.max()-.3737134010445908)<1e-10; assert 0<predecir(m,pd.read_csv('ejemplo.csv'))[0]<1; print('Pruebas correctas')
