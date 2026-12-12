import json, io, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from motor import validar,predecir,evaluar,curva
ROOT=Path(__file__).parent
st.set_page_config(page_title='UrbanMarket | Analítica predictiva',page_icon='📊',layout='wide')
st.sidebar.title('Predictive Analytics')
up=st.sidebar.file_uploader('Importar otro modelo JSON',type='json')
try:
    raw=up.getvalue() if up else (ROOT/'modelo.json').read_bytes(); m=validar(json.loads(raw)); mid=hashlib.sha256(raw).hexdigest()[:12]
except Exception as e: st.error(f'Modelo inválido: {e}'); st.stop()
st.sidebar.download_button('Descargar configuración',raw,'modelo.json','application/json')
page=st.sidebar.radio('Navegación',['Inicio','Modelo estadístico','Predicción individual','Predicción masiva','Evaluación predictiva','Optimización del corte','Simulación de escenarios','Configurar modelo'])
ev=st.sidebar.file_uploader('Evaluación: CSV observado/probabilidad',type='csv')
d=None; roc=None; auc=None; best=None
try:
    if ev: d=pd.read_csv(ev)
    elif not up: d=pd.read_csv(ROOT/'evaluacion.csv',float_precision='round_trip')
    if d is not None:
        roc,auc=curva(d.observado,d.probabilidad); best=roc.loc[roc.Youden.idxmax()]
except Exception as e: st.sidebar.error(f'Evaluación inválida: {e}'); d=None; roc=None
key='cut_'+mid
if key not in st.session_state: st.session_state[key]=float(m['cutoff'])
if best is not None: st.sidebar.button('Aplicar máximo de Youden',on_click=lambda:st.session_state.update({key:float(best.Corte)}))
st.sidebar.button('Restablecer corte',on_click=lambda:st.session_state.update({key:float(m['cutoff'])}))
c=st.sidebar.number_input('Punto de corte (global)',0.0,1.0,step=.01,format='%.10f',key=key)
st.sidebar.caption('Clase positiva si probabilidad ≥ corte. El corte no modifica la probabilidad.')
st.title(m['name']); st.caption('Regresión logística binomial · De jamovi a la decisión empresarial')
vs=m['variables']; names=[v['name'] for v in vs]
def inputs(prefix):
    out={}; cols=st.columns(3)
    for i,v in enumerate(vs):
        with cols[i%3]:
            if v['type']=='category':
                opts=list(v['levels']); out[v['name']]=st.selectbox(v['label'],opts,index=opts.index(str(v['default'])),format_func=lambda x,v=v:v.get('labels',{}).get(x,x),key=prefix+mid+v['name'])
            else: out[v['name']]=st.number_input(v['label'],value=float(v['default']),step=float(v['step']),key=prefix+mid+v['name'],help=f"Rango observado: {v['min']}–{v['max']}")
    return out

def metrics(r):
    cols=st.columns(4)
    for col,k in zip(cols,['Exactitud','Sensibilidad','Especificidad','Youden']): col.metric(k,f'{r[k]:.4f}' if k=='Youden' else f'{r[k]:.2%}')
    a,b,e=st.columns(3)
    a.metric('Precisión positiva (VPP)', 'No definida' if r['VPP'] is None else f"{r['VPP']:.2%}"); b.metric('F1',f"{r['F1']:.2%}"); e.metric('Exactitud equilibrada',f"{r['Equilibrada']:.2%}")

if page=='Inicio':
    st.header('Del modelo a la acción'); st.write('Estima la probabilidad del evento positivo, clasifica casos y estudia el efecto del umbral. El modelo no se reestima al cambiar el corte.')
    a,b,e=st.columns(3); a.metric('Predictores',len(vs)); b.metric('Corte activo',f'{c:.5f}'); e.metric('AUC','—' if auc is None else f'{auc:.4f}')
    st.info('Utiliza el menú lateral. Las métricas originales de UrbanMarket proceden de la muestra de estimación, no de una prueba independiente.')
elif page=='Modelo estadístico':
    st.header('Coeficientes y ajuste'); rows=[{'Término':'Constante','β':m['intercept'],'p':m.get('intercept_p','—')}]
    for v in vs:
        if v['type']=='numeric': rows.append({'Término':v['name'],'β':v['coef'],'p':v.get('p','—')})
        else:
            for k,b in v['levels'].items(): rows.append({'Término':f"{v['name']} = {k}",'β':b,'p':v.get('p','—') if k!=v.get('reference') and len(v['levels'])==2 else '—'})
    tab=pd.DataFrame(rows); tab['Odds ratio']=np.exp(tab['β']); st.dataframe(tab,hide_index=True); st.json(m.get('fit',{}),expanded=True); st.latex(r'P(Y=1)=1/(1+e^{-z})'); st.write('Los coeficientes representan cambios en el logaritmo de las odds. No implican causalidad.')
elif page=='Predicción individual':
    st.header('Perfil del caso'); x=inputs('individual'); p=predecir(m,pd.DataFrame([x]))[0]; a,b=st.columns(2); a.metric('Probabilidad del evento',f'{p:.2%}'); b.metric('Clasificación',m['positive'] if p>=c else m['negative']); st.progress(float(p)); st.caption(f'Corte activo: {c:.10g}')
    for v in vs:
        if v['type']=='numeric' and not v['min']<=x[v['name']]<=v['max']: st.warning('Fuera del rango observado: '+v['name'])
    st.download_button('Descargar predicción',pd.DataFrame([{**x,'probabilidad':p,'clasificacion':int(p>=c)}]).to_csv(index=False),'prediccion.csv')
elif page=='Predicción masiva':
    st.header('Predicción por lotes'); st.download_button('Plantilla CSV',pd.DataFrame(columns=names).to_csv(index=False),'plantilla.csv'); st.download_button('Ejemplo ficticio',pd.DataFrame([{v['name']:v['default'] for v in vs}]).to_csv(index=False),'ejemplo.csv'); f=st.file_uploader('Archivo CSV o Excel',type=['csv','xlsx']); st.caption('Los encabezados deben coincidir con el modelo. CSV con coma y decimal con punto.')
    if f:
        try:
            df=pd.read_excel(f) if f.name.endswith('.xlsx') else pd.read_csv(f); p=predecir(m,df); out=df.copy(); out['probabilidad_modelo']=p; out['clasificacion_modelo']=(p>=c).astype(int); st.dataframe(out); st.download_button('Descargar CSV',out.to_csv(index=False),'predicciones.csv'); buf=io.BytesIO(); out.to_excel(buf,index=False); st.download_button('Descargar Excel',buf.getvalue(),'predicciones.xlsx')
        except Exception as e: st.error(str(e))
elif page in ['Evaluación predictiva','Optimización del corte']:
    if d is None: st.info('Carga un CSV de evaluación con columnas observado (0/1) y probabilidad, correspondiente al modelo activo.'); st.stop()
    st.warning('UrbanMarket: evaluación sobre la muestra de estimación.' if not ev else 'Verifica que los datos de evaluación correspondan al modelo activo y sean independientes si buscas medir generalización.')
    r=evaluar(d.observado,d.probabilidad,c); metrics(r)
    if page=='Evaluación predictiva':
        st.subheader('Matriz de confusión'); mat=[[r['VN'],r['FP']],[r['FN'],r['VP']]]; st.plotly_chart(px.imshow(mat,x=[m['negative'],m['positive']],y=[m['negative'],m['positive']],text_auto=True,labels={'x':'Predicción','y':'Observado','color':'Casos'},color_continuous_scale='Blues'),use_container_width=True); st.caption('Exactitud = «Precisión» en el output de jamovi; VPP = VP/(VP+FP).')
        fig=go.Figure(); fig.add_scatter(x=[0,*roc.FPR,1],y=[0,*roc.Sensibilidad,1],name=f'AUC {auc:.4f}'); fig.add_scatter(x=[0,1],y=[0,1],name='Azar',line=dict(dash='dash')); fig.add_scatter(x=[1-r['Especificidad']],y=[r['Sensibilidad']],mode='markers',name='Corte activo'); fig.update_layout(xaxis_title='1 − Especificidad',yaxis_title='Sensibilidad'); st.plotly_chart(fig,use_container_width=True)
    else:
        st.subheader('Optimización de Youden'); st.metric('Corte óptimo',f'{best.Corte:.10f}'); st.metric('Youden máximo',f'{best.Youden:.4f}'); st.caption('Se evalúan todos los umbrales observados; en caso de empate se toma el mayor.'); fig=px.line(roc.sort_values('Corte'),x='Corte',y=['Sensibilidad','Especificidad','Youden']); fig.add_vline(x=c,line_dash='dash'); fig.add_vline(x=float(best.Corte),line_color='green'); st.plotly_chart(fig,use_container_width=True); cuts=sorted(set([0,.1,.2,.3,.35,.36,.4,.45,.5,.55,.6,.7,.8,.9,1,c,float(best.Corte)])); table=pd.DataFrame([{'Corte':k,**evaluar(d.observado,d.probabilidad,k)} for k in cuts]); st.dataframe(table,hide_index=True); st.download_button('Descargar comparación',table.to_csv(index=False),'umbrales.csv')
elif page=='Simulación de escenarios':
    st.header('¿Qué ocurre si cambia un predictor?'); x=inputs('scenario'); name=st.selectbox('Variable a modificar',names); v=next(v for v in vs if v['name']==name); vals=list(v['levels']) if v['type']=='category' else np.linspace(v['min'],v['max'],101); df=pd.DataFrame([{**x,name:k} for k in vals]); df['Probabilidad']=predecir(m,df); fig=px.bar(df,x=name,y='Probabilidad') if v['type']=='category' else px.line(df,x=name,y='Probabilidad'); fig.add_hline(y=c,line_dash='dash'); st.plotly_chart(fig,use_container_width=True); st.caption('Asociación estimada manteniendo constantes los demás predictores; no es un efecto causal.')
else:
    st.header('Configuración universal'); st.write('Edita el JSON para añadir o eliminar predictores numéricos o categóricos. Descarga y vuelve a importar el archivo desde el menú lateral.'); txt=st.text_area('Configuración JSON',json.dumps(m,ensure_ascii=False,indent=2),height=550)
    try:
        new=validar(json.loads(txt)); st.download_button('Guardar modelo JSON',json.dumps(new,ensure_ascii=False,indent=2),'nuevo_modelo.json'); st.success('Configuración válida')
    except Exception as e: st.error(f'Configuración inválida: {e}')
