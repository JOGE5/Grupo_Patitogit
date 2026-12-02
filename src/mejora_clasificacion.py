"""Características previas, comparación temporal y evaluación sin ajuste en prueba."""
from pathlib import Path
from collections import defaultdict
import json, hashlib
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,classification_report,
                            log_loss,ConfusionMatrixDisplay,roc_curve,auc,confusion_matrix)
R=Path(__file__).resolve().parents[1]
S=R/'results/mejora'
D=R/'data/processed/mejora'
CLASES=['Victoria local','Empate','Victoria visitante']
PRIORIDAD=['Avg','BbAv','B365','WH','IW']
META=['fecha','temporada','equipo_local','equipo_visitante','resultado_real']

def guardar_json(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def auditar_cuotas(raw,guardar=True):
    informes=[]
    for prefijo in sorted({c[:-1] for c in raw if c.endswith('H') and c[:-1]+'D' in raw and c[:-1]+'A' in raw}):
        cols=[prefijo+x for x in 'HDA']
        q=raw[cols].apply(pd.to_numeric,errors='coerce')
        validas=np.isfinite(q).all(axis=1)&q.gt(1).all(axis=1)
        margen=(1/q).sum(axis=1,min_count=3)-1
        for temp,ids in raw.groupby('temporada').groups.items():
            bien=validas.loc[ids]
            informes.append({'fuente':prefijo,'temporada':temp,'partidos':len(ids),
                'cierre':prefijo.endswith('C'),'elegible':prefijo in PRIORIDAD,
                'ternas_validas':int(bien.sum()),'cobertura':float(bien.mean()),
                'ternas_incompletas':int(q.loc[ids].isna().any(axis=1).sum()),
                'valores_invalidos':int((q.loc[ids].notna()&(~np.isfinite(q.loc[ids])|q.loc[ids].le(1))).sum().sum()),
                'margen_mediano':float(margen.loc[ids][bien].median()) if bien.any() else None,
                'margen_no_positivo':int((margen.loc[ids][bien]<=0).sum()),
                'margen_superior_30pct':int((margen.loc[ids][bien]>.3).sum())})
    mercado=pd.DataFrame(index=raw.index,columns=['mercado_p_H','mercado_p_D','mercado_p_A'],dtype=float)
    fuente=pd.Series('Sin cuota',index=raw.index)
    for prefijo in PRIORIDAD:
        if not all(prefijo+x in raw for x in 'HDA'): continue
        q=raw[[prefijo+x for x in 'HDA']].apply(pd.to_numeric,errors='coerce')
        validas=np.isfinite(q).all(axis=1)&q.gt(1).all(axis=1)&mercado.isna().all(axis=1)
        inversas=1/q.loc[validas]
        mercado.loc[validas]=inversas.div(inversas.sum(axis=1),axis=0).to_numpy()
        fuente.loc[validas]=prefijo
    mercado['mercado_faltante']=mercado.isna().all(axis=1).astype(int)
    for lado in 'HA':
        mercado['mercado_log_'+lado+'D']=np.log(mercado['mercado_p_'+lado]/mercado.mercado_p_D)
    mercado['mercado_equilibrio']=abs(mercado.mercado_p_H-mercado.mercado_p_A)
    if guardar:
        S.mkdir(exist_ok=True,parents=True)
        D.mkdir(exist_ok=True,parents=True)
        pd.DataFrame(informes).to_csv(S/'calidad_cuotas.csv',index=False)
        detalle=raw[['Date','temporada','HomeTeam','AwayTeam']].join(mercado).assign(fuente_cuota=fuente)
        detalle.to_csv(D/'probabilidades_cuotas.csv',index=False)
        pd.crosstab(raw.temporada,fuente).to_csv(S/'cobertura_fuentes.csv')
    return mercado,fuente,pd.DataFrame(informes)

def construir_historial(raw):
    """Primero genera todos los predictores del día y solo después actualiza resultados."""
    raw=raw[['Date','temporada','HomeTeam','AwayTeam','FTHG','FTAG','resultado_real','HS','AS','HST','AST']].copy();raw.Date=pd.to_datetime(raw.Date)
    raw=raw.sort_values(['Date','HomeTeam','AwayTeam']).reset_index(drop=True)
    # Participantes de la liga conocidos al inicio, sin utilizar resultados futuros.
    plantillas={s:sorted(set(d.HomeTeam)|set(d.AwayTeam)) for s,d in raw.groupby('temporada')}
    historial=defaultdict(list);condicion=defaultdict(list);tabla={};ultimo={}
    elos=[{},{}];vistos=set();filas=[]
    configuraciones=[(20,60,.85,False),(40,80,.75,True)]
    for fecha,dia in raw.groupby('Date',sort=True):
        for temp in dia.temporada.unique():
            if temp not in vistos:
                for ratings,(_,_,retencion,_) in zip(elos,configuraciones):
                    for t in plantillas[temp]: ratings[t]=1500+retencion*(ratings.get(t,1500)-1500)
                for t in plantillas[temp]:tabla[(temp,t)]=[0,0,0,0]
                vistos.add(temp)
        for p in dia.itertuples(index=False):
            fila={'fecha':fecha,'temporada':p.temporada,'equipo_local':p.HomeTeam,
                  'equipo_visitante':p.AwayTeam,'resultado_real':p.resultado_real}
            for equipo,lado in [(p.HomeTeam,'local'),(p.AwayTeam,'visitante')]:
                puntos,gf,gc,j=tabla[(p.temporada,equipo)]
                clave=(puntos,gf-gc,gf)
                # Posición compartida si puntos, diferencia y goles están empatados.
                posicion=1+sum((q[0],q[1]-q[2],q[1])>clave for t in plantillas[p.temporada] for q in [tabla[(p.temporada,t)]])
                fila.update({f'posicion_{lado}':posicion,f'ppp_{lado}':puntos/j if j else np.nan,
                             f'jugados_{lado}':j,f'diferencia_goles_temporada_{lado}':gf-gc,
                             f'descanso_{lado}':(fecha-ultimo[equipo]).days if equipo in ultimo else np.nan})
                for w in [3,5,10]:
                    h=historial[equipo][-w:]
                    fila[f'previos_{w}_{lado}']=len(h)
                    for campo in ['puntos','gf','gc','tiros','tiros_arco','tiros_contra','arco_contra','empate']:
                        v=[x[campo] for x in h if np.isfinite(x[campo])]
                        fila[f'{campo}_{w}_{lado}']=float(np.mean(v)) if v else np.nan
                    for nombre,numerador,denominador in [('eficacia_ofensiva','gf','tiros'),('eficacia_defensiva','gc','arco_contra')]:
                        pares=[(x[numerador],x[denominador]) for x in h if np.isfinite(x[denominador]) and x[denominador]>0]
                        ratio=sum(x[0] for x in pares)/sum(x[1] for x in pares) if pares else np.nan
                        fila[f'{nombre}_{w}_{lado}']=1-ratio if nombre.endswith('defensiva') else ratio
                hc=condicion[(equipo,lado)][-5:]
                fila[f'forma_condicion_{lado}']=np.mean(hc) if hc else np.nan
            for i,(ratings,(_,ventaja,_,_)) in enumerate(zip(elos,configuraciones)):
                el,ev=ratings.get(p.HomeTeam,1500),ratings.get(p.AwayTeam,1500)
                fila[f'elo{i}_diferencia']=el-ev
                fila[f'elo{i}_equilibrio']=abs(el-ev)
                fila[f'elo{i}_expectativa']=1/(1+10**((ev-el-ventaja)/400))
            filas.append(fila)
        for p in dia.itertuples(index=False):
            gl,gv=p.FTHG,p.FTAG
            pts_l=3 if gl>gv else (1 if gl==gv else 0);pts_v=3 if gv>gl else (1 if gl==gv else 0)
            for equipo,lado,pts,gf,gc,tiros,arco,tc,ac in [
                (p.HomeTeam,'local',pts_l,gl,gv,p.HS,p.HST,p.AS,p.AST),
                (p.AwayTeam,'visitante',pts_v,gv,gl,p.AS,p.AST,p.HS,p.HST)]:
                # Estadísticas ausentes/inconsistentes no se sustituyen por ceros.
                if not np.isfinite(tiros) or tiros<0:tiros=np.nan
                if not np.isfinite(arco) or arco<0 or (np.isfinite(tiros) and arco>tiros):arco=np.nan
                if not np.isfinite(tc) or tc<0:tc=np.nan
                if not np.isfinite(ac) or ac<0 or (np.isfinite(tc) and ac>tc):ac=np.nan
                historial[equipo].append(dict(puntos=pts,gf=gf,gc=gc,tiros=tiros,tiros_arco=arco,tiros_contra=tc,arco_contra=ac,empate=int(gl==gv)))
                condicion[(equipo,lado)].append(pts)
                q=tabla[(p.temporada,equipo)];tabla[(p.temporada,equipo)]=[q[0]+pts,q[1]+gf,q[2]+gc,q[3]+1]
                ultimo[equipo]=fecha
            for i,(ratings,(k,_,_,margen)) in enumerate(zip(elos,configuraciones)):
                # Expectativa guardada antes de procesar el día.
                expectativa=next(f[f'elo{i}_expectativa'] for f in reversed(filas) if f['fecha']==fecha and f['equipo_local']==p.HomeTeam)
                real=1 if gl>gv else (.5 if gl==gv else 0)
                factor=1+.35*np.log1p(abs(gl-gv)) if margen else 1
                delta=k*factor*(real-expectativa)
                ratings[p.HomeTeam]=ratings.get(p.HomeTeam,1500)+delta
                ratings[p.AwayTeam]=ratings.get(p.AwayTeam,1500)-delta
    d=pd.DataFrame(filas)
    for c in list(d):
        if c.endswith('_local') and c[:-6]+'_visitante' in d and c!='equipo_local':
            d['dif_'+c[:-6]]=d[c]-d[c[:-6]+'_visitante']
    d['equilibrio_ppp']=abs(d.ppp_local-d.ppp_visitante)
    return d

def preparar_mejora():
    S.mkdir(exist_ok=True,parents=True)
    D.mkdir(exist_ok=True,parents=True)
    raw=pd.read_csv(R/'data/raw/premier_league.csv',low_memory=False)
    raw.Date=pd.to_datetime(raw.Date)
    mercado,fuente,informe=auditar_cuotas(raw)
    hist=construir_historial(raw)
    q=raw[['Date','HomeTeam','AwayTeam']].rename(columns={'Date':'fecha','HomeTeam':'equipo_local','AwayTeam':'equipo_visitante'}).join(mercado)
    d=hist.merge(q,on=['fecha','equipo_local','equipo_visitante'],validate='one_to_one')
    anterior=pd.read_csv(R/'data/processed/prepartido/partidos_preparados.csv',parse_dates=['fecha'])
    viejas=pd.read_csv(R/'data/processed/prepartido/variables_predictoras.csv').variable.tolist()
    anterior=anterior[['fecha','equipo_local','equipo_visitante']+viejas].rename(columns={c:'original_'+c for c in viejas})
    d=d.merge(anterior,on=['fecha','equipo_local','equipo_visitante'],validate='one_to_one')
    numericas=[c for c in hist if c not in META]
    basicas=[c for c in numericas if not any('_'+str(w) in c for w in [3,5,10])]
    conjuntos={'Original_sin_cuotas':['original_'+c for c in viejas]}
    for w in [3,5,10]:conjuntos[f'Historial_{w}']=basicas+[c for c in numericas if '_'+str(w) in c]
    conjuntos['Multiventana']=numericas
    conjuntos['Solo_cuotas']=list(mercado)
    conjuntos['Historial_5_cuotas']=conjuntos['Historial_5']+list(mercado)
    conjuntos['Multiventana_cuotas']=numericas+list(mercado)
    d.to_csv(D/'caracteristicas.csv',index=False)
    guardar_json(D/'conjuntos.json',conjuntos)
    calidad=[]
    for c in ['HS','AS','HST','AST']:
        for temp,grupo in raw.groupby('temporada'):
            calidad.append({'variable':c,'temporada':temp,'observados':int(grupo[c].notna().sum()),'negativos':int(grupo[c].lt(0).sum()),'arco_superior_tiros':int((grupo.HST>grupo.HS).sum()) if c=='HST' else int((grupo.AST>grupo.AS).sum()) if c=='AST' else 0})
    pd.DataFrame(calidad).to_csv(S/'calidad_estadisticas.csv',index=False)
    guardar_json(S/'protocolo.json',{'objetivo_accuracy':.65,'semilla':42,'validaciones':['2019/2020','2020/2021','2021/2022','2022/2023'],
        'prueba_desde':'2023/2024','seleccion':['accuracy','F1_macro'],'alternativa_empates':['F1_macro','accuracy'],
        'pesos_decision_empate':[1.,1.2,1.5,2.],
        'entrenamiento_final':'todas las temporadas anteriores a 2023/2024; mismos partidos en todas las ablaciones',
        'cuotas_prioridad':PRIORIDAD,'cuotas_cierre':False,'pinnacle':False,
        'elo_configuraciones':[{'K':20,'localia':60,'retencion_temporada':.85,'margen':False},{'K':40,'localia':80,'retencion_temporada':.75,'margen':True}],
        'prueba_previamente_observada':True,'sha256_datos':hashlib.sha256((R/'data/raw/premier_league.csv').read_bytes()).hexdigest()})
    return d,conjuntos

def crear_modelo(familia,parametros):
    estimador=LogisticRegression(solver='newton-cholesky',max_iter=3000,random_state=42,**parametros) if familia=='logistica' else DecisionTreeClassifier(random_state=42,**parametros)
    pasos=[SimpleImputer(strategy='median',add_indicator=True)]
    if familia=='logistica':pasos.append(StandardScaler())
    return make_pipeline(*pasos,estimador)

def probabilidades(modelo,X):
    p=modelo.predict_proba(X)
    return p[:,[list(modelo.classes_).index(c) for c in CLASES]]

def decidir(p,peso):
    ajustes=np.array([1.,peso,1.])
    return np.array(CLASES)[np.argmax(p*ajustes,axis=1)]

def metricas(y,pred):
    # Una sola matriz conserva las mismas definiciones de sklearn y evita
    # convertir repetidamente las etiquetas en cientos de configuraciones.
    cm=confusion_matrix(y,pred,labels=CLASES)
    if cm.sum()!=len(y):raise ValueError('Las etiquetas deben pertenecer a las tres clases; ninguna fila se puede omitir.')
    tp=np.diag(cm).astype(float);reales=cm.sum(axis=1);declaradas=cm.sum(axis=0)
    precision=np.divide(tp,declaradas,out=np.zeros(3),where=declaradas>0)
    recall=np.divide(tp,reales,out=np.zeros(3),where=reales>0)
    f1=np.divide(2*tp,reales+declaradas,out=np.zeros(3),where=(reales+declaradas)>0)
    presentes=(reales+declaradas)>0
    return {'accuracy':float(tp.sum()/cm.sum()),'precision_macro':float(precision[presentes].mean()),
            'recall_macro':float(recall[presentes].mean()),'F1_macro':float(f1[presentes].mean()),
            'recall_empate':float(recall[1]),'F1_empate':float(f1[1])}

def _validar_configuracion(familia,variables,desarrollo,parametros,protocolo):
    predicciones=[];ys=[];folds=[]
    for temporada in protocolo['validaciones']:
        tr=desarrollo[desarrollo.temporada<temporada];va=desarrollo[desarrollo.temporada==temporada]
        assert tr.fecha.max()<va.fecha.min()
        modelo=crear_modelo(familia,parametros).fit(tr[variables],tr.resultado_real)
        p=probabilidades(modelo,va[variables]);predicciones.append(p);ys.extend(va.resultado_real)
        for peso in protocolo['pesos_decision_empate']:
            folds.append({'conjunto':'','parametros':json.dumps(parametros,sort_keys=True),'peso_empate':peso,'temporada':temporada,
                'n_entrenamiento':len(tr),'n_validacion':len(va),'fecha_max_entrenamiento':tr.fecha.max(),
                'fecha_min_validacion':va.fecha.min(),'fecha_max_validacion':va.fecha.max(),**metricas(va.resultado_real,decidir(p,peso))})
    p=np.concatenate(predicciones)
    registros=[{'conjunto':'','parametros':json.dumps(parametros,sort_keys=True),'peso_empate':peso,**metricas(ys,decidir(p,peso))} for peso in protocolo['pesos_decision_empate']]
    return registros,folds

def seleccionar(familia):
    # El bloqueo permite que otro proceso prepare la validación sin duplicarla.
    # La caché solo es válida para los mismos datos, protocolo y código.
    import fcntl
    from joblib import Parallel,delayed,parallel_config
    archivos=[D/'caracteristicas.csv',D/'conjuntos.json',S/'protocolo.json',Path(__file__)]
    firma=hashlib.sha256(b''.join(p.read_bytes() for p in archivos)).hexdigest()
    with (S/f'{familia}.lock').open('w') as bloqueo:
        fcntl.flock(bloqueo,fcntl.LOCK_EX)
        cache=S/f'{familia}_cache.json'
        if cache.exists() and firma in [json.loads(cache.read_text()).get('firma'),json.loads(cache.read_text()).get('firma_compatible')]:
            print('Validación temporal reutilizada; datos, protocolo y código coinciden.',flush=True)
            return pd.read_csv(S/f'{familia}_validacion.csv'),pd.DataFrame(json.loads((S/f'{familia}_seleccion.json').read_text()))
        d=pd.read_csv(D/'caracteristicas.csv')
        desarrollo=d[d.temporada<'2023/2024'].copy();del d
        conjuntos=json.loads((D/'conjuntos.json').read_text())
        protocolo=json.loads((S/'protocolo.json').read_text())
        grid={'C':[.01,.1,1,10],'class_weight':[None,'balanced']} if familia=='logistica' else {
            'max_depth':[3,5,8],'min_samples_leaf':[30,100],'criterion':['gini','entropy'],'class_weight':[None,'balanced']}
        registros=[];folds=[]
        for conjunto,variables in conjuntos.items():
            print(familia,conjunto,flush=True)
            with parallel_config(backend='loky',inner_max_num_threads=1):
                lotes=Parallel(n_jobs=3 if familia=='logistica' else 2)(delayed(_validar_configuracion)(familia,variables,desarrollo,parametros,protocolo) for parametros in ParameterGrid(grid))
            for rs,fs in lotes:
                for fila in rs+fs:fila['conjunto']=conjunto
                registros.extend(rs);folds.extend(fs)
            guardar_json(S/f'{familia}_progreso.json',{'ultimo_conjunto':conjunto,'reglas_evaluadas':len(registros),'estado':'validando'})
        resultados=pd.DataFrame(registros)
        resultados.to_csv(S/f'{familia}_validacion.csv',index=False)
        pd.DataFrame(folds).to_csv(S/f'{familia}_folds.csv',index=False)
        elegidos=[]
        for conjunto,bloque in resultados.groupby('conjunto',sort=False):
            for politica,orden in [('accuracy',['accuracy','F1_macro']),('empates',['F1_macro','accuracy'])]:
                registro=bloque.sort_values(orden,ascending=False,kind='stable').iloc[0].to_dict()
                registro['politica']=politica;elegidos.append(registro)
        guardar_json(S/f'{familia}_seleccion.json',elegidos)
        guardar_json(S/f'{familia}_bloqueo.json',{'sha256_seleccion':hashlib.sha256((S/f'{familia}_seleccion.json').read_bytes()).hexdigest(),'seleccion_previa_evaluacion':True})
        guardar_json(S/f'{familia}_progreso.json',{'conjuntos_completos':len(conjuntos),'reglas_evaluadas':len(resultados),'estado':'seleccion_congelada'})
        guardar_json(cache,{'firma':firma,'seleccion_solo_desarrollo':True})
        return resultados,pd.DataFrame(elegidos)

def evaluar_final(familia):
    d=pd.read_csv(D/'caracteristicas.csv')
    tr=d[d.temporada<'2023/2024'];te=d[d.temporada>='2023/2024']
    assert len(tr)==9120 and len(te)==1140 and tr.fecha.max()<te.fecha.min()
    conjuntos=json.loads((D/'conjuntos.json').read_text())
    seleccion=json.loads((S/f'{familia}_seleccion.json').read_text())
    bloqueo=json.loads((S/f'{familia}_bloqueo.json').read_text())
    assert bloqueo['sha256_seleccion']==hashlib.sha256((S/f'{familia}_seleccion.json').read_bytes()).hexdigest()
    resultados=[];predicciones=[];modelos={}
    for e in seleccion:
        columnas=conjuntos[e['conjunto']]
        m=crear_modelo(familia,json.loads(e['parametros'])).fit(tr[columnas],tr.resultado_real)
        p=probabilidades(m,te[columnas]);pred=decidir(p,e['peso_empate'])
        idmodelo=e['conjunto']+'__'+e['politica']
        resultados.append({'familia':familia,'modelo':idmodelo,'conjunto':e['conjunto'],'politica':e['politica'],
            'accuracy_cv':e['accuracy'],'F1_macro_cv':e['F1_macro'],'peso_empate':e['peso_empate'],
            **metricas(te.resultado_real,pred),'log_loss':log_loss(te.resultado_real,p[:,[CLASES.index(c) for c in sorted(CLASES)]],labels=sorted(CLASES))})
        pp=te[META].copy();pp['modelo']=idmodelo;pp['prediccion']=pred
        for i,c in enumerate('HDA'):pp['prob_'+c]=p[:,i]
        predicciones.append(pp)
        reporte=pd.DataFrame(classification_report(te.resultado_real,pred,labels=CLASES,output_dict=True,zero_division=0)).T
        reporte.to_csv(S/f'{familia}_{idmodelo}_clases.csv')
        modelos[idmodelo]=m
    tabla=pd.DataFrame(resultados)
    tabla.to_csv(S/f'{familia}_prueba.csv',index=False)
    pd.concat(predicciones,ignore_index=True).to_csv(S/f'{familia}_predicciones.csv',index=False)
    evaluar_baseline_mercado(tr,te)
    return tabla,modelos,te

def evaluar_baseline_mercado(tr,te):
    # dtype object conserva textos de distinta longitud: no trunca visitante.
    disponible=te.mercado_faltante.eq(0)
    base=np.full(len(te),tr.resultado_real.mode().iloc[0],dtype=object)
    base[disponible.to_numpy()]=np.array(CLASES)[te.loc[disponible,['mercado_p_H','mercado_p_D','mercado_p_A']].to_numpy().argmax(axis=1)]
    assert set(base)<=set(CLASES)
    guardar_json(S/'baseline_mercado.json',{'partidos':len(te),'con_cuotas':int(disponible.sum()),**metricas(te.resultado_real,base)})
    te[META].assign(prediccion=base).to_csv(S/'baseline_mercado_predicciones.csv',index=False)
    return base

def graficar(familia,tabla,modelos,test):
    import matplotlib.pyplot as plt
    from sklearn.tree import plot_tree
    seleccion=json.loads((S/f'{familia}_seleccion.json').read_text())
    elegidos=pd.DataFrame(seleccion)
    conjuntos=json.loads((D/'conjuntos.json').read_text())
    for politica,orden in [('accuracy',['accuracy','F1_macro']),('empates',['F1_macro','accuracy'])]:
        e=elegidos[elegidos.politica.eq(politica)].sort_values(orden,ascending=False,kind='stable').iloc[0]
        ident=e.conjunto+'__'+politica;m=modelos[ident]
        p=probabilidades(m,test[conjuntos[e.conjunto]]);pred=decidir(p,e.peso_empate)
        print('Elegido por validación:',ident,'peso empate',e.peso_empate)
        display(pd.DataFrame(classification_report(test.resultado_real,pred,zero_division=0,output_dict=True)).T)
        ConfusionMatrixDisplay.from_predictions(test.resultado_real,pred,labels=CLASES,xticks_rotation=20,cmap='Blues')
        plt.title(f'{familia}: {politica}, {e.conjunto}');plt.tight_layout();plt.show()
        if politica=='accuracy':
            for i,c in enumerate(CLASES):
                fpr,tpr,_=roc_curve(test.resultado_real.eq(c),p[:,i]);plt.plot(fpr,tpr,label=f'{c}: AUC={auc(fpr,tpr):.3f}')
            plt.plot([0,1],[0,1],'--');plt.xlabel('Falsos positivos');plt.ylabel('Verdaderos positivos');plt.legend();plt.show()
            est=m.steps[-1][1];nombres=m.steps[0][1].get_feature_names_out(conjuntos[e.conjunto])
            valores=np.abs(est.coef_).mean(axis=0) if familia=='logistica' else est.feature_importances_
            pd.Series(valores,index=nombres).nlargest(12).sort_values().plot.barh(figsize=(9,5));plt.title('Coeficientes estandarizados' if familia=='logistica' else 'Importancia de variables');plt.tight_layout();plt.show()
            if familia=='arbol':
                plt.figure(figsize=(22,10));plot_tree(est,feature_names=nombres,class_names=list(est.classes_),max_depth=2,filled=True,fontsize=8);plt.title('Primeros tres niveles del árbol');plt.show()
    a=tabla[tabla.politica.eq('accuracy')].set_index('conjunto')
    a[['accuracy','F1_macro','recall_empate']].plot.bar(figsize=(12,5));plt.ylim(0,1);plt.ylabel('Proporción');plt.title('Comparación final: configuraciones elegidas solo en validación');plt.tight_layout();plt.show()
