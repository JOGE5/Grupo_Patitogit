"""Predicción del resultado final al entretiempo, con selección temporal."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.special import gammainccinv
from scipy.stats import skellam
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid,ParameterSampler
from sklearn.metrics import confusion_matrix,log_loss
from joblib import Parallel,delayed,parallel_config,dump
from xgboost import XGBClassifier
R=Path(__file__).resolve().parents[1]
S=R/'results/entretiempo'
D=R/'data/processed/entretiempo'
CLASES=['Victoria local','Empate','Victoria visitante']
META=['fecha','temporada','equipo_local','equipo_visitante','resultado_real']
FAMILIAS=['logistica','arbol','random_forest','xgboost']
VALIDACIONES=['2019/2020','2020/2021','2021/2022','2022/2023']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def escribir(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def preparar():
    S.mkdir(exist_ok=True,parents=True)
    D.mkdir(exist_ok=True,parents=True)
    raw=pd.read_csv(R/'data/raw/premier_league.csv',low_memory=False)
    assert len(raw)==10260
    assert sha(R/'data/raw/premier_league.csv')==json.loads((R/'results/auditorias/validacion.json').read_text())['sha256']
    # El historial ya fue verificado y se reutiliza sin recalcular con marcadores actuales.
    comprobacion=json.loads((R/'results/mejora/pruebas_caracteristicas.json').read_text())
    assert comprobacion['huellas']['data/processed/mejora/caracteristicas.csv']==sha(R/'data/processed/mejora/caracteristicas.csv')
    previo=pd.read_csv(R/'data/processed/mejora/caracteristicas.csv')
    claves=['fecha','equipo_local','equipo_visitante']
    r=raw.rename(columns={'Date':'fecha','HomeTeam':'equipo_local','AwayTeam':'equipo_visitante'})
    parcial=r[claves+['HTHG','HTAG','HTR']].copy()
    informe={'partidos':len(raw),'momento':'entretiempo, después de conocerse el marcador de la primera mitad',
        'faltantes_originales':raw[['HTHG','HTAG','HTR']].isna().sum().to_dict(),
        'sha256_csv':sha(R/'data/raw/premier_league.csv'),'sha256_historial':sha(R/'data/processed/mejora/caracteristicas.csv')}
    for c in ['HTHG','HTAG']:
        parcial[c]=pd.to_numeric(parcial[c],errors='coerce')
        invalido=parcial[c].notna()&((parcial[c]<0)|(parcial[c]!=np.floor(parcial[c]))|~np.isfinite(parcial[c]))
        informe['invalidos_'+c]=int(invalido.sum());parcial.loc[invalido,c]=np.nan
    esperado=np.where(parcial.HTHG>parcial.HTAG,'H',np.where(parcial.HTHG<parcial.HTAG,'A','D'))
    conocidos=parcial[['HTHG','HTAG']].notna().all(axis=1)
    discrepancia=conocidos&parcial.HTR.isin(['H','D','A'])&parcial.HTR.ne(esperado)
    assert not discrepancia.any(),'HTR no coincide con goles parciales'
    parcial.loc[~parcial.HTR.isin(['H','D','A']),'HTR']=np.nan
    # Una etiqueta ausente se puede reconstruir solo con goles parciales observados.
    reconstruir=parcial.HTR.isna()&conocidos
    parcial.loc[reconstruir,'HTR']=esperado[reconstruir]
    informe['HTR_reconstruidos']=int(reconstruir.sum())
    parcial['diferencia_HT']=parcial.HTHG-parcial.HTAG
    parcial['total_HT']=parcial.HTHG+parcial.HTAG
    parcial['ventaja_absoluta_HT']=abs(parcial.diferencia_HT)
    parcial['HT_faltante']=parcial[['HTHG','HTAG','HTR']].isna().any(axis=1).astype(int)
    for c in 'HDA':parcial['HTR_'+c]=np.where(parcial.HTR.notna(),parcial.HTR.eq(c).astype(float),np.nan)
    ht=[c for c in parcial if c not in claves+['HTR']]
    d=previo.merge(parcial,on=claves,validate='one_to_one').copy()
    # Cuotas PREVIAS de goles: no se usan cuotas in-play ni de cierre.
    under=pd.Series(np.nan,index=r.index);fuente=pd.Series('Sin cuota',index=r.index)
    for pref in ['Avg','BbAv','B365']:
        cols=[pref+'>2.5',pref+'<2.5']
        if not all(c in r for c in cols):continue
        q=r[cols].apply(pd.to_numeric,errors='coerce')
        bien=np.isfinite(q).all(axis=1)&q.gt(1).all(axis=1)&under.isna()
        inv=1/q.loc[bien];under.loc[bien]=(inv.iloc[:,1]/inv.sum(axis=1));fuente.loc[bien]=pref
    mercados=r[claves].copy();mercados['p_menos_2_5']=under
    mercados['cuota_goles_faltante']=under.isna().astype(int)
    mercados['goles_esperados_pre']=gammainccinv(3,under)
    d=d.merge(mercados,on=claves,validate='one_to_one').copy()
    for col in ['mercado_log_HD','mercado_log_AD','elo0_diferencia','elo1_diferencia']:
        d['interaccion_HT_'+col]=d.diferencia_HT*d[col]
    d['HT_igualado_bajos_goles']=d.HTR_D*d.p_menos_2_5
    d['HT_igualado_equilibrio']=d.HTR_D*d.mercado_equilibrio
    # Aproximación física fija: mitad de goles esperados aún por jugar.
    # No utiliza goles finales ni ajusta parámetros con la prueba.
    lam=d.goles_esperados_pre
    reparto=d.mercado_p_H+.5*d.mercado_p_D
    lh=(.5*lam*reparto).clip(lower=.01);la=(.5*lam*(1-reparto)).clip(lower=.01)
    diferencia=d.diferencia_HT
    d['poisson_HT_H']=1-skellam.cdf(-diferencia,lh,la)
    d['poisson_HT_D']=skellam.pmf(-diferencia,lh,la)
    d['poisson_HT_A']=skellam.cdf(-diferencia-1,lh,la)
    mercado=[c for c in d if c.startswith('mercado_')]+['p_menos_2_5','cuota_goles_faltante','goles_esperados_pre']
    hist=json.loads((R/'data/processed/mejora/conjuntos.json').read_text())
    extras=[c for c in d if c.startswith(('interaccion_HT_','HT_igualado_','poisson_HT_'))]
    compacto=[c for c in hist['Historial_5'] if c.startswith(('dif_','elo','equilibrio_'))]
    conjuntos={'Solo_HT':ht,'HT_cuotas':ht+mercado,
               'HT_historial':ht+hist['Historial_5'],
               'HT_cuotas_historial':ht+mercado+hist['Multiventana'],
               'HT_interacciones':ht+mercado+compacto+extras}
    for nombre,cols in conjuntos.items():
        assert len(cols)==len(set(cols)),nombre
        assert not set(cols)&{'FTHG','FTAG','FTR','HS','AS','HST','AST','resultado_real','resultado_codigo'}
        assert all(pd.api.types.is_numeric_dtype(d[c]) for c in cols)
    assert len(d)==10260 and not d.duplicated(claves).any()
    d=d.copy()
    d['objetivo']=d.resultado_real.map({c:i for i,c in enumerate(CLASES)})
    d.to_csv(D/'caracteristicas.csv',index=False)
    escribir(D/'conjuntos.json',conjuntos)
    escribir(S/'calidad.json',informe)
    r[claves].assign(fuente_cuota_goles=fuente).to_csv(D/'fuente_cuotas_goles.csv',index=False)
    return d,conjuntos,informe

def metricas(y,pred):
    cm=confusion_matrix(y,pred,labels=[0,1,2]);assert cm.sum()==len(y)
    tp=np.diag(cm).astype(float);reales=cm.sum(axis=1);declarados=cm.sum(axis=0)
    precision=np.divide(tp,declarados,out=np.zeros(3),where=declarados>0)
    recall=np.divide(tp,reales,out=np.zeros(3),where=reales>0)
    f1=np.divide(2*tp,reales+declarados,out=np.zeros(3),where=(reales+declarados)>0)
    return {'accuracy':float(tp.sum()/cm.sum()),'precision_macro':float(precision.mean()),
            'recall_macro':float(recall.mean()),'F1_macro':float(f1.mean()),
            'recall_empate':float(recall[1]),'F1_empate':float(f1[1])}

def configuraciones(familia,conjunto=None):
    if familia=='logistica':return list(ParameterGrid({'C':[.01,.1,1,10],'class_weight':[None,'balanced']}))
    if familia=='arbol':
        grid={'max_depth':[3,5,8,12,None],'min_samples_leaf':[10,40,100],
              'criterion':['gini','entropy'],'class_weight':[None,'balanced']};n=24
    elif familia=='random_forest':
        grid={'n_estimators':[64,128],'max_depth':[5,10,None],'min_samples_leaf':[2,10,30],
              'max_features':['sqrt',.8],'class_weight':[None,'balanced_subsample'],'max_leaf_nodes':[32,64]};n=16
    else:
        grid={'n_estimators':[80,160,320],'learning_rate':[.04,.1,.2],'max_depth':[2,3,5],
              'min_child_weight':[1,5,15],'subsample':[.8,1.], 'colsample_bytree':[.8,1.],
              'reg_lambda':[1.,10.,30.],'reg_alpha':[0.,.2]};n=16
    if familia=='random_forest' and conjunto in ['HT_historial','HT_cuotas_historial','HT_interacciones']:
        grid['max_features']=['sqrt',.2]
    return list(ParameterSampler(grid,n_iter=n,random_state=42))

def crear(familia,parametros):
    if familia=='logistica':return LogisticRegression(solver='newton-cholesky',max_iter=1500,random_state=42,**parametros)
    if familia=='arbol':return DecisionTreeClassifier(random_state=42,**parametros)
    if familia=='random_forest':return RandomForestClassifier(n_jobs=1,random_state=42,**parametros)
    return XGBClassifier(objective='multi:softprob',num_class=3,eval_metric='mlogloss',tree_method='hist',
                         max_bin=64,n_jobs=1,random_state=42,**parametros)

def preprocesar(train,otro,cols,familia):
    im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    x=im.fit_transform(train[cols]);v=im.transform(otro[cols]);esc=None
    if familia=='logistica':
        esc=StandardScaler();x=esc.fit_transform(x);v=esc.transform(v)
    return np.asarray(x,dtype=np.float64 if familia=='logistica' else np.float32),np.asarray(v,dtype=np.float64 if familia=='logistica' else np.float32),im,esc

def evaluar_config(familia,parametros,folds):
    ps=[];ys=[];registros=[]
    for f in folds:
        m=crear(familia,parametros).fit(f['X'],f['y'])
        p=m.predict_proba(f['V']);assert list(m.classes_)==[0,1,2]
        pred=p.argmax(axis=1)
        registros.append({**f['meta'],**metricas(f['yv'],pred)})
        ps.append(p);ys.extend(f['yv'])
    p=np.vstack(ps);ys=np.asarray(ys)
    return {'parametros':parametros,**metricas(ys,p.argmax(axis=1)),'log_loss':float(log_loss(ys,p,labels=[0,1,2]))},registros,p

def firma_estudio():
    # Los cambios en informes/figuras no invalidan un entrenamiento idéntico.
    import ast
    nombres={'metricas','configuraciones','crear','preprocesar','evaluar_config','optimizar','elegir_ensamble'}
    arbol=ast.parse(Path(__file__).read_text())
    nodos=[n for n in arbol.body if isinstance(n,ast.FunctionDef) and n.name in nombres]
    class Normalizar(ast.NodeTransformer):
        def visit_Assign(self,node):
            if any(isinstance(t,ast.Name) and t.id=='firma' for t in node.targets):node.value=ast.Constant(value='cache-key')
            return self.generic_visit(node)
    codigo=ast.dump(Normalizar().visit(ast.Module(body=nodos,type_ignores=[])))
    constantes=json.dumps([CLASES,FAMILIAS,VALIDACIONES,META])
    return hashlib.sha256((sha(D/'caracteristicas.csv')+sha(D/'conjuntos.json')+sha(R/'requirements.txt')+codigo+constantes).encode()).hexdigest()

def optimizar():
    """Todos los modelos se seleccionan antes de evaluar cualquier resultado de prueba."""
    import fcntl
    firma=firma_estudio()
    with (S/'optimizacion.lock').open('w') as bloqueo_archivo:
        fcntl.flock(bloqueo_archivo,fcntl.LOCK_EX)
        if (S/'bloqueo.json').exists():
            b=json.loads((S/'bloqueo.json').read_text())
            if b.get('firma')==firma:
                assert b['seleccion_sha256']==sha(S/'seleccion.json')
                print('Selección temporal congelada y caché verificada.',flush=True)
                return pd.read_csv(S/'validacion.csv')
        d=pd.read_csv(D/'caracteristicas.csv');dev=d[d.temporada<'2023/2024'].copy();del d
        conjuntos=json.loads((D/'conjuntos.json').read_text());todos=[];detalles=[];elegidos=[];oof={}
        escribir(S/'plan_busqueda.json',{'firma':firma,'momento':'entretiempo','objetivo_deseado':.8,
            'validaciones':VALIDACIONES,'prueba_desde':'2023/2024','seleccion':'accuracy CV, desempate F1 macro',
            'familias':{f:configuraciones(f) for f in FAMILIAS},'configuraciones_por_conjunto':{f:{c:configuraciones(f,c) for c in conjuntos} for f in FAMILIAS},'conjuntos':conjuntos,
            'prohibido':'usar goles finales, estadísticas finales o cuotas de cierre del partido actual',
            'evaluacion_previamente_observada':True,'filas_prueba':1140,'filas_entrenamiento_final':9120})
        for familia in FAMILIAS:
            for nombre,cols in conjuntos.items():
                folds=[]
                for temporada in VALIDACIONES:
                    tr=dev[dev.temporada<temporada];va=dev[dev.temporada==temporada]
                    assert tr.fecha.max()<va.fecha.min()
                    x,v,_,_=preprocesar(tr,va,cols,familia)
                    folds.append({'X':x,'V':v,'y':tr.objetivo.to_numpy(dtype=int),'yv':va.objetivo.to_numpy(dtype=int),
                        'meta':{'temporada':temporada,'n_entrenamiento':len(tr),'n_validacion':len(va),
                                'fecha_max_entrenamiento':tr.fecha.max(),'fecha_min_validacion':va.fecha.min(),'fecha_max_validacion':va.fecha.max()}})
                print('VALIDANDO',familia,nombre,len(configuraciones(familia,nombre)),'configuraciones',flush=True)
                reutilizar=pd.DataFrame()
                if (S/'reanudacion.json').exists():
                    procedencia=json.loads((S/'reanudacion.json').read_text())
                    assert procedencia['sha256_caracteristicas']==sha(D/'caracteristicas.csv')
                    assert procedencia['sha256_validacion_reutilizable']==sha(S/'validacion_reutilizable.csv')
                    cache=pd.read_csv(S/'validacion_reutilizable.csv',float_precision='round_trip')
                    reutilizar=cache[cache.familia.eq(familia)&cache.conjunto.eq(nombre)]
                if len(reutilizar):
                    esperados={json.dumps(p,sort_keys=True) for p in configuraciones(familia,nombre)}
                    assert set(reutilizar.parametros)==esperados
                    todos.extend(reutilizar.to_dict('records'))
                    mejor=reutilizar.sort_values(['accuracy','F1_macro'],ascending=False,kind='stable').iloc[0].to_dict()
                    real,fs,prob=evaluar_config(familia,json.loads(mejor['parametros']),folds)
                    for metrica in ['accuracy','F1_macro','recall_empate']:
                        assert np.isclose(real[metrica],mejor[metrica]),metrica
                else:
                    with parallel_config(backend='loky',inner_max_num_threads=1):
                        salidas=Parallel(n_jobs=3)(delayed(evaluar_config)(familia,p,folds) for p in configuraciones(familia,nombre))
                    filas=[]
                    for i,(r,_,_) in enumerate(salidas):
                        registro={'familia':familia,'conjunto':nombre,'configuracion':i,**r}
                        registro['parametros']=json.dumps(r['parametros'],sort_keys=True)
                        todos.append(registro);filas.append(registro)
                    mejor=pd.DataFrame(filas).sort_values(['accuracy','F1_macro'],ascending=False,kind='stable').iloc[0].to_dict()
                    _,fs,prob=salidas[int(mejor['configuracion'])]
                for f in fs:detalles.append({'familia':familia,'conjunto':nombre,'configuracion':mejor['configuracion'],**f})
                elegidos.append(mejor);oof[familia+'__'+nombre]=prob
                pd.DataFrame(todos).to_csv(S/'validacion.csv',index=False)
                escribir(S/'progreso.json',{'familia':familia,'conjunto':nombre,'conjuntos_completos':len(elegidos),'total_conjuntos':20})
        pd.DataFrame(detalles).to_csv(S/'folds.csv',index=False)
        escribir(S/'seleccion.json',elegidos)
        np.savez_compressed(S/'oof_probabilidades.npz',**oof)
        oo=dev[dev.temporada.isin(VALIDACIONES)].copy().sort_values(['temporada','fecha','equipo_local','equipo_visitante'])
        # Las filas originales ya están ordenadas por fecha; estos cortes conservan ese orden.
        assert len(oo)==1520
        oo[META+['objetivo']].to_csv(S/'oof_etiquetas.csv',index=False)
        elegir_ensamble(pd.DataFrame(elegidos),oof,oo.objetivo.to_numpy(dtype=int))
        escribir(S/'bloqueo.json',{'firma':firma,'seleccion_sha256':sha(S/'seleccion.json'),
            'ensamble_sha256':sha(S/'ensamble_seleccion.json'),'seleccion_completa_antes_prueba':True})
        return pd.DataFrame(todos)

def elegir_ensamble(seleccion,oof,y):
    ids=[]
    for fam in FAMILIAS:
        e=seleccion[seleccion.familia.eq(fam)].sort_values(['accuracy','F1_macro'],ascending=False,kind='stable').iloc[0]
        ids.append(fam+'__'+e.conjunto)
    cubo=np.stack([oof[i] for i in ids])
    rng=np.random.default_rng(42)
    pesos=np.vstack([np.eye(4),np.ones((1,4))/4,rng.dirichlet(np.ones(4),size=200)])
    filas=[]
    for w in pesos:
        p=np.einsum('i,ijk->jk',w,cubo)
        filas.append({'pesos':w.tolist(),**metricas(y,p.argmax(axis=1))})
    mejor=pd.DataFrame(filas).sort_values(['accuracy','F1_macro'],ascending=False,kind='stable').iloc[0].to_dict()
    escribir(S/'ensamble_seleccion.json',{'modelos':ids,**mejor,'ajuste':'combinación convexa elegida solo con predicciones fuera de muestra temporales'})

def evaluar_familia(familia):
    bloqueo=json.loads((S/'bloqueo.json').read_text());assert bloqueo['seleccion_completa_antes_prueba']
    assert bloqueo['seleccion_sha256']==sha(S/'seleccion.json')
    d=pd.read_csv(D/'caracteristicas.csv');tr=d[d.temporada<'2023/2024'];te=d[d.temporada>='2023/2024']
    assert len(tr)==9120 and len(te)==1140 and tr.fecha.max()<te.fecha.min()
    conjuntos=json.loads((D/'conjuntos.json').read_text());elecciones=pd.DataFrame(json.loads((S/'seleccion.json').read_text()))
    filas=[];preds=[];modelos={}
    for e in elecciones[elecciones.familia.eq(familia)].itertuples(index=False):
        cols=conjuntos[e.conjunto];x,v,im,esc=preprocesar(tr,te,cols,familia)
        m=crear(familia,json.loads(e.parametros)).fit(x,tr.objetivo.to_numpy(dtype=int))
        p=m.predict_proba(v);pred=p.argmax(axis=1)
        filas.append({'familia':familia,'conjunto':e.conjunto,'accuracy_cv':e.accuracy,'F1_macro_cv':e.F1_macro,
                      **metricas(te.objetivo,pred),'log_loss':float(log_loss(te.objetivo,p,labels=[0,1,2]))})
        frame=te[META+['HTHG','HTAG']].copy();frame['modelo']=familia+'__'+e.conjunto
        frame['prediccion']=np.array(CLASES)[pred]
        for i,c in enumerate('HDA'):frame['prob_'+c]=p[:,i]
        preds.append(frame)
        modelos[e.conjunto]=(m,im,esc,cols)
    tabla=pd.DataFrame(filas);tabla.to_csv(S/f'{familia}_prueba.csv',index=False)
    pd.concat(preds,ignore_index=True).to_csv(S/f'{familia}_predicciones.csv',index=False)
    elegido=elecciones[elecciones.familia.eq(familia)].sort_values(['accuracy','F1_macro'],ascending=False,kind='stable').iloc[0]
    m,im,esc,cols=modelos[elegido.conjunto]
    dump({'modelo':m,'imputador':im,'escalador':esc,'variables':cols,'clases':CLASES,'momento':'entretiempo'},S/f'{familia}_modelo.joblib',compress=3)
    return tabla,modelos,te

def graficar(familia,tabla,modelos,test):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay,classification_report,roc_curve,auc
    from sklearn.tree import plot_tree
    elecciones=pd.DataFrame(json.loads((S/'seleccion.json').read_text()))
    e=elecciones[elecciones.familia.eq(familia)].sort_values(['accuracy','F1_macro'],ascending=False,kind='stable').iloc[0]
    modelo,im,esc,cols=modelos[e.conjunto]
    x=im.transform(test[cols]);x=esc.transform(x) if esc is not None else x
    p=modelo.predict_proba(x);pred=p.argmax(axis=1);y=test.objetivo.to_numpy(dtype=int)
    print('Predicción AL ENTRETIEMPO; elegido por validación:',e.conjunto)
    reporte=pd.DataFrame(classification_report(y,pred,labels=[0,1,2],target_names=CLASES,output_dict=True,zero_division=0)).T
    reporte.to_csv(S/f'{familia}_clases.csv');display(reporte)
    ConfusionMatrixDisplay.from_predictions(y,pred,labels=[0,1,2],display_labels=CLASES,xticks_rotation=20,cmap='Blues')
    plt.title(f'{familia}: resultado final predicho al entretiempo');plt.tight_layout();plt.show()
    for i,c in enumerate(CLASES):
        fpr,tpr,_=roc_curve(y==i,p[:,i]);plt.plot(fpr,tpr,label=f'{c}: AUC={auc(fpr,tpr):.3f}')
    plt.plot([0,1],[0,1],'--');plt.xlabel('Falsos positivos');plt.ylabel('Verdaderos positivos');plt.legend();plt.title('ROC multiclase al entretiempo');plt.show()
    nombres=im.get_feature_names_out(cols)
    imp=np.abs(modelo.coef_).mean(axis=0) if familia=='logistica' else modelo.feature_importances_
    pd.Series(imp,index=nombres).nlargest(15).sort_values().plot.barh(figsize=(10,6));plt.title('Magnitud de coeficientes' if familia=='logistica' else 'Importancia de variables');plt.tight_layout();plt.show()
    tabla.set_index('conjunto')[['accuracy','F1_macro','recall_empate']].plot.bar(figsize=(12,5));plt.ylim(0,1);plt.title('Comparación de conjuntos: predicción al entretiempo');plt.ylabel('Proporción');plt.tight_layout();plt.show()
    segmentos=[]
    for nombre,mascara in [('Empatados HT',test.diferencia_HT.eq(0)),('Diferencia HT = 1',test.diferencia_HT.abs().eq(1)),('Diferencia HT >= 2',test.diferencia_HT.abs().ge(2))]:
        if mascara.any():segmentos.append({'segmento':nombre,'partidos':int(mascara.sum()),**metricas(y[mascara],pred[mascara])})
    pd.DataFrame(segmentos).to_csv(S/f'{familia}_segmentos.csv',index=False);display(pd.DataFrame(segmentos))
    if familia=='arbol':
        plt.figure(figsize=(24,10));plot_tree(modelo,feature_names=nombres,class_names=CLASES,max_depth=2,filled=True,fontsize=8);plt.title('Primeros tres niveles del árbol al entretiempo');plt.show()
    r=tabla[tabla.conjunto.eq(e.conjunto)].iloc[0]
    print(f'Accuracy real global: {r.accuracy:.2%}, con {len(y)} partidos, sin filtrar por dificultad.')
    print('Objetivo 80%:', 'alcanzado' if r.accuracy>=.8 else 'no alcanzado')

def finalizar():
    seleccion=pd.DataFrame(json.loads((S/'seleccion.json').read_text()))
    tablas=[];preds=[]
    for f in FAMILIAS:
        tablas.append(pd.read_csv(S/f'{f}_prueba.csv'));preds.append(pd.read_csv(S/f'{f}_predicciones.csv',float_precision='round_trip'))
    tabla=pd.concat(tablas,ignore_index=True);pred=pd.concat(preds,ignore_index=True)
    d=pd.read_csv(D/'caracteristicas.csv');tr=d[d.temporada<'2023/2024'];te=d[d.temporada>='2023/2024'].reset_index(drop=True)
    ens=json.loads((S/'ensamble_seleccion.json').read_text())
    cubo=[]
    for ident in ens['modelos']:
        pp=pred[pred.modelo.eq(ident)].reset_index(drop=True)
        assert pp.fecha.equals(te.fecha) and pp.equipo_local.equals(te.equipo_local)
        cubo.append(pp[['prob_H','prob_D','prob_A']].to_numpy())
    p=np.einsum('i,ijk->jk',ens['pesos'],np.stack(cubo));yy=p.argmax(axis=1)
    en=te[META].copy();en['prediccion']=np.array(CLASES)[yy]
    for i,c in enumerate('HDA'):en['prob_'+c]=p[:,i]
    en.to_csv(S/'ensamble_predicciones.csv',index=False)
    escribir(S/'ensamble_prueba.json',{'accuracy_cv':ens['accuracy'],**metricas(te.objetivo,yy)})
    # Referencias válidas, con los mismos 1.140 encuentros.
    base=te.HTR_H.eq(1).map({True:0,False:1}).to_numpy(copy=True)
    base[te.HTR_A.eq(1)]=2
    referencia=[]
    referencia.append({'modelo':'Mantener resultado del entretiempo',**metricas(te.objetivo,base)})
    mixto=base.copy();empate=te.diferencia_HT.eq(0).to_numpy()
    cuotas=te[['mercado_p_H','mercado_p_D','mercado_p_A']].to_numpy()
    disponibles=np.isfinite(cuotas).all(axis=1)
    mixto[empate&disponibles]=cuotas[empate&disponibles].argmax(axis=1)
    referencia.append({'modelo':'Líder HT; si empate, favorito de cuotas',**metricas(te.objetivo,mixto)})
    pd.DataFrame(referencia).to_csv(S/'referencias.csv',index=False)
    te[META].assign(mantener_HT=np.array(CLASES)[base],lider_o_cuotas=np.array(CLASES)[mixto]).to_csv(S/'referencias_predicciones.csv',index=False)
    por_temp=pred.assign(acierto=pred.prediccion.eq(pred.resultado_real)).groupby(['modelo','temporada']).acierto.agg(['size','mean'])
    por_temp.to_csv(S/'resultados_por_temporada.csv')
    elegido=seleccion.sort_values(['accuracy','F1_macro'],ascending=False,kind='stable').iloc[0]
    final=tabla[(tabla.familia==elegido.familia)&(tabla.conjunto==elegido.conjunto)].iloc[0]
    # Comparación con ensamble seleccionada por CV, nunca por prueba.
    usar_ensamble=ens['accuracy']>elegido.accuracy or (ens['accuracy']==elegido.accuracy and ens['F1_macro']>elegido.F1_macro)
    seleccionado='ensamble temporal' if usar_ensamble else elegido.familia+' / '+elegido.conjunto
    accuracy=metricas(te.objetivo,yy)['accuracy'] if usar_ensamble else final.accuracy
    escribir(S/'resumen.json',{'momento':'entretiempo','partidos_totales':len(d),'entrenamiento':len(tr),'prueba':len(te),
        'seleccionado_por_validacion':seleccionado,'accuracy_prueba':float(accuracy),
        'maximo_descriptivo_prueba':float(max(tabla.accuracy.max(),metricas(te.objetivo,yy)['accuracy'])),
        'objetivo_80_alcanzado':bool(accuracy>=.8),'seleccion_sin_prueba':True,
        'advertencia':'Prueba ya utilizada en entregas anteriores; requiere confirmación futura. No se ajustó después de evaluar.'})
    tabla.to_csv(S/'comparacion.csv',index=False)
    return tabla,pd.DataFrame(referencia)

from IPython.display import display
