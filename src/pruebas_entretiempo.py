"""Pruebas de causalidad al descanso, cobertura, selección y métricas reales."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json,sys,hashlib
import numpy as np
import pandas as pd
import nbformat
from joblib import load
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,log_loss
import entretiempo as e
R=e.R;S=e.S;D=e.D

def probar_caracteristicas():
    raw=pd.read_csv(R/'data/raw/premier_league.csv',low_memory=False)
    d=pd.read_csv(D/'caracteristicas.csv');conjuntos=json.loads((D/'conjuntos.json').read_text())
    assert len(raw)==len(d)==10260
    assert e.sha(R/'data/raw/premier_league.csv')==json.loads((R/'results/auditorias/validacion.json').read_text())['sha256']
    assert not d.duplicated(['fecha','equipo_local','equipo_visitante']).any()
    for c,f in [('HTHG','FTHG'),('HTAG','FTAG')]:
        assert raw[c].dropna().ge(0).all()
        assert (raw[c].isna()|raw[c].le(raw[f])).all()
    claves=['fecha','equipo_local','equipo_visitante']
    original=raw.rename(columns={'Date':'fecha','HomeTeam':'equipo_local','AwayTeam':'equipo_visitante'})
    alineado=d[claves].merge(original,on=claves,validate='one_to_one')
    assert (alineado.resultado_real==d.resultado_real).all()
    np.testing.assert_allclose(d.HTHG,alineado.HTHG,equal_nan=True)
    np.testing.assert_allclose(d.HTAG,alineado.HTAG,equal_nan=True)
    np.testing.assert_allclose(d.diferencia_HT,d.HTHG-d.HTAG,equal_nan=True)
    assert [len(d[d.temporada<'2023/2024']),len(d[d.temporada>='2023/2024'])]==[9120,1140]
    for cols in conjuntos.values():
        assert not set(cols)&{'FTHG','FTAG','FTR','HS','AS','HST','AST','HR','AR','HY','AY','HC','AC','HF','AF','HTR','resultado_real','objetivo','resultado_codigo'}
        assert set(['HTHG','HTAG','diferencia_HT','HTR_H','HTR_D','HTR_A'])<=set(cols)
    # La historia previa tiene su propia prueba temporal ya aprobada y huella válida.
    prueba=json.loads((R/'results/mejora/pruebas_caracteristicas.json').read_text())
    assert prueba['estado']=='OK'
    assert prueba['huellas']['data/processed/mejora/caracteristicas.csv']==e.sha(R/'data/processed/mejora/caracteristicas.csv')
    # Contrafactual en memoria: cambiar estadísticas FINALES no cambia entradas al HT.
    real_read=pd.read_csv
    def reconstruir(cambio,carpeta):
        def lector(path,*args,**kwargs):
            if Path(path).resolve()==(R/'data/raw/premier_league.csv').resolve():return cambio.copy()
            return real_read(path,*args,**kwargs)
        with patch.object(e,'S',carpeta),patch.object(e,'D',carpeta),patch.object(e.pd,'read_csv',side_effect=lector):
            return e.preparar()[0]
    with TemporaryDirectory(prefix='premier-ht-test-') as tmp:
        base=Path(tmp)
        mod=raw.copy();mod[['FTHG','FTAG','HS','AS','HST','AST']]=[8,1,30,4,12,2]
        mod['FTR']='H';mod['resultado_real']='Victoria local'
        alternativo=reconstruir(mod,base/'finales')
        cols=list(dict.fromkeys(c for cs in conjuntos.values() for c in cs))
        np.testing.assert_allclose(d[cols],alternativo[cols],rtol=1e-10,atol=1e-10,equal_nan=True)
        # Prueba no vacía: cambiar el marcador HT sí modifica las entradas propias.
        mod=raw.copy();i=mod.index[-1];mod.loc[i,'HTHG']+=1
        mod.loc[i,'HTR']='H' if mod.loc[i,'HTHG']>mod.loc[i,'HTAG'] else ('D' if mod.loc[i,'HTHG']==mod.loc[i,'HTAG'] else 'A')
        alternativo=reconstruir(mod,base/'parcial')
        llave=raw.loc[i,['Date','HomeTeam','AwayTeam']].tolist()
        mascara=d.fecha.eq(llave[0])&d.equipo_local.eq(llave[1])&d.equipo_visitante.eq(llave[2])
        assert np.isclose(alternativo.loc[mascara,'diferencia_HT'].iloc[0],d.loc[mascara,'diferencia_HT'].iloc[0]+1)
        mod=raw.copy();mod.loc[i,['HTHG','HTAG','HTR']]=[np.nan,np.nan,np.nan]
        faltante=reconstruir(mod,base/'faltantes')
        assert len(faltante)==10260 and faltante.loc[mascara,'HT_faltante'].iloc[0]==1
        train=d[d.temporada<'2023/2024'];otro=faltante[mascara]
        for familia in e.FAMILIAS:
            x,v,im,esc=e.preprocesar(train,otro,conjuntos['HT_interacciones'],familia)
            assert np.isfinite(x).all() and np.isfinite(v).all()
            medianas=train[conjuntos['HT_interacciones']].median().fillna(0).to_numpy()
            np.testing.assert_allclose(im.statistics_,medianas,rtol=1e-10,atol=1e-10)
    return {'estado':'OK','sha_csv':e.sha(R/'data/raw/premier_league.csv'),'sha_caracteristicas':e.sha(D/'caracteristicas.csv'),
            'controles':['10.260 filas intactas y marcadores parciales consistentes','sin dependencia de goles ni tiros FINALES del partido actual',
                        'sensibilidad al marcador HT observada','faltantes retenidos e imputación solo con entrenamiento','historial previo validado y sin fuga temporal']}

def probar_resultados():
    origen=pd.read_csv(S/'verificacion_origen.csv')
    assert len(origen)==27 and origen.coincide.all() and origen.partidos.sum()==10260
    assert json.loads((S/'origen.json').read_text())['sha256']==e.sha(R/'data/raw/premier_league.csv')
    d=pd.read_csv(D/'caracteristicas.csv');te=d[d.temporada>='2023/2024'].reset_index(drop=True)
    val=pd.read_csv(S/'validacion.csv',float_precision='round_trip')
    folds=pd.read_csv(S/'folds.csv');sel=pd.DataFrame(json.loads((S/'seleccion.json').read_text()))
    bloqueo=json.loads((S/'bloqueo.json').read_text())
    assert bloqueo['seleccion_sha256']==e.sha(S/'seleccion.json')
    assert bloqueo['ensamble_sha256']==e.sha(S/'ensamble_seleccion.json')
    assert bloqueo['seleccion_completa_antes_prueba']
    assert folds.fecha_max_entrenamiento.lt(folds.fecha_min_validacion).all()
    assert folds.fecha_max_validacion.lt('2023-08-01').all() and folds.n_validacion.eq(380).all()
    assert len(folds)==4*len(sel) and len(sel)==20
    oof=np.load(S/'oof_probabilidades.npz');yt=pd.read_csv(S/'oof_etiquetas.csv').objetivo.to_numpy()
    esperadas=d[d.temporada.isin(e.VALIDACIONES)].sort_values(['temporada','fecha','equipo_local','equipo_visitante'])
    np.testing.assert_array_equal(yt,esperadas.objetivo)
    for s in sel.itertuples(index=False):
        ranking=val[val.familia.eq(s.familia)&val.conjunto.eq(s.conjunto)].sort_values(['accuracy','F1_macro'],ascending=False,kind='stable')
        assert ranking.iloc[0].parametros==s.parametros
        p=oof[s.familia+'__'+s.conjunto];assert p.shape==(1520,3)
        assert np.isclose(accuracy_score(yt,p.argmax(axis=1)),s.accuracy)
        assert np.isclose(f1_score(yt,p.argmax(axis=1),average='macro'),s.F1_macro)
    for familia in e.FAMILIAS:
        pred=pd.read_csv(S/f'{familia}_predicciones.csv',float_precision='round_trip')
        met=pd.read_csv(S/f'{familia}_prueba.csv',float_precision='round_trip')
        assert len(met)==5 and len(pred)==5*1140
        for m,g in pred.groupby('modelo',sort=False):
            g=g.reset_index(drop=True);assert len(g)==1140
            for c in e.META:assert g[c].equals(te[c])
            p=g[['prob_H','prob_D','prob_A']].to_numpy();np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-6)
            assert np.isfinite(p).all() and (p>=0).all()
            np.testing.assert_array_equal(np.array(e.CLASES)[p.argmax(axis=1)],g.prediccion)
            y=te.objetivo.to_numpy();pr=p.argmax(axis=1)
            fila=met[met.conjunto.eq(m.split('__',1)[1])].iloc[0]
            assert np.isclose(fila.accuracy,accuracy_score(y,pr))
            for col,func in [('precision_macro',precision_score),('recall_macro',recall_score),('F1_macro',f1_score)]:
                assert np.isclose(fila[col],func(y,pr,labels=[0,1,2],average='macro',zero_division=0))
            # XGBoost exporta float32: al leer CSV como float64 hay redondeo ~1e-7.
            # Se renormaliza para verificar log-loss en doble precisión, sin cambiar argmax.
            pn=p/p.sum(axis=1,keepdims=True)
            assert np.isclose(fila.log_loss,log_loss(y,pn,labels=[0,1,2]),rtol=1e-5)
        ganador=sel[sel.familia.eq(familia)].sort_values(['accuracy','F1_macro'],ascending=False,kind='stable').iloc[0]
        reporte=pd.read_csv(S/f'{familia}_clases.csv',index_col=0)
        medida=met[met.conjunto.eq(ganador.conjunto)].iloc[0]
        assert np.isclose(reporte.loc['accuracy','f1-score'],medida.accuracy)
        assert pd.read_csv(S/f'{familia}_segmentos.csv').partidos.sum()==1140
        paquete=load(S/f'{familia}_modelo.joblib')
        assert paquete['momento']=='entretiempo' and paquete['clases']==e.CLASES
        xx=paquete['imputador'].transform(te[paquete['variables']])
        if paquete['escalador'] is not None:xx=paquete['escalador'].transform(xx)
        xx=np.asarray(xx,dtype=np.float64 if familia=='logistica' else np.float32)
        reproducida=np.array(e.CLASES)[paquete['modelo'].predict_proba(xx).argmax(axis=1)]
        referencia=pred[pred.modelo.eq(familia+'__'+ganador.conjunto)].reset_index(drop=True)
        np.testing.assert_array_equal(reproducida,referencia.prediccion.to_numpy())
    ens=json.loads((S/'ensamble_seleccion.json').read_text());ep=pd.read_csv(S/'ensamble_predicciones.csv',float_precision='round_trip')
    er=json.loads((S/'ensamble_prueba.json').read_text())
    assert len(ep)==1140 and np.isclose(sum(ens['pesos']),1) and min(ens['pesos'])>=0
    cubo=np.stack([oof[k] for k in ens['modelos']])
    cv_ens=np.einsum('i,ijk->jk',ens['pesos'],cubo)
    assert np.isclose(accuracy_score(yt,cv_ens.argmax(axis=1)),ens['accuracy'])
    rng=np.random.default_rng(42)
    pesos=np.vstack([np.eye(4),np.ones((1,4))/4,rng.dirichlet(np.ones(4),size=200)])
    assert all(accuracy_score(yt,np.einsum('i,ijk->jk',w,cubo).argmax(axis=1))<=ens['accuracy']+1e-12 for w in pesos)
    assert np.isclose(accuracy_score(ep.resultado_real,ep.prediccion),er['accuracy'])
    refs=pd.read_csv(S/'referencias_predicciones.csv');rm=pd.read_csv(S/'referencias.csv')
    for columna,i in [('mantener_HT',0),('lider_o_cuotas',1)]:
        assert len(refs)==1140 and set(refs[columna])<=set(e.CLASES)
        assert np.isclose(accuracy_score(refs.resultado_real,refs[columna]),rm.accuracy.iloc[i])
    resumen=json.loads((S/'resumen.json').read_text())
    assert resumen['partidos_totales']==10260 and resumen['prueba']==1140
    ganador=sel.sort_values(['accuracy','F1_macro'],ascending=False,kind='stable').iloc[0]
    comparar=pd.read_csv(S/'comparacion.csv')
    fila=comparar[comparar.familia.eq(ganador.familia)&comparar.conjunto.eq(ganador.conjunto)].iloc[0]
    usar_ens=ens['accuracy']>ganador.accuracy or (ens['accuracy']==ganador.accuracy and ens['F1_macro']>ganador.F1_macro)
    esperado=er['accuracy'] if usar_ens else fila.accuracy
    assert np.isclose(resumen['accuracy_prueba'],esperado)
    assert resumen['objetivo_80_alcanzado']==bool(esperado>=.8)
    todas=pd.read_csv(S/'comparacion.csv')
    assert np.isclose(resumen['maximo_descriptivo_prueba'],max(todas.accuracy.max(),er['accuracy']))
    return {'estado':'OK','controles':['selección de 20 configuraciones y ensamble congelada antes de prueba','cuatro cortes temporales de 380 partidos',
            'métricas CV comprobadas con predicciones fuera de muestra','20 modelos y referencias evaluados en los mismos 1.140 partidos',
            'accuracy, precision, recall, F1 y log-loss recalculados','probabilidades alineadas y sin etiquetas truncadas']}

def probar_notebooks():
    for i in range(9,15):
        p=next((R/'notebooks').glob(f'{i:02d}_*.ipynb'));b=nbformat.read(p,4);nbformat.validate(b)
        codigos=[c for c in b.cells if c.cell_type=='code' and c.source.strip()]
        assert all(c.execution_count is not None for c in codigos),p.name
        assert not any(o.output_type=='error' for c in codigos for o in c.outputs),p.name
        assert any('image/png' in o.get('data',{}) for c in codigos for o in c.outputs),p.name
    ejecucion=json.loads((S/'ejecucion.json').read_text());assert len(ejecucion)==6
    assert all('.venv/bin/python' in r['python'] and r['errores']==0 for r in ejecucion)

if __name__=='__main__':
    modo=sys.argv[1] if len(sys.argv)>1 else 'todo'
    if modo!='--resultados':
        f=probar_caracteristicas();e.escribir(S/'pruebas_caracteristicas.json',f);print('Entradas al entretiempo, ausencia de fuga y faltantes: OK',flush=True)
    else:
        f=json.loads((S/'pruebas_caracteristicas.json').read_text())
        assert f['estado']=='OK' and f['sha_csv']==e.sha(R/'data/raw/premier_league.csv') and f['sha_caracteristicas']==e.sha(D/'caracteristicas.csv')
    if modo=='--caracteristicas':sys.exit(0)
    r=probar_resultados();probar_notebooks();e.escribir(S/'pruebas.json',{'estado':'OK','controles':f['controles']+r['controles']+['marcadores finales y parciales contrastados con 27 temporadas fuente','seis notebooks ejecutados con figuras y sin errores']})
    print('Selección, resultados, referencias y notebooks: OK',flush=True)
