"""Pruebas de datos, ausencia de fuga temporal y resultados exportados."""
from pathlib import Path
import hashlib,json,os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import pandas as pd
import nbformat
from sklearn.metrics import accuracy_score, f1_score,precision_score,recall_score,mean_squared_error,mean_absolute_error,r2_score
from auditoria import validar_dataset
R=Path(__file__).resolve().parents[1]

def probar_datos():
    raw=pd.read_csv(R/'data/raw/premier_league.csv',low_memory=False)
    validar_dataset(raw)
    informe=json.loads((R/'results/auditorias/validacion.json').read_text())
    assert informe['origen_verificado']
    assert informe['sha256']==hashlib.sha256((R/'data/raw/premier_league.csv').read_bytes()).hexdigest()
    origen=pd.read_csv(R/'results/auditorias/verificacion_origen.csv')
    assert len(origen)==27 and origen.coincide.all() and origen.partidos.sum()==10260
    return raw

def probar_historial(raw):
    raw=raw.copy(); raw.Date=pd.to_datetime(raw.Date)
    partidos=raw[['Date','temporada','HomeTeam','AwayTeam','FTHG','FTAG','resultado_real']].sort_values('Date').reset_index(drop=True)
    b=nbformat.read(R/'notebooks'/'03_preparacion_datos.ipynb',4)
    historico=next(c.source for c in b.cells if c.cell_type=='code' and c.source.startswith('def resumen_historial'))
    elo=next(c.source for c in b.cells if c.cell_type=='code' and c.source.startswith('elo ='))
    def construir(p):
        espacio={'pd':pd,'np':np,'partidos':p.copy()}
        exec(historico,espacio)
        exec(elo,espacio)
        return espacio['preparado']
    original=construir(partidos)
    cambiado=partidos.copy()
    fecha=partidos.Date.sort_values().iloc[len(partidos)//2]
    mascara=cambiado.Date.ge(fecha)
    cambiado.loc[mascara,'FTHG']=9
    cambiado.loc[mascara,'FTAG']=0
    cambiado.loc[mascara,'resultado_real']='Victoria local'
    alternativo=construir(cambiado)
    variables=[c for c in original if c not in ['fecha','temporada','equipo_local','equipo_visitante','resultado_real']]
    antes=original.fecha.le(fecha)
    pd.testing.assert_frame_equal(original.loc[antes,variables],alternativo.loc[antes,variables])
    assert not original.loc[~antes,variables].equals(alternativo.loc[~antes,variables])
    # Contraste independiente del historial de cinco partidos en una muestra fija.
    muestra=original.sample(60,random_state=42)
    for p in muestra.itertuples(index=False):
        for equipo,sufijo in [(p.equipo_local,'local'),(p.equipo_visitante,'visitante')]:
            previos=partidos[(partidos.Date<p.fecha)&((partidos.HomeTeam==equipo)|(partidos.AwayTeam==equipo))].tail(5)
            assert getattr(p,'partidos_previos_'+sufijo)==len(previos)
            if len(previos):
                gf=np.where(previos.HomeTeam.eq(equipo),previos.FTHG,previos.FTAG)
                gc=np.where(previos.HomeTeam.eq(equipo),previos.FTAG,previos.FTHG)
                puntos=np.where(gf>gc,3,np.where(gf==gc,1,0))
                assert np.isclose(getattr(p,'forma_'+sufijo),puntos.mean())
                assert np.isclose(getattr(p,'goles_favor_'+sufijo),gf.mean())
    return 'Cambiar los resultados de una fecha y del futuro no modifica sus predictores previos; 60 historiales contrastados.'

def probar_particiones():
    P=R/'data/processed/prepartido'
    train,val,test=[pd.read_csv(P/(s+'.csv')) for s in ['entrenamiento','validacion','prueba']]
    variables=pd.read_csv(P/'variables_predictoras.csv').variable.tolist()
    assert [len(d) for d in [train,val,test]]==[8360,760,1140]
    assert train.fecha.max()<val.fecha.min() and val.fecha.max()<test.fecha.min()
    assert not set(variables)&{'FTHG','FTAG','FTR','resultado_codigo','resultado_real','fecha','equipo_local','equipo_visitante'}
    completo=pd.read_csv(P/'partidos_preparados.csv')
    mediana=completo[completo.temporada<'2021/2022'][variables].median()
    guardada=pd.read_csv(P/'medianas_entrenamiento.csv',index_col=0).iloc[:,0]
    np.testing.assert_allclose(mediana,guardada,rtol=1e-10)
    for d in [train,val,test]:
        assert np.isfinite(d[variables].to_numpy()).all()
        assert not d.duplicated(['fecha','equipo_local','equipo_visitante']).any()
        ids=['fecha','equipo_local','equipo_visitante']
        esperado=d[ids].merge(completo[ids+variables],on=ids,validate='one_to_one')[variables].fillna(mediana)
        np.testing.assert_allclose(d[variables],esperado,rtol=1e-10,atol=1e-10)
    return test

def probar_metricas(test,raw):
    M=R/'results/prepartido'
    for nombre in ['regresion_logistica','arbol_decision']:
        pred=pd.read_csv(M/(nombre+'_predicciones.csv'))
        pd.testing.assert_frame_equal(pred[['fecha','equipo_local','equipo_visitante','resultado_real']],test[['fecha','equipo_local','equipo_visitante','resultado_real']])
        metricas=pd.read_csv(M/(nombre+'_metricas.csv'),index_col=0)
        assert np.isclose(accuracy_score(pred.resultado_real,pred.prediccion),metricas.loc['Ajustado','Accuracy'])
        assert np.isclose(f1_score(pred.resultado_real,pred.prediccion,average='macro'),metricas.loc['Ajustado','F1'])
        assert np.isclose(precision_score(pred.resultado_real,pred.prediccion,average='macro',zero_division=0),metricas.loc['Ajustado','Precision'])
        assert np.isclose(recall_score(pred.resultado_real,pred.prediccion,average='macro',zero_division=0),metricas.loc['Ajustado','Recall'])
        ranking=pd.read_csv(M/(nombre+'_validacion.csv'))
        assert ranking.Accuracy.iloc[0]==ranking.Accuracy.max()
    raw=raw.rename(columns={'Date':'fecha','HomeTeam':'equipo_local','AwayTeam':'equipo_visitante'})
    raw.fecha=pd.to_datetime(raw.fecha).dt.strftime('%Y-%m-%d')
    for nombre in ['arbol_regresion','regresion_lineal']:
        pred=pd.read_csv(M/(nombre+'_predicciones.csv'))
        assert len(pred)==1140
        unido=pred.merge(raw,on=['fecha','equipo_local','equipo_visitante'],validate='one_to_one')
        np.testing.assert_allclose(unido.goles_reales,unido.FTHG+unido.FTAG)
        met=pd.read_csv(M/(nombre+'_metricas.csv'),index_col=0)
        for columna,func in [('MSE',mean_squared_error),('MAE',mean_absolute_error),('R2',r2_score)]:
            assert np.isclose(func(pred.goles_reales,pred.prediccion),met.loc['Modelo',columna])
    agrupado=pd.read_csv(M/'kmeans_partidos.csv')
    resumen=json.loads((M/'kmeans_resumen.json').read_text())
    tabla=pd.read_csv(M/'kmeans_metricas.csv')
    assert len(agrupado)==10260 and agrupado.cluster.nunique()==resumen['K']
    assert resumen['K']==int(tabla.loc[tabla.Silueta.idxmax(),'K'])
    assert -1<=resumen['silueta_entrenamiento']<=1

def probar_notebooks():
    archivos=sorted((R/'notebooks').glob('0[1-8]*.ipynb'))
    assert len(archivos)==8
    for p in archivos:
        b=nbformat.read(p,4);nbformat.validate(b)
        codigos=[c for c in b.cells if c.cell_type=='code' and c.source.strip()]
        assert all(c.execution_count is not None for c in codigos),p.name
        assert not any(o.output_type=='error' for c in codigos for o in c.outputs),p.name
        if not p.name.startswith(('01','03')):
            assert any('image/png' in o.get('data',{}) for c in codigos for o in c.outputs),p.name
    assert len(json.loads((R/'results/auditorias/ejecucion.json').read_text()))==8

if __name__=='__main__':
    resultados=[]
    raw=probar_datos();resultados.append('Dataset y origen: OK')
    resultados.append(probar_historial(raw));print(resultados[-1],flush=True)
    test=probar_particiones();resultados.append('Separación temporal e imputación: OK')
    probar_metricas(test,raw);resultados.append('Métricas recalculadas desde predicciones: OK')
    probar_notebooks();resultados.append('Ocho notebooks ejecutados y gráficos guardados: OK')
    (R/'results/auditorias/pruebas.json').write_text(json.dumps({'estado':'OK','comprobaciones':resultados},ensure_ascii=False,indent=2))
    print('\n'.join(resultados),flush=True)
