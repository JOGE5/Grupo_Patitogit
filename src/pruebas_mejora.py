"""Comprueba respaldo, cuotas, causalidad temporal, rankings y métricas reales."""
from pathlib import Path
import hashlib,json,sys,ast
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss,accuracy_score,precision_score,recall_score,f1_score
from mejora_clasificacion import (D,S,R,CLASES,PRIORIDAD,construir_historial,auditar_cuotas,metricas,decidir)

def respaldo():
    A=R/'docs/historico/resultados_anteriores/607613b1'
    m=json.loads((A/'MANIFIESTO.json').read_text())
    for nombre,h in m['archivos'].items():assert hashlib.sha256((A/nombre).read_bytes()).hexdigest()==h,nombre
    assert hashlib.sha256((R/'data/raw/premier_league.csv').read_bytes()).hexdigest()==m['sha256_csv']
    assert json.loads((S/'protocolo.json').read_text())['sha256_datos']==m['sha256_csv']

def cuotas(raw):
    p,fuente,_=auditar_cuotas(raw,guardar=False)
    disponibles=p.mercado_faltante.eq(0)
    np.testing.assert_allclose(p.loc[disponibles,['mercado_p_H','mercado_p_D','mercado_p_A']].sum(axis=1),1,atol=1e-12)
    assert set(fuente.unique())<=set(PRIORIDAD+['Sin cuota'])
    assert p.loc[~disponibles,['mercado_p_H','mercado_p_D','mercado_p_A']].isna().all().all()
    for i in p[disponibles].sample(60,random_state=42).index:
        q=raw.loc[i,[fuente[i]+c for c in 'HDA']].to_numpy(dtype=float)
        esperado=(1/q)/(1/q).sum()
        np.testing.assert_allclose(p.loc[i,['mercado_p_H','mercado_p_D','mercado_p_A']].to_numpy(dtype=float),esperado)
    guardado=pd.read_csv(D/'probabilidades_cuotas.csv')
    assert len(guardado)==10260
    np.testing.assert_allclose(guardado[p.columns],p,rtol=1e-10,atol=1e-10,equal_nan=True)

def causalidad(raw):
    original=construir_historial(raw)
    cambiado=raw.copy()
    fecha=pd.to_datetime(raw.Date).sort_values().iloc[len(raw)//2]
    futuro=pd.to_datetime(cambiado.Date).ge(fecha)
    cambiado.loc[futuro,['FTHG','FTAG','HS','AS','HST','AST']]=[7,0,25,5,10,2]
    cambiado.loc[futuro,'resultado_real']='Victoria local'
    nuevo=construir_historial(cambiado)
    numericas=[c for c in original if c not in ['fecha','temporada','equipo_local','equipo_visitante','resultado_real']]
    pasado=original.fecha.le(fecha)
    pd.testing.assert_frame_equal(original.loc[pasado,numericas],nuevo.loc[pasado,numericas])
    assert not original.loc[~pasado,numericas].equals(nuevo.loc[~pasado,numericas])
    real=raw.copy();real.Date=pd.to_datetime(real.Date)
    for p in original.sample(40,random_state=42).itertuples(index=False):
        anteriores=real[real.Date<p.fecha]
        temporada=anteriores[anteriores.temporada.eq(p.temporada)]
        participantes=set(real[real.temporada.eq(p.temporada)].HomeTeam)|set(real[real.temporada.eq(p.temporada)].AwayTeam)
        tabla={t:[0,0,0] for t in participantes}
        for q in temporada.itertuples(index=False):
            for equipo,gf,gc in [(q.HomeTeam,q.FTHG,q.FTAG),(q.AwayTeam,q.FTAG,q.FTHG)]:
                v=tabla[equipo];v[0]+=3 if gf>gc else (1 if gf==gc else 0);v[1]+=gf-gc;v[2]+=gf
        for equipo,lado in [(p.equipo_local,'local'),(p.equipo_visitante,'visitante')]:
            esperado=1+sum(tuple(v)>tuple(tabla[equipo]) for v in tabla.values())
            assert getattr(p,'posicion_'+lado)==esperado
            h=anteriores[anteriores.HomeTeam.eq(equipo)|anteriores.AwayTeam.eq(equipo)].sort_values('Date')
            if len(h):assert getattr(p,'descanso_'+lado)==(p.fecha-h.Date.max()).days
            for w in [3,5,10]:
                prev=h.tail(w)
                assert getattr(p,f'previos_{w}_{lado}')==len(prev)
                if not len(prev):continue
                gf=np.where(prev.HomeTeam.eq(equipo),prev.FTHG,prev.FTAG)
                gc=np.where(prev.HomeTeam.eq(equipo),prev.FTAG,prev.FTHG)
                puntos=np.where(gf>gc,3,np.where(gf==gc,1,0))
                assert np.isclose(getattr(p,f'puntos_{w}_{lado}'),puntos.mean())
                tiros=np.where(prev.HomeTeam.eq(equipo),prev.HS,prev.AS)
                finitos=np.isfinite(tiros)&(tiros>=0)
                if finitos.any():assert np.isclose(getattr(p,f'tiros_{w}_{lado}'),tiros[finitos].mean())
    guardado=pd.read_csv(D/'caracteristicas.csv',parse_dates=['fecha'])
    np.testing.assert_allclose(guardado[numericas],original[numericas],rtol=1e-10,atol=1e-10,equal_nan=True)

def resultados():
    d=pd.read_csv(D/'caracteristicas.csv');test=d[d.temporada>='2023/2024'].reset_index(drop=True)
    assert len(d)==10260 and len(test)==1140 and len(d[d.temporada<'2023/2024'])==9120
    assert not d.duplicated(['fecha','equipo_local','equipo_visitante']).any()
    for familia in ['logistica','arbol']:
        bloqueo=json.loads((S/f'{familia}_bloqueo.json').read_text())
        assert bloqueo['sha256_seleccion']==hashlib.sha256((S/f'{familia}_seleccion.json').read_bytes()).hexdigest()
        cv=pd.read_csv(S/f'{familia}_validacion.csv',float_precision='round_trip');folds=pd.read_csv(S/f'{familia}_folds.csv')
        assert folds.fecha_max_entrenamiento.lt(folds.fecha_min_validacion).all()
        assert folds.fecha_max_validacion.lt('2023-08-01').all() and folds.n_validacion.eq(380).all()
        assert len(folds)==len(cv)*4
        eleccion=json.loads((S/f'{familia}_seleccion.json').read_text())
        for e in eleccion:
            orden=['accuracy','F1_macro'] if e['politica']=='accuracy' else ['F1_macro','accuracy']
            mejor=cv[cv.conjunto.eq(e['conjunto'])].sort_values(orden,ascending=False,kind='stable').iloc[0]
            assert np.isclose(e[orden[0]],mejor[orden[0]])
            assert e['parametros']==mejor.parametros and e['peso_empate']==mejor.peso_empate
        pred=pd.read_csv(S/f'{familia}_predicciones.csv',float_precision='round_trip');medidas=pd.read_csv(S/f'{familia}_prueba.csv',float_precision='round_trip')
        assert len(pred)==1140*16 and len(medidas)==16
        for e in eleccion:
            identidad=e['conjunto']+'__'+e['politica']
            p=pred[pred.modelo.eq(identidad)].reset_index(drop=True)
            assert len(p)==1140
            for c in ['fecha','equipo_local','equipo_visitante','resultado_real']:assert p[c].equals(test[c])
            probabilidades=p[['prob_H','prob_D','prob_A']].to_numpy()
            np.testing.assert_allclose(probabilidades.sum(axis=1),1,atol=1e-10)
            assert np.isfinite(probabilidades).all() and (probabilidades>=0).all()
            assert (decidir(probabilidades,e['peso_empate'])==p.prediccion).all()
            esperadas=metricas(p.resultado_real,p.prediccion)
            assert np.isclose(esperadas['accuracy'],accuracy_score(p.resultado_real,p.prediccion))
            for clave,func in [('precision_macro',precision_score),('recall_macro',recall_score),('F1_macro',f1_score)]:
                assert np.isclose(esperadas[clave],func(p.resultado_real,p.prediccion,average='macro',zero_division=0))
            fila=medidas[medidas.modelo.eq(identidad)].iloc[0]
            for k,v in esperadas.items():assert np.isclose(fila[k],v),k
            perdida=log_loss(p.resultado_real,probabilidades[:,[CLASES.index(c) for c in sorted(CLASES)]],labels=sorted(CLASES))
            assert np.isclose(fila.log_loss,perdida)
    referencia=pd.read_csv(S/'baseline_mercado_predicciones.csv')
    assert len(referencia)==1140 and referencia.resultado_real.equals(test.resultado_real)
    assert set(referencia.prediccion)<=set(CLASES)
    referencia_metricas=json.loads((S/'baseline_mercado.json').read_text())
    assert np.isclose(referencia_metricas['accuracy'],accuracy_score(referencia.resultado_real,referencia.prediccion))
    esperado=np.array(CLASES)[test[['mercado_p_H','mercado_p_D','mercado_p_A']].to_numpy().argmax(axis=1)]
    assert (referencia.prediccion.to_numpy()==esperado).all()
    try:
        metricas(['Victoria local'],['Victoria visit'])
    except ValueError:pass
    else:raise AssertionError('No se permiten etiquetas truncadas ni filas omitidas')
    conjuntos=json.loads((D/'conjuntos.json').read_text())
    for nombre,cols in conjuntos.items():
        assert not set(cols)&{'resultado_real','FTHG','FTAG','FTR','HS','AS','HST','AST'}
        if nombre not in ['Solo_cuotas','Historial_5_cuotas','Multiventana_cuotas']:assert not any(c.startswith('mercado_') for c in cols)

if __name__=='__main__':
    modo=sys.argv[1] if len(sys.argv)>1 else 'todo'
    archivos=[R/'data/raw/premier_league.csv',D/'caracteristicas.csv']
    huellas={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in archivos}
    arbol=ast.parse((R/'src/mejora_clasificacion.py').read_text())
    funciones=[n for n in arbol.body if isinstance(n,ast.FunctionDef) and n.name in ['auditar_cuotas','construir_historial','preparar_mejora']]
    huellas['funciones_caracteristicas']=hashlib.sha256(ast.dump(ast.Module(body=funciones,type_ignores=[])).encode()).hexdigest()
    if modo!='--resultados':
        respaldo();print('Respaldo anterior y CSV intactos: OK',flush=True)
        raw=pd.read_csv(R/'data/raw/premier_league.csv',low_memory=False)
        cuotas(raw);print('Cuotas, fuentes permitidas y probabilidades normalizadas: OK',flush=True)
        causalidad(raw);print('Sin fuga temporal; posiciones, descanso y ventanas contrastados: OK',flush=True)
        (S/'pruebas_caracteristicas.json').write_text(json.dumps({'estado':'OK','huellas':huellas},indent=2))
    else:
        previo=json.loads((S/'pruebas_caracteristicas.json').read_text())
        assert previo['estado']=='OK' and previo['huellas']==huellas
        respaldo()
    if modo=='--caracteristicas':sys.exit(0)
    resultados();print('Selección temporal congelada y métricas recalculadas: OK',flush=True)
    (S/'pruebas.json').write_text(json.dumps({'estado':'OK','comprobaciones':['respaldo y dataset intactos','normalización y cobertura de cuotas','perturbación de resultados y tiros futuros sin modificar predictores previos','40 posiciones, descansos y ventanas contrastados independientemente','selección de hiperparámetros por cuatro cortes temporales','métricas y decisiones recalculadas para 32 modelos finales sin descartar partidos']},ensure_ascii=False,indent=2))
