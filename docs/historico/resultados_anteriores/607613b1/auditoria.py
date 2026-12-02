"""Validación estricta de los partidos; no imputa ni crea resultados."""
import pandas as pd
import numpy as np

def validar_dataset(d):
    esenciales=['Date','temporada','HomeTeam','AwayTeam','FTHG','FTAG','FTR','resultado_real']
    assert len(d)==10260
    assert not d[esenciales].isna().any().any()
    assert not d.duplicated(['Date','HomeTeam','AwayTeam']).any()
    assert (d.HomeTeam != d.AwayTeam).all()
    g=d[['FTHG','FTAG']].to_numpy(dtype=float)
    assert np.isfinite(g).all() and (g>=0).all() and (g==np.floor(g)).all()
    esperado=np.select([d.FTHG>d.FTAG,d.FTHG<d.FTAG],['H','A'],default='D')
    assert (d.FTR==esperado).all()
    assert (d.resultado_real==d.FTR.map({'H':'Victoria local','A':'Victoria visitante','D':'Empate'})).all()
    assert set(d.temporada)=={f'{y}/{y+1}' for y in range(1999,2026)}
    for temporada,t in d.groupby('temporada'):
        y=int(temporada[:4]); fechas=pd.to_datetime(t.Date)
        fin='2020-07-31' if y==2019 else f'{y+1}-06-30'
        assert fechas.between(f'{y}-07-01',fin).all()
        assert len(t)==380 and len(set(t.HomeTeam)|set(t.AwayTeam))==20
        assert not t.duplicated(['HomeTeam','AwayTeam']).any()
        assert t.HomeTeam.value_counts().eq(19).all() and t.AwayTeam.value_counts().eq(19).all()
    return {'partidos':len(d),'temporadas':27,'duplicados':0,'marcadores_inconsistentes':0}
