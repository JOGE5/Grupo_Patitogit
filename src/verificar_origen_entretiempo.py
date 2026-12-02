"""Contrasta también HTHG, HTAG y HTR sin modificar el CSV original."""
from pathlib import Path
from datetime import datetime, timezone
from io import StringIO
import hashlib,json,csv
import pandas as pd
import requests
from auditoria import validar_dataset
R=Path(__file__).resolve().parents[1]
local=pd.read_csv(R/'data/raw/premier_league.csv',low_memory=False)
local.Date=pd.to_datetime(local.Date)
validar_dataset(local)
registros=[]
for anio in range(1999,2026):
    url=f'https://www.football-data.co.uk/mmz4281/{anio%100:02d}{(anio+1)%100:02d}/E0.csv'
    respuesta=requests.get(url,timeout=45); respuesta.raise_for_status()
    filas=csv.reader(StringIO(respuesta.content.decode('latin1')))
    encabezado=next(filas)
    remoto=pd.DataFrame([(f+[None]*len(encabezado))[:len(encabezado)] for f in filas if any(x.strip() for x in f)],columns=encabezado)
    remoto=remoto.loc[:,~remoto.columns.duplicated()]
    for c in ['FTHG','FTAG','HTHG','HTAG']:
        remoto[c]=pd.to_numeric(remoto[c],errors='coerce')
    remoto=remoto.replace(r'^\s*$',float('nan'),regex=True)
    remoto=remoto.dropna(subset=['Date','HomeTeam','AwayTeam','FTHG','FTAG','FTR']).copy()
    remoto.Date=pd.to_datetime(remoto.Date,dayfirst=True,format='mixed')
    cols=['Date','HomeTeam','AwayTeam','FTHG','FTAG','FTR','HTHG','HTAG','HTR']
    a=local[local.temporada==f'{anio}/{anio+1}'][cols].sort_values(cols[:3]).reset_index(drop=True)
    b=remoto[cols].sort_values(cols[:3]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b,check_dtype=False)
    registros.append({'temporada':f'{anio}/{anio+1}','partidos':len(a),'coincide':True,'url':url,'sha256_fuente':hashlib.sha256(respuesta.content).hexdigest()})
    print(anio,'380 marcadores finales y parciales coinciden',flush=True)
pd.DataFrame(registros).to_csv(R/'results/entretiempo/verificacion_origen.csv',index=False)
(R/'results/entretiempo/origen.json').write_text(json.dumps({**validar_dataset(local),'fecha_utc':datetime.now(timezone.utc).isoformat(),'sha256':hashlib.sha256((R/'data/raw/premier_league.csv').read_bytes()).hexdigest(),'origen_verificado':True,'alcance':'fecha, equipos, goles y resultados FINALES y AL ENTRETIEMPO; no se certifican todas las columnas opcionales'},indent=2))
