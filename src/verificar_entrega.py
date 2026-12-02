"""Verificar integridad de la migración, ejecución completa y resultados reales."""
from pathlib import Path
import json,hashlib,ast,subprocess,sys
import nbformat
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verificar():
    m=json.loads((ROOT/'docs/migracion_archivos.json').read_text())
    archivos=m['archivos'];cambiados=[];intactos=0
    originales=subprocess.run(['git','ls-tree','-r','--name-only','origin/premier-league'],cwd=ROOT,check=True,capture_output=True,text=True).stdout.splitlines()
    assert {p for p in originales if not p.startswith('.venv/') and p!='.gitignore'}=={f['origen'] for f in archivos}
    for f in archivos:
        p=ROOT/f['destino'];assert p.is_file(),str(p)
        if sha(p)==f['sha256_original']:intactos+=1
        else:cambiados.append(f['destino'])
        if any(f['destino'].startswith(d) for d in ['docs/archivo_original/','docs/historico/resultados_anteriores/','data/']):
            assert sha(p)==f['sha256_original'],f['destino']
    proof=json.loads((ROOT/'docs/migracion/cache.json').read_text())
    for nombre,h in proof['modulos'].items():
        assert sha(ROOT/'src'/nombre)==h['sha_actual']
        assert sha(ROOT/'docs/migracion/codigo_original'/nombre)==h['sha_original']
    raw=ROOT/'data/raw/premier_league.csv'
    assert sha(raw)=='f042042720b058864bd551c75efc7234618110cf6382d186e87617b96495b8f5'
    d=pd.read_csv(raw,low_memory=False);assert len(d)==10260 and d.temporada.nunique()==27
    assert d.groupby('temporada').size().eq(380).all()
    assert not d.duplicated(['Date','HomeTeam','AwayTeam']).any()
    origen=pd.read_csv(ROOT/'results/entretiempo/verificacion_origen.csv')
    assert len(origen)==27 and origen.coincide.all() and origen.partidos.sum()==10260
    for fam in ['mejora','entretiempo']:
        assert len(pd.read_csv(ROOT/f'data/processed/{fam}/caracteristicas.csv'))==10260
        assert json.loads((ROOT/f'results/{fam}/pruebas.json').read_text())['estado']=='OK'
    assert json.loads((ROOT/'results/auditorias/pruebas.json').read_text())['estado']=='OK'
    registros=json.loads((ROOT/'results/auditorias/ejecucion_final.json').read_text())
    notebooks=sorted((ROOT/'notebooks').glob('*.ipynb'))
    assert len(registros)==len(notebooks)==14
    assert [int(p.name[:2]) for p in notebooks]==list(range(1,15))
    assert all(r['errores']==0 and '.venv/bin/python' in r['python'] for r in registros)
    figuras=[]
    for p in notebooks:
        b=nbformat.read(p,4);nbformat.validate(b)
        cod=[c for c in b.cells if c.cell_type=='code' and c.source.strip()]
        assert all(c.execution_count is not None for c in cod),p.name
        assert not any(o.output_type=='error' for c in cod for o in c.outputs),p.name
        n=sum('image/png' in o.get('data',{}) for c in cod for o in c.outputs)
        assert n>0 or p.name.startswith('01'),p.name
        pngs=list((ROOT/'results/graficos'/p.stem).glob('*.png'))
        assert len(pngs)==n,(p.name,n,len(pngs))
        assert all(f.read_bytes().startswith(b'\x89PNG\r\n\x1a\n') for f in pngs)
        figuras.extend(pngs)
    # Previous metric files are unchanged numerically; compare against the preserved development branch.
    comparados=[]
    for f in archivos:
        nuevo=ROOT/f['destino']
        if f['origen'].startswith('PremierLeague/datos/') and nuevo.suffix=='.csv' and any(w in nuevo.name for w in ['metricas','prueba.csv','comparacion.csv','predicciones.csv','referencias.csv']):
            previo=subprocess.run(['git','show',f"origin/premier-league:{f['origen']}"],cwd=ROOT,check=True,capture_output=True).stdout
            from io import BytesIO
            a=pd.read_csv(BytesIO(previo));b=pd.read_csv(nuevo)
            pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1e-5,atol=1e-7)
            comparados.append(f['destino'])
    resumen=json.loads((ROOT/'results/entretiempo/resumen.json').read_text())
    ep=pd.read_csv(ROOT/'results/entretiempo/ensamble_predicciones.csv')
    assert len(ep)==1140
    assert np.isclose(accuracy_score(ep.resultado_real,ep.prediccion),resumen['accuracy_prueba'])
    assert np.isclose(resumen['accuracy_prueba'],714/1140)
    assert np.isclose(resumen['maximo_descriptivo_prueba'],717/1140)
    for f in (ROOT/'src').glob('*.py'):ast.parse(f.read_text())
    tracked=subprocess.run(['git','ls-files','.venv'],cwd=ROOT,check=True,capture_output=True,text=True).stdout
    assert not tracked
    assert (ROOT/'.venv/bin/python').exists()
    assert not subprocess.run(['git','ls-files','--others','--exclude-standard','.venv'],cwd=ROOT,check=True,capture_output=True,text=True).stdout
    informe={'estado':'OK','partidos':10260,'temporadas':27,'notebooks_ejecutados':14,'graficos_png':len(figuras),
        'archivos_trasladados':len(archivos),'archivos_intactos':intactos,'archivos_actualizados':cambiados,
        'csv_metricas_y_predicciones_comparados':comparados,'accuracy_entretiempo':resumen['accuracy_prueba'],
        'maximo_descriptivo':resumen['maximo_descriptivo_prueba'],'sha256_csv':sha(raw),
        'controles':['datasets, archivo original e históricos conservados byte por byte','sin pérdida de partidos','14 notebooks sin errores y gráficos exportados',
                    'métricas y predicciones coinciden con desarrollo previo','entorno local conservado y excluido del índice']}
    (ROOT/'results/auditorias/entrega_final.json').write_text(json.dumps(informe,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in informe.items() if k not in ['archivos_actualizados','csv_metricas_y_predicciones_comparados']},ensure_ascii=False,indent=2))
if __name__=='__main__':verificar()
