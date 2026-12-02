"""Ejecutar 01–14 en orden con el mismo Python y guardar salidas y gráficos."""
from pathlib import Path
import os,sys,json,time,subprocess,base64,argparse
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MPLBACKEND']='module://matplotlib_inline.backend_inline'
os.environ['IPYTHONDIR']='/tmp/patitogit-ipython'
os.environ['JUPYTER_RUNTIME_DIR']='/tmp/patitogit-jupyter'
import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager
ROOT=Path(__file__).resolve().parents[1]

def ejecutar(desde=1):
    registro=ROOT/'results/auditorias/ejecucion_final.json'
    registros=[r for r in json.loads(registro.read_text()) if int(r['notebook'][:2])<desde] if desde>1 else []
    figuras=[str(p.relative_to(ROOT)) for p in sorted((ROOT/'results/graficos').rglob('*.png')) if int(p.parent.name[:2])<desde] if desde>1 else []
    for i in range(desde,15):
        p=next((ROOT/'notebooks').glob(f'{i:02d}_*.ipynb'))
        print('EJECUTANDO',p.name,flush=True)
        b=nbformat.read(p,4);km=AsyncKernelManager(kernel_name='python3')
        km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
        inicio=time.time()
        try:
            NotebookClient(b,timeout=3600,startup_timeout=90,
                resources={'metadata':{'path':str(ROOT/'notebooks')}},km=km).execute(cleanup_kc=True)
        finally:
            nbformat.write(b,p)
        for ci,c in enumerate(b.cells):
            if c.cell_type!='code':continue
            for oi,o in enumerate(c.outputs):
                if 'image/png' in o.get('data',{}):
                    destino=ROOT/'results/graficos'/p.stem/f'celda_{ci:02d}_{oi:02d}.png'
                    destino.parent.mkdir(parents=True,exist_ok=True)
                    destino.write_bytes(base64.b64decode(o.data['image/png']))
                    figuras.append(str(destino.relative_to(ROOT)))
        registros.append({'notebook':p.name,'segundos':round(time.time()-inicio,2),'errores':0,'python':sys.executable})
        (ROOT/'results/auditorias/ejecucion_final.json').write_text(json.dumps(registros,indent=2))
        if i<=8:
            (ROOT/'results/auditorias/ejecucion.json').write_text(json.dumps(registros,indent=2))
        else:
            (ROOT/'results/entretiempo/ejecucion.json').write_text(json.dumps(registros[8:],indent=2))
        print('OK',p.name,flush=True)
        if i==3:
            subprocess.run([sys.executable,str(ROOT/'src/pruebas_mejora.py'),'--caracteristicas'],cwd=ROOT,check=True)
        if i==8:
            for script in ['pruebas.py','pruebas_mejora.py']:
                subprocess.run([sys.executable,str(ROOT/'src'/script)]+(['--resultados'] if script=='pruebas_mejora.py' else []),cwd=ROOT,check=True)
    (ROOT/'results/auditorias/graficos.json').write_text(json.dumps(figuras,indent=2))
    subprocess.run([sys.executable,str(ROOT/'src/pruebas_entretiempo.py')],cwd=ROOT,check=True)
    print('14 notebooks ejecutados; gráficos exportados:',len(figuras),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--desde',type=int,choices=range(1,15),default=1)
    ejecutar(parser.parse_args().desde)
