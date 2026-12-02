"""Ejecuta 01–08 con el intérprete activo de .venv y conserva gráficos."""
from pathlib import Path
import os,sys,json,time
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MPLBACKEND']='module://matplotlib_inline.backend_inline'
os.environ['IPYTHONDIR']='/tmp/premier-ipython'
os.environ['JUPYTER_RUNTIME_DIR']='/tmp/premier-jupyter'
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
R=Path(__file__).resolve().parent
registros=[]
for p in sorted(R.glob('0[1-8]*.ipynb')):
    print('Ejecutando',p.name,flush=True)
    b=nbformat.read(p,4)
    km=KernelManager(kernel_name='python3')
    km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    inicio=time.time()
    try:
        NotebookClient(b,timeout=900,startup_timeout=60,resources={'metadata':{'path':str(R)}},km=km).execute(cleanup_kc=True)
    finally:
        nbformat.write(b,p)
    registros.append({'notebook':p.name,'segundos':round(time.time()-inicio,2),'errores':0,'python':sys.executable})
    (R/'datos/ejecucion.json').write_text(json.dumps(registros,indent=2))
    print('OK',p.name,flush=True)
