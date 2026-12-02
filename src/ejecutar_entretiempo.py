"""Ejecutar únicamente 09–14 con .venv y guardar todas las salidas."""
from pathlib import Path
import os,sys,json,time,argparse
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
os.environ['MPLBACKEND']='module://matplotlib_inline.backend_inline'
os.environ['IPYTHONDIR']='/tmp/premier-ht-ipython';os.environ['JUPYTER_RUNTIME_DIR']='/tmp/premier-ht-jupyter'
import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager
R=Path(__file__).resolve().parents[1];S=R/'results/entretiempo';S.mkdir(exist_ok=True)
parser=argparse.ArgumentParser();parser.add_argument('--desde',type=int,default=9,choices=range(9,15));args=parser.parse_args()
p=S/'ejecucion.json'
registros=[r for r in json.loads(p.read_text()) if int(r['notebook'][:2])<args.desde] if args.desde>9 and p.exists() else []
for i in range(args.desde,15):
    archivo=next((R/'notebooks').glob(f'{i:02d}_*.ipynb'));print('Ejecutando',archivo.name,flush=True)
    b=nbformat.read(archivo,4);km=AsyncKernelManager(kernel_name='python3')
    km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    inicio=time.time()
    try:NotebookClient(b,timeout=2400,startup_timeout=90,resources={'metadata':{'path':str(R)}},km=km).execute(cleanup_kc=True)
    finally:nbformat.write(b,archivo)
    registros.append({'notebook':archivo.name,'segundos':round(time.time()-inicio,2),'errores':0,'python':sys.executable,'momento':'entretiempo'})
    p.write_text(json.dumps(registros,indent=2));print('OK',archivo.name,flush=True)
