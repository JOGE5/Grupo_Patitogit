"""Generar el README de entrega leyendo exclusivamente resultados guardados."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def generar():
    r=json.loads((ROOT/'results/entretiempo/resumen.json').read_text())
    seleccion=pd.DataFrame(json.loads((ROOT/'results/entretiempo/seleccion.json').read_text()))
    prueba=pd.read_csv(ROOT/'results/entretiempo/comparacion.csv')
    filas=[]
    for familia,b in seleccion.groupby('familia',sort=False):
        elegido=b.sort_values(['accuracy','F1_macro'],ascending=False,kind='stable').iloc[0]
        m=prueba[prueba.familia.eq(familia)&prueba.conjunto.eq(elegido.conjunto)].iloc[0]
        filas.append(f'| {familia} | {elegido.conjunto} | {elegido.accuracy:.2%} | {m.accuracy:.2%} | {m.recall_empate:.2%} |')
    regresiones=[]
    for nombre in ['arbol_regresion','regresion_lineal']:
        m=pd.read_csv(ROOT/f'results/prepartido/{nombre}_metricas.csv',index_col=0).loc['Modelo']
        regresiones.append(f'| {nombre} | {m.MSE:.4f} | {m.MAE:.4f} | {m.R2:.4f} |')
    k=json.loads((ROOT/'results/prepartido/kmeans_resumen.json').read_text())
    notebooks='\n'.join(f'- [{p.name}](notebooks/{p.name})' for p in sorted((ROOT/'notebooks').glob('*.ipynb')))
    texto=f'''# Premier League — entrega final de Minería de Datos

Proyecto basado en `premier-league`, con **10.260 partidos reales**, 27 temporadas (1999/2000–2025/2026), sin descartar encuentros por dificultad ni inventar resultados. Fuente: [Football-Data UK](https://www.football-data.co.uk/englandm.php). El CSV original se conserva sin cambios; se verificaron contra las 27 fuentes fecha, equipos, goles y resultados finales y al descanso. Esto no certifica todas las columnas opcionales del proveedor.

## Resultados reales

Antes del partido, el modelo elegido por validación temporal obtuvo **54,47%** de accuracy; la entrega anterior de **52,28%** permanece respaldada. Al entretiempo se conocen HTHG, HTAG, HTR y la diferencia de goles: es una tarea con más información disponible.

| Modelo al entretiempo | Variables elegidas por CV | Accuracy CV | Accuracy prueba | Recall de empates |
| --- | --- | --- | --- | --- |
{chr(10).join(filas)}

El ensamble seleccionado mediante validación temporal obtuvo **{r['accuracy_prueba']:.2%}** en los mismos **1.140 partidos** de prueba. El máximo descriptivo entre finalistas fue **{r['maximo_descriptivo_prueba']:.2%}**; no se usa para elegir el modelo. **No se alcanzó el 80%.** El 65% tampoco se obtuvo en la evaluación final. El conjunto de prueba ya había sido observado en entregas previas: estos resultados son retrospectivos y requieren confirmación con partidos futuros.

La búsqueda utiliza cuatro cortes temporales expansivos (2019/2020–2022/2023); entrenamiento final: 9.120 partidos, prueba: 2023/2024–2025/2026. No se ajustan parámetros con la prueba. Historial, forma de 3/5/10 partidos, ELO, posiciones, tiros y descanso utilizan únicamente encuentros anteriores. Las imputaciones y escaladores se ajustan con entrenamiento. Las estadísticas finales del partido actual no entran en la predicción al descanso. La hora exacta de cada cuota no está registrada; se usan campos clasificados como previos por el proveedor, excluyendo cierre.

Los notebooks 06–07 predicen goles totales antes del partido:

| Regresión | MSE prueba | MAE prueba | R² prueba |
| --- | --- | --- | --- |
{chr(10).join(regresiones)}

Los R² negativos indican limitaciones reales, que se conservan. K-Means seleccionó **K={k['K']}**, silueta de entrenamiento **{k['silueta_entrenamiento']:.4f}** y de prueba **{k['silueta_prueba']:.4f}**; es agrupamiento exploratorio, no accuracy de clasificación.

## Estructura

```text
data/
  raw/premier_league.csv       # dataset original inalterado
  processed/prepartido/        # particiones y variables del protocolo inicial
  processed/mejora/            # historial previo y probabilidades de cuotas
  processed/entretiempo/       # características conocidas al descanso
notebooks/                    # 01–14, ejecutados y con gráficos incrustados
src/                          # preparación, modelos, ejecución y pruebas
results/
  auditorias/                 # origen, ejecución y comprobaciones
  eda/                        # análisis exploratorio
  prepartido/                 # regresiones, K-Means y resultados iniciales
  mejora/                     # validación y predicciones antes del partido
  entretiempo/                # métricas, predicciones, OOF y modelos joblib
  graficos/                   # PNG extraídos de los notebooks ejecutados
docs/
  archivo_original/           # proyecto de clase completo, conservado como archivo
  historico/                  # informes y respaldos anteriores inalterados
  migracion/                  # evidencia de equivalencia de código y caché
README.md
requirements.txt
.gitignore
```

Los datasets del proyecto anterior permanecen junto a su código en `docs/archivo_original/Data/`, para preservar el archivo completo. Sus notebooks son referencias de clase, no parte de la secuencia activa 01–14.

## Ejecución reproducible

Desde la raíz del repositorio, con Python 3.12:

```bash
# Solo si todavía no existe el entorno local:
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/ejecutar_todo.py
.venv/bin/python src/verificar_entrega.py
.venv/bin/python src/generar_readme.py
```

En esta entrega se utilizó el `.venv` existente. No se versiona el entorno; `requirements.txt` fija las dependencias. La ejecución usa exactamente el intérprete activo, guarda las salidas de los 14 notebooks y exporta sus gráficos. Los notebooks pueden abrirse desde la raíz o desde `notebooks/` usando el mismo entorno.

La selección temporal congelada se reutiliza únicamente cuando coinciden datos y firmas verificadas. Durante la reorganización se comprobó la equivalencia de todas las funciones de modelado tras normalizar exclusivamente las rutas; la evidencia está en [docs/migracion/cache.json](docs/migracion/cache.json). Cada ejecución vuelve a generar características, ajustar modelos finales y recalcular las métricas. Si cambian datos o código de entrenamiento, las firmas invalidan la caché. No se presenta la reutilización como una nueva búsqueda de hiperparámetros.

Comprobaciones por separado:

```bash
.venv/bin/python src/pruebas.py
.venv/bin/python src/pruebas_mejora.py
.venv/bin/python src/pruebas_entretiempo.py
# Contraste en línea con las 27 temporadas, sin reemplazar el CSV local:
.venv/bin/python src/verificar_origen_entretiempo.py
```

Los modelos `.joblib` se cargan solo desde este repositorio de confianza y con las versiones fijadas. Los informes completos están en [docs/informe_entretiempo.md](docs/informe_entretiempo.md), [el informe prepartido conservado](docs/historico/README_PREPARTIDO.md) y los CSV de `results/`. Las pruebas recalculan métricas desde predicciones y comprueban causalidad temporal, imputación, faltantes, 10.260 filas y salidas de notebooks.

## Notebooks, en orden

{notebooks}

## Ramas y colaboración

- `backup-original`: copia del `main` remoto anterior a esta organización (`c54e02444efd20bec168eea81b199eae8e2a7d2c`).
- `premier-league`: respaldo del desarrollo, conservado en `749d5f8f`.
- `develop`: integración y verificación de la entrega.
- `main`: entrega estable integrada desde `develop` y rama predeterminada.
- `feat/diana`, `feat/felipe`, `feat/yorch`, `feat/farid`: parten de la versión estable de `develop`, listas para aportes reales. No se crearon commits atribuidos a estudiantes ni se inventó participación.

Consulta [docs/GIT_FLOW.md](docs/GIT_FLOW.md). Se conserva la historia de commits: no hay reescrituras ni push forzado. Los archivos temporales, cachés y `.venv` se excluyeron del árbol actual; el historial anterior permanece accesible.

El [manifiesto de migración](docs/migracion_archivos.json) registra origen, destino y SHA-256 previo de cada archivo trasladado. La [verificación final](results/auditorias/entrega_final.json) resume el estado comprobado de la entrega. Los informes históricos y el material original son archivos congelados: sus rutas y comandos reflejan su versión original; para ejecutar la entrega usa este README y `src/`.
'''
    (ROOT/'README.md').write_text(texto,encoding='utf-8')
    print('README generado con métricas reales.')

if __name__=='__main__':generar()
