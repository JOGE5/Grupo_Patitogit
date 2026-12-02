# Premier League — entrega final de Minería de Datos

Proyecto basado en `premier-league`, con **10.260 partidos reales**, 27 temporadas (1999/2000–2025/2026), sin descartar encuentros por dificultad ni inventar resultados. Fuente: [Football-Data UK](https://www.football-data.co.uk/englandm.php). El CSV original se conserva sin cambios; se verificaron contra las 27 fuentes fecha, equipos, goles y resultados finales y al descanso. Esto no certifica todas las columnas opcionales del proveedor.

## Resultados reales

Antes del partido, el modelo elegido por validación temporal obtuvo **54,47%** de accuracy; la entrega anterior de **52,28%** permanece respaldada. Al entretiempo se conocen HTHG, HTAG, HTR y la diferencia de goles: es una tarea con más información disponible.

| Modelo al entretiempo | Variables elegidas por CV | Accuracy CV | Accuracy prueba | Recall de empates |
| --- | --- | --- | --- | --- |
| logistica | HT_cuotas | 65.26% | 62.54% | 24.01% |
| arbol | HT_interacciones | 64.28% | 62.54% | 19.35% |
| random_forest | HT_cuotas | 64.87% | 62.89% | 25.81% |
| xgboost | HT_cuotas | 65.00% | 62.54% | 24.37% |

El ensamble seleccionado mediante validación temporal obtuvo **62.63%** en los mismos **1.140 partidos** de prueba. El máximo descriptivo entre finalistas fue **62.89%**; no se usa para elegir el modelo. **No se alcanzó el 80%.** El 65% tampoco se obtuvo en la evaluación final. El conjunto de prueba ya había sido observado en entregas previas: estos resultados son retrospectivos y requieren confirmación con partidos futuros.

La búsqueda utiliza cuatro cortes temporales expansivos (2019/2020–2022/2023); entrenamiento final: 9.120 partidos, prueba: 2023/2024–2025/2026. No se ajustan parámetros con la prueba. Historial, forma de 3/5/10 partidos, ELO, posiciones, tiros y descanso utilizan únicamente encuentros anteriores. Las imputaciones y escaladores se ajustan con entrenamiento. Las estadísticas finales del partido actual no entran en la predicción al descanso. La hora exacta de cada cuota no está registrada; se usan campos clasificados como previos por el proveedor, excluyendo cierre.

Los notebooks 06–07 predicen goles totales antes del partido:

| Regresión | MSE prueba | MAE prueba | R² prueba |
| --- | --- | --- | --- |
| arbol_regresion | 2.7546 | 1.3234 | -0.0392 |
| regresion_lineal | 2.6804 | 1.3001 | -0.0112 |

Los R² negativos indican limitaciones reales, que se conservan. K-Means seleccionó **K=2**, silueta de entrenamiento **0.1985** y de prueba **0.2127**; es agrupamiento exploratorio, no accuracy de clasificación.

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

- [01_recoleccion_CORREGIDO.ipynb](notebooks/01_recoleccion_CORREGIDO.ipynb)
- [02_analisis_exploratorio.ipynb](notebooks/02_analisis_exploratorio.ipynb)
- [03_preparacion_datos.ipynb](notebooks/03_preparacion_datos.ipynb)
- [04_regresion_logistica.ipynb](notebooks/04_regresion_logistica.ipynb)
- [05_arbol_decision.ipynb](notebooks/05_arbol_decision.ipynb)
- [06_arbol_regresion.ipynb](notebooks/06_arbol_regresion.ipynb)
- [07_regresion_lineal.ipynb](notebooks/07_regresion_lineal.ipynb)
- [08_kmeans.ipynb](notebooks/08_kmeans.ipynb)
- [09_preparacion_entretiempo.ipynb](notebooks/09_preparacion_entretiempo.ipynb)
- [10_logistica_entretiempo.ipynb](notebooks/10_logistica_entretiempo.ipynb)
- [11_arbol_entretiempo.ipynb](notebooks/11_arbol_entretiempo.ipynb)
- [12_random_forest_entretiempo.ipynb](notebooks/12_random_forest_entretiempo.ipynb)
- [13_xgboost_entretiempo.ipynb](notebooks/13_xgboost_entretiempo.ipynb)
- [14_comparacion_entretiempo.ipynb](notebooks/14_comparacion_entretiempo.ipynb)

## Ramas y colaboración

- `backup-original`: copia del `main` remoto anterior a esta organización (`c54e02444efd20bec168eea81b199eae8e2a7d2c`).
- `premier-league`: respaldo del desarrollo, conservado en `749d5f8f`.
- `develop`: integración y verificación de la entrega.
- `main`: entrega estable integrada desde `develop` y rama predeterminada.
- `feat/diana`, `feat/felipe`, `feat/yorch`, `feat/farid`: parten de la versión estable de `develop`, listas para aportes reales. No se crearon commits atribuidos a estudiantes ni se inventó participación.

Consulta [docs/GIT_FLOW.md](docs/GIT_FLOW.md). Se conserva la historia de commits: no hay reescrituras ni push forzado. Los archivos temporales, cachés y `.venv` se excluyeron del árbol actual; el historial anterior permanece accesible.

El [manifiesto de migración](docs/migracion_archivos.json) registra origen, destino y SHA-256 previo de cada archivo trasladado. La [verificación final](results/auditorias/entrega_final.json) resume el estado comprobado de la entrega. Los informes históricos y el material original son archivos congelados: sus rutas y comandos reflejan su versión original; para ejecutar la entrega usa este README y `src/`.

## Anexo para la defensa

[Notebook 15: métricas base e importancia](notebooks/15_metricas_base_e_importancia.ipynb), [tabla verificada](results/metricas_base_defensa.csv) y [correcciones de defensa](docs/correcciones_defensa.md). El anexo es adicional a los 14 notebooks originales; sus celdas nuevas están pendientes de ejecución local. Los aciertos se verificaron directamente contra los CSV guardados.
