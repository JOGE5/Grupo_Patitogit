# Minería de Datos: Premier League

Proyecto completado y ejecutado con datos reales. Los cambios de esta entrega pertenecen únicamente a `PremierLeague` en la rama `premier-league`. El proyecto anterior de `Codigo/Notebooks` se conserva como referencia.

## Estado y resultados principales

- Ocho notebooks ejecutados en orden con el intérprete de la `.venv` existente, sin errores de ejecución; gráficos y conclusiones guardados dentro de los notebooks.
- **10.260 partidos**, 27 temporadas de 380 partidos, desde 1999/2000 hasta 2025/2026. Se reutilizó el CSV local sin modificarlo.
- Familia con mayor accuracy de validación: **Árbol de decisión**, 55.53% en validación y **52.28% en prueba** para su configuración seleccionada.
- Objetivo deseado del 70%: **no alcanzado**. Se publican las mediciones reales, incluidos resultados desfavorables.
- Pruebas de origen, integridad, separación temporal, imputación, fuga de información y recálculo de métricas: **OK**.

## Datos y comprobación del origen

Fuente: [Football-Data UK, Inglaterra](https://www.football-data.co.uk/englandm.php). Cada temporada utiliza la dirección `https://www.football-data.co.uk/mmz4281/XXYY/E0.csv`.

La comparación remota del 2026-12-02 contrastó **fecha, equipo local, equipo visitante, goles locales, goles visitantes y resultado** en los 10.260 encuentros. Los 27 archivos coinciden con el CSV existente. También se comprobó que cada temporada tenga 20 equipos, 19 partidos como local y 19 como visitante por equipo, sin encuentros duplicados, goles negativos o resultados inconsistentes.

El CSV tiene 230 columnas con cobertura variable. La verificación de origen certifica las columnas esenciales anteriores, **no todas las estadísticas y cuotas opcionales**. Los CSV antiguos pueden incluir campos adicionales sin encabezado; el lector conserva los campos identificados y no omite partidos por ese motivo.

- Dataset: `datos/premier_league.csv`.
- Comparación por temporada, URL y huella del archivo fuente: `datos/verificacion_origen.csv`.
- Informe de integridad y huella del CSV local: `datos/validacion.json`.
- SHA-256 del CSV reutilizado: `f042042720b058864bd551c75efc7234618110cf6382d186e87617b96495b8f5`.

## Orden de los notebooks

1. [01_recoleccion_CORREGIDO.ipynb](01_recoleccion_CORREGIDO.ipynb)
2. [02_analisis_exploratorio.ipynb](02_analisis_exploratorio.ipynb)
3. [03_preparacion_datos.ipynb](03_preparacion_datos.ipynb)
4. [04_regresion_logistica.ipynb](04_regresion_logistica.ipynb)
5. [05_arbol_decision.ipynb](05_arbol_decision.ipynb)
6. [06_arbol_regresion.ipynb](06_arbol_regresion.ipynb)
7. [07_regresion_lineal.ipynb](07_regresion_lineal.ipynb)
8. [08_kmeans.ipynb](08_kmeans.ipynb)

El notebook 01 conserva el nombre local `01_recoleccion_CORREGIDO.ipynb`; reemplaza al anterior `01_recoleccion_datos.ipynb`. No hay dos versiones distintas que deban ejecutarse.

Los notebooks antiguos orientan los métodos y gráficos: EDA con distribuciones, IQR, dispersión y correlación; clasificación con matrices de confusión y ROC multiclase; árboles con importancias y visualización; regresión con errores, coeficientes, p-valores exploratorios y residuos; K-Means con codo, silueta y PCA. Los objetivos relacionados con votos del proyecto anterior se adaptaron a goles totales porque el CSV nuevo no contiene esos votos. No se crearon etiquetas ficticias para sustituirlos.

## Preparación y prevención de fuga

| Conjunto | Temporadas | Partidos | Uso |
| --- | --- | --- | --- |
| Entrenamiento | 1999/2000–2020/2021 | 8.360 | Aprender imputación, escalado y modelos |
| Validación | 2021/2022–2022/2023 | 760 | Elegir variables e hiperparámetros de clasificación y árbol de regresión |
| Prueba | 2023/2024–2025/2026 | 1.140 | Evaluación final |

Los predictores se calculan con partidos de fechas estrictamente anteriores: forma en cinco partidos, goles históricos, rendimiento por localía, puntos previos de temporada y enfrentamientos previos. Elo comienza en 1500, añade 65 puntos por localía y se actualiza con paso 20. Estas constantes se fijaron antes de evaluar la prueba. No se optimizaron con sus resultados.

Todos los partidos de una fecha reciben sus características antes de actualizar el historial de ese día. La mediana se calcula solo con entrenamiento. Los escaladores se ajustan solo con entrenamiento. Se excluyen el marcador, resultado, tiros del partido actual, cuotas, fecha e identificadores de equipos de las entradas de los modelos.

La evaluación simula predicción jornada a jornada: los resultados de partidos de días pasados actualizan los historiales, también durante validación y prueba. **No representa predecir tres temporadas completas de una sola vez**. No hay división aleatoria. La prueba no se utiliza para seleccionar parámetros, ni se vuelve a ajustar el modelo después de verla.

## Clasificación: resultado del encuentro

Tres clases: victoria local, empate y victoria visitante. Accuracy es la proporción de partidos acertados; precision, recall y F1 se promedian por clase (macro) para mostrar el desempeño de las clases menos frecuentes.

| Modelo | Versión | Accuracy prueba | Precision macro | Recall macro | F1 macro |
| --- | --- | --- | --- | --- | --- |
| Regresión logística | Baseline | 43.16% | 0.1439 | 0.3333 | 0.2010 |
| Regresión logística | Inicial | 52.72% | 0.6860 | 0.4497 | 0.3904 |
| Regresión logística | Ajustado | 52.28% | 0.3474 | 0.4460 | 0.3855 |
| Árbol de decisión | Baseline | 43.16% | 0.1439 | 0.3333 | 0.2010 |
| Árbol de decisión | Inicial | 38.25% | 0.3639 | 0.3616 | 0.3624 |
| Árbol de decisión | Ajustado | 52.28% | 0.4154 | 0.4456 | 0.3870 |

La línea base predice siempre la clase mayoritaria del entrenamiento. El inicial usa el historial sin Elo y parámetros por defecto. El ajustado compara historial con y sin Elo y selecciona por accuracy de validación; F1 macro desempata. Una mejora en validación puede no repetirse en prueba.

- **Regresión logística:** mejor accuracy de validación 55.13%; variables elegidas: Historial y Elo; parámetros: `{'C': 0.1, 'class_weight': None}`. La accuracy de prueba del ajuste cambia -0.44 puntos porcentuales frente al inicial. Recall de empate: 0.00%. Máximo en validación sin Elo: 54.47%; con Elo: 55.13%.
- **Árbol de decisión:** mejor accuracy de validación 55.53%; variables elegidas: Historial y Elo; parámetros: `{'class_weight': None, 'criterion': 'entropy', 'max_depth': 5, 'min_samples_leaf': 10}`. La accuracy de prueba del ajuste cambia +14.04 puntos porcentuales frente al inicial. Recall de empate: 0.36%. Máximo en validación sin Elo: 53.95%; con Elo: 55.53%.

Se exploraron 24 configuraciones de regresión logística y 180 de árbol de decisión, incluyendo los dos conjuntos de variables. La búsqueda puede sobreajustarse a las dos temporadas de validación; las últimas tres temporadas se reservaron para medir esa generalización. Las tablas completas están en `datos/modelos/*_validacion.csv`; la configuración elegida, en `*_seleccion.json`. Los reportes por clase, predicciones y accuracy por temporada se guardan junto a las métricas.

El empate es especialmente difícil: revisar su recall en los reportes y las matrices de confusión. Una accuracy alta por sí sola no garantiza reconocer las tres clases. Las curvas ROC se calculan como una clase frente al resto; AUC no equivale a accuracy.

## Regresión: goles totales

Ambos modelos estiman `FTHG + FTAG` usando solo predictores históricos. Los goles actuales se recuperan únicamente como etiqueta. MSE penaliza errores grandes, MAE expresa el error promedio en goles y R² compara con predecir la media del conjunto evaluado.

| Modelo | Versión | MSE prueba | MAE prueba (goles) | R² prueba |
| --- | --- | --- | --- | --- |
| Árbol de regresión | Promedio entrenamiento | 2.7481 | 1.3218 | -0.0367 |
| Árbol de regresión | Inicial | 6.0070 | 1.9158 | -1.2662 |
| Árbol de regresión | Modelo | 2.7546 | 1.3234 | -0.0392 |
| Regresión lineal | Promedio entrenamiento | 2.7481 | 1.3218 | -0.0367 |
| Regresión lineal | Modelo | 2.6804 | 1.3001 | -0.0112 |

R² negativo significa que el modelo no supera la media de la prueba. La referencia operativa usa la media del entrenamiento y también se reporta; es distinta de la media de la prueba que utiliza la fórmula de R². Mejorar un árbol inicial sin límites no garantiza superar esa referencia. Estas regresiones no tienen accuracy ni se evalúan contra el objetivo del 70%.

La regresión lineal incluye coeficientes estandarizados y mínimos cuadrados con p-valores robustos HC3 calculados con entrenamiento; se retiran columnas linealmente redundantes para ese análisis. Los p-valores son exploratorios: HC3 no elimina la dependencia temporal entre encuentros ni demuestra causalidad.

## K-Means

Se escala con entrenamiento y se compara K de 2 a 8. El codo muestra la reducción de inercia; se elige la mayor silueta de una muestra reproducible de hasta 2.000 partidos de entrenamiento. Semilla 42 y diez inicializaciones.

- K elegido: **2**.
- Silueta de entrenamiento: **0.1985**.
- Davies-Bouldin de entrenamiento: **1.7905**.
- Silueta de prueba: **0.2127**.

Los grupos muestran perfiles de rendimiento previo; no son clases de resultados ni tienen una accuracy comparable con clasificación. Una silueta baja señala grupos superpuestos. PCA solo proyecta los grupos a dos dimensiones. Los perfiles y la asignación de los 10.260 partidos se guardan en `datos/modelos/kmeans_perfiles.csv` y `kmeans_partidos.csv`.

## Cómo reproducir

Desde la raíz del repositorio, con la rama `premier-league` activa:

```bash
.venv/bin/python PremierLeague/verificar_origen.py
.venv/bin/python PremierLeague/ejecutar_notebooks.py
.venv/bin/python PremierLeague/pruebas.py
.venv/bin/python PremierLeague/generar_readme.py
```

La primera orden necesita Internet y contrasta el origen sin reemplazar el CSV. La segunda usa el mismo intérprete de `.venv` para cada kernel, ejecuta 01–08 con directorio de trabajo `PremierLeague` y guarda las salidas. Jupyter necesita comunicación local con sus kernels; si el entorno la bloquea, hay que habilitarla. Los siguientes pasos son locales. El registro de ejecución está en `datos/ejecucion.json`; las versiones directas usadas están en `requirements.txt`. No se instaló ni creó otro entorno virtual.

## Pruebas realizadas

- Dataset y origen: OK
- Cambiar los resultados de una fecha y del futuro no modifica sus predictores previos; 60 historiales contrastados.
- Separación temporal e imputación: OK
- Métricas recalculadas desde predicciones: OK
- Ocho notebooks ejecutados y gráficos guardados: OK

La prueba de fuga cambia en memoria los goles y resultados de una fecha y todas las posteriores, sin modificar el dataset ni entrenar con esos valores: ninguna característica de esa fecha ni de fechas anteriores puede cambiar. También exige que cambien características posteriores, y contrasta de forma independiente 60 historiales. Las métricas de clasificación y regresión se recalculan desde las predicciones exportadas. Se comprueba que los ocho notebooks tengan celdas ejecutadas, ningún output de error y gráficos guardados donde corresponde.

## Limitaciones y estado final

La fuerza de los equipos cambia, los empates son difíciles y la validación comprende solo dos temporadas. Elo e historiales se conservan entre temporadas, sin incorporar fichajes, lesiones o alineaciones; equipos nuevos comienzan sin historial y con Elo 1500. Las últimas tres temporadas contienen cambios de distribución respecto al entrenamiento. Los resultados son una evaluación de este dataset y protocolo, no una garantía de rendimiento futuro.

La entrega contiene datos originales conservados, datos preparados, métricas, predicciones, verificaciones y notebooks ejecutados. No se modificó `main` ni se eliminó el proyecto anterior. El objetivo del 70% se informa según las mediciones reales, sin fabricar partidos ni métricas.
