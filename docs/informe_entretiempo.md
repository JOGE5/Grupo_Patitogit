# Premier League — resultado final predicho AL ENTRETIEMPO

## Momento de la predicción y resultado real

**Esta entrega predice victoria local, empate o victoria visitante DESPUÉS de terminar la primera mitad.** Utiliza `HTHG`, `HTAG`, `HTR` y diferencia de goles al descanso, junto con cuotas previas e historial. **No es un pronóstico anterior al inicio del partido.**

- Modelo elegido exclusivamente por validación temporal: **ensamble temporal**.
- Accuracy GLOBAL de prueba: **62.63%**, sobre **1.140 partidos completos evaluados**, incluidos todos los empatados al descanso.
- Máximo descriptivo entre las 20 configuraciones finalistas y el ensamble: **62.89%**. Este máximo no se usa para elegir ni reajustar parámetros.
- Objetivo deseado del **80%: no alcanzado por el modelo seleccionado**. Se publica la cifra realmente medida. No se cambió el denominador, no se inventaron métricas y no se siguió ajustando con resultados de prueba hasta hacer aparecer el objetivo.
- **10.260 partidos reales conservados**, 27 temporadas de 380 encuentros; CSV original sin cambios.
- Notebooks 09–14 ejecutados con `.venv`, gráficos y conclusiones guardados. Pruebas: **OK**.

Las entregas previas se conservan: [informe prepartido histórico](historico/README_PREPARTIDO.md), notebooks 01–08 y resultados en `results/mejora`/`results/prepartido`. Sus cifras (54,47% antes del partido y 52,28% en la versión anterior) corresponden a otro momento de información y no deben compararse como si el problema fuera idéntico. Copia documental previa: `docs/historico/resultados_anteriores/76a31308`, con huellas de verificación. También permanece la copia íntegra de `docs/historico/resultados_anteriores/607613b1`. La reorganización final se integra mediante `develop` hacia `main`; el desarrollo original permanece en `premier-league` y el material de clase en `docs/archivo_original/Codigo/Notebooks`.

## Datos disponibles al descanso

- `HTHG`: goles locales de primera mitad.
- `HTAG`: goles visitantes de primera mitad.
- `HTR`: resultado al descanso; se codifica con tres indicadores.
- `diferencia_HT = HTHG - HTAG`, total parcial y ventaja absoluta.
- Cuotas 1X2 PREVIAS normalizadas, siguiendo la prioridad validada Avg → BbAv → Bet365 → William Hill → Interwetten. Se excluyen cuotas de cierre y Pinnacle; no se han añadido cuotas in-play sin marca temporal. El CSV no conserva una hora individual para cada cuota: se utiliza la clasificación del proveedor como precio previo al partido.
- Cuotas PREVIAS de más/menos 2,5 goles, con prioridad Avg → BbAv → Bet365, convertidas en probabilidades normalizadas.
- Forma, Elo, posiciones, puntos, goles, tiros, eficacia y descanso calculados con encuentros de fechas anteriores. Se reutiliza el historial ya verificado, comprobando su huella.
- Interacciones entre la diferencia parcial y la fuerza previa. Un conjunto compacto incorpora una aproximación Poisson fija de goles restantes: se deduce la expectativa de goles del mercado de más/menos 2,5 y se supone la mitad pendiente, repartida por fuerza previa. Es una aproximación como predictor; no utiliza goles futuros observados ni se presenta como probabilidad verdadera.

**Se excluyen como entradas los goles finales (`FTHG`, `FTAG`), el resultado final (`FTR`) y tiros, tarjetas o estadísticas FINALES del encuentro actual.** El resultado final solo actúa como etiqueta de entrenamiento/evaluación. Los tiros de partidos anteriores sí son información histórica válida.

### Calidad y faltantes

Faltantes reales en el CSV: HTHG **0**, HTAG **0**, HTR **0**. Marcadores parciales negativos o no enteros detectados: HTHG **0**, HTAG **0**. Reconstrucciones de HTR necesarias: **0**.

Se comprobaron coherencia entre HTR y goles al descanso y que estos no superen los goles finales. Estas comprobaciones de calidad no forman predictores. Si faltara HTR y ambos goles parciales estuvieran observados, se reconstruye únicamente a partir de ellos. Si falta información parcial o histórica se mantiene el encuentro y se usa mediana aprendida SOLO en entrenamiento, con indicadores de ausencia. Una columna completamente vacía en entrenamiento se conserva con valor técnico cero e indicador; no se afirma que ese cero sea observado. En este CSV no faltan los marcadores parciales; sí hay cobertura histórica variable de cuotas y otras estadísticas.

SHA-256 del CSV original: `f042042720b058864bd551c75efc7234618110cf6382d186e87617b96495b8f5`. Se contrastaron fecha, equipos, goles finales y parciales y sus resultados con las 27 temporadas de Football-Data UK; las 10.260 filas coinciden. Evidencia y huellas de origen: `verificacion_origen.csv` y `origen.json`. Auditoría: `results/entretiempo/calidad.json`. Características y conjuntos: `caracteristicas.csv` y `conjuntos.json`. Ningún partido se elimina por ausencia de cuotas o por dificultad.

## Optimización y separación temporal

Para cada conjunto y configuración se validan **2019/2020, 2020/2021, 2021/2022 y 2022/2023**, entrenando cada vez únicamente con temporadas anteriores. Son **1.520 predicciones fuera de muestra temporales**. La mediana, indicadores y escalado se ajustan por separado con el entrenamiento de cada corte; sus matrices se reutilizan entre hiperparámetros que comparten exactamente ese corte.

La política principal maximiza accuracy de validación y desempata con F1 macro. Se comparan estos conjuntos: marcador HT solo, HT con cuotas, HT con historial, HT con cuotas e historial completo y HT con interacciones compactas.

| Método | Configuraciones por conjunto | Configuraciones totales | Ajustes de entrenamiento CV |
| --- | --- | --- | --- |
| logistica | 8 | 40 | 160 |
| arbol | 24 | 120 | 480 |
| random_forest | 16 | 80 | 320 |
| xgboost | 16 | 80 | 320 |

La búsqueda principal comprende **1280 ajustes de entrenamiento** de los cuatro métodos. Se reutilizaron 192 configuraciones completas de logística, árbol y los dos primeros conjuntos de Random Forest, sin cambiar sus parámetros, datos ni cortes; se reconstruyeron sus 48 ajustes ganadores por corte para obtener OOF y comprobar las métricas. La etapa preliminar de Random Forest sin límite de hojas se conserva en archivos de búsqueda inicial y no se mezcla con la nueva rejilla limitada a 64 o 128 árboles y 32 o 64 hojas por árbol, para controlar coste y sobreajuste. En los conjuntos de mayor dimensión, RF compara sqrt y 20% de variables por división. XGBoost compara 80, 160 y 320 iteraciones y profundidades 2, 3 y 5. Las búsquedas preliminares se conservan aparte, sin mezclarlas con la selección principal. No se eliminó ningún partido. Los folds guardados corresponden a los 20 ganadores; las métricas agregadas de todas las configuraciones están en validacion.csv. La búsqueda de logística recorre C y pesos de clase; árbol, profundidad/hojas/criterio/pesos; Random Forest, árboles/profundidad/hojas/variables/pesos/límite de hojas; XGBoost, iteraciones/profundidad/tasa de aprendizaje/muestreo/regularización. En árbol, RF y XGBoost se muestrean configuraciones reproducibles de la rejilla con semilla 42. Se guardan exactamente las configuraciones en `plan_busqueda.json`, métricas en `validacion.csv` y fechas/partidos de cada corte en `folds.csv`.

El ensamble combina probabilidades de los mejores conjuntos de cada familia. Sus pesos no negativos, de suma uno, se seleccionan entre combinaciones prefijadas y 200 muestras reproducibles, usando SOLO predicciones temporales fuera de muestra. La selección de modelos y pesos comparte los datos de validación: su score puede ser optimista; no es una evaluación final independiente.

**Todos los parámetros y pesos quedan congelados antes de evaluar cualquier modelo en prueba.** `seleccion.json`, `ensamble_seleccion.json` y `bloqueo.json` guardan la selección y sus huellas. Después se reentrena con **9.120 partidos de 1999/2000–2022/2023** y se evalúan **los mismos 1.140 de 2023/2024–2025/2026** en todas las variantes.

**Limitación:** la prueba ya se observó en entregas anteriores. No se usa para optimizar esta búsqueda, pero la confirmación requiere un período nuevo y reservado. No se cambian parámetros después de observarla ni se convierte el máximo entre comparaciones en un rendimiento garantizado.

## Resultados de los modelos elegidos por validación

Todos los porcentajes siguientes son globales, con el mismo denominador de 1.140 encuentros. F1 macro da igual importancia a las tres clases. Recall de empate indica qué proporción de empates finales se reconoce.

| Familia | Variables elegidas | Accuracy CV | Accuracy prueba | F1 macro prueba | Recall empate prueba | Parámetros/pesos |
| --- | --- | --- | --- | --- | --- | --- |
| logistica | HT_cuotas | 65.26% | 62.54% | 0.5665 | 24.01% | {"C": 10, "class_weight": null} |
| arbol | HT_interacciones | 64.28% | 62.54% | 0.5542 | 19.35% | {"class_weight": null, "criterion": "gini", "max_depth": 5, "min_samples_leaf": 40} |
| random_forest | HT_cuotas | 64.87% | 62.89% | 0.5734 | 25.81% | {"class_weight": null, "max_depth": null, "max_features": "sqrt", "max_leaf_nodes": 32, "min_samples_leaf": 10, "n_estimators": 128} |
| xgboost | HT_cuotas | 65.00% | 62.54% | 0.5677 | 24.37% | {"colsample_bytree": 1.0, "learning_rate": 0.04, "max_depth": 2, "min_child_weight": 15, "n_estimators": 80, "reg_alpha": 0.0, "reg_lambda": 1.0, "subsample": 0.8} |
| Ensamble | Pesos elegidos solo en CV | 65.33% | 62.63% | 0.5688 | 24.73% | [0.6312579286725122, 0.007513162279947032, 0.34024567922784865, 0.020983229819691966] |

### Referencias al entretiempo

| Referencia | Accuracy prueba | F1 macro | Recall empate |
| --- | --- | --- | --- |
| Mantener resultado del entretiempo | 57.46% | 0.5675 | 54.12% |
| Líder HT; si empate, favorito de cuotas | 60.88% | 0.4596 | 0.00% |

### Todas las comparaciones finalistas

Las configuraciones de esta tabla se eligieron por CV. Se publican también las que empeoran el resultado. El máximo de esta tabla es descriptivo; no se vuelve a ajustar el modelo después de verla.

| Familia | Conjunto | Accuracy CV | Accuracy prueba | F1 macro | Recall empate |
| --- | --- | --- | --- | --- | --- |
| logistica | Solo_HT | 60.39% | 58.77% | 0.5595 | 38.71% |
| logistica | HT_cuotas | 65.26% | 62.54% | 0.5665 | 24.01% |
| logistica | HT_historial | 64.21% | 60.26% | 0.5307 | 17.20% |
| logistica | HT_cuotas_historial | 65.07% | 62.11% | 0.5587 | 22.22% |
| logistica | HT_interacciones | 64.54% | 61.75% | 0.5621 | 24.73% |
| arbol | Solo_HT | 60.39% | 58.77% | 0.5595 | 38.71% |
| arbol | HT_cuotas | 64.14% | 62.11% | 0.5472 | 18.64% |
| arbol | HT_historial | 63.29% | 60.79% | 0.5771 | 37.28% |
| arbol | HT_cuotas_historial | 64.14% | 62.11% | 0.5472 | 18.64% |
| arbol | HT_interacciones | 64.28% | 62.54% | 0.5542 | 19.35% |
| random_forest | Solo_HT | 60.46% | 58.51% | 0.5596 | 40.14% |
| random_forest | HT_cuotas | 64.87% | 62.89% | 0.5734 | 25.81% |
| random_forest | HT_historial | 63.82% | 61.32% | 0.5466 | 20.43% |
| random_forest | HT_cuotas_historial | 64.80% | 62.46% | 0.5691 | 25.45% |
| random_forest | HT_interacciones | 64.80% | 62.11% | 0.5681 | 26.52% |
| xgboost | Solo_HT | 60.46% | 58.51% | 0.5596 | 40.14% |
| xgboost | HT_cuotas | 65.00% | 62.54% | 0.5677 | 24.37% |
| xgboost | HT_historial | 64.14% | 60.09% | 0.5360 | 19.00% |
| xgboost | HT_cuotas_historial | 64.93% | 62.54% | 0.5677 | 24.37% |
| xgboost | HT_interacciones | 64.87% | 62.37% | 0.5696 | 26.16% |

### Dificultad según marcador del descanso

Estos segmentos son diagnósticos y juntos conservan toda la muestra cuando el marcador parcial está observado. **Una accuracy de 80% o más en partidos con ventaja amplia NO equivale a 80% global.** Se mantienen los partidos empatados y las ventajas mínimas en todas las métricas principales.

| Familia | Marcador parcial | Partidos | Accuracy del segmento | Recall empate |
| --- | --- | --- | --- | --- |
| logistica | Empatados HT | 432 | 47.69% | 44.37% |
| logistica | Diferencia HT = 1 | 500 | 62.80% | 0.00% |
| logistica | Diferencia HT >= 2 | 208 | 92.79% | 0.00% |
| arbol | Empatados HT | 432 | 48.15% | 34.44% |
| arbol | Diferencia HT = 1 | 500 | 62.80% | 1.69% |
| arbol | Diferencia HT >= 2 | 208 | 91.83% | 0.00% |
| random_forest | Empatados HT | 432 | 49.07% | 47.68% |
| random_forest | Diferencia HT = 1 | 500 | 62.40% | 0.00% |
| random_forest | Diferencia HT >= 2 | 208 | 92.79% | 0.00% |
| xgboost | Empatados HT | 432 | 48.38% | 45.03% |
| xgboost | Diferencia HT = 1 | 500 | 62.20% | 0.00% |
| xgboost | Diferencia HT >= 2 | 208 | 92.79% | 0.00% |

Predicciones, probabilidades, reportes por clase y temporada se guardan en `results/entretiempo`. Cada modelo elegido se conserva en `*_modelo.joblib` con imputador, escalador cuando procede, columnas y clases. No hay promesa de rendimiento futuro ni modelo actualizado automáticamente con resultados posteriores al período de entrenamiento.

## Notebooks y gráficos guardados

1. [09: preparación y búsqueda temporal](../notebooks/09_preparacion_entretiempo.ipynb).
2. [10: regresión logística](../notebooks/10_logistica_entretiempo.ipynb).
3. [11: árbol de decisión](../notebooks/11_arbol_entretiempo.ipynb).
4. [12: Random Forest](../notebooks/12_random_forest_entretiempo.ipynb).
5. [13: XGBoost](../notebooks/13_xgboost_entretiempo.ipynb).
6. [14: comparación y conclusiones](../notebooks/14_comparacion_entretiempo.ipynb).

Se mantienen los gráficos de clase: matriz de confusión, ROC multiclase, barras de métricas, coeficientes/importancias y visualización del árbol. Se añade la comparación por marcador parcial. Las figuras están incrustadas en los notebooks ejecutados. AUC no es accuracy y los coeficientes/importancias no demuestran causalidad.

## Reproducción

Desde la raíz del repositorio, en `premier-league`, usando la `.venv` existente:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/ejecutar_entretiempo.py
.venv/bin/python src/pruebas_entretiempo.py
.venv/bin/python src/resumen_entretiempo.py
```

Para reanudar después de la preparación, puede usarse `ejecutar_entretiempo.py --desde 10`. La selección temporal se reutiliza únicamente si coinciden sus datos, conjuntos, código y huella de selección. Los modelos finales se vuelven a ajustar y los notebooks guardan las nuevas salidas. El registro de ejecución está en `results/entretiempo/ejecucion.json`. La verificación de origen puede repetirse con `.venv/bin/python src/verificar_origen_entretiempo.py` y requiere Internet; no reemplaza el CSV local.

Se instaló **xgboost-cpu** en la `.venv` existente, sin crear otro entorno. Es la [distribución oficial para CPU](https://xgboost.readthedocs.io/en/stable/install.html#minimal-installation-cpu-only). Las versiones usadas están en `requirements.txt`.

## Pruebas realizadas y límites

- 10.260 filas intactas y marcadores parciales consistentes
- sin dependencia de goles ni tiros FINALES del partido actual
- sensibilidad al marcador HT observada
- faltantes retenidos e imputación solo con entrenamiento
- historial previo validado y sin fuga temporal
- selección de 20 configuraciones y ensamble congelada antes de prueba
- cuatro cortes temporales de 380 partidos
- métricas CV comprobadas con predicciones fuera de muestra
- 20 modelos y referencias evaluados en los mismos 1.140 partidos
- accuracy, precision, recall, F1 y log-loss recalculados
- probabilidades alineadas y sin etiquetas truncadas
- marcadores finales y parciales contrastados con 27 temporadas fuente
- seis notebooks ejecutados con figuras y sin errores

Las pruebas contrafactuales alteran en memoria estadísticas finales y verifican que no cambien las entradas del entretiempo. Cambiar HTHG sí debe cambiar su diferencia y sus características; también se simulan faltantes para verificar que la fila se conserva y la imputación no mira el futuro. Esas alteraciones son únicamente datos de prueba en memoria y archivos temporales: no se guardan como partidos reales ni se utilizan para entrenar los resultados publicados.

El objetivo del 80% se informa según la medición global. Para mejorar más podría hacer falta información realmente observada al descanso —por ejemplo tiros, ocasiones o expulsiones con hora de evento— que este CSV no distingue de las estadísticas finales. No es válido utilizar sus totales de final del partido como si fueran conocidos al entretiempo. Los encuentros empatados siguen siendo parte obligatoria de la evaluación.
