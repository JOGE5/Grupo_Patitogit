# Premier League — mejora de clasificación con y sin cuotas

## Resultado real y estado de la entrega

- **10.260 partidos conservados**, sin eliminar encuentros difíciles ni modificar el CSV original.
- Modelo principal seleccionado por validación temporal: **logistica / Solo_cuotas**. Accuracy de validación **54.54%**; accuracy de prueba **54.47%**, F1 macro **0.4057**, recall de empate **0.00%**.
- Objetivo del **65%: no alcanzado** por el modelo seleccionado.
- Máximo observado entre las **32 comparaciones predefinidas**: **54.47%** (logistica, Solo_cuotas, política accuracy). Es un máximo descriptivo de prueba; **no se usa para elegir ni reajustar el modelo**.
- Cambio frente al 52,28% anterior: **+2.19 puntos porcentuales**. El entrenamiento final ahora llega hasta 2022/2023; la comparación emparejada posterior permite separar mejor los aportes.
- Referencia sin entrenar que elige el favorito de las cuotas: **54.21%** en los 1.140 partidos de prueba, con recall de empate **0.00%**.
- Diferencia del modelo principal frente al favorito de cuotas: **+0.26 puntos porcentuales**. Una ventaja pequeña en esta muestra no demuestra una mejora estable.
- Ocho notebooks ejecutados en orden con `.venv`, salidas y gráficos guardados; pruebas de integridad, causalidad temporal, selección y métricas: **OK**.

## Copia de la entrega anterior

La entrega de accuracy **52,28%** de ambos clasificadores ajustados se conserva en [resultados_anteriores/607613b1](resultados_anteriores/607613b1/README.md): ocho notebooks ejecutados, README, código de reproducción, datos preparados, métricas y predicciones. `MANIFIESTO.json` registra las huellas de sus archivos y del CSV original. La copia se creó antes de modificar los notebooks.

`datos/modelos` y `datos/preparados` mantienen las salidas del protocolo anterior para los notebooks de regresión y K-Means. **Los resultados de esta mejora están en `datos/mejora`**. No se debe confundir ambas entregas. El proyecto anterior de `Codigo/Notebooks` se conserva.

## Datos, cobertura y calidad de cuotas

Fuente: [Football-Data UK](https://www.football-data.co.uk/englandm.php). Temporadas 1999/2000–2025/2026, 380 partidos por temporada. La verificación previa contrastó fecha, equipos, goles y resultado de los 10.260 partidos con los archivos fuente. El hash del CSV sigue siendo `f042042720b058864bd551c75efc7234618110cf6382d186e87617b96495b8f5`. No se volvió a descargar ni se generaron partidos.

Se detectaron **40 familias de ternas 1X2**, incluyendo las de cierre que solo se auditan. Se publican por fuente y temporada los valores inválidos, ausencias, cobertura, margen mediano y márgenes atípicos en `calidad_cuotas.csv`.

- Ternas previas utilizables: **9.880 / 10.260** (96.30%).
- En prueba: **1140 / 1.140** (100.00%).
- Prioridad fija: **Avg → BbAv → B365 → WH → IW**. Se usa una terna completa de una sola fuente. La prioridad depende de semántica y disponibilidad, no de aciertos.
- Solo se aceptan cuotas finitas mayores que uno. Los partidos sin terna válida permanecen con valores faltantes y un indicador; la mediana se aprende en cada entrenamiento. Esa imputación no es una cuota observada.
- Se excluyen cuotas de cierre (C), máximos entre casas y Pinnacle. La [documentación oficial](https://www.football-data.co.uk/data.php) advierte de cotizaciones desactualizadas de Pinnacle desde el 23/07/2025.

Las [notas de las columnas](https://www.football-data.co.uk/notes.txt) distinguen las cuotas previas al cierre de las de cierre. **No hay una marca temporal por observación**: se supone que la cuota registrada ya estaba disponible al hacer la predicción. No se afirma que sea cuota de apertura ni una señal conocida varios días antes. Es una limitación del backtest con cuotas.

### Fuente utilizada por temporada

| Temporada | Avg | B365 | BbAv | IW | Sin cuota | WH |
| --- | --- | --- | --- | --- | --- | --- |
| 1999/2000 | 0 | 0 | 0 | 0 | 380 | 0 |
| 2000/2001 | 0 | 0 | 0 | 0 | 0 | 380 |
| 2001/2002 | 0 | 0 | 0 | 6 | 0 | 374 |
| 2002/2003 | 0 | 380 | 0 | 0 | 0 | 0 |
| 2003/2004 | 0 | 380 | 0 | 0 | 0 | 0 |
| 2004/2005 | 0 | 380 | 0 | 0 | 0 | 0 |
| 2005/2006 | 0 | 0 | 380 | 0 | 0 | 0 |
| 2006/2007 | 0 | 0 | 380 | 0 | 0 | 0 |
| 2007/2008 | 0 | 0 | 380 | 0 | 0 | 0 |
| 2008/2009 | 0 | 0 | 380 | 0 | 0 | 0 |
| 2009/2010 | 0 | 0 | 380 | 0 | 0 | 0 |
| 2010/2011 | 0 | 0 | 380 | 0 | 0 | 0 |
| 2011/2012 | 0 | 0 | 380 | 0 | 0 | 0 |
| 2012/2013 | 0 | 0 | 380 | 0 | 0 | 0 |
| 2013/2014 | 0 | 0 | 380 | 0 | 0 | 0 |
| 2014/2015 | 0 | 0 | 380 | 0 | 0 | 0 |
| 2015/2016 | 0 | 0 | 380 | 0 | 0 | 0 |
| 2016/2017 | 0 | 0 | 380 | 0 | 0 | 0 |
| 2017/2018 | 0 | 0 | 380 | 0 | 0 | 0 |
| 2018/2019 | 0 | 0 | 380 | 0 | 0 | 0 |
| 2019/2020 | 380 | 0 | 0 | 0 | 0 | 0 |
| 2020/2021 | 380 | 0 | 0 | 0 | 0 | 0 |
| 2021/2022 | 380 | 0 | 0 | 0 | 0 | 0 |
| 2022/2023 | 380 | 0 | 0 | 0 | 0 | 0 |
| 2023/2024 | 380 | 0 | 0 | 0 | 0 | 0 |
| 2024/2025 | 380 | 0 | 0 | 0 | 0 | 0 |
| 2025/2026 | 380 | 0 | 0 | 0 | 0 | 0 |

### Conversión a probabilidades

Para cada resultado `i` se calcula `q_i = 1 / cuota_i` y después `p_i = q_i / (q_H + q_D + q_A)`. Las tres probabilidades observadas suman uno. Esto retira proporcionalmente el margen; **no garantiza calibración ni que sean probabilidades verdaderas**. No se usan resultados para construirlas. Se añaden logaritmos de razones H/D y A/D y una medida de equilibrio H frente a A.

## Variables históricas, calculadas antes del encuentro

- **Posición de liga:** puntos, diferencia de goles y goles anotados hasta el día anterior. Los empates en esos tres criterios comparten posición. Los 20 participantes se consideran conocidos al inicio de temporada; nunca se usa la clasificación final.
- **Forma de 3, 5 y 10 partidos:** puntos, goles a favor y en contra y frecuencia de empates. Se conserva el número real de partidos disponibles.
- **Tiros históricos:** propios, recibidos, al arco propios y al arco recibidos. La temporada 1999/2000 carece de estas estadísticas; no se reemplazan por ceros.
- **Eficacia ofensiva:** goles / tiros acumulados en la ventana, usando pares observados. **Eficacia defensiva:** uno menos goles recibidos / tiros al arco recibidos. Si el denominador es cero, queda faltante. Autogoles o diferencias de registro pueden producir razones fuera del rango habitual: no se interpretan como probabilidades calibradas.
- **Descanso:** días desde el último partido de Premier League de cada equipo. No incluye copas, competiciones europeas o selecciones.
- **Elo mejorado:** se comparan dos señales predefinidas. Una usa K=20, ventaja local=60 y retención anual del 85%; otra K=40, ventaja=80 y retención del 75%, ponderando la diferencia de goles con `1 + 0,35 × log(1 + diferencia absoluta)`. La retención aproxima las fuerzas a 1500 entre temporadas. Los nuevos equipos parten de 1500. La retención se aplica al entrar en una temporada con participación; no se aplica un decaimiento adicional por cada año fuera de la liga. Se incluyen diferencia y equilibrio de fuerza.
- Se incluyen diferencias local–visitante, puntos por partido, diferencia de goles de temporada y forma previa por localía.

Todos los predictores de una fecha se calculan **antes de actualizar cualquier resultado o estadística de ese día**. Los resultados de días pasados actualizan los historiales durante validación y prueba: se simula predicción secuencial, no pronosticar tres temporadas de una sola vez. El marcador y los tiros actuales nunca son entradas del modelo. Las cuotas son las únicas variables del encuentro actual, bajo la hipótesis de disponibilidad previa documentada.

Calidad de tiros por temporada: `calidad_estadisticas.csv`. Los valores negativos y tiros al arco mayores que tiros se tratan como faltantes al construir el historial; no se elimina ningún partido. La cobertura original de cada variable se audita, sin suponer que falta equivale a cero.

## Validación temporal y selección congelada

Se utilizan cuatro cortes expansivos. Para validar 2019/2020 se entrena con temporadas anteriores; luego se hace lo mismo para 2020/2021, 2021/2022 y 2022/2023. Cada corte evalúa 380 partidos, **1.520 en total**. La imputación y el escalado se ajustan dentro de cada entrenamiento.

Después de seleccionar, todos los modelos se ajustan con **9.120 partidos de 1999/2000–2022/2023**. Se evalúan sobre los mismos **1.140 de 2023/2024–2025/2026**. Todos los conjuntos de variables usan las mismas filas y fechas, incluso sin cuotas. Los parámetros y reglas se guardan con una huella antes de evaluar la prueba (`*_seleccion.json`, `*_bloqueo.json`). Los cortes registran fechas máximas de entrenamiento y mínimas de validación.

**Limitación de evaluación:** la prueba ya se observó en la entrega anterior. No se utiliza para elegir hiperparámetros, ventanas, conjuntos ni umbrales en esta iteración, pero no constituye una nueva prueba totalmente ciega. Las cuatro temporadas de validación también se reutilizan para comparar muchas configuraciones; sus métricas pueden ser optimistas. La confirmación requiere temporadas futuras, sin seguir ajustando a esta prueba.

### Conjuntos comparados

| Conjunto | Predictores |
| --- | --- |
| Original_sin_cuotas | 29 |
| Historial_3 | 58 |
| Historial_5 | 58 |
| Historial_10 | 58 |
| Multiventana | 124 |
| Solo_cuotas | 7 |
| Historial_5_cuotas | 65 |
| Multiventana_cuotas | 131 |

`Original_sin_cuotas` reproduce las variables anteriores bajo el mismo protocolo nuevo: ayuda a distinguir el aporte de variables del efecto de disponer de entrenamiento más reciente. La comparación directa con 52,28% también cambia el período de entrenamiento final, por lo que no toda la diferencia puede atribuirse a las cuotas.

### Métodos y búsqueda

Regresión logística con solucionador newton-cholesky (misma función objetivo multinomial con penalización L2), y C de 0,01, 0,1, 1 y 10; árbol con profundidades 3, 5 y 8, mínimo de 30 o 100 partidos por hoja y criterios Gini/entropía. Ambos comparan pesos de clase normales y equilibrados. Se fija semilla 42. Para cada configuración se comparan multiplicadores de empate 1, 1,2, 1,5 y 2. El multiplicador cambia la **decisión de clase**, no las probabilidades originales de ROC y log-loss.

- logistica: 256 reglas de decisión evaluadas en validación, 256 ajustes de entrenamiento entre cuatro cortes
- arbol: 768 reglas de decisión evaluadas en validación, 768 ajustes de entrenamiento entre cuatro cortes

La política principal maximiza accuracy de validación y usa F1 macro para desempatar. La alternativa maximiza F1 macro y desempata por accuracy. No se realiza búsqueda posterior tras observar prueba. Se mantienen los métodos y gráficos de clase: matrices de confusión, precision/recall/F1, ROC multiclase, coeficientes, importancias y árbol.

## Comparación con y sin cuotas

Cada fila elige la mejor configuración de su grupo **por validación**, no por prueba.

| Familia | Cuotas | Variables elegidas | Accuracy CV | Accuracy prueba | F1 macro prueba | Recall empate prueba |
| --- | --- | --- | --- | --- | --- | --- |
| logistica | Sin cuotas | Multiventana | 53.62% | 52.81% | 0.3988 | 1.08% |
| logistica | Con cuotas | Solo_cuotas | 54.54% | 54.47% | 0.4057 | 0.00% |
| arbol | Sin cuotas | Historial_3 | 53.42% | 53.25% | 0.3940 | 0.00% |
| arbol | Con cuotas | Solo_cuotas | 54.34% | 53.25% | 0.4011 | 0.36% |

### Aporte de cuotas manteniendo el mismo historial y los mismos partidos

Se permite optimizar los hiperparámetros de cada conjunto con el mismo protocolo temporal. El cambio mide la diferencia de los modelos seleccionados al añadir cuotas, no un efecto causal.

| Familia | Historial | Sin cuotas | Con cuotas | Cambio (puntos porcentuales) |
| --- | --- | --- | --- | --- |
| logistica | Historial_5 | 52.98% | 53.07% | +0.09 |
| logistica | Multiventana | 52.81% | 51.93% | -0.88 |
| arbol | Historial_5 | 52.11% | 54.04% | +1.93 |
| arbol | Multiventana | 52.72% | 53.60% | +0.88 |

## Capacidad de reconocer empates

Elegido por F1 macro de validación: **arbol / Multiventana_cuotas**, multiplicador de empate **1.0**. En prueba logra accuracy **50.35%**, F1 macro **0.4793**, recall de empate **32.26%** y F1 de empate **0.2975**.

El modelo principal por accuracy reconoce **0.00%** de los empates. Las matrices y reportes completos permiten ver el coste de declarar más empates. No se presenta una accuracy alta ocultando que se ignora una clase.

## Todas las comparaciones finales predefinidas

Precision, recall y F1 macro dan igual peso a las tres clases. Todas las filas tienen 1.140 partidos; no hay filtrado por confianza, cuotas disponibles ni dificultad.

| Familia | Conjunto | Política | Accuracy CV | Accuracy prueba | F1 macro | Recall empate | F1 empate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| logistica | Original_sin_cuotas | accuracy | 53.42% | 52.72% | 0.3884 | 0.00% | 0.0000 |
| logistica | Original_sin_cuotas | empates | 50.79% | 49.21% | 0.4394 | 15.41% | 0.1903 |
| logistica | Historial_3 | accuracy | 52.96% | 53.42% | 0.4019 | 0.72% | 0.0139 |
| logistica | Historial_3 | empates | 51.05% | 49.39% | 0.4327 | 15.77% | 0.1841 |
| logistica | Historial_5 | accuracy | 53.49% | 52.98% | 0.3923 | 0.00% | 0.0000 |
| logistica | Historial_5 | empates | 51.64% | 50.18% | 0.4403 | 16.13% | 0.1915 |
| logistica | Historial_10 | accuracy | 53.62% | 52.54% | 0.3911 | 0.00% | 0.0000 |
| logistica | Historial_10 | empates | 51.51% | 49.04% | 0.4246 | 12.90% | 0.1538 |
| logistica | Multiventana | accuracy | 53.62% | 52.81% | 0.3988 | 1.08% | 0.0208 |
| logistica | Multiventana | empates | 47.43% | 45.79% | 0.4434 | 31.90% | 0.2751 |
| logistica | Solo_cuotas | accuracy | 54.54% | 54.47% | 0.4057 | 0.00% | 0.0000 |
| logistica | Solo_cuotas | empates | 51.32% | 50.18% | 0.4676 | 24.37% | 0.2528 |
| logistica | Historial_5_cuotas | accuracy | 53.68% | 53.07% | 0.4062 | 1.79% | 0.0339 |
| logistica | Historial_5_cuotas | empates | 52.24% | 51.23% | 0.4568 | 19.00% | 0.2208 |
| logistica | Multiventana_cuotas | accuracy | 54.01% | 51.93% | 0.3967 | 1.43% | 0.0264 |
| logistica | Multiventana_cuotas | empates | 51.78% | 49.04% | 0.4340 | 16.49% | 0.1870 |
| arbol | Original_sin_cuotas | accuracy | 53.29% | 51.84% | 0.3834 | 0.72% | 0.0139 |
| arbol | Original_sin_cuotas | empates | 50.13% | 48.68% | 0.4592 | 26.88% | 0.2613 |
| arbol | Historial_3 | accuracy | 53.42% | 53.25% | 0.3940 | 0.00% | 0.0000 |
| arbol | Historial_3 | empates | 49.54% | 48.16% | 0.4567 | 27.24% | 0.2589 |
| arbol | Historial_5 | accuracy | 53.22% | 52.11% | 0.3861 | 0.36% | 0.0068 |
| arbol | Historial_5 | empates | 50.53% | 48.16% | 0.4567 | 27.24% | 0.2589 |
| arbol | Historial_10 | accuracy | 53.42% | 53.25% | 0.3933 | 0.00% | 0.0000 |
| arbol | Historial_10 | empates | 50.39% | 48.51% | 0.4551 | 25.09% | 0.2473 |
| arbol | Multiventana | accuracy | 53.16% | 52.72% | 0.3855 | 0.00% | 0.0000 |
| arbol | Multiventana | empates | 50.46% | 48.16% | 0.4567 | 27.24% | 0.2589 |
| arbol | Solo_cuotas | accuracy | 54.34% | 53.25% | 0.4011 | 0.36% | 0.0071 |
| arbol | Solo_cuotas | empates | 51.91% | 50.53% | 0.4816 | 34.05% | 0.3069 |
| arbol | Historial_5_cuotas | accuracy | 53.88% | 54.04% | 0.4091 | 1.79% | 0.0342 |
| arbol | Historial_5_cuotas | empates | 51.91% | 50.53% | 0.4816 | 34.05% | 0.3069 |
| arbol | Multiventana_cuotas | accuracy | 53.95% | 53.60% | 0.4357 | 7.17% | 0.1146 |
| arbol | Multiventana_cuotas | empates | 51.71% | 50.35% | 0.4793 | 32.26% | 0.2975 |

CSV completos: `*_validacion.csv`, `*_folds.csv`, `*_prueba.csv`, `*_predicciones.csv` y `*_clases.csv`. `resultados_por_temporada.csv` muestra la variación entre temporadas. Las probabilidades de predicción están alineadas en orden H, D, A y log-loss utiliza ese orden correctamente.

## Notebooks y reproducción

Los notebooks 01–08 conservan el orden: recolección validada, EDA, preparación ampliada, logística, árbol de clasificación, árbol de regresión, regresión lineal y K-Means. Los tres últimos conservan sus variables y objetivos anteriores; sus métricas se reproducen, no se atribuyen a esta mejora de clasificación.

Desde la raíz del repositorio, en `premier-league`:

```bash
.venv/bin/python PremierLeague/ejecutar_notebooks.py
.venv/bin/python PremierLeague/pruebas.py
.venv/bin/python PremierLeague/pruebas_mejora.py
.venv/bin/python PremierLeague/generar_readme.py
```

El CSV validado se reutiliza. El notebook 03 genera `datos/mejora/caracteristicas.csv` y las auditorías. Los notebooks 04 y 05 ejecutan la selección temporal y después las evaluaciones congeladas. Se usa el entorno `.venv` existente, con las versiones de `requirements.txt`. Se reutilizaron las bibliotecas instaladas; joblib, ya disponible, se declara explícitamente para ejecutar configuraciones independientes en paralelo. La validación puede reutilizarse si coinciden los datos, el protocolo y el código. El registro de ejecución está en `datos/ejecucion.json`.

## Pruebas y limitaciones

Se verifican las huellas de todos los archivos respaldados y del dataset, la normalización de cuotas, las fuentes permitidas, ausencia de partidos eliminados, orden temporal de los cortes, selección congelada y recálculo de métricas desde predicciones. En memoria se alteran resultados y tiros de una fecha y del futuro: eso no puede modificar los predictores de esa fecha ni de las anteriores. Se contrastan independientemente 40 posiciones históricas, descansos y ventanas de forma/tiros. Los datos alterados son solo una prueba de causalidad; no se guardan ni se usan para entrenar.

Los empates continúan siendo difíciles. Las cuotas sintetizan información externa, pero no garantizan aciertos; su hora exacta de disponibilidad no está registrada. Hay cambios de régimen y cobertura entre temporadas, datos ausentes y equipos ascendidos sin historial. La clasificación histórica usa los criterios principales de desempate y posiciones compartidas; no reconstruye deducciones administrativas de puntos no registradas en el dataset. El descanso no cubre todas las competiciones. El máximo de prueba entre múltiples comparaciones no debe confundirse con rendimiento futuro garantizado.

La entrega anterior permanece intacta en su copia. Los cambios pertenecen únicamente a `PremierLeague` en `premier-league`; `main` y `Codigo/Notebooks` se conservan.
