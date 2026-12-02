# Aporte individual — Felipe

## Alcance de la revisión

Se revisaron los notebooks de la rama `feat/felipe`:

- `notebooks/04_regresion_logistica.ipynb`: regresión logística para clasificar el resultado final del partido (victoria local, empate o victoria visitante), con configuraciones con y sin cuotas.
- `notebooks/07_regresion_lineal.ipynb`: regresión lineal para estimar la cantidad total de goles del partido.
- `notebooks/10_logistica_entretiempo.ipynb`: regresión logística para predecir el resultado final usando información disponible al descanso.

Las cifras de este documento se transcriben de las salidas guardadas en los notebooks de esta rama. No se modificaron ni recalcularon las métricas.

---

## 1. Notebook 04 — Regresión logística prepartido

### Protocolo

El notebook compara ocho conjuntos de variables y conserva todos los partidos. La selección se realiza mediante validación temporal en cuatro temporadas (2019/2020 a 2022/2023), entrenando cada corte solo con temporadas anteriores. La evaluación final usa 1.140 partidos de 2023/2024 a 2025/2026, con configuraciones congeladas.

El notebook advierte que esas temporadas ya se habían evaluado en la entrega anterior. Por tanto, aunque no se reajustan parámetros con ellas en este experimento, no constituyen una prueba completamente nueva y ciega. Se necesitan temporadas futuras para confirmar la generalización.

### Resultados

La configuración elegida por accuracy de validación es **Solo_cuotas**, con accuracy de validación de **54,54 %**. En la evaluación final registra:

| Métrica | Resultado |
|---|---:|
| Accuracy | 54,47 % |
| F1 macro | 0,406 |
| Recall de empate | 0,00 % |
| F1 de empate | 0,000 |
| Partidos evaluados | 1.140 |

El reporte por clase muestra:

| Clase | Precisión | Recall | F1 |
|---|---:|---:|---:|
| Empate | 0,000 | 0,000 | 0,000 |
| Victoria local | 0,556 | 0,823 | 0,663 |
| Victoria visitante | 0,526 | 0,585 | 0,554 |

La meta del 65 % no se alcanza. Aunque la accuracy global supera ligeramente la mitad de los partidos, el modelo seleccionado por accuracy no reconoce los empates en esta prueba. Por ello, la accuracy por sí sola oculta un problema importante de rendimiento entre clases.

El notebook también presenta una política alternativa que prioriza F1 macro. Para **Solo_cuotas** con esa política, la prueba registra accuracy de **50,18 %**, F1 macro de **0,468**, recall de empate de **24,37 %** y F1 de empate de **0,253**. Esta alternativa reconoce más empates, pero reduce la accuracy global. Es un intercambio entre rendimiento agregado y cobertura de la clase empate, no una mejora absoluta en todas las métricas.

### Interpretación y limitaciones

- La accuracy representa la proporción total de predicciones correctas.
- El F1 macro promedia el F1 de las clases con el mismo peso, por lo que permite ver mejor los desequilibrios.
- El recall de empate mide qué proporción de los empates reales fue identificada.
- Aumentar el peso de la probabilidad de empate cambia la clase predicha; no cambia las probabilidades originales utilizadas para ROC y log-loss.
- Los coeficientes e importancias representan asociaciones aprendidas por el modelo, no efectos causales. En el notebook se muestran gráficamente; no se presenta en la salida revisada una tabla numérica completa de coeficientes por clase.
- La evaluación final no debe utilizarse para escoger retrospectivamente la mejor configuración: hacerlo produciría una estimación optimista.

---

## 2. Notebook 07 — Regresión lineal de goles totales

### Objetivo y evaluación

Este notebook estima una variable numérica: los goles totales del partido. No convierte victoria, empate y derrota en una escala numérica. La partición temporal contiene 8.360 registros de entrenamiento, 760 de validación y 1.140 de prueba.

Se compara la regresión lineal con una referencia constante que predice el promedio de goles del entrenamiento.

| Métrica | Referencia promedio | Regresión lineal |
|---|---:|---:|
| MSE | 2,7481 | 2,6804 |
| MAE | 1,3218 | 1,3001 |
| R² | -0,0367 | -0,0112 |

La regresión lineal reduce ligeramente el error frente a la referencia: el MAE es aproximadamente **1,30 goles** y el MSE es **2,6804**. Sin embargo, el R² es **-0,0112**, por lo que el modelo sigue explicando muy poco la variabilidad del objetivo y queda por debajo de la referencia ideal de R² = 0 calculada sobre el propio conjunto de prueba.

El MAE indica el error absoluto medio en goles. El MSE penaliza más los errores grandes porque eleva las diferencias al cuadrado. R² compara el ajuste con una predicción constante basada en la media del conjunto evaluado; un valor negativo indica que el modelo rinde peor que esa referencia en prueba. Estas métricas no son accuracy y no deben compararse directamente con las de clasificación.

### Coeficientes y errores

Las variables se estandarizan antes del ajuste. Por ello, los coeficientes del modelo expresan el cambio estimado en goles totales asociado a un aumento de una desviación estándar en la variable, manteniendo constantes las demás variables del modelo lineal.

Para el análisis OLS complementario, el notebook elimina una columna redundante mediante descomposición QR y calcula errores estándar y p-valores robustos HC3 usando solo entrenamiento. Entre los coeficientes con p-valor HC3 menor que 0,05 aparecen:

| Variable | Coeficiente | p-valor HC3 |
|---|---:|---:|
| elo_local | 0,5059 | 0,000050 |
| expectativa_elo | -0,5135 | 0,003929 |
| puntos_visitante | -0,1629 | 0,010325 |
| elo_visitante | -0,2740 | 0,042686 |

El signo positivo indica asociación con una estimación mayor de goles totales; el signo negativo indica asociación con una estimación menor, según la codificación y estandarización del conjunto. No significa que modificar esa variable cause el cambio indicado.

### Limitaciones

- El R² negativo evidencia capacidad explicativa insuficiente en el conjunto de prueba.
- El error medio de 1,30 goles puede ser relevante para un objetivo de conteo de goles.
- Los p-valores HC3 son exploratorios: el ajuste robusto no elimina la dependencia temporal ni la posible dependencia entre partidos de un mismo equipo.
- La significancia estadística no demuestra causalidad.
- La regresión lineal puede producir predicciones no enteras y no impone por sí sola que los goles sean valores enteros no negativos.

---

## 3. Notebook 10 — Regresión logística al entretiempo

### Protocolo

Este notebook predice el resultado final usando variables disponibles al descanso. La selección de cinco combinaciones de variables y sus parámetros se realiza en el notebook 09, con cortes anteriores a 2023/2024. Se entrena con **9.120 partidos** y se evalúa con **1.140 partidos** de las tres temporadas siguientes. No se filtran partidos por confianza o dificultad.

La combinación elegida por validación es **HT_cuotas**, con regularización C = 10 y sin ponderación de clases.

### Resultados de prueba

| Métrica | Resultado |
|---|---:|
| Accuracy | 62,54 % |
| Precisión macro | 0,576 |
| Recall macro | 0,574 |
| F1 macro | 0,567 |
| Recall de empate | 24,01 % |
| F1 de empate | 0,298 |
| Log-loss | 0,8308 |
| Partidos evaluados | 1.140 |

Reporte por clase:

| Clase | Precisión | Recall | F1 |
|---|---:|---:|---:|
| Victoria local | 0,663 | 0,805 | 0,727 |
| Empate | 0,394 | 0,240 | 0,298 |
| Victoria visitante | 0,670 | 0,678 | 0,674 |

La accuracy global es **62,54 %**, pero el recall de empate es de solo **24,01 %**. El modelo identifica mejor las victorias locales y visitantes que los empates. Por tanto, no es correcto describirlo como igualmente preciso para los tres resultados.

### Interpretación y limitaciones

- La regularización C controla la fuerza de regularización: un C mayor implica una regularización más débil. El notebook seleccionó C = 10 para HT_cuotas mediante validación, no por inspección de la prueba.
- Log-loss evalúa la calidad de las probabilidades predichas y penaliza las probabilidades muy seguras cuando son incorrectas; menor es mejor.
- La matriz de confusión y las métricas por clase permiten localizar los errores que la accuracy global no muestra.
- El notebook informa accuracy global sin filtrar: los resultados por segmentos del marcador al descanso son diagnósticos y no sustituyen la métrica global.
- La accuracy de 92,79 % en el segmento con diferencia de al menos dos goles corresponde solo a 208 partidos; no representa el rendimiento general del modelo.
- Los coeficientes se presentan gráficamente. Su signo y magnitud describen asociaciones del modelo, no causalidad.
- La prueba cubre tres temporadas ya identificadas en el proyecto; una evaluación con temporadas futuras permitiría comprobar mejor la generalización.

---

## 4. Conclusiones del aporte

1. Los notebooks tienen objetivos distintos y sus métricas no deben mezclarse: el 04 y el 10 son clasificadores multiclase; el 07 es una regresión numérica de goles.
2. En el notebook 04, la configuración elegida por accuracy obtiene 54,47 %, pero no identifica empates en la prueba. La política orientada a F1 macro recupera parte de los empates y sacrifica accuracy.
3. En el notebook 07, el MAE es 1,30 goles y el R² es negativo. La mejora frente a la referencia promedio es pequeña y no permite afirmar que el modelo explique bien los goles totales.
4. En el notebook 10, la accuracy alcanza 62,54 %, pero el recall de empate permanece bajo (24,01 %). Se debe comunicar el rendimiento por clase y no solo la accuracy.
5. Los coeficientes son asociaciones condicionadas por las variables y el preprocesamiento. Los p-valores HC3 del notebook 07 son exploratorios y no establecen causalidad.
6. No se propone aumentar artificialmente las métricas ni ocultar limitaciones. La mejora futura debe evaluarse con validación temporal y datos de temporadas no utilizadas anteriormente.

## 5. Archivos revisados

- `notebooks/04_regresion_logistica.ipynb`
- `notebooks/07_regresion_lineal.ipynb`
- `notebooks/10_logistica_entretiempo.ipynb`

Este documento resume las salidas existentes en la rama `feat/felipe`; no modifica los resultados almacenados en los notebooks.
