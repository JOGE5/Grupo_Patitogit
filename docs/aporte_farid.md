# Aporte individual — Farid

**Rama:** `feat/farid` · **Proyecto:** análisis de partidos de la Premier League.

## 1. Alcance y evidencia

El aporte consiste en revisar e interpretar los resultados existentes de los notebooks [08 — K-Means](../notebooks/08_kmeans.ipynb) y [14 — Comparación al entretiempo](../notebooks/14_comparacion_entretiempo.ipynb). Se añaden explicaciones en Markdown sin cambiar código, salidas guardadas, datos, parámetros ni etiquetas. La revisión parte de la versión de develop `5420a172`.

Los experimentos responden a preguntas distintas: el 08 busca perfiles de partidos **antes de comenzar** mediante aprendizaje no supervisado; el 14 predice el resultado final **al descanso** mediante clasificación supervisada. No se compara silueta con accuracy como si fueran la misma métrica.

## 2. Notebook 08 — Agrupación K-Means

### Preparación y selección de K

Se utilizan 29 variables prepartido y 10.260 encuentros: 8.360 de entrenamiento, 760 de validación y 1.140 de prueba en orden temporal. StandardScaler y K-Means se ajustan únicamente con entrenamiento; el resultado real no interviene en la agrupación. K-Means minimiza la suma de distancias euclídeas cuadradas a los centroides.

| K | Inercia | Silueta |
|---:|---:|---:|
| 2 | 189482,47 | 0,1985 |
| 3 | 164953,50 | 0,1632 |
| 4 | 154893,52 | 0,1453 |
| 5 | 146469,35 | 0,1307 |
| 6 | 136753,80 | 0,1251 |
| 7 | 130200,74 | 0,1258 |
| 8 | 125761,80 | 0,1187 |

Fuente: [kmeans_metricas.csv](../results/prepartido/kmeans_metricas.csv). Valores redondeados a partir de los archivos del proyecto.

El gráfico del codo muestra la mayor caída de inercia entre K=2 y K=3 (24.528,97), dentro del rango ensayado. Al crecer K, la inercia disminuye por construcción; elegir el menor valor conduciría a K=8 sin justificar mayor utilidad. El gráfico no demuestra un codo inequívoco. La regla implementada elige **K=2**, por máxima silueta entre 2 y 8.

La silueta compara cohesión y separación (rango -1 a 1). El valor 0,1985 muestra una separación limitada; no respalda grupos perfectamente diferenciados. Se calcula en una muestra de hasta 2.000 partidos de entrenamiento con semilla 42, mientras que los centroides se ajustan sobre todo el entrenamiento con 10 inicializaciones. Davies-Bouldin de entrenamiento es 1,7905 y la silueta de prueba, 0,2127 ([resumen](../results/prepartido/kmeans_resumen.json)). No se debe interpretar el pequeño aumento de silueta como una mejora demostrada: cambian la muestra y el conjunto evaluado.

### PCA y gráficos de los grupos

El diagrama de dispersión muestra los partidos de entrenamiento en dos componentes principales del espacio estandarizado. Los colores representan el cluster asignado por K-Means antes de proyectar; las coordenadas no equivalen a goles ni probabilidades. PCA facilita la inspección visual, pero dos dimensiones no representan necesariamente todas las relaciones originales. El notebook no reporta varianza explicada ni cargas, por lo que no se cuantifica la información retenida ni se atribuye cada eje a una característica.

La barra de frecuencias muestra cuántos partidos se asignan a cada grupo en los tres conjuntos, no aciertos ni errores. A partir de [kmeans_partidos.csv](../results/prepartido/kmeans_partidos.csv) y [kmeans_perfiles.csv](../results/prepartido/kmeans_perfiles.csv), y de la tabla de resultados reales guardada en el notebook:

| Indicador | Cluster 0 | Cluster 1 |
|---|---:|---:|
| Partidos | 5233 (51,0 %) | 5027 (49,0 %) |
| Diferencia Elo media (local - visitante) | +98,75 | -102,88 |
| Diferencia media de puntos por partido | +0,50 | -0,58 |
| Victoria local | 57,9 % | 33,2 % |
| Empate | 23,7 % | 25,9 % |
| Victoria visitante | 18,3 % | 40,9 % |

El cluster 0 describe ventaja relativa local; el 1, ventaja relativa visitante. Los perfiles contienen todos los conjuntos y el resultado final se usa a posteriori. No son probabilidades calibradas para nuevos partidos, y las etiquetas 0 y 1 no representan clases de resultados. Las proporciones pueden no sumar exactamente 100 % por redondeo.

## 3. Notebook 14 — Comparación al entretiempo

### Protocolo

Se conservan 10.260 partidos: 9.120 anteriores a 2023/2024 para desarrollo y 1.140 desde esa temporada para prueba. Se comparan cinco conjuntos de variables para cada familia (logística, árbol de decisión, Random Forest y XGBoost), además del ensamble temporal. HT indica entretiempo; las cuotas son previas al partido. Las configuraciones se seleccionan por validación temporal, sin ajustar hiperparámetros a la prueba.

| Modelo / configuración | Accuracy prueba | F1 macro | Recall empate |
|---|---:|---:|---:|
| Mantener resultado HT | 57,46 % | 0,5675 | 0,5412 |
| Líder HT o favorito por cuotas | 60,88 % | 0,4596 | 0,0000 |
| Logística / HT_cuotas | 62,54 % | 0,5665 | 0,2401 |
| Árbol / HT_historial | 60,79 % | 0,5771 | 0,3728 |
| Random Forest / HT_cuotas | 62,89 % | 0,5734 | 0,2581 |
| XGBoost / HT_cuotas | 62,54 % | 0,5677 | 0,2437 |
| Ensamble temporal (elegido) | 62,63 % | 0,5688 | 0,2473 |

Fuentes: [comparacion.csv](../results/entretiempo/comparacion.csv), [referencias.csv](../results/entretiempo/referencias.csv), [ensamble_prueba.json](../results/entretiempo/ensamble_prueba.json). La tabla presenta configuraciones ilustrativas y no implica selección por prueba.

### Interpretación de accuracy y F1

El primer gráfico agrupa las 20 configuraciones por conjunto de variables y familia. Con Solo_HT se obtiene entre 58,51 % y 58,77 %; con HT_cuotas, entre 62,11 % y 62,89 %. La información de cuotas aporta una mejora descriptiva frente a usar únicamente el descanso en las cuatro familias. El historial y las interacciones no mejoran necesariamente todas las configuraciones. La línea del 80 % es la meta; ninguna barra la alcanza.

El segundo gráfico evalúa F1 macro, que promedia F1 de las tres clases con igual peso. El mayor valor entre esas 20 configuraciones es 0,5771 del árbol con HT_historial, distinto del máximo de accuracy (Random Forest con HT_cuotas, 62,89 %). La referencia líder/favorito logra 60,88 % de accuracy pero recall de empate cero. Esto ilustra por qué conviene revisar también rendimiento por clase.

En la comparación de probabilidades, logística con HT_cuotas obtiene log loss 0,8308 y Random Forest con HT_cuotas, 0,8347. Menor log loss es preferible en el mismo conjunto de prueba, pero no demuestra calibración por sí sola. Los gráficos del notebook no incluyen el ensamble ni las referencias, que se informan por separado.

### Selección final

El [ensamble temporal](../results/entretiempo/ensamble_seleccion.json) combina probabilidades con pesos elegidos sobre predicciones temporales fuera de muestra: logística 63,13 %, árbol 0,75 %, Random Forest 34,02 % y XGBoost 2,10 % (redondeados). Su accuracy de validación es 65,33 %. La selección por validación determina el modelo final.

El [resumen oficial](../results/entretiempo/resumen.json) informa 62,63 % de accuracy en prueba (714/1.140). Esto supone +5,18 puntos porcentuales sobre mantener el descanso y +1,75 frente a líder/favorito. Random Forest con HT_cuotas alcanza un máximo descriptivo de 62,89 % (717/1.140): tres aciertos más no bastan para demostrar superioridad general sin estimar incertidumbre y comparar los errores de forma pareada. No corresponde reemplazar el ensamble por ese resultado de prueba.

**La meta de 80 % no se alcanzó:** el modelo elegido queda a 17,37 puntos porcentuales. La evaluación es retrospectiva al descanso y no representa una predicción prepartido ni una garantía de ganancias.

## 4. Limitaciones y próximos pasos

- K-Means usa distancias euclídeas y favorece grupos compactos; valores extremos y variables correlacionadas pueden afectar el resultado aun con escalado. La búsqueda de K es limitada y los perfiles no equivalen a clasificación supervisada. Sería útil evaluar estabilidad con varias semillas y ventanas temporales, además de varianza y cargas de PCA.
- El conjunto de prueba ya fue consultado en entregas previas, como advierte el resumen. Se necesita una temporada futura no consultada para confirmar generalización. No se recomienda ajustar de nuevo con la prueba actual.
- El empate sigue siendo difícil de recuperar (24,73 % de recall para el ensamble). Conviene analizar errores por clase y temporada, disponibilidad de cuotas, cambio de distribución y calibración; no eliminar partidos para elevar accuracy.
- No se estimaron intervalos de incertidumbre ni se hizo una comparación pareada. Las diferencias observadas no se presentan como estadísticamente significativas.

## 5. Conclusión

K-Means permite explorar dos perfiles de ventaja relativa, con separación modesta; aporta comprensión de los datos, no predicción directa. Al descanso, el ensamble temporal elegido por validación mejora las referencias en accuracy, pero aún tiene limitaciones para distinguir empates y no satisface el objetivo del 80 %. La principal contribución de esta revisión es explicar qué significan los resultados, qué no permiten concluir y cómo preservar una comparación temporal honesta.

**Verificación del aporte:** se contrastaron las salidas existentes con los CSV y JSON versionados; se comprobó que los notebooks siguen siendo JSON válido y que todas las celdas originales, sus salidas y metadatos se conservan. El aporte es documental; no corresponde a una nueva ejecución de los entrenamientos ni a un nuevo cálculo de PCA.
