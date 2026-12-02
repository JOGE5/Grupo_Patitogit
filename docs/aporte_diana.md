# Aporte individual de Diana Alejandra Segales Chuquimia

## Planteamiento y objetivos

El equipo busca anticipar el resultado final de partidos de la Premier League en tres clases: victoria local, empate y victoria visitante. La pregunta de partida es cuánto se puede anticipar antes del inicio con información disponible en ese momento. El pronóstico al descanso responde a una pregunta adicional: cuánto cambia la predicción cuando ya se conoce el marcador parcial.

El objetivo general es identificar patrones históricos y usarlos para orientar una clasificación evaluada en partidos posteriores. Mi aporte se centra en comprobar qué registros y variables pueden utilizarse, explicar los gráficos y conectar los hallazgos con la evaluación. La meta original de 65 % de exactitud se verifica sobre todos los partidos de prueba del escenario correspondiente y se acompaña de F1 macro y recall de empate.

## Qué muestran los gráficos

El [notebook de análisis exploratorio](../notebooks/02_analisis_exploratorio.ipynb) analiza 10.260 partidos de 27 temporadas, de 1999/2000 a 2025/2026, con una fila por partido.

| Resultado | Partidos | Porcentaje |
|---|---:|---:|
| Victoria local | 4.699 | 45,80 % |
| Empate | 2.543 | 24,79 % |
| Victoria visitante | 3.018 | 29,42 % |

- **Barras de resultados.** La victoria local es la clase más frecuente y el empate representa casi uno de cada cuatro partidos. Elegir siempre al local acertaría el 45,80 % de la muestra histórica, con cero empates detectados. Para comparar esa regla con los modelos hay que medirla en la misma prueba. [Conteos originales](../results/eda/distribucion_resultados.csv).
- **Histogramas y boxplots de goles.** Los resultados bajos son frecuentes y el máximo observado es de nueve goles en cada condición. Un punto fuera de los bigotes requiere revisar el partido en la fuente antes de tomar una decisión. Los locales promediaron 1,54 goles y los visitantes 1,18, una diferencia descriptiva de 0,36. El agregado no controla la fortaleza de los clubes ni las diferencias entre temporadas. Evidencia en las celdas de valores atípicos, distribución de goles y localía.
- **Dispersión y correlación.** Los remates a puerta muestran mayor asociación con los goles del mismo encuentro (0,439 de local y 0,458 de visitante) que los remates totales (0,290 y 0,322). Hay 9.880 partidos con remates registrados. La asociación no permite atribuir una causa. Para predecir antes del inicio, estas estadísticas se pueden usar como historial de encuentros anteriores.
- **Calidad.** Trece columnas carecen de valores, las cuatro variables de remates tienen 380 ausencias cada una y no hay claves repetidas de fecha y equipos. Una ausencia de registro no indica cero remates. [Auditoría de columnas](../results/eda/calidad_variables.csv).

## Cómo se aplica a la evaluación

El desbalance explica por qué, además de la exactitud, importa cuántos empates logra detectar el modelo. El F1 macro asigna el mismo peso a las tres clases. La prueba cronológica aproxima el uso del modelo en fechas posteriores. Los goles finales y los remates finales del encuentro en curso se usan para describirlo o comprobar su resultado después de terminado.

El [README del proyecto](../README.md) reporta 54,47 % de exactitud antes del partido para la opción seleccionada por validación temporal y 62,54 % para la regresión logística al descanso. La meta original de 65 % no se alcanza en prueba, tampoco en el escenario al descanso. La disponibilidad del marcador parcial explica por qué esa cifra responde a otro momento de decisión.

## Diapositiva y defensa

**Título sugerido.** Casi uno de cada cuatro partidos termina empatado.

Usar el gráfico de barras del notebook y resaltar la barra de empate. Guion: «Revisé 10.260 partidos. La victoria local fue la clase más frecuente, con 45,80 %, y el 24,79 % acabó empatado. Si pronosticamos victoria local todo el tiempo, acertamos parte de los partidos pero perdemos todos los empates. Por eso miramos el rendimiento por clase antes de decidir si el modelo sirve».
