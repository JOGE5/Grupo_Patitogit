# Correcciones solicitadas en la defensa

## Métrica principal y meta
La métrica principal es accuracy global (aciertos / total). La meta original del informe es 65%; la meta experimental posterior fue 80%. No se alcanzaron en prueba. No confundir la meta con los resultados ni con los segmentos de partidos.

| Momento | Referencia / modelo | Aciertos de 1.140 | Accuracy |
|---|---|---:|---:|
| Prepartido | Favorito de cuotas | 618 | 54,21% |
| Prepartido | Regresión logística | 621 | 54,47% |
| Entretiempo | Mantener marcador parcial | 655 | 57,46% |
| Entretiempo | Líder HT o favorito de cuotas | 694 | 60,88% |
| Entretiempo | Ensamble elegido por validación | 714 | 62,63% |
| Entretiempo | Random Forest (máximo descriptivo) | 717 | 62,89% |

Los aciertos se recalcularon directamente de los CSV de predicciones. Ver [tabla](../results/metricas_base_defensa.csv) y [notebook 15](../notebooks/15_metricas_base_e_importancia.ipynb) para reproducirlos.

## Importancia de variables
Mostrar el gráfico de importancia del [notebook 12](../notebooks/12_random_forest_entretiempo.ipynb). El anexo 15 vuelve a extraer los valores del modelo guardado, sin reentrenarlo. Explicar que el bosque utiliza datos del descanso y probabilidades de cuotas anteriores al inicio, y que la reducción de impureza representa importancia para el modelo, no causalidad.

## Conclusiones para las diapositivas
- La predicción previa alcanza 54,47%; solo tres aciertos adicionales frente al favorito de cuotas.
- Con el marcador parcial, el ensamble alcanza 62,63%, mejorando 1,75 puntos porcentuales frente a la referencia de 60,88% que usa el descanso y las cuotas.
- Random Forest llega a 62,89% como máximo observado; los empates siguen siendo difíciles.
- No se alcanzó el 65% global. La evaluación es retrospectiva; confirmar con temporadas futuras sin reutilizar prueba.

## Reproducción
Abrir el notebook 15 en el entorno .venv del proyecto y ejecutar sus celdas. Las métricas de la tabla se verificaron independientemente desde los CSV; la ejecución completa del nuevo anexo y la exportación de sus figuras deben realizarse en el entorno local. Los 14 notebooks anteriores permanecen sin cambios en su ejecución.
