"""README basado exclusivamente en resultados medidos al entretiempo."""
from pathlib import Path
import json
import pandas as pd
R=Path(__file__).resolve().parents[1];S=R/'results/entretiempo'

def tabla(cols,filas):
    return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(map(str,f))+' |' for f in filas])

def generar():
    resumen=json.loads((S/'resumen.json').read_text())
    pruebas=json.loads((S/'pruebas.json').read_text());assert pruebas['estado']=='OK'
    ejecucion=json.loads((S/'ejecucion.json').read_text());assert len(ejecucion)==6
    calidad=json.loads((S/'calidad.json').read_text())
    plan=json.loads((S/'plan_busqueda.json').read_text())
    seleccion=pd.DataFrame(json.loads((S/'seleccion.json').read_text()))
    resultados=pd.read_csv(S/'comparacion.csv');referencias=pd.read_csv(S/'referencias.csv')
    ens=json.loads((S/'ensamble_prueba.json').read_text());ens_sel=json.loads((S/'ensamble_seleccion.json').read_text())
    ganadores=[]
    for familia,g in seleccion.groupby('familia',sort=False):
        e=g.sort_values(['accuracy','F1_macro'],ascending=False,kind='stable').iloc[0]
        t=resultados[resultados.familia.eq(familia)&resultados.conjunto.eq(e.conjunto)].iloc[0]
        ganadores.append([familia,e.conjunto,f'{e.accuracy:.2%}',f'{t.accuracy:.2%}',f'{t.F1_macro:.4f}',f'{t.recall_empate:.2%}',e.parametros])
    ganadores.append(['Ensamble','Pesos elegidos solo en CV',f"{ens['accuracy_cv']:.2%}",f"{ens['accuracy']:.2%}",f"{ens['F1_macro']:.4f}",f"{ens['recall_empate']:.2%}",str(ens_sel['pesos'])])
    ab=[]
    for r in resultados.itertuples(index=False):ab.append([r.familia,r.conjunto,f'{r.accuracy_cv:.2%}',f'{r.accuracy:.2%}',f'{r.F1_macro:.4f}',f'{r.recall_empate:.2%}'])
    segmentos=[]
    for familia in ['logistica','arbol','random_forest','xgboost']:
        for r in pd.read_csv(S/f'{familia}_segmentos.csv').itertuples(index=False):
            segmentos.append([familia,r.segmento,r.partidos,f'{r.accuracy:.2%}',f'{r.recall_empate:.2%}'])
    counts=[[f,len(ps),len(ps)*5,len(ps)*5*4] for f,ps in plan['familias'].items()]
    total=sum(len(ps)*5*4 for ps in plan['familias'].values())
    texto=f'''# Premier League — resultado final predicho AL ENTRETIEMPO

## Momento de la predicción y resultado real

**Esta entrega predice victoria local, empate o victoria visitante DESPUÉS de terminar la primera mitad.** Utiliza `HTHG`, `HTAG`, `HTR` y diferencia de goles al descanso, junto con cuotas previas e historial. **No es un pronóstico anterior al inicio del partido.**

- Modelo elegido exclusivamente por validación temporal: **{resumen['seleccionado_por_validacion']}**.
- Accuracy GLOBAL de prueba: **{resumen['accuracy_prueba']:.2%}**, sobre **1.140 partidos completos evaluados**, incluidos todos los empatados al descanso.
- Máximo descriptivo entre las 20 configuraciones finalistas y el ensamble: **{resumen['maximo_descriptivo_prueba']:.2%}**. Este máximo no se usa para elegir ni reajustar parámetros.
- Objetivo deseado del **80%: {'alcanzado por el modelo seleccionado' if resumen['objetivo_80_alcanzado'] else 'no alcanzado por el modelo seleccionado'}**. Se publica la cifra realmente medida. No se cambió el denominador, no se inventaron métricas y no se siguió ajustando con resultados de prueba hasta hacer aparecer el objetivo.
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

Faltantes reales en el CSV: HTHG **{calidad['faltantes_originales']['HTHG']}**, HTAG **{calidad['faltantes_originales']['HTAG']}**, HTR **{calidad['faltantes_originales']['HTR']}**. Marcadores parciales negativos o no enteros detectados: HTHG **{calidad['invalidos_HTHG']}**, HTAG **{calidad['invalidos_HTAG']}**. Reconstrucciones de HTR necesarias: **{calidad['HTR_reconstruidos']}**.

Se comprobaron coherencia entre HTR y goles al descanso y que estos no superen los goles finales. Estas comprobaciones de calidad no forman predictores. Si faltara HTR y ambos goles parciales estuvieran observados, se reconstruye únicamente a partir de ellos. Si falta información parcial o histórica se mantiene el encuentro y se usa mediana aprendida SOLO en entrenamiento, con indicadores de ausencia. Una columna completamente vacía en entrenamiento se conserva con valor técnico cero e indicador; no se afirma que ese cero sea observado. En este CSV no faltan los marcadores parciales; sí hay cobertura histórica variable de cuotas y otras estadísticas.

SHA-256 del CSV original: `{calidad['sha256_csv']}`. Se contrastaron fecha, equipos, goles finales y parciales y sus resultados con las 27 temporadas de Football-Data UK; las 10.260 filas coinciden. Evidencia y huellas de origen: `verificacion_origen.csv` y `origen.json`. Auditoría: `results/entretiempo/calidad.json`. Características y conjuntos: `caracteristicas.csv` y `conjuntos.json`. Ningún partido se elimina por ausencia de cuotas o por dificultad.

## Optimización y separación temporal

Para cada conjunto y configuración se validan **2019/2020, 2020/2021, 2021/2022 y 2022/2023**, entrenando cada vez únicamente con temporadas anteriores. Son **1.520 predicciones fuera de muestra temporales**. La mediana, indicadores y escalado se ajustan por separado con el entrenamiento de cada corte; sus matrices se reutilizan entre hiperparámetros que comparten exactamente ese corte.

La política principal maximiza accuracy de validación y desempata con F1 macro. Se comparan estos conjuntos: marcador HT solo, HT con cuotas, HT con historial, HT con cuotas e historial completo y HT con interacciones compactas.

{tabla(['Método','Configuraciones por conjunto','Configuraciones totales','Ajustes de entrenamiento CV'],counts)}

La búsqueda principal comprende **{total} ajustes de entrenamiento** de los cuatro métodos. Se reutilizaron 192 configuraciones completas de logística, árbol y los dos primeros conjuntos de Random Forest, sin cambiar sus parámetros, datos ni cortes; se reconstruyeron sus 48 ajustes ganadores por corte para obtener OOF y comprobar las métricas. La etapa preliminar de Random Forest sin límite de hojas se conserva en archivos de búsqueda inicial y no se mezcla con la nueva rejilla limitada a 64 o 128 árboles y 32 o 64 hojas por árbol, para controlar coste y sobreajuste. En los conjuntos de mayor dimensión, RF compara sqrt y 20% de variables por división. XGBoost compara 80, 160 y 320 iteraciones y profundidades 2, 3 y 5. Las búsquedas preliminares se conservan aparte, sin mezclarlas con la selección principal. No se eliminó ningún partido. Los folds guardados corresponden a los 20 ganadores; las métricas agregadas de todas las configuraciones están en validacion.csv. La búsqueda de logística recorre C y pesos de clase; árbol, profundidad/hojas/criterio/pesos; Random Forest, árboles/profundidad/hojas/variables/pesos/límite de hojas; XGBoost, iteraciones/profundidad/tasa de aprendizaje/muestreo/regularización. En árbol, RF y XGBoost se muestrean configuraciones reproducibles de la rejilla con semilla 42. Se guardan exactamente las configuraciones en `plan_busqueda.json`, métricas en `validacion.csv` y fechas/partidos de cada corte en `folds.csv`.

El ensamble combina probabilidades de los mejores conjuntos de cada familia. Sus pesos no negativos, de suma uno, se seleccionan entre combinaciones prefijadas y 200 muestras reproducibles, usando SOLO predicciones temporales fuera de muestra. La selección de modelos y pesos comparte los datos de validación: su score puede ser optimista; no es una evaluación final independiente.

**Todos los parámetros y pesos quedan congelados antes de evaluar cualquier modelo en prueba.** `seleccion.json`, `ensamble_seleccion.json` y `bloqueo.json` guardan la selección y sus huellas. Después se reentrena con **9.120 partidos de 1999/2000–2022/2023** y se evalúan **los mismos 1.140 de 2023/2024–2025/2026** en todas las variantes.

**Limitación:** la prueba ya se observó en entregas anteriores. No se usa para optimizar esta búsqueda, pero la confirmación requiere un período nuevo y reservado. No se cambian parámetros después de observarla ni se convierte el máximo entre comparaciones en un rendimiento garantizado.

## Resultados de los modelos elegidos por validación

Todos los porcentajes siguientes son globales, con el mismo denominador de 1.140 encuentros. F1 macro da igual importancia a las tres clases. Recall de empate indica qué proporción de empates finales se reconoce.

{tabla(['Familia','Variables elegidas','Accuracy CV','Accuracy prueba','F1 macro prueba','Recall empate prueba','Parámetros/pesos'],ganadores)}

### Referencias al entretiempo

{tabla(['Referencia','Accuracy prueba','F1 macro','Recall empate'],[[r.modelo,f'{r.accuracy:.2%}',f'{r.F1_macro:.4f}',f'{r.recall_empate:.2%}'] for r in referencias.itertuples(index=False)])}

### Todas las comparaciones finalistas

Las configuraciones de esta tabla se eligieron por CV. Se publican también las que empeoran el resultado. El máximo de esta tabla es descriptivo; no se vuelve a ajustar el modelo después de verla.

{tabla(['Familia','Conjunto','Accuracy CV','Accuracy prueba','F1 macro','Recall empate'],ab)}

### Dificultad según marcador del descanso

Estos segmentos son diagnósticos y juntos conservan toda la muestra cuando el marcador parcial está observado. **Una accuracy de 80% o más en partidos con ventaja amplia NO equivale a 80% global.** Se mantienen los partidos empatados y las ventajas mínimas en todas las métricas principales.

{tabla(['Familia','Marcador parcial','Partidos','Accuracy del segmento','Recall empate'],segmentos)}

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

{chr(10).join('- '+c for c in pruebas['controles'])}

Las pruebas contrafactuales alteran en memoria estadísticas finales y verifican que no cambien las entradas del entretiempo. Cambiar HTHG sí debe cambiar su diferencia y sus características; también se simulan faltantes para verificar que la fila se conserva y la imputación no mira el futuro. Esas alteraciones son únicamente datos de prueba en memoria y archivos temporales: no se guardan como partidos reales ni se utilizan para entrenar los resultados publicados.

El objetivo del 80% se informa según la medición global. Para mejorar más podría hacer falta información realmente observada al descanso —por ejemplo tiros, ocasiones o expulsiones con hora de evento— que este CSV no distingue de las estadísticas finales. No es válido utilizar sus totales de final del partido como si fueran conocidos al entretiempo. Los encuentros empatados siguen siendo parte obligatoria de la evaluación.
'''
    (R/'docs/informe_entretiempo.md').write_text(texto,encoding='utf-8');print('README actualizado: predicción AL ENTRETIEMPO y métricas reales.',flush=True)

if __name__=='__main__':generar()
