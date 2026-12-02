"""Publica resultados de mejora y límites a partir de los CSV reales."""
from pathlib import Path
import json
import pandas as pd
R=Path(__file__).resolve().parents[1];S=R/'results/mejora'

def tabla(cols,filas):
    return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(map(str,f))+' |' for f in filas])

def generar():
    if (R/'results/entretiempo/resumen.json').exists():
        from resumen_entretiempo import generar as generar_ht
        return generar_ht()
    assert json.loads((S/'pruebas.json').read_text())['estado']=='OK'
    ejecucion=json.loads((R/'results/auditorias/ejecucion.json').read_text());assert len(ejecucion)==8
    protocolo=json.loads((S/'protocolo.json').read_text())
    finales=[];selecciones=[]
    for familia in ['logistica','arbol']:
        finales.append(pd.read_csv(S/f'{familia}_prueba.csv'))
        e=pd.DataFrame(json.loads((S/f'{familia}_seleccion.json').read_text()));e['familia']=familia;selecciones.append(e)
    final=pd.concat(finales,ignore_index=True);sel=pd.concat(selecciones,ignore_index=True)
    def elegir(bloque,politica='accuracy'):
        orden=['accuracy','F1_macro'] if politica=='accuracy' else ['F1_macro','accuracy']
        e=bloque[bloque.politica.eq(politica)].sort_values(orden,ascending=False,kind='stable').iloc[0]
        f=final[(final.familia==e.familia)&(final.conjunto==e.conjunto)&(final.politica==politica)].iloc[0]
        return e,f
    e,principal=elegir(sel)
    ee,empates=elegir(sel,'empates')
    maximo=final.sort_values(['accuracy','F1_macro'],ascending=False,kind='stable').iloc[0]
    comparaciones=[];mejores=[]
    for fam in ['logistica','arbol']:
        for mercado in [False,True]:
            bloque=sel[(sel.familia==fam)&sel.conjunto.isin(['Solo_cuotas','Historial_5_cuotas','Multiventana_cuotas']).eq(mercado)]
            c,f=elegir(bloque)
            mejores.append([fam,'Con cuotas' if mercado else 'Sin cuotas',c.conjunto,f'{c.accuracy:.2%}',f'{f.accuracy:.2%}',f'{f.F1_macro:.4f}',f'{f.recall_empate:.2%}'])
        for base in ['Historial_5','Multiventana']:
            a=final[(final.familia==fam)&final.conjunto.eq(base)&final.politica.eq('accuracy')].iloc[0]
            b=final[(final.familia==fam)&final.conjunto.eq(base+'_cuotas')&final.politica.eq('accuracy')].iloc[0]
            comparaciones.append([fam,base,f'{a.accuracy:.2%}',f'{b.accuracy:.2%}',f'{100*(b.accuracy-a.accuracy):+.2f}'])
    rows=[]
    for f in final.itertuples(index=False):rows.append([f.familia,f.conjunto,f.politica,f'{f.accuracy_cv:.2%}',f'{f.accuracy:.2%}',f'{f.F1_macro:.4f}',f'{f.recall_empate:.2%}',f'{f.F1_empate:.4f}'])
    cobertura=pd.read_csv(S/'cobertura_fuentes.csv',index_col=0)
    cuotas=pd.read_csv(S/'probabilidades_cuotas.csv')
    n_cuotas=int(cuotas.mercado_faltante.eq(0).sum())
    n_cuotas_texto=format(n_cuotas,',').replace(',','.')
    test=cuotas[cuotas.temporada>='2023/2024'];n_test=int(test.mercado_faltante.eq(0).sum())
    calidad=pd.read_csv(S/'calidad_cuotas.csv');estad=pd.read_csv(S/'calidad_estadisticas.csv')
    mercado=json.loads((S/'baseline_mercado.json').read_text())
    conjuntos=json.loads((S/'conjuntos.json').read_text())
    cuenta=[]
    for fam in ['logistica','arbol']:
        cv=pd.read_csv(S/f'{fam}_validacion.csv');fold=pd.read_csv(S/f'{fam}_folds.csv')
        cuenta.append(f"{fam}: {len(cv)} reglas de decisión evaluadas en validación, {len(fold.drop_duplicates(['conjunto','parametros','temporada']))} ajustes de entrenamiento entre cuatro cortes")
    # Accuracy por temporada para detectar cambios de distribución, sin volver a ajustar.
    por_temporada=[]
    for fam in ['logistica','arbol']:
        pred=pd.read_csv(S/f'{fam}_predicciones.csv')
        for (modelo,temp),d in pred.groupby(['modelo','temporada']):
            por_temporada.append({'familia':fam,'modelo':modelo,'temporada':temp,'partidos':len(d),'accuracy':d.resultado_real.eq(d.prediccion).mean()})
    pd.DataFrame(por_temporada).to_csv(S/'resultados_por_temporada.csv',index=False)
    anterior=R/'docs/historico/resultados_anteriores/607613b1'
    nombre_previo='regresion_logistica' if principal.familia=='logistica' else 'arbol_decision'
    previo=pd.read_csv(anterior/'results/prepartido'/f'{nombre_previo}_metricas.csv',index_col=0).loc['Ajustado','Accuracy']
    meta=json.loads((R/'results/auditorias/validacion.json').read_text())
    texto=f'''# Premier League — mejora de clasificación con y sin cuotas

## Resultado real y estado de la entrega

- **10.260 partidos conservados**, sin eliminar encuentros difíciles ni modificar el CSV original.
- Modelo principal seleccionado por validación temporal: **{principal.familia} / {principal.conjunto}**. Accuracy de validación **{e.accuracy:.2%}**; accuracy de prueba **{principal.accuracy:.2%}**, F1 macro **{principal.F1_macro:.4f}**, recall de empate **{principal.recall_empate:.2%}**.
- Objetivo del **65%: {'alcanzado' if principal.accuracy>=.65 else 'no alcanzado'}** por el modelo seleccionado.
- Máximo observado entre las **32 comparaciones predefinidas**: **{maximo.accuracy:.2%}** ({maximo.familia}, {maximo.conjunto}, política {maximo.politica}). Es un máximo descriptivo de prueba; **no se usa para elegir ni reajustar el modelo**.
- Cambio frente al 52,28% anterior: **{(principal.accuracy-previo)*100:+.2f} puntos porcentuales**. El entrenamiento final ahora llega hasta 2022/2023; la comparación emparejada posterior permite separar mejor los aportes.
- Referencia sin entrenar que elige el favorito de las cuotas: **{mercado['accuracy']:.2%}** en los 1.140 partidos de prueba, con recall de empate **{mercado['recall_empate']:.2%}**.
- Diferencia del modelo principal frente al favorito de cuotas: **{(principal.accuracy-mercado['accuracy'])*100:+.2f} puntos porcentuales**. Una ventaja pequeña en esta muestra no demuestra una mejora estable.
- Ocho notebooks ejecutados en orden con `.venv`, salidas y gráficos guardados; pruebas de integridad, causalidad temporal, selección y métricas: **OK**.

## Copia de la entrega anterior

La entrega de accuracy **52,28%** de ambos clasificadores ajustados se conserva en [docs/historico/resultados_anteriores/607613b1](docs/historico/resultados_anteriores/607613b1/README.md): ocho notebooks ejecutados, README, código de reproducción, datos preparados, métricas y predicciones. `MANIFIESTO.json` registra las huellas de sus archivos y del CSV original. La copia se creó antes de modificar los notebooks.

`results/prepartido` y `data/processed/prepartido` mantienen las salidas del protocolo anterior para los notebooks de regresión y K-Means. **Los resultados de esta mejora están en `results/mejora`**. No se debe confundir ambas entregas. El proyecto anterior de `Codigo/Notebooks` se conserva.

## Datos, cobertura y calidad de cuotas

Fuente: [Football-Data UK](https://www.football-data.co.uk/englandm.php). Temporadas 1999/2000–2025/2026, 380 partidos por temporada. La verificación previa contrastó fecha, equipos, goles y resultado de los 10.260 partidos con los archivos fuente. El hash del CSV sigue siendo `{meta['sha256']}`. No se volvió a descargar ni se generaron partidos.

Se detectaron **{calidad.fuente.nunique()} familias de ternas 1X2**, incluyendo las de cierre que solo se auditan. Se publican por fuente y temporada los valores inválidos, ausencias, cobertura, margen mediano y márgenes atípicos en `calidad_cuotas.csv`.

- Ternas previas utilizables: **{n_cuotas_texto} / 10.260** ({n_cuotas/10260:.2%}).
- En prueba: **{n_test} / 1.140** ({n_test/1140:.2%}).
- Prioridad fija: **Avg → BbAv → B365 → WH → IW**. Se usa una terna completa de una sola fuente. La prioridad depende de semántica y disponibilidad, no de aciertos.
- Solo se aceptan cuotas finitas mayores que uno. Los partidos sin terna válida permanecen con valores faltantes y un indicador; la mediana se aprende en cada entrenamiento. Esa imputación no es una cuota observada.
- Se excluyen cuotas de cierre (C), máximos entre casas y Pinnacle. La [documentación oficial](https://www.football-data.co.uk/data.php) advierte de cotizaciones desactualizadas de Pinnacle desde el 23/07/2025.

Las [notas de las columnas](https://www.football-data.co.uk/notes.txt) distinguen las cuotas previas al cierre de las de cierre. **No hay una marca temporal por observación**: se supone que la cuota registrada ya estaba disponible al hacer la predicción. No se afirma que sea cuota de apertura ni una señal conocida varios días antes. Es una limitación del backtest con cuotas.

### Fuente utilizada por temporada

{tabla(['Temporada']+list(cobertura.columns),[[temp]+[int(v) for v in fila] for temp,fila in cobertura.iterrows()])}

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

{tabla(['Conjunto','Predictores'],[[nombre,len(cols)] for nombre,cols in conjuntos.items()])}

`Original_sin_cuotas` reproduce las variables anteriores bajo el mismo protocolo nuevo: ayuda a distinguir el aporte de variables del efecto de disponer de entrenamiento más reciente. La comparación directa con 52,28% también cambia el período de entrenamiento final, por lo que no toda la diferencia puede atribuirse a las cuotas.

### Métodos y búsqueda

Regresión logística con solucionador newton-cholesky (misma función objetivo multinomial con penalización L2), y C de 0,01, 0,1, 1 y 10; árbol con profundidades 3, 5 y 8, mínimo de 30 o 100 partidos por hoja y criterios Gini/entropía. Ambos comparan pesos de clase normales y equilibrados. Se fija semilla 42. Para cada configuración se comparan multiplicadores de empate 1, 1,2, 1,5 y 2. El multiplicador cambia la **decisión de clase**, no las probabilidades originales de ROC y log-loss.

{chr(10).join('- '+x for x in cuenta)}

La política principal maximiza accuracy de validación y usa F1 macro para desempatar. La alternativa maximiza F1 macro y desempata por accuracy. No se realiza búsqueda posterior tras observar prueba. Se mantienen los métodos y gráficos de clase: matrices de confusión, precision/recall/F1, ROC multiclase, coeficientes, importancias y árbol.

## Comparación con y sin cuotas

Cada fila elige la mejor configuración de su grupo **por validación**, no por prueba.

{tabla(['Familia','Cuotas','Variables elegidas','Accuracy CV','Accuracy prueba','F1 macro prueba','Recall empate prueba'],mejores)}

### Aporte de cuotas manteniendo el mismo historial y los mismos partidos

Se permite optimizar los hiperparámetros de cada conjunto con el mismo protocolo temporal. El cambio mide la diferencia de los modelos seleccionados al añadir cuotas, no un efecto causal.

{tabla(['Familia','Historial','Sin cuotas','Con cuotas','Cambio (puntos porcentuales)'],comparaciones)}

## Capacidad de reconocer empates

Elegido por F1 macro de validación: **{empates.familia} / {empates.conjunto}**, multiplicador de empate **{ee.peso_empate}**. En prueba logra accuracy **{empates.accuracy:.2%}**, F1 macro **{empates.F1_macro:.4f}**, recall de empate **{empates.recall_empate:.2%}** y F1 de empate **{empates.F1_empate:.4f}**.

El modelo principal por accuracy reconoce **{principal.recall_empate:.2%}** de los empates. Las matrices y reportes completos permiten ver el coste de declarar más empates. No se presenta una accuracy alta ocultando que se ignora una clase.

## Todas las comparaciones finales predefinidas

Precision, recall y F1 macro dan igual peso a las tres clases. Todas las filas tienen 1.140 partidos; no hay filtrado por confianza, cuotas disponibles ni dificultad.

{tabla(['Familia','Conjunto','Política','Accuracy CV','Accuracy prueba','F1 macro','Recall empate','F1 empate'],rows)}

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

El CSV validado se reutiliza. El notebook 03 genera `data/processed/mejora/caracteristicas.csv` y las auditorías. Los notebooks 04 y 05 ejecutan la selección temporal y después las evaluaciones congeladas. Se usa el entorno `.venv` existente, con las versiones de `requirements.txt`. Se reutilizaron las bibliotecas instaladas; joblib, ya disponible, se declara explícitamente para ejecutar configuraciones independientes en paralelo. La validación puede reutilizarse si coinciden los datos, el protocolo y el código. El registro de ejecución está en `results/auditorias/ejecucion.json`.

## Pruebas y limitaciones

Se verifican las huellas de todos los archivos respaldados y del dataset, la normalización de cuotas, las fuentes permitidas, ausencia de partidos eliminados, orden temporal de los cortes, selección congelada y recálculo de métricas desde predicciones. En memoria se alteran resultados y tiros de una fecha y del futuro: eso no puede modificar los predictores de esa fecha ni de las anteriores. Se contrastan independientemente 40 posiciones históricas, descansos y ventanas de forma/tiros. Los datos alterados son solo una prueba de causalidad; no se guardan ni se usan para entrenar.

Los empates continúan siendo difíciles. Las cuotas sintetizan información externa, pero no garantizan aciertos; su hora exacta de disponibilidad no está registrada. Hay cambios de régimen y cobertura entre temporadas, datos ausentes y equipos ascendidos sin historial. La clasificación histórica usa los criterios principales de desempate y posiciones compartidas; no reconstruye deducciones administrativas de puntos no registradas en el dataset. El descanso no cubre todas las competiciones. El máximo de prueba entre múltiples comparaciones no debe confundirse con rendimiento futuro garantizado.

La entrega anterior permanece intacta en su copia. Los cambios pertenecen únicamente a `PremierLeague` en `premier-league`; `main` y `Codigo/Notebooks` se conservan.
'''
    (R/'README.md').write_text(texto,encoding='utf-8')
    print('README actualizado con resultados reales y limitaciones.',flush=True)

if __name__=='__main__':generar()
