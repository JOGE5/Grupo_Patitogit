# Organización para la entrega

La base del trabajo es el commit `749d5f8f` de `premier-league`. El `main` remoto previo, `c54e02444efd20bec168eea81b199eae8e2a7d2c`, se conserva en `backup-original`. Las dos ramas de respaldo permanecen accesibles sin reescribir commits.

Los 14 notebooks activos están en `notebooks/`. Los scripts de reproducción y pruebas se trasladaron a `src/`. El CSV original está en `data/raw/`; las características y particiones están en `data/processed/`. Las métricas, predicciones, modelos, comprobaciones y gráficos están en `results/`.

El proyecto de clase anterior se conserva completo y sin modificar sus archivos en `docs/archivo_original/`, incluidos código, notebooks, datasets, notas y presentaciones. Es un archivo de consulta. Las versiones anteriores de resultados de Premier League permanecen intactas en `docs/historico/resultados_anteriores/`. Se conserva la documentación de cada entrega para no sustituir resultados previos con conclusiones posteriores.

`migracion_archivos.json` permite identificar cada archivo trasladado mediante su destino y SHA-256 original. Los notebooks, scripts activos y registros de ejecución se actualizaron de forma intencionada; el dataset original y los respaldos congelados conservan sus bytes. `results/auditorias/entrega_final.json` enumera los archivos actualizados y comprueba las métricas y predicciones contra la rama de desarrollo conservada.

Los notebooks localizan la raíz del proyecto al abrirse desde la raíz o desde `notebooks/`; el código de `src/` usa rutas basadas en su ubicación. Los informes históricos conservan sus comandos originales como referencia documental: las instrucciones vigentes son las del README de la raíz.

La selección temporal previamente congelada se migró sin volver a seleccionar según los resultados de prueba. Se verificó la igualdad del AST de todas las funciones de los dos módulos de modelado, normalizando solamente rutas y la creación de la nueva carpeta de datos. Se conservaron las huellas previas y actuales en `migracion/cache.json`. Los notebooks vuelven a calcular las características y reentrenar los modelos finales; las búsquedas temporales verificadas se reutilizan. Si cambian las entradas o el código de modelado, sus firmas ya no coinciden y se ejecuta la búsqueda correspondiente.

`.venv` estaba versionado. Se retiró únicamente del índice, conservándolo en disco para ejecutar el proyecto. Las versiones están fijadas en `requirements.txt`, y el entorno, cachés y archivos temporales se excluyen mediante `.gitignore`. El historial que contiene versiones previas del entorno no se reescribió.
