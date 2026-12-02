# Ramas de la entrega

`main` contiene la entrega estable; `develop` integra los cambios y ejecuta las comprobaciones antes de llegar a `main`. `backup-original` conserva el main remoto previo y `premier-league` conserva el desarrollo de Premier League sin modificar. No se reescribe su historial.

Las ramas `feat/diana`, `feat/felipe`, `feat/yorch` y `feat/farid` nacen desde la misma versión estable de `develop`. No contienen aportes ficticios: cada integrante debe hacer sus propios cambios con su identidad real. Los commits de organización usan la identidad ya configurada en el repositorio.

Para un aporte real, cada integrante utiliza su propia rama:

```bash
git fetch origin
git switch feat/diana  # sustituir por la rama propia
git merge origin/develop
# Realizar y comprobar el aporte.
git add <archivos-del-aporte>
git commit -m "Describir el cambio realizado"
git push origin feat/diana
```

Después se abre un pull request hacia `develop`. Antes de integrar una nueva entrega, ejecutar `.venv/bin/python src/ejecutar_todo.py` y `.venv/bin/python src/verificar_entrega.py`. La versión comprobada se integra mediante un merge de `develop` hacia `main`.

Áreas sugeridas para coordinar trabajo futuro: documentación y exposición; calidad y preparación de datos; clasificación y validación temporal; regresiones y agrupamiento. Son propuestas, no atribuciones de trabajo ya realizado. El equipo decide su distribución real.
