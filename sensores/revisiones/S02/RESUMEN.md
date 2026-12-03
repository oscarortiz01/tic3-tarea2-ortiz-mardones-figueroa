# Revisión técnica cerrada — Joaquín — S02

Copias revisadas a 200 Hz, ±8 g y UDP. Los originales permanecen intactos.

| Actividad | Segmentos | Segundos aprovechables | Ventanas de 400 muestras |
|---|---:|---:|---:|
| caminar | 1 | 183.087417 | 181 |
| trotar | 2 | 185.083644 | 154 |
| correr | 1 | 181.465637 | 28 |
| saltar | 1 | 183.050613 | 169 |
| quieto | 1 | 183.090532 | 180 |

Se excluyen valores con cualquier eje ≥7,84 g en valor absoluto, incluidos los recortes en ±8 g. Se conservan los recortes y exclusiones originales salvo ajustes explícitamente justificados en la evidencia de recuperación parcial.
Las ventanas conservan sujeto y sesión, no cruzan muestras excluidas, pérdidas o intervalos fuera de 2,5–7,5 ms. No se interpola ni se reconstruye el pico perdido.
El tiempo aprovechable suma intervalos válidos; las ventanas se solapan y su duración no se suma para acreditar tiempo adicional.
Identidad y actividad se apoyan en los registros y confirmación del usuario. La revisión técnica no afirma una observación presencial de toda la ejecución.
Los metadatos originales pueden seguir pendientes: la aprobación técnica y los CSV utilizables están en esta copia. No usar los CSV crudos completos como entrada directa de entrenamiento.

## Recuperaciones parciales verificadas

El resumen, transport_ok=false, eventos y datos originales se conservan. Solo se acreditan observaciones realmente recibidas y continuas; no se reconstruyen muestras faltantes. Los ajustes de recorte se documentan por sesión.

- 20261118_150111_3cc3880f57: registrado 135.115008 s; aprobado 132.792138 s; recortes 2/0 s. Evidencia: {'basis': 'Confirmación explícita del grupo y fallo de transporte documentado; actividad mantenida hasta la detención inesperada. Se conserva el recorte inicial y se recupera el final realmente recibido.', 'activity_continued_until_failure': True, 'trim_end_s': 0, 'question': 'Para evaluar el recorte final de las copias revisadas: ¿Gabriel seguía corriendo y Joaquín seguía trotando cuando esas dos grabaciones se detuvieron, sin haber pasado antes a caminar o quedarse quietos?', 'answer': 'Sí, ambos seguían con la actividad indicada', 'original_trim_end_s': 2, 'initial_trim_preserved': True, 'scope': 'Solo copia revisada; no contar muestras no recibidas ni ocultar transport_ok=false'}