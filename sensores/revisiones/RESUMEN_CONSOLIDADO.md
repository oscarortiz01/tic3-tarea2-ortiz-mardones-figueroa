# Dataset revisado — resumen consolidado S01/S02/S03

Los tres sujetos cumplen el mínimo de 180 s aprobados por actividad bajo los criterios acordados. Las revisiones son independientes de los originales; no se ocultaron los fallos de transporte.

| Persona / actividad | Registrado (s) | Candidato (s) | Aprobado (s) | Filas excluidas (rango) | Ventanas | Faltante (s) |
|---|---:|---:|---:|---:|---:|---:|
| S01 / Caminar | 187.101348 | 183.070441 | 183.070441 | 800 (0) | 178 | 0.000000 |
| S01 / Trotar | 187.101446 | 183.087235 | 183.087235 | 800 (0) | 179 | 0.000000 |
| S01 / Correr | 187.186434 | 180.663636 | 180.663636 | 1200 (0) | 174 | 0.000000 |
| S01 / Saltar | 196.553165 | 184.522090 | 184.522090 | 2402 (0) | 179 | 0.000000 |
| S01 / Quieto | 187.101509 | 182.916901 | 182.916901 | 801 (0) | 175 | 0.000000 |
| S02 / Caminar | 187.101368 | 183.087417 | 183.087417 | 801 (0) | 181 | 0.000000 |
| S02 / Trotar | 191.463482 | 185.083644 | 185.083644 | 1218 (18) | 154 | 0.000000 |
| S02 / Correr | 187.101397 | 181.465637 | 181.465637 | 968 (174) | 28 | 0.000000 |
| S02 / Saltar | 187.103796 | 183.050613 | 183.050613 | 803 (2) | 169 | 0.000000 |
| S02 / Quieto | 187.102725 | 183.090532 | 183.090532 | 800 (0) | 180 | 0.000000 |
| S03 / Caminar | 198.202693 | 190.069104 | 190.069104 | 1602 (0) | 183 | 0.000000 |
| S03 / Trotar | 192.306112 | 180.258721 | 180.258721 | 2401 (0) | 167 | 0.000000 |
| S03 / Correr | 200.509322 | 180.316944 | 180.316944 | 4002 (0) | 170 | 0.000000 |
| S03 / Saltar | 204.610276 | 180.402942 | 180.402942 | 4814 (12) | 154 | 0.000000 |
| S03 / Quieto | 198.203015 | 189.758338 | 189.758338 | 1602 (0) | 182 | 0.000000 |

Las filas excluidas cuentan observaciones recibidas que no se aprobaron por transición/rango; entre paréntesis se muestra el subconjunto por rango. Las muestras que no llegaron no se reconstruyen y no se inventan filas para ellas. Las ventanas solapadas no suman tiempo físico extra.

## Recuperaciones parciales

- S01 correr (20261118_141200_755b69a118): 123.085010 s registrados, 122.694757 s entre primera y última muestra recibida, 120.564451 s recuperados/aprobados, 115 ventanas. Se conservan 2 s de recorte inicial y se elimina el recorte final solo en la copia revisada tras la confirmación explícita del grupo de que la actividad continuó hasta el fallo. transport_ok permanece false.
- S02 trotar (20261118_150111_3cc3880f57): 135.115008 s registrados, 134.944652 s entre primera y última muestra recibida, 132.792138 s recuperados/aprobados, 113 ventanas. Se conservan 2 s de recorte inicial y se elimina el recorte final solo en la copia revisada tras la confirmación explícita del grupo de que la actividad continuó hasta el fallo. transport_ok permanece false.

Ventanas: 400 muestras, avance 200, IDs consecutivos, intervalos de 2500–7500 µs y ningún cruce de huecos, exclusiones o sesiones. Se excluye desde |eje|≥7,84 g. No se interpolan ni reconstruyen valores.

Clasificación exclusivamente con ax, ay, az y derivados; el giroscopio se conserva en archivos originales/revisados y queda fuera de las entradas. Preparación y particiones en `../PLAN_PARTE_A.md`; sin entrenamiento ni B1/B2.
