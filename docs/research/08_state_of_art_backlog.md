# Estado del arte y backlog experimental

Registro acumulativo — 2026-12-11. Estado: candidatos pendientes de comprobación primaria y reproducción; no resultados propios ni aprobación de integración. Complementa [protocolo experimental](07_protocol.md).

| ID | Candidato y fuente declarada | Experimento | Prioridad |
|---|---|---|---|
| RD-01 | [Mamba-2 JAX/XLA](https://arxiv.org/abs/2603.09555), [código candidato](https://github.com/jax-state-spaces/mamba2-jax) | Comparar scan y decode incremental con referencia PyTorch; comprobar gradientes | P0 |
| RD-02 | Portabilidad TPU/GPU | Comparar Transformer, SSM e híbridos con controles de parámetros, tokens y cómputo | P0 |
| RD-03 | [LePallas](https://arxiv.org/abs/2612.14168) | Verificar disponibilidad de Lean 4/Mosaic y propiedades de memoria, DMA y corrección funcional | P1 |
| RD-04 | [Mamba CGLA](https://arxiv.org/abs/2612.05664) | Medir residencia de estados, fusión de proyecciones y transferencias; no extrapolar FPGA a TPU | P1 |
| RD-05 | [Pallas](https://docs.jax.dev/en/latest/pallas/index.html) | Comparar XLA automático y kernels especializados | P1 |
| RD-07 | [JAX Linear Attention](https://github.com/jla-org/jax-linear-attention) | Evaluar compatibilidad Mosaic GPU/H100 en MareNostrum-5 | P2 |
| RD-08 | CGLA propio | Vigilancia, sin inversión en hardware | P3 |

## Protocolo y puertas de aceptación
- Confirmar título, autores, fecha, licencia, código y métricas en fuente primaria; distinguir preprint, revisión por pares y replicación independiente. No registrar cifras sin evidencia.
- Respetar escalas piloto del protocolo 07; evaluar 300M/600M/1.2B solo tras pilotos y presupuesto. Contextos 2K/8K/32K, BF16, híbridos 25/50% atención como hipótesis, no diseño aprobado.
- Medir pérdida, throughput, MFU, memoria, compilación, prefill/decode, coste y energía cuando medible; al menos tres semillas/repeticiones cuando viable. Separar entrenamiento de inferencia.
- CPU local para coordinación; GPU/TPU remota para cómputo. SQLite local para catálogo; GitHub para código, manifiestos y resultados resumidos, sin duplicar datasets/checkpoints.
- Registrar commit, entorno, hardware, semilla, baseline, tolerancias, fallos y hashes de artefactos. Exigir tests diferenciales, CI real y revisión antes de integrar. Mantener ramas experimentales aisladas.
- Actualizar este registro semanalmente por ID, sin duplicar referencias. Estados: candidato, verificado, en experimento, reproducido, aceptado, descartado. Ninguno está aceptado todavía.

## 2026-12-25 — candidatos del radar (sin verificación adicional)

| ID | Fuente declarada | Experimento pendiente | Prioridad |
|---|---|---|---|
| RD-09 | [JAX 0.12.2](https://github.com/jax-ml/jax/releases/tag/jax-v0.12.2) | Comparar en entorno aislado con baseline fijado por CI; no actualizar dependencias aún | P0 |
| RD-10 | [Incidencia Pallas v5e](https://github.com/jax-ml/jax/issues/43652) | Verificar incidencia y versiones reales de libtpu; regresión nativa de máscaras y resets antes de habilitar Pallas | P0 |
| RD-11 | [NVIDIA JAX 26.12](https://docs.nvidia.com/deeplearning/frameworks/jax-release-notes/rel-26-12.html) | Evaluar imagen compatible con H100/SLURM | P1 |
| RD-12 | [Pebble-25M](https://huggingface.co/basically-ai/Pebble-25M) | Ablaciones híbridas 25–100M con parámetros y cómputo controlados | P1 |
| RD-13 | [Artisan](https://arxiv.org/abs/2612.36066) | Optimización asistida por agentes, únicamente con referencia y medición verificable | P2 |
| RD-14 | [NeuraTensor](https://arxiv.org/abs/2612.36984) | Spiking-SSM; medir gradientes, calidad y coste real | P2 |

## 2027-01-01 — RD-01/02/05/07/13: selección adaptativa experimental

Referencia complementaria (no una publicación semanal nueva): [Dew](https://github.com/AshishKumar4/dew), [benchmark](https://dewml.dev/reference/performance/).
Verificar fuente, licencia, correcciones metodológicas y resultados antes de usar números como evidencia.
No incorporar métricas provisionales ni extrapolar la RTX 4080 a H100 o TPU.
El inventario de main identifica `models/scan_dispatch.py`, `models/selective_scan.py`,
`models/pallas_scan.py`, `models/cpu_scan.py` y tests existentes; no se necesita otro registro.

Primera fase (rama experimental; pendiente CI y aceleradores): perfiles exactos por forma,
precisión, hardware y entorno, búsqueda acotada de tamaños de bloque XLA, validación de
salidas, estado final y seis gradientes, tiempo de compilación separado y sincronización
de resultados. Fallback XLA secuencial si no hay perfil elegible. No se altera el modelo
ni el backend por defecto. El 5% de reducción de latencia requerido es un umbral de piloto, no una
afirmación de aceleración ni un criterio de promoción a producción.

### Piloto local de un dispositivo

```sh
python -m scripts.benchmark_scan_dispatch --runtime-id '<commit>-<driver/libtpu>-<config>' --length 128 --dtype float32
```

El informe JSON conserva tiempos individuales, mediana, tolerancia, semilla, criterio y
selección. La memoria estimada de coeficientes no equivale a pico de memoria real;
el piloto reporta ese dato como no medido. No importa perfiles externos, no instala
Dew, no lanza trabajos remotos y no habilita Pallas. No reutilizar el perfil si cambia
el código, JAX/jaxlib, libtpu, driver, características del dispositivo, forma o dtype.

Siguientes puertas: CI de paridad con JAX fijado; prueba nativa de RD-10 y Pallas en
TPU v5e y H100 (los tests interpretados no certifican el hardware); tres semillas,
orden de ejecución alternado, dispersión, memoria real, perfiles de entrenamiento
completo y presupuesto de cómputo autorizado antes de promoción. Si falla la
equivalencia, el candidato no puede seleccionarse. No fusionar a main en esta fase.

### Fase 2 — evidencia CPU y preparación de RD-10

CI de [be74174](https://github.com/anachroni-co/capibaraGPT_v3/commit/be74174f33e922b6d67754c0e4c18726fdb9b216):
[Canonical core numerical tests](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53120160999),
117 passed, 6 skipped (Pallas nativo), 8 subtests passed. JAX 0.4.38, CPU.
[Python application](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53120160967)
y [docs](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53120160939) también en verde.
El piloto de forward+backward FP32/BF16 se ejecutó en CI; no es un benchmark de aceleración ni certificación TPU/GPU.

Corrección bibliográfica: el informe pertinente es
[JAX #43652](https://github.com/jax-ml/jax/issues/43652), no #43654 (sobre batching de
linear_call). El autor de #43652 declara resultados incorrectos con flags booleanos
transportados en bucles/condiciones anidados en TPU v5e, libtpu 0.0.50 y 0.0.53.3;
resultados correctos en el repro con 0.0.54/0.0.55 y al usar flags int32.
Es un informe primario de incidencia, no una reproducción de Capibara ni garantía
general de corrección. Nuestro kernel transporta estados FP32 y convierte las
máscaras de entrada a int32; eso no demuestra inmunidad a errores de lowering.

Se amplía el test de Capibara con una referencia NumPy independiente, dos batches,
dos tiles, padding total/parcial, resets en tokens válidos e inválidos y aislamiento
documental, forward y gradiente de x en FP32/BF16. El test original reúne además
los seis gradientes con referencia JAX. No se altera el kernel ni la política de
selección. La puerta estricta de [validación nativa](../guides/pallas-gpu-validation.md)
exige siete casos nativos por backend sin skips ni xfails y guarda evidencia JSON.
CI CPU de esta ampliación pendiente; RD-10 requiere todavía repro original en
TPU v5e y verificación del entorno real. No se ha actualizado JAX/libtpu ni lanzado
ninguna tarea remota; Pallas automático permanece deshabilitado.

### Fase 3 — RD-10, puerta reproducible de TPU v5e

Fase 2: [CI numérico a291a7e](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53124494489),
130 passed, 14 skipped (7 nativos TPU y 7 GPU), 8 subtests passed.
[CI Python](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53124494345)
y [docs](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53124494588)
completados correctamente.

Se prepara `scripts/validate_rd10.py`: identificación de un TPU v5e real,
revisión Git limpia, hash del reproducer original de JAX #43652, tres
repeticiones por modo con identidad y valores numéricos comprobados,
y, solo después de nueve resultados correctos, los siete casos nativos
de Capibara sobre el mismo entorno. Genera evidencia JSON sin sobrescribir
resultados anteriores. Véase [guía](../guides/pallas-gpu-validation.md).
La fuente original no se incorpora al repositorio ni se descarga automáticamente.
Los tests de la puerta usan salidas ficticias de procesos y no reproducen
la incidencia; verificar localmente el código fuente antes de ejecutarlo.
No hay TPU ni gcloud en el entorno de desarrollo actual: **NO-GO para activar
Pallas**, pendiente de acceso a una asignación real y del informe nativo.
No se instalan dependencias ni se hacen cambios en el runtime estable.

### Fase 4 — benchmark de ejecución y memoria

La puerta RD-10 del commit [5511d8b](https://github.com/anachroni-co/capibaraGPT_v3/commit/5511d8b40f8c3cdc156d283f6a96fc680e55e400)
pasó [CI numérico](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53125557838)
con 138 passed, 14 skipped (nativos), 10 subtests passed. Documentación en verde;
sin recurso TPU real ni evidencia RD-10 nativa, no se promueve Pallas.

Se amplía el piloto existente `scripts/benchmark_scan_dispatch.py`, sin
duplicar dispatcher: XLA secuencial/por bloques y Pallas nativo opcional,
previa evidencia compatible del mismo commit, dispositivo, versiones y
runtime-id (RD-10 completo para TPU, puerta nativa para GPU). El gate nativo
registra ahora la revisión Git verificada. Las mediciones se intercalan con
orden rotado, resultados completos sincronizados y validados por muestra,
referencia NumPy para forward y referencia JAX para gradientes.
Se informa de tiempo de compilación, mediana/min/max, posiciones por segundo,
speedup relativo, estimaciones del compilador y telemetría global acumulada.
No confundir esta última con pico de memoria por kernel; el pico sigue sin
medir y queda null. Pallas mantiene backward de referencia y no pasa a la
selección automática aunque sea más rápido. Véase [guía](../guides/pallas-gpu-validation.md).
La ejecución real y el perfilado aislado de memoria en TPU v5e/H100 son
pendientes; pruebas CPU y sintéticas no certifican el acelerador. No se
actualizan las dependencias, no se lanzan trabajos remotos.

Corrección durante fase 4: el [CI Python de 5511d8b](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53125557836)
falló en el escáner de seguridad que detectó el lector de literales Python
de RD-10 (1401 passed, 1 failed, 137 skipped). Se sustituye por un parser
estricto de tres claves de versión sin evaluación de expresiones y con tests
de valores duplicados, desconocidos y malformados. No se altera el escáner.

### Fase 5 — catálogo experimental y selección offline de perfiles XLA

Cierre fase 4: [CI numérico](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53126441441)
145 passed, 14 skipped nativos, 10 subtests passed;
[CI Python](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53126441312)
y [docs](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53126441310)
en verde para `0042624`.

Se incorpora una tabla SQLite versionada específica de perfiles
(`scan_profile_reports_v1`), compatible con la base local de control ya
existente, sin duplicar registros HPC ni cambiar el dispatcher de producción.
El benchmark permite capturar un objetivo actual y guardar evidencia de una
revisión Git limpia, versiones y runtime configurado por el operador. Se
conservan muestras, informe original y SHA-256; reimportación idempotente,
sin reemplazo silencioso de una semilla ni aceptación de campañas incompletas.
Solo XLA secuencial/por bloques: tres semillas distintas como mínimo, mejora
pareada del 5% en cada semilla y recomendación determinista mediante la
política existente. Un cambio de revisión, dispositivo, versiones, runtime,
forma, dtype, presupuesto, grid o repeticiones deja de coincidir con el
perfil; se mantiene el histórico y se recomienda secuencial sin evidencia
suficiente. El proceso de selección se ejecuta en CPU, sin JAX ni red.
Ver [procedimiento](../guides/pallas-gpu-validation.md#fase-5--perfiles-xla-reproducibles-y-catálogo-local).

La evidencia se importa explícitamente; el catálogo no inicia trabajos,
no modifica entrenamiento ni activa Pallas. No hay mediciones físicas en
esta fase. Pendiente fase 6: integrar la lectura de recomendaciones y
trazabilidad de evidencia en Training Studio (sin envío remoto automático),
validar con recursos autorizados TPU/GPU y medir memoria real y entrenamiento
completo antes de cualquier promoción.

### Fase 6 — Training Studio, consulta experimental y compatibilidad

Cierre fase 5: [CI numérico](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53127349696)
155 passed, 14 skipped nativos, 45 subtests; [CI Python](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53127349572)
1419 passed, 137 skipped, 73 subtests, y [docs](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53127349568)
en verde para `7a223fb`.

Se integra la recomendación offline en la API privada y LiveView de Training
Studio, con el mismo catálogo SQLite, consulta limitada/autenticada y
funcionamiento sin conectividad remota. Se extrae la política y el catálogo
a `scan_profiles` (solo biblioteca estándar) para que el paquete Linux
no dependa del paquete de modelos ni de JAX; se conservan los imports y
comandos anteriores. La interfaz muestra tiempos por candidato, peor ratio
pareado, presupuesto de coeficientes, estimaciones del compilador si están
completas y hashes por semilla. No presenta dichas estimaciones como pico
físico, que sigue sin medir.

Se contrasta opcionalmente un objetivo con el intento y la observación
runtime ya almacenada: identidad, digest, dispositivo/topología, código,
versiones, batch, contexto y precisión. La ejecución MN5 actual utiliza
cuatro GPU por nodo y es incompatible con perfiles de un solo dispositivo.
La identidad exacta del driver/flags/libtpu y D/N no está en RuntimeRecord
v1/v1.1; incluso una coincidencia parcial bloquea la recomendación vinculada
al intento. La consulta independiente del objetivo sigue disponible, sin
promover perfiles basados en una identidad incompleta. Véase
[flujo científico de Training Studio](../guides/training-studio-scientific-workflow.md#experimental-xla-scan-profiles-phase-6).

Pendiente: campaña física autorizada TPU v5e/H100, medición aislada de
memoria, alcance y protocolo multi-dispositivo, evidencia de driver y
dimensiones efectivas del kernel, evaluación de entrenamiento completo y
puerta de promoción explícita. Sin envío de trabajos ni cambios de runtime.

### Fase 7 — perfiles XLA multidispositivo y comunicación

Cierre fase 6 para `361bb37`: [núcleo numérico](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53128713139)
155 passed, 14 nativos omitidos, 45 subtests;
[Python](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53128713158)
1425 passed, 137 skipped, 73 subtests;
[HPC](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53128713203),
[Phoenix](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53128713167),
[paquete Linux](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53128713257)
y [docs](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53128713126)
completados correctamente.

Se añade el protocolo v2 al catálogo SQLite existente, aislando las tablas
y claves de v1/v2. Piloto acotado: 2–8 dispositivos homogéneos de un solo
proceso, orden y coordenadas TPU cuando estén disponibles, batch global,
revisión y runtime exactos. El benchmark usa pmap data-parallel de XLA,
con A replicada FP32 y pmean de ese gradiente, no la totalidad del modelo.
Compara forward/estado con NumPy y los seis gradientes con referencia JAX
vmap de un dispositivo. Mide latencia distribuida, reducción colectiva
frente a control local, y escalabilidad sintética con carga global fija
(uno frente a N), alternando órdenes y verificando cada muestra. Distingue
la carga lógica de comunicación del tráfico físico. Conserva estimaciones
del compilador y telemetría de asignadores cuando esté disponible; nunca
declara picos físicos no medidos. Selección offline con la misma política
de tres semillas y mejora pareada del 5%; sin Pallas ni cambio de runtime.

Training Studio muestra v2, comunicación y escalabilidad solo para un
objetivo exacto con evidencia suficiente. La observación de cuatro GPU MN5
puede coincidir en conteo pero no identifica driver/libtpu/flags, orden
de dispositivos y dimensiones efectivas del scan; asociación a intento
sigue bloqueada. Pruebas programadas en CI de 2 y 4 CPU lógicas, no
mediciones físicas. Véase [guía del piloto](../guides/pallas-gpu-validation.md#fase-7--perfil-distribuido-v2-un-proceso-varios-dispositivos).

Pendiente: medición física con asignaciones autorizadas de TPU/H100,
memoria aislada por candidato, definición de identidad multi-host y
protocolo colectivo global coordinado, procedencia exacta del kernel en
entrenamiento real y puerta de promoción. No se envían jobs ni se
fusiona main.

### Fase 8 — diagnóstico multi-host y evidencia por rank

Cierre fase 7 para `79bdec1`: [núcleo numérico](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53132196711)
155 passed, 14 nativos omitidos, 45 subtests; 5/5 pruebas de protocolo y
JAX por cada configuración de 2 y 4 CPU lógicas.
[Python](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53132196720)
1430 passed, 138 skipped, 97 subtests.
[HPC](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53132196785),
[Phoenix](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53132196774),
[paquete Linux](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53132196718)
y [docs](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53132196768) en verde.

Se incorpora el piloto multiproceso acotado (2–4 ranks, hasta 16 dispositivos)
con consenso global del objetivo y reducción FP32, comparación por rank con
NumPy y los seis gradientes de la referencia global JAX. Se agregan solo
campañas completas, preservando los informes originales y sus hashes. La
latencia de la campaña se reconstruye usando el rank más lento por
repetición. SQLite conserva un contrato diagnóstico separado y no permite
que estos resultados recomienden perfiles v1/v2. Nueva puerta CI con dos
procesos JAX CPU reales en un mismo host, sin inferir resultados físicos.
Véase [protocolo y limitaciones](../guides/pallas-gpu-validation.md#fase-8--diagnóstico-coordinado-multiproceso).

Pendiente: validación física en asignaciones ya autorizadas, watch-dog
del scheduler para todos los ranks, identidad del runtime del modelo y
evidencia de memoria, protocolo de tres semillas y promoción explícita.
No se crean asignaciones, no se activa Pallas ni se fusiona main.

### Fase 9 — preparación de la validación física reproducible

Cierre fase 8 para `99f9a75`: [núcleo numérico/coordinación](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53133752067)
155 passed, 14 nativos omitidos, 45 subtests; 5/5 + 24 subtests en
cada topología 2/4 CPU lógicas, y 5/5 + 24 subtests y dos procesos JAX
efectivos para el diagnóstico coordinado.
[Python](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53133751999)
1435 passed, 138 skipped, 121 subtests. Los seis workflows concluyeron
en verde, incluidos [HPC](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53133752000),
[Phoenix](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53133752143),
[Linux](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53133752087) y
[docs](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/53133751984).

Nuevo protocolo independiente de seis grupos aislados, 3 semillas y
dos candidatos XLA, con límites explícitos de recursos, identificación
observada de backend/driver/libtpu/flags/topología, evidencia por rank,
consenso global y paridad forward/estado/seis gradientes. Preparado
para MN5 H100 y TPU v5e-64 (8 hosts × 8 chips según documentación de
Google Cloud); la CI requiere campaña completa CPU FP32/BF16 y bloqueo
de promoción desde simulación. Medición de allocator antes de la
referencia, máximo rank por muestra y criterio 5% por semilla sin
regresión de memoria observada. Comparación offline de escalabilidad
con carga global fija; fuente y limitaciones en
[guía fase 9](../guides/pallas-gpu-validation.md#fase-9--campañas-aisladas-para-h100-y-tpu-v5e).

Pendiente: ejecución en asignaciones físicas autorizadas y revisión de
los contadores reales (pico físico HBM aún no medido), vínculo exacto
del kernel y configuración del modelo de entrenamiento, validación
end-to-end y puerta explícita de promoción. No hay asignaciones
accesibles en el entorno de desarrollo, no se despachan trabajos,
no se activa Pallas ni se fusiona main.
