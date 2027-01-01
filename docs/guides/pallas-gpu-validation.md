# Experimental Pallas GPU validation

The shared Pallas scan supports an explicit target="gpu" using Triton lowering
on the pinned JAX 0.4.38 API. This is not a certified H100 kernel.
The backward uses JAX reference replay, not native Triton gradients.
Do not enable it by default or replace the existing HPC backend.

Inside an allocated NVIDIA GPU job, using the site's approved CUDA/JAX environment:

```sh
nvidia-smi
python -c 'import jax; print(jax.__version__, jax.devices()); assert jax.default_backend()=="gpu"'
python -m pytest tests/unit/test_pallas_scan.py -v -rs
```

Record GPU model, driver, JAX/jaxlib versions, commit, test outcomes and skips.
Native GPU cases must execute, not skip. CPU interpreter results are not GPU certification.
Compare forward, final state and all six gradients with the reference.
Before performance claims, measure synchronized warm execution separately from compilation,
and record peak device memory for forward and backward across sequence lengths.
No multi-node scaling or SLURM integration is claimed by this change.

## Strict native correctness gate — TPU and GPU

Use only an existing authorized accelerator allocation. In a single-process,
single-visible-device environment, inspect exact backend and device_kind first:

```sh
python -c 'import jax; print(jax.default_backend(), [(d.platform,d.device_kind) for d in jax.local_devices()])'
```

Record the exact code revision, driver/runtime configuration and loaded libtpu
on TPU (package metadata alone does not establish which library was loaded).

```sh
python -m scripts.validate_pallas_native --target tpu --device-kind 'TPU v5 lite' --runtime-id '<revision>-<runtime>' --report tpu-native.json
```

For GPU change target to gpu and use the exact NVIDIA device_kind reported above,
e.g. H100 on MareNostrum-5. Do not copy the example kind if the device reports a
different name. The CLI refuses backend/device mismatches, missing libtpu
package metadata on TPU, multiple devices/processes, nonzero pytest status,
empty/partial selection and skips/xfails. Use a fresh report filename per run.
It checks seven native cases (one forward, two VJP, four mask/reset cases).
This is a correctness gate for the Capibara prototype only, not a performance
claim or a guarantee of upstream compiler correctness.

For RD-10 separately run the original reproducer from
[JAX #43652](https://github.com/jax-ml/jax/issues/43652) in an isolated compatible
TPU v5e environment. Check the actual values and explicit OK output for bool
and int32 flags, not exit status alone. Record JAX, jaxlib, libtpu, device,
revision, all individual outcomes and whether the interpreter or native path
ran. Do not downgrade or upgrade the stable environment just to reproduce the
issue. Missing native evidence, wrong output, failure to compile or skipped
cases means NO-GO for Pallas activation. Passing either check does not imply
the other passed. Performance and memory profiling are separate later gates.

## RD-10 combined gate (TPU v5e only)

Use a clean checkout of this experimental branch in a **previously authorized**
single-chip TPU v5e allocation. No dependency installation, cloud provisioning
or remote submission is performed by this command.

Copy the Python block from [JAX #43652](https://github.com/jax-ml/jax/issues/43652)
to a local `min_repro.py` after reviewing it. The original source is not
vendored or downloaded by the gate. The UTF-8 block as retrieved from the issue
has SHA-256 `8aea30ea15a33479495047f1ee92956ef0defc9d4dcff46df351aa306b3f4207`,
with LF line endings and exactly one final newline. The gate rejects changes
apart from CRLF conversion or restoring a missing final newline. It executes
a verified temporary copy, not an arbitrary supplied script.

```sh
python -m scripts.validate_rd10 --repro /path/to/min_repro.py --runtime-id '<revision>-<driver-loaded-libtpu-config>' --report rd10-v5e.json
```

The preflight is a separate process, verifies one TPU with JAX device_kind
`TPU v5 lite`, one process, jax/jaxlib/libtpu package versions, and a clean
tracked Git checkout. Record the *loaded* libtpu identity separately in
runtime-id: package metadata alone does not prove which shared library loaded.
The checked device kind is deliberately exact; an unknown alias is NO-GO
until explicitly investigated. No main-branch environment changes.

The campaign rotates three repetitions of native bool, native int32 and
interpreted bool. Each invocation must report the same device, versions and
mode, both expected grid values and explicit OK with zero exit status.
The known wrong-output pattern is recorded separately as
`reported_regression_observed`, never GO. Compile/runtime errors, timeouts,
missing or ambiguous evidence stop the campaign; no native Capibara tests
follow a failed upstream repro. When all nine observations pass, the seven
Capibara native tests execute in a separate process on the same recorded
runtime. The report must match identity, versions and exact test count; skips,
xfails, wrong backend, failures or missing reports are NO-GO.

The JSON report includes Git revision, source digest, preflight, raw stdout
and stderr, individual outcomes and native report; choose a fresh report path.
Review output before sharing. The default 120-second per-process timeout
bounds ten preflight/repro processes plus a 300-second native gate (worst-case
25 minutes excluding overhead and Git queries); this is not a reservation
or cost estimate. Use only a permitted allocation. CPU CI tests the gate
with synthetic process outputs; they do not prove TPU correctness. A passing
result applies only to the exact tested environment and does not approve
Pallas automatic selection, performance claims or a new dependency version.

## Fase 4 — bounded XLA/Pallas comparison

Run the native correctness gate again on the **same clean Git revision and
exact runtime** as the benchmark: the native gate now records the verified
revision. TPU uses the combined RD-10 report, GPU uses the stand-alone native
gate report. A report produced on an older revision is not sufficient.
The benchmark verifies device kind, versions, runtime-id and seven native
results; for TPU it additionally checks all nine RD-10 process outputs.
These are trusted local evidence files, not signed attestations.

```sh
python -m scripts.benchmark_scan_dispatch --runtime-id '<same-runtime-id>' --native-evidence rd10-v5e.json --length 128 --dim 128 --state-size 8 --dtype float32 --seed 0 --report scan-v5e-seed0.json
```

For H100 substitute the GPU correctness report and use the exact device kind
and runtime identified by that report. Repeat with seeds 1 and 2, BF16,
and progressively larger shapes within the workload and coefficient budgets,
subject to authorized accelerator time. The CLI does not start cloud resources
or remote jobs. Without native evidence the original XLA-only pilot remains
available; no Pallas candidate is attempted.

Each candidate uses identical synthetic inputs, mask/reset patterns and loss.
Return full forward output, final state and all six gradients; use an
independent NumPy forward oracle plus JAX sequential gradient parity.
Validate every timed result outside its timed interval. Warm each compiled
candidate, then rotate execution order per round and synchronize all leaves.
Report raw samples, median/min/max latency, positions/s (not full-model
tokens/s), speedup versus XLA sequential and compilation duration including
lowering (possibly cached; not a cold compilation guarantee).
Pallas uses the existing reference-replay VJP, not an accelerated native
backward kernel. Reject compilation/execution/parity failures from timing
summaries. Pallas is NEVER eligible for automatic profile selection.

Report compiler buffer estimates (argument + output + temporary minus alias,
when supported) and allocator snapshots before/after the campaign. Several
compiled candidates are resident during round-robin timing, and allocator
peaks are cumulative; these are not per-kernel hardware peak memory.
`peak_memory_bytes` remains null. Real per-candidate peaks require isolated
process profiling on the accelerator. No claim is made about overall model
training throughput or energy. A GO for timing is not a GO for production.

## Fase 5 — perfiles XLA reproducibles y catálogo local

The experimental catalog is an **offline recommendation**, not a training
runtime switch, scheduler or Pallas promotion. It uses a versioned
`scan_profile_reports_v1` table in a local SQLite database. It may coexist
with the existing experiment/artifact tables; no additional service or remote
registry is required. Raw bounded JSON reports and SHA-256 are retained in
that table for reproducibility. Do not commit the SQLite database to Git.

On a previously authorized single-device accelerator, use a clean tracked
checkout and an explicit runtime ID identifying the actual loaded driver,
libtpu (not merely package metadata), flags, device configuration and relevant
runtime settings. The command records Git revision, JAX/jaxlib/libtpu
package versions, platform, device kind and single-device/process identity.
The caller is responsible for a truthful runtime ID and isolated measurement
conditions; this is not hardware attestation. Capture a fresh target and
run identical settings for distinct seeds. Example (XLA-only; TPU/GPU/CPU):

```sh
RUNTIME='<actual-driver-libtpu-flags-device-configuration>'
python -m scripts.benchmark_scan_dispatch --runtime-id "$RUNTIME" --length 128 --dim 128 --state-size 8 --chunks 16 32 64 --repetitions 5 --describe-target --report target.json
for seed in 0 1 2; do
  python -m scripts.benchmark_scan_dispatch --runtime-id "$RUNTIME" --length 128 --dim 128 --state-size 8 --chunks 16 32 64 --repetitions 5 --seed "$seed" --report "scan-seed-$seed.json" || break
done
```

All report paths must be fresh. The target command initializes the already
exposed local backend but does not benchmark, provision or submit work.
Persisted benchmark reports now require a clean tracked checkout and record
the verified revision. Transfer the reviewed small reports and fresh target
to the CPU control plane using an authorized method. The CPU does not need
JAX or an accelerator for import/selection.

```sh
for seed in 0 1 2; do
  python -m scripts.scan_profile_catalog --db /path/to/control.sqlite import "scan-seed-$seed.json" || break
done
python -m scripts.scan_profile_catalog --db /path/to/control.sqlite recommend target.json
```

Protocol v1 rejects legacy reports, Pallas diagnostic reports, ambiguous JSON,
non-finite or incomplete timings, errors, invalid numerical parity flags,
unexpected candidate sets, mismatched summaries/round order and conflicting
copies of the same seed. All planned XLA candidates must have complete
validated samples in each imported report. Reimporting the exact same bytes
is idempotent; another observation of the same seed is not silently replaced.
Use a fresh catalog for a new independent measurement campaign rather than
overwriting selected seeds. Reports are bounded to 256 KiB and 20 distinct
seeds per exact target. On read, raw digests and evidence identities are
checked again; corrupt evidence is an explicit error, never a recommendation.

At least three distinct seeds are needed. A chunked plan must improve
the paired sequential median by at least 5% in **every** accepted seed.
Among consistent candidates, use the median of seed medians and the existing
`select_profiled_scan` policy; otherwise recommend sequential. The target
must match all fields, including revision, driver/runtime ID, versions,
device kind, workload, shape, dtype, coefficient budget, chunk grid and
repetition count. Changes yield no eligible profile (historical evidence
remains intact); an invalid target is an error. Recompute the target on the
actual intended accelerator whenever anything changes. A stale target file
can only describe the historical configuration, not certify the current one.

Reports remain trusted operator-provided evidence, not signed proof of
numerical correctness. The catalog checks raw timing consistency and the
benchmark's parity outcomes; it cannot re-run remote tests or determine
whether the operator recorded the true loaded libraries or clock settings.
It does not estimate full-model throughput or device peak memory. Native
Pallas correctness, real hardware performance, isolated peak memory,
end-to-end training trials and a separate promotion decision remain required.

## Fase 7 — perfil distribuido v2 (un proceso, varios dispositivos)

The original v1 single-device benchmark and selector remain unchanged in
scope. V2 is a separate **synthetic data-parallel scan pilot**: 2–8 homogeneous
local JAX devices, one process, fixed ordered `pmap` data axis, distinct
per-device synthetic inputs, replicated FP32 A and exactly one shared A
gradient pmean per scan invocation. Other gradients remain local. This is
not model/tensor/sequence parallelism, an actual model optimizer, or
multi-host training. Multi-process TPU slices and MN5 multi-node jobs are
explicitly rejected; no distributed initialization or resource provisioning
is performed. In particular, do not launch this on every worker of an
existing multi-host allocation.

The identity v2 includes all v1 shape, dtype, revision, versions, runtime
configuration and protocol fields plus scheme, execution class, device
count, process count, ordered device IDs/kinds, TPU coordinates/core when
available, and global batch. The runtime ID must identify actual loaded
driver/libtpu/flags and configuration; do not include credentials. CPU
logical devices have execution class `cpu_simulated`; they are not TPU/GPU
evidence. The workload is capped at 4,194,304 global B×L×D×N elements and
the single-device scaling reference must fit the coefficient budget (not a
total memory guarantee). Each report requires a clean tracked Git revision
before and after the benchmark, exact exposed device count and full
numerical parity: NumPy forward and final state plus single-device JAX
vmap gradients and mean shared A gradient.

Example for an **already authorized**, single-process H100 allocation with
four local GPUs; use a fresh path for every output and identical flags
across seeds. For a single-process TPU use `--platform tpu` and the actual
2–8 exposed devices only. Do not initialize a multi-host allocation to try
this pilot.

```sh
RUNTIME='<actual-driver-libtpu-flags-topology-config>'
python -m scripts.benchmark_scan_distributed --platform gpu --expected-devices 4 --runtime-id "$RUNTIME" --batch-per-device 1 --length 128 --dim 128 --state-size 8 --chunks 16 32 64 --repetitions 5 --describe-target --report distributed-target.json
for seed in 0 1 2; do
  python -m scripts.benchmark_scan_distributed --platform gpu --expected-devices 4 --runtime-id "$RUNTIME" --batch-per-device 1 --length 128 --dim 128 --state-size 8 --chunks 16 32 64 --repetitions 5 --seed "$seed" --report "distributed-seed-$seed.json" || break
done
```

For reproducible **CPU simulation only**, start a fresh process with
`JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=2` (or
4) before importing JAX, and substitute `--platform cpu` and the matching
device count. CI executes real JAX collectives on these logical devices;
timing is not a GPU/TPU speed claim. The benchmark warms executables,
rotates scan candidates and alternates the order of paired microbenchmarks.
Every timed result is synchronized and revalidated outside the timed
interval. Input placement, compilation, and host comparisons are outside
timing.

- Scan candidate timings compare distributed sequential/chunked XLA with the
  same distributed reduction. Positions/s is global synthetic scan work,
  not full-model tokens/s.
- Fixed-global-workload scaling compares the identical sequential operation
  and all outputs/gradients using one device (vmap, same logical replica
  inputs) versus all local devices (pmap with mean A gradient). The paired
  speedup is single/multi latency and efficiency is speedup/device count.
  This measures a synthetic strong-scaling comparison, not a training step.
- The separate FP32 pmean microbenchmark compares synchronized collective
  plus local increment with local increment only; both results are checked.
  Logical payload per device is 4×D×N bytes. Timings include dispatch and
  synchronization; neither their difference nor payload size is a measured
  network traffic, bandwidth or pure transport cost.
- Compiler buffer estimates are those of the pmap executable where reported
  (aggregation semantics depend on backend). Each actual device's allocator
  counters before/after are recorded when available. They may be cumulative
  and include several compiled executables, not isolated physical peak
  memory; `peak_memory_bytes` remains null. Real per-candidate peaks require
  separate isolated accelerator profiling.

Transfer reviewed reports to the CPU control plane and use the same
`python -m scan_profiles.cli --db /path/to/control.sqlite import ...` and
`recommend distributed-target.json` commands as v1. The same SQLite
catalog uses a separate versioned v2 table; no v1 profile can be reused for
a v2 target, or across device layouts. Require three distinct complete seeds
and ≥5% improvement versus the distributed sequential baseline in each
seed to recommend a chunked plan. Only then expose the paired seed-median
communication/strong-scaling summaries. Invalid topology, partial paired
samples, parity errors, mismatched arithmetic summaries, fake peak claims
or missing allocator identities are rejected; actual unavailable counters
are null. Existing v1 records are untouched. Training Studio reads v2 in
standalone mode; its observed MN5 runtime can now match the four-device
count but it lacks exact loaded identity, ordered topology and effective
scan D/N. An attempt-bound recommendation remains blocked. Never activate
Pallas or change any training runtime based on these reports.

### Fase 8 — diagnóstico coordinado multiproceso

El piloto `scripts.benchmark_scan_multihost` admite 2–4 procesos con 1–4
dispositivos homogéneos por proceso, hasta 16 en total. Cada proceso debe
ver el mismo inventario global ordenado por rank, revisión Git limpia,
versiones, identidad declarada del runtime, dimensiones, presupuesto y
candidatos. Un rendezvous JAX comprueba el SHA-256 de campaña/objetivo/semilla
mediante all-gather y verifica el índice global y la suma colectiva de
todos los índices (más uno), antes de ejecutar el scan.

Por candidato se comprueba forward/estado contra NumPy y los seis
gradientes contra una referencia JAX vmap secuencial de trabajo global
fijo en un dispositivo local de cada proceso. A es compartida y su
gradiente se reduce en FP32 mediante pmean global; los otros gradientes
son locales. Cada muestra se sincroniza previamente fuera del intervalo
y se comprueba numéricamente después. Los tiempos incluyen la ejecución
y sincronización local del resultado, no el rendezvous previo o la
validación posterior. No miden latencia pura de red ni picos de memoria.
La latencia diagnóstica global se calcula como la mediana de los máximos
de rank por repetición, **no** el máximo o promedio de las medianas.
La referencia global y el presupuesto de coeficientes están acotados.

Prueba local, CPU lógica (JAX 0.4.38, Gloo, dos procesos independientes):

```bash
python -m scripts.benchmark_scan_multihost local \
  --runtime-id local-cpu-jax-0.4.38 --report /tmp/scan-mh.json
python -m scripts.benchmark_scan_multihost import \
  --db /tmp/studio.sqlite /tmp/scan-mh.json
```

El orquestador local limita tiempo y termina ambos procesos ante fallo;
no acepta resultados parciales. La CI ejecuta este caso de forma
separada, no equivale a varios nodos físicos.

Para un piloto físico futuro autorizado, el lanzador de la asignación
existente debe iniciar un trabajador por rank, usando los mismos
parámetros y un coordinador alcanzable, rank único y ruta de informe
individual nueva. No se asignan recursos desde este script. Ejemplo
**dentro de una asignación existente**, tras fijar los valores reales
de las variables y validar visibilidad/localidad:

```bash
python -m scripts.benchmark_scan_multihost worker \
  --platform "$PLATFORM" --process-count "$WORLD_SIZE" --rank "$RANK" \
  --local-devices "$LOCAL_DEVICES" --coordinator "$COORDINATOR" \
  --campaign "$CAMPAIGN_HEX32" --runtime-id "$RUNTIME_ID" \
  --report "$OUTPUT_DIR/rank-$RANK.json"
# Fuera del trabajador, únicamente tras el éxito de todos los ranks:
python -m scripts.benchmark_scan_multihost assemble \
  --report /tmp/scan-mh.json "$OUTPUT_DIR"/rank-*.json
```

La inicialización tiene timeout acotado. Para hardware, el scheduler
externo debe imponer un límite total y cancelar el grupo entero si falla
un rank; no hay un lanzador remoto automático. No reutilizar informes
de trabajos anteriores ni coordinadores ajenos. El agregador rechaza
ranks faltantes, duplicados, mezclados, inconsistentes o sin todas las
muestras y pruebas de paridad, conserva los bytes UTF-8 y SHA-256 de cada
rank y reconstruye los campos derivados antes de importar. El registro
`scan_multihost_evidence_v1` comparte el archivo SQLite, no las tablas
de perfiles v1/v2. No se sobrescribe una campaña; un mismo informe es
idempotente. El hash detecta corrupción y mezcla de evidencias locales
de confianza; no acredita identidad física ni firma los datos.

Este protocolo es **solo diagnóstico**: no recomienda un plan, no
modifica el runtime, no activa Pallas ni admite un objetivo multi-host
en la API de recomendación v1/v2. Quedan pendientes la campaña física
con autorización, evidencia de driver/flags/libtpu y dimensiones del
kernel de entrenamiento, validación de memoria aislada y del modelo
completo, tres semillas y puerta explícita de promoción. Las mejoras de
tiempo de CPU simulada no son extrapolables a TPU/H100.

### Fase 9 — campañas aisladas para H100 y TPU v5e

Contrato experimental independiente `scan_physical_candidate_v1`.
El controlador local **no** aprovisiona ni envía jobs. Un manifiesto UUID
con revisión Git, proveedor esperado, etiqueta no secreta de asignación,
topología, dimensiones efectivas del scan sintético, precisión y
presupuesto define seis grupos de procesos nuevos. Semillas fijas
0, 1, 2; por semilla secuencial vs. chunked (un candidato efectivo).
El orden alterna por semilla, y cada grupo usa los mismos parámetros,
un coordinador propio y archivos nuevos. No ejecutar dos grupos al mismo
tiempo. El límite planificado es 6 × dispositivos × minutos por grupo;
no es contabilidad real ni autorización de gasto. El scheduler existente
debe imponer exclusividad de dispositivos, límite de tiempo total,
cancelación de todos los ranks ante fallo y comprobar éxito antes de
comenzar el grupo siguiente.

Topologías previstas: MN5 H100, 1–4 nodos × 4 GPU; TPU v5e, hasta
8 hosts × 8 chips (64), además de las configuraciones de un host 1/4/8
y los cortes completos de 16/32. Fuente de las topologías TPU:
[Google Cloud, TPU v5e](https://cloud.google.com/tpu/docs/v5e).
No se promete que una asignación de 64 chips permita exponer un corte
menor ni que el orden JAX sea siempre rank-major; cualquier discrepancia
bloquea el piloto. No hay prueba física aún.

Crear el manifiesto **offline**, indicando la revisión exacta y un límite
aprobado. Los números siguientes son un ejemplo de planificación, no
una solicitud de recursos (768 chip-minutos máximos planificados,
equivalentes a 12,8 chip-horas):

```bash
python -m scripts.benchmark_scan_physical plan \
  --provider tpu_v5e --revision "$REVISION_SHA" --runtime-id "$REVIEWED_RUNTIME_ID" \
  --allocation-label "$NONSECRET_ALLOCATION_LABEL" --process-count 8 --local-devices 8 \
  --wall-minutes 2 --max-device-minutes 768 --dtype bfloat16 \
  --manifest /tmp/capibara-mh-plan.json
```

Para H100 en MN5, usar `--provider mn5_h100 --process-count 2
--local-devices 4`, por ejemplo, y el límite aprobado correspondiente
(96 GPU-min con dos minutos por grupo). El trabajador exige una
asignación Slurm y exactamente un proceso por nodo; verifica
`SLURM_PROCID/NTASKS/NNODES/LOCALID`. En TPU la etiqueta de asignación
es declarada por el operador, no verificada por una API de Cloud.
La identidad observada incluye revisión Git limpia de archivos
versionados, versiones JAX/jaxlib/libtpu, versión del backend, versión
NVIDIA observada por nvidia-smi cuando procede, hash de libtpu
realmente mapeada cuando está disponible, huella de parámetros
relevantes de JAX/XLA/allocator/NCCL/libtpu, versiones Python/NumPy,
inventario global y digest de hostname con sal de campaña. No se
almacenan nombres reales de host, flags en claro, rutas de librerías ni
un volcado del entorno. Las huellas tienen alcance explícito, no son
atestación de hardware ni aislamiento criptográfico.

En una **asignación existente y autorizada**, copiar el mismo manifiesto
a cada host. Para cada slot 0–5, ejecutar una nueva instancia del
trabajador por rank con parámetros del scheduler y coordinador
alcanzable. En una topología de un proceso se omite el coordinador.

```bash
python -m scripts.benchmark_scan_physical worker \
  --manifest "$MANIFEST" --slot "$SLOT" --rank "$RANK" \
  --coordinator "$COORDINATOR" --report "$OUTPUT_DIR/slot-$SLOT-rank-$RANK.json"
# Solo tras éxito de los seis grupos completos:
python -m scripts.benchmark_scan_physical assemble \
  --manifest "$MANIFEST" --report /tmp/capibara-physical.json "$OUTPUT_DIR"/slot-*-rank-*.json
python -m scripts.benchmark_scan_physical import \
  --db /tmp/studio.sqlite /tmp/capibara-physical.json
```

Temporalmente se desactiva la caché persistente de compilación en cada
trabajador experimental. Cada candidato se ejecuta en un grupo nuevo,
sin la referencia previa: se mide tras el calentamiento, se copia cada
resultado al host, se toma el snapshot final y **después** se valida
todo (warmup y muestras) con NumPy forward/estado y seis gradientes de
la referencia JAX global. Incluye reducción A FP32 y consenso de todos
los ranks. Las muestras excluyen compilación, barreras previas y
validación posterior. El contador de memoria es el high-water del
allocator de JAX desde inicialización de proceso, incluyendo
rendezvous, inputs y compilación, medido antes de la referencia. No es
pico total de HBM, tráfico de red, ni memoria de entrenamiento completo.
Si los contadores no están presentes o el pico no sube respecto del
snapshot inicial, se bloquea la comparación de memoria. Una campaña
de CPU jamás puede resultar elegible.

El agregador reconstruye tiempos (máximo rank por repetición y mediana),
tokens/s sintéticos, contador de memoria por dispositivo, ratio
candidato/base por semilla, y decisión. Requiere todos los informes,
nonce distinto por proceso, identidad de runtime y topología estables,
tres semillas y paridad completa; elegibilidad solo para revisión
manual de modelo si cada semilla mejora al menos un 5% y no retrocede
el high-water de ningún dispositivo. La evidencia original y sus hashes
se guardan en la tabla independiente `scan_physical_campaigns_v1`,
idempotente e inmutable; corrupción o conflicto falla cerrado.
`recommendation` y `physical_peak_memory_bytes` siempre son null.

Escalabilidad de carga global fija: realizar campañas independientes
con misma revisión, runtime/driver/configuración, versión y kind,
precisión, longitud, D/N, chunk, semillas y presupuesto, ajustando
batch por dispositivo para mantener idéntico batch global. El
comparador rechaza CPU, identidad incompleta y cargas distintas:

```bash
python -m scripts.benchmark_scan_physical compare-scaling small.json large.json
```

La comparación da speedup y eficiencia por semilla entre esas campañas,
no una medida pura de la red. Falta instrumentar pico físico HBM mediante
herramientas nativas verificadas (por ejemplo, [JAX/XProf](https://docs.jax.dev/en/latest/device_memory_profiling.html))
y controlar efectos de asignaciones distintas. Continúa bloqueada la
vinculación positiva a intento de entrenamiento: el RuntimeRecord
v1/v1.1 no acredita la forma efectiva D/N ni la identidad completa del
kernel del modelo. El resultado nunca activa Pallas, un perfil ni
entrenamiento. CI reproduce los seis grupos en CPU lógica FP32/BF16;
no sustituye la campaña física ni la evaluación de modelo completo.
