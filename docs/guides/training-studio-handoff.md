# Training Studio development handoff — phase 61
Historical stop point: feat/training-studio-hpc at de93dd4. Integrated into main via PR #164 on 2026-12-14. Main is now canonical; old branch retained as historical reference. No release tag.
Baseline 340e0e336a1573b77df0179ae6abc6b16d85682c: HPC 222 tests passed
(run 49176554908), mutation 25/25 (49176554954). Linux deb first build and
install succeeded (49176145406); native Rust build succeeded (49176145249).
Latest package/GUI workflows must be checked before release.
Phase 61 adds real CPU ingestion, SentencePiece, SQLite restart, dispatcher
subprocess and receipt recovery integration through the production API.
It is not a GUI test or an actual HPC smoke test. Historical phase 61 CI passed: 223 Python tests (49176801251), 25/25 curated mutations (49176801034), Phoenix (49176801028). Linux package and relocated AppDir passed at phase 60 (49176554912); actual AppImage build skipped. These results do not certify the newer main integration commit.

## Resume gates (in order)
1. Run all specialized workflows on main, fix failures before features.
2. Install current deb on Ubuntu 24.04 amd64; validate real Tauri window,
   Basic Auth, LiveView websocket, native import, Secret Service, startup,
   shutdown during work, and preservation of user profile/DB across upgrade.
   Review interpreter relocation, locked dependencies and signing.
3. AppImage: configure verified appimagetool URL/digest, build and test
   on target host; host Python 3.12 and GTK dependencies remain.
4. Provision private anachroni-co/capibara-training-registry (last lookup
   returned 404), least privilege credentials, verify a real publication.
   Codespaces stays read-only; no tunnel or instance has been created.
5. On MareNostrum 5 confirm actual allocation, SSH host identity, account,
   partition, QoS, GPFS, modules, runtime and quotas. Explicit operator
   authorization for a small GPU smoke job, then distributed and recovery
   tests. No real GPU jobs have been submitted during this development.
6. Review release readiness and only then decide tag/release 0.1.0.

## Scope constraints
Laptop CPU only. One operational SQLite authority. GPFS for heavy remote
artifacts, GitHub for code and scientific metadata. Never duplicate data
or silently retry ambiguous operations. No automatic GPU dispatch.
macOS and Windows installers, native platform credentials and TPU dispatch
are future releases. Do not start further development phases until requested.


---

# Cierre de estabilización y traspaso operativo — 2026-12-16

Este registro posterior sustituye **el estado de aceptación**, no la evidencia histórica de la fase 61. La referencia de código validada es `main@27c491bf3da22ea8aeeec808cd1b77a82c20e1d5` (merge del 16-12-2026 a las 09:00 UTC). El alcance aquí es documentación y planificación; no se inicia desarrollo adicional, despliegue, evaluación remota ni release.

## 1. Historial y decisiones de la fase

- [PR #164](https://github.com/anachroni-co/capibaraGPT_v3/pull/164): integración histórica del control plane y Training Studio; main es la referencia canónica.
- [PR #166](https://github.com/anachroni-co/capibaraGPT_v3/pull/166), merge `2fd8a2b`: consolidación Linux/HPC posterior al taller MN5. Descubrimiento de módulos y dependencias, preparación de runtime y transferencias reguladas, staging de código y controles de escritorio; ver [checklist de consolidación](training-studio-linux-consolidation.md).
- [PR #167](https://github.com/anachroni-co/capibaraGPT_v3/pull/167), merge `9993686`: corrección de referencia del fixture de transferencia de código y compatibilidad de hashing de archivos con Python 3.9+ (commits `513fed3`, `a90a331`). Req fijado a 0.6.3 en `3647ff1`; verificar advisories y lock antes de release.
- [PR #168](https://github.com/anachroni-co/capibaraGPT_v3/pull/168), merge `27c491b`: Evolution Engine integrado. Descriptores y genealogía verificables, expertos, protocolos y perfiles multidimensionales, ranking/CQS, campeones, Pareto, candidatos de composición, historial SQLite, verificación física y atestación SLURM, cola y presupuesto consultivo. Ver [contratos y limitaciones](checkpoint-evolution-engine.md). No implica promoción automática ni ejecución real de composiciones.
- El NO-GO de mutación `cpu-uncertain-block` queda resuelto: el runner aislado incluye config, distingue fallos de infraestructura y dirige la mutación al test específico. El test encola una segunda tarea válida y exige que ambas funciones de procesamiento permanezcan sin invocar mientras la primera está UNCERTAIN. No se debilitó la protección runtime. El baseline completo CPU se ejecuta por separado. Ver [diagnóstico de estabilización](training-mutation-stabilization.md).
- Se conserva el principio: portátil CPU, una autoridad SQLite, catálogo de artefactos existente, GPFS para datos/pesos pesados, GitHub para código y metadatos científicos sanitizados; no duplicar datos ni despachar/reintentar automáticamente operaciones ambiguas.

## 2. Evidencias de aceptación automatizada

Todos los runs siguientes corresponden al evento push del mismo SHA de main, no a otra rama o commit. Consultados el 16-12-2026.

| Workflow | Run | Resultado y alcance |
|---|---|---|
| HPC control plane | [107](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/49759033136) | success; 50 + 1 + 219 tests aprobados (270 ejecuciones de tests en tres grupos), smoke colectivo JAX CPU con 2 dispositivos de host, dry-run MN5, sintaxis Slurm, CLI |
| Safety mutation tests | [50](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/49759033291) | success; 7/7 baseline CPU queue, 26/26 mutaciones de seguridad detectadas; 0 supervivientes |
| Checkpoint Evolution CPU | [36](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/49759033168) | success; 51 tests de contratos/ranking, 60/60 mutaciones dirigidas |
| Training Studio Phoenix | [93](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/49759033353) | success; compilación, mix test (log: 4 tests, 0 failures, 1 skipped), política real de upgrade WebSocket e integración LiveView-FastAPI con Slurm simulado |
| Python application | [413](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/49759033052) | success; imports, lint, pytest y gates de cobertura/superficie; Docker MVP API smoke |
| Training Studio Linux package | [23](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/49759033648) | success; build .deb, SHA256SUMS, instalación en runner y AppDir relocalizado; AppImage real omitido |
| Deploy docs to GitHub Pages | [55](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/49759033063) | success; despliegue documental |

**7/7 workflows correctos; cero workflows fallidos o pendientes.** Los dos conjuntos de mutaciones son suites dirigidas distintas, no una medición exhaustiva de cobertura ni una certificación de ausencia de defectos. No sumar los tests de suites potencialmente solapadas como si fueran únicos.

Log de [seguridad](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/49759033291/job/153289029070): resultado exacto `{"killed":26,"total":26}` (extracto de campos). Incluye `cpu-uncertain-block killed`, `discovery-user-binding killed`, presupuesto, reconciliación, integridad, propiedad de artefactos y guardas offline. [Evolution](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/49759033168/job/153289028904): 51 tests, 60/60 killed. [HPC](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/49759033136/job/153289029038) y [Phoenix](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/49759033353/job/153289029079): evidencia CPU/simulada, no GPU real ni ventana Tauri de usuario.

### Artefacto candidato exacto

- [Run Linux](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/49759033648); [job deb](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/49759033648/job/153289029803).
- Artefacto [training-studio-linux-amd64-candidate](https://github.com/anachroni-co/capibaraGPT_v3/actions/runs/49759033648/artifacts/16980950602), ID 16980950602; ZIP 47,093,460 bytes; digest del ZIP SHA-256 `0122a3a8e38acf2badf16e4839ef6fb4e305f59864be2498dd4b96469e037fac`. **No es el hash del .deb**; validar el .deb con el SHA256SUMS incluido.
- Paquete `capibara-training-studio_0.1.0_amd64.deb`; disponible según metadatos consultados, caduca 2026-12-23 09:04:48 UTC (10:04:48 CET). Descargar/preservar de forma autorizada antes de caducidad; si caduca, reconstruir desde el mismo SHA y registrar nuevos hashes y evidencia.
- Candidato de desarrollo no firmado; 0.1.0 no es una release certificada. Sin tag nuevo. AppImage requiere herramienta verificada y ensayos separados.

## 3. Dictamen de cierre

| Gate | Decisión |
|---|---|
| CI y regresión de seguridad | GO (7/7; safety 26/26; Evolution 60/60) |
| Candidato Linux automatizado | GO para probar, no para publicar |
| Instalación/upgrade real Ubuntu 24.04 WSL2, Tauri y Secret Service | PENDIENTE |
| Transferencias reales y runtime MN5 | PENDIENTE / bloqueado hasta comprobar acceso y cuota |
| Entrenamiento CapibaraGPT, Orbax restore y evaluación real | PENDIENTE |
| TPU real, composición de pesos y promoción científica | FUERA de la próxima validación mínima; dispatch TPU sigue deshabilitado |
| Producción/release | NO-GO hasta acreditar gates operativos aplicables |

La fase de estabilización del CI está cerrada para el SHA indicado. GO para comenzar validación operacional, no para dar por probado el producto en producción. Los resultados del taller (job GPU y smoke JAX aislado, SSH manual, transferencia manual de código) son antecedentes, no pruebas de la versión actual. La reserva del taller expiró; no reutilizar ni publicar identificadores privados, credenciales o rutas de usuario.

## 4. Próxima fase: validación operativa integral (sin construir funcionalidades)

Ejecutar en orden; cada punto debe quedar PASS, FAIL, BLOCKED o NOT APPLICABLE con evidencia y responsable. No iniciar los siguientes pasos que dependan de un gate fallido. Los responsables abajo son roles propuestos, no asignaciones aceptadas.

| ID / prioridad | Actividad y responsable propuesto | Criterio de aceptación y evidencia |
|---|---|---|
| V01 / P0 | Operador local: congelar candidato | Descargar artefacto exacto, revisar SHA del ZIP y SHA256SUMS, confirmar amd64, versión, commit y dependencias; conservar recibo hash y copia autorizada del paquete. |
| V02 / P0 | Operador local: instalación/upgrade WSL2 | Copia de seguridad consistente del perfil y SQLite con servicios detenidos; instalar .deb en Ubuntu 24.04 amd64; comprobar arranque/parada, puertos loopback 4001/8890, persistencia de configuración/DB, Secret Service sin credenciales en logs y rollback con paquete previo y backup. No sobrescribir datos. |
| V03 / P0 | Operador local: UI nativa | Tauri y Chrome fallback: login, navegación, clics, LiveView/WebSocket, selección nativa de archivos, estado de controlador y error visible; comprobar ambos hosts loopback y rechazo de orígenes no autorizados. Capturas sanitizadas y resultado por control. |
| V04 / P0 | Operador local: CPU local y recuperación | Con corpus sintético pequeño, validar ingesta, normalización, deduplicación, SentencePiece, shards, hashes, cola y reinicio; repetir misma petición no crea artefacto duplicado; tarea UNCERTAIN bloquea la siguiente hasta reconciliación legítima. Probar desconexión local sin dispatch, sin eliminar datos. |
| V05 / P0 | Operador HPC: preflight solo lectura | Confirmar acceso actual autorizado a MN5, host SSH, cuenta/partición/QoS y asignación reales, límites, GPFS y cuota de transferencia, identidad del alias dedicado, módulos MKL/HDF5/Python y stack JAX/Flax/Optax/Orbax. Nada de instalación en login; diagnóstico no envía jobs. Si no hay asignación, BLOCKED. |
| V06 / P1 | Operador HPC: staging controlado | Revisar wheelhouse/lock y procedencia/ABI; aprobar cuota y destino separados de source/runtime/dataset; transferir muestra sintética y código exacto con inventario y SHA verificados; registrar receipts; simular pérdida de confirmación de forma segura: comprobar destino antes de reintentar, sin sobrescribir ni borrar automáticamente. |
| V07 / P1 | Operador HPC: lifecycle y smoke | Aprobación explícita de compute y presupuesto, límite GPU-minutos registrado; job mínimo de una GPU con datos sintéticos, submit/monitor/logs/accounting, pérdida de conexión y cancelación controlada en prueba separada autorizada. Identidad de job/attempt, estados y exit code coherentes y sin duplicados. No lanzar pruebas si presupuesto/acceso no están confirmados. |
| V08 / P1 | Operador HPC: CapibaraGPT y checkpoint | Runtime real en nodo compute, pequeño entrenamiento con loss finita, guardar checkpoint nativo y restaurar paso/estado/optimizador vía Orbax existente, comparar continuación controlada y registrar hashes/config/tokenizer/dataset/source. No confundir smoke JAX con entrenamiento Capibara. |
| V09 / P1 | Responsable científico: Evolution Engine | Registrar evidencia real con catálogo y descriptores, ancestros y protocolo versionado/holdout; verificar artefacto físicamente, asociar job y atestación sacct independiente, aprobar digest del informe de forma independiente, obtener ranking/presencia de bloqueos, campeón por categoría y Pareto en cohorte comparable. Repetir con artefacto incompatible o evidencia ausente para comprobar rechazo. Con un solo checkpoint no se demuestra una selección competitiva. Sin composición ni promoción automática. |
| V10 / P1 | Operador + responsable científico: aceptación y rollback | Consolidar evidencias; aprobar únicamente alcance validado. Revisar dependencias/avisories, firma/procedencia, rollback, privacidad, registro privado y capacidad de soporte. Decidir release en revisión separada; no cambiar código durante esta fase de planificación. |

Backlog diferido y no comprometido: pruebas multihost GPU y restauración colectiva, promoción y rollback de campeones, composiciones SLERP/TIES/DARE/LoRA/MoE/destilación con evidencia científica, registro privado/publicación real, evaluación TPU/adapter dispatch habilitado solo tras controles, AppImage real, Windows/macOS. Una necesidad de código encontrada durante validación se documenta como incidencia con severidad y reproducción para una futura autorización, no se implementa en esta intervención.

### Condiciones de parada

- Hash/commit distinto, pérdida de datos, fuga de secretos, acceso/host no verificado, presupuesto desconocido, autorización ausente, cuota insuficiente o resultado ambiguo: parar y conservar evidencia sanitizada.
- No usar reserva de taller caducada, no despachar desde CI, no reintentar automáticamente ni resolver UNCERTAIN por suposición.
- FAIL de P0 impide probar dependencias posteriores; BLOCKED no equivale a éxito. No forzar GO para producción por CI verde.
- Si main cambia, volver a fijar candidato, CI y artefacto del mismo SHA; no mezclar resultados de revisiones distintas.

### Registro de ejecución (rellenar cuando haya evidencia)

| Gate | Estado inicial | Evidencia/ubicación privada | Responsable/fecha | Incidencia/decisión |
|---|---|---|---|---|
| V01 | PENDIENTE | — | — | — |
| V02 | PENDIENTE | — | — | — |
| V03 | PENDIENTE | — | — | — |
| V04 | PENDIENTE | — | — | — |
| V05 | PENDIENTE | — | — | — |
| V06 | PENDIENTE | — | — | — |
| V07 | PENDIENTE | — | — | — |
| V08 | PENDIENTE | — | — | — |
| V09 | PENDIENTE | — | — | — |
| V10 | PENDIENTE | — | — | — |

Cada ejecución debe registrar UTC, SHA de código, hash de paquete/artefactos, versión de sistema y runtime, configuración sanitizada, identificador de prueba, resultado esperado/obtenido y enlace a evidencia. Los recibos de Slurm, perfiles y datos reales permanecen en almacenamiento privado autorizado; no incorporar secretos, pesos ni datos sensibles al repositorio.

**Próxima intervención concreta:** V01 + V02, usando el paquete del run 49759033648 antes de que caduque. Después, V03 y V04. Mantener congelado el desarrollo hasta revisar los hallazgos de aceptación.
