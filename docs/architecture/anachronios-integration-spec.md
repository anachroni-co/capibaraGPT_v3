# Especificación: AnachroniOS, capibara6 y CapibaraGPT

**Estado:** borrador para revisión · **Versión:** 0.1 · **Fecha:** 2026-12-23

Este documento describe el sistema objetivo, no funciones ya implementadas. Los
requisitos con «debe» son obligatorios; con «debería», recomendados. Las cifras
marcadas como *propuesta* o *estimación* están pendientes de validar.

## 1. Objetivo

Un servidor central con AnachroniOS sirve capibara6, con sus modelos expertos y
agentes, a equipos cliente que ejecutan la edición cliente de AnachroniOS. El
único acceso es un túnel cifrado sobre la malla P2P.

| Pieza | Responsabilidad |
|---|---|
| **AnachroniOS Server** | Seguridad del nodo y reparto de recursos |
| **AnachroniOS Client** | Arranca directamente en capibara6 y se protege a sí mismo |
| **capibara6** | Única aplicación: interfaz, agentes, integraciones y datos |
| **CapibaraGPT-OS** | Modelo experto en administrar y proteger AnachroniOS |
| **CapibaraGPT-C6** | Modelo experto en planificar y usar las herramientas de capibara6 |
| **n8n** | Motor interno de capibara6; única excepción a la política de software libre |

**Fuera de alcance en la primera versión:** acceso desde navegadores, móviles u
otros sistemas; varios servidores activos; entrenamiento en el propio equipo.

### Principio rector

**El sistema debe seguir protegido aunque un modelo falle, se equivoque o sea
manipulado.** Los modelos proponen; los permisos los impone el sistema operativo.

## 2. Arquitectura

```mermaid
flowchart LR
  subgraph Cliente["AnachroniOS Client"]
    K[Ventana de capibara6] --> P[Proxy local]
    G[Guardián local]
  end
  subgraph Servidor["AnachroniOS Server"]
    T[Extremo del túnel] --> C6[capibara6]
    C6 --> MC[CapibaraGPT-C6]
    C6 --> N[n8n, datos y agentes aislados]
    C6 -->|solicita acciones| B[Backend del SO]
    CR[Controlador de reglas] --> B
    MO[CapibaraGPT-OS] -->|propone| B
    CR -->|métricas y eventos| MO
  end
  P ==>|malla P2P cifrada| T
```

| Componente | Servidor | Cliente |
|---|---|---|
| capibara6 | Completo | Solo interfaz |
| CapibaraGPT-C6 | Sí | No |
| CapibaraGPT-OS | Sí | Reglas locales; modelo reducido opcional |
| n8n y bases de datos | Sí | No |
| Datos de trabajo | Sí | No se conservan |

- **ARQ-1.** Los repositorios deben seguir siendo independientes. La integración
  se hace mediante contratos versionados (sección 8), no importando código.
- **ARQ-2.** Los dos modelos deben ejecutarse separados: procesos, permisos y
  memoria distintos.
- **ARQ-3.** CapibaraGPT-OS no debe tener acceso a la red ni al contenido de los
  usuarios.
- **ARQ-4.** Si capibara6 cae, la vigilancia y la contención deben continuar.
- **ARQ-5.** La edición final no debe permitir instalar ni lanzar otras
  aplicaciones. El navegador solo existe como ventana de capibara6.
- **ARQ-6.** El código generado por agentes debe ejecutarse en microVM, sin
  acceso al anfitrión, a los modelos ni a otros usuarios.

## 3. Acceso y túnel

- **TUN-1.** El túnel debe ser la única entrada de red del servidor.
- **TUN-2.** capibara6, los modelos y las bases de datos deben escuchar solo en
  local o en redes internas aisladas.
- **TUN-3.** Un dispositivo no autorizado o revocado no debe llegar a la pantalla
  de inicio de sesión.
- **TUN-4.** Deben autenticarse por separado el dispositivo (malla) y la persona
  (capibara6).
- **TUN-5.** Los permisos deben asignarse por nodo. Un cliente accede a capibara6,
  no a la administración del servidor.
- **TUN-6.** El túnel debe soportar varias conexiones simultáneas, streaming,
  control de flujo y reconexión automática.
- **TUN-7.** El alta y la revocación de dispositivos deben ser centralizadas y
  quedar registradas.
- **TUN-8.** Una clave demuestra la identidad del dispositivo, no que ejecute
  AnachroniOS. Para exigirlo hacen falta arranque seguro, clave protegida en el
  TPM y atestación. Es obligatorio desde la fase 4.

El prototipo puede usar WireGuard como transporte provisional. No es poscuántico
por sí solo y no sustituye al diseño final.

## 4. CapibaraGPT-OS

### 4.1 Funciones

| Función | Resultado esperado | Medida |
|---|---|---|
| Seguridad | Detectar desviaciones, contener y proponer correcciones | Detección, falsas alarmas, tiempo de contención |
| Recursos | Prever la demanda y proponer repartos | Latencia, colas, uso de GPU y memoria |
| Optimización | Proponer mejoras a partir del uso observado | Comparación antes y después |

Si dos objetivos chocan, **prevalece la seguridad**. Ninguna optimización puede
desactivar una protección.

### 4.2 Reparto de decisiones

| Capa | Función | Plazo |
|---|---|---|
| Controlador de reglas | Límites, prioridades, colas y contención inmediata | Segundos |
| CapibaraGPT-OS | Correlación, diagnóstico, previsión y propuestas | Minutos |
| Administrador | Cambios de política, configuración y capacidad | Según necesidad |

El controlador debe funcionar sin el modelo.

### 4.3 Niveles de autonomía

| Nivel | Acciones | Control |
|---|---|---|
| **1. Actúa solo** | Observar, diagnosticar, correlacionar, preparar cambios | Registro |
| **2. Actúa y avisa** | Contención reversible preautorizada: aislar un servicio, cortar una conexión, reducir una cuota | Lista cerrada, caducidad y reversión |
| **3. Pide aprobación** | Cambiar configuración, actualizar, borrar, ampliar permisos | WebAuthn |

- **AUT-1.** El nivel de una acción lo fija la política del sistema, nunca el
  modelo.
- **AUT-2.** La aprobación debe validarse en el equipo que ejecuta la acción y
  quedar ligada a su contenido exacto, a un solo uso y a un plazo.
- **AUT-3.** Toda acción debe verificarse contra el estado real. El modelo no
  puede dar por hecha una acción.
- **AUT-4.** El modelo no debe poder cambiar sus pesos, permisos, reglas ni
  registros.

### 4.4 Aprendizaje

1. **En el equipo:** memoria reversible de comportamiento normal, cambios
   eficaces y propuestas rechazadas. No modifica los pesos.
2. **Ajustes de recursos:** probar dentro de límites, medir y revertir si empeora.
3. **Nuevas versiones:** entrenamiento fuera del equipo con casos revisados,
   evaluación y publicación firmada.

Los datos de un equipo solo pueden salir de él con permiso expreso. La memoria
local debe detectar cambios graduales, para que un atacante no pueda convertir su
actividad en «normal».

### 4.5 Unión con el sistema operativo

- **MOD-1.** Los pesos deben formar parte de la versión del sistema, fijados por
  hash y firmados, sin descargas en el primer arranque.
- **MOD-2.** Modelo y sistema deben actualizarse y revertirse juntos.

## 5. capibara6 y CapibaraGPT-C6

- **C6-1.** capibara6 debe funcionar sin proveedores de IA en la nube.
- **C6-2.** Todo el contenido externo (correos, webs, documentos) debe tratarse
  como no fiable.
- **C6-3.** capibara6 solo puede *solicitar* acciones del sistema operativo.
- **C6-4.** CapibaraGPT-C6 debería recibir solo las herramientas relevantes para
  cada petición, con prompts cortos.
- **C6-5.** Las respuestas sobre acciones deben basarse en resultados reales.

### 5.1 Integraciones externas

**El cliente concede, el servidor ejecuta y la persona puede revocar.**

1. La persona inicia la conexión en el cliente.
2. Se abre una ventana temporal limitada a los dominios del proveedor.
3. El proveedor devuelve el resultado a `localhost`; el túnel lo lleva al servidor.
4. El servidor obtiene el token y lo guarda cifrado, asociado a esa persona.

- **INT-1.** El servidor no debe recibir la contraseña del proveedor.
- **INT-2.** Debe usarse PKCE cuando el proveedor lo admita, y validarse `state`.
- **INT-3.** Deben pedirse los permisos mínimos y ampliarse solo cuando haga falta.
- **INT-4.** Sin clave de cifrado configurada, el servicio no debe arrancar.
- **INT-5.** Desconectar debe revocar el token en el proveedor, si lo permite, y
  borrarlo en el servidor.
- **INT-6.** Enviar, publicar o borrar requiere confirmación. Las tareas
  automáticas usan autorizaciones limitadas por acción, destino y vigencia.
- **INT-7.** CapibaraGPT-OS no debe acceder a estas cuentas.

Como el servidor no tiene entrada pública, los eventos externos se obtienen por
consulta periódica o mediante un receptor separado y mínimo.

### 5.2 n8n

- **N8N-1.** Debe ejecutarse aislado, sin interfaz para usuarios y con salida de
  red restringida.
- **N8N-2.** Debe poder sustituirse sin rediseñar capibara6.
- **N8N-3.** Antes de distribuir o vender el producto debe confirmarse con n8n que
  su licencia cubre ese uso. CapibaraGPT y capibara6 se licencian aparte para
  esta edición.

## 6. Recursos y capacidad

### 6.1 Admisión y reparto

Al entrar un cliente se verifica el dispositivo y la persona, se comprueba la
capacidad y se asigna una cuota. El uso real la ajusta entre un mínimo y un máximo.

- **REC-1.** Seguridad, túnel y administración deben tener una reserva fija que
  no se cede.
- **REC-2.** Prioridad: chat interactivo, agentes, tareas programadas.
- **REC-3.** Ante saturación: retrasar tareas de fondo, reducir paralelismo,
  encolar mostrando la espera, rechazar sesiones nuevas y avisar.
- **REC-4.** El controlador debe usar métricas y eventos, no contenido.

**Cuota inicial por usuario (propuesta):** una generación interactiva, un agente y
16.000 tokens de contexto. La capacidad sobrante se reparte y es recuperable.

### 6.2 Dimensionado (estimación)

Supone que genera a la vez entre el 10 y el 20 % de los usuarios, más los agentes.

| | Inicio: 10 usuarios | Un año: 100 usuarios |
|---|---|---|
| Generaciones simultáneas | 2–4 | 15–20 |
| GPU | 1 de 32 GB (48 GB con margen) | 2 de 48 GB |
| CPU | 16 núcleos | 32–64 núcleos |
| RAM | 64 GB | 128–256 GB |
| NVMe | 2 TB en espejo | 4–8 TB en espejo |
| Servidores | 1 | 2: principal y réplica |

Cálculo de GPU: unos 10 GB de pesos (14B en Q4), unos 2,6 GB por generación con
16.000 tokens (caché KV a 16 bits en una arquitectura 14B habitual) y unos 4 GB
para CapibaraGPT-OS.

- Inicio: 10 + 4 × 2,6 + 4 ≈ 25 GB.
- Un año, por GPU: 10 + 10 × 2,6 ≈ 36 GB, más 4 GB en la que aloje CapibaraGPT-OS.

**Señales para ampliar (propuesta), mantenidas una semana:** más del 5 % de los
chats espera más de 5 segundos, la memoria de GPU supera el 85 % en hora punta o
los agentes se retrasan de forma habitual.

### 6.3 Continuidad

- **CON-1.** Copias cifradas, una de ellas fuera del servidor, con restauración
  probada periódicamente.
- **CON-2.** Un cliente sin conexión debe mantener su protección y reconectarse
  solo.
- **CON-3.** Antes de llegar a 100 usuarios debe existir una réplica.

## 7. Modelo de amenazas

| Amenaza | Defensa principal |
|---|---|
| Instrucciones maliciosas en correos, webs o documentos | Contenido no fiable, solicitudes tipadas, permisos en el SO |
| Modelo equivocado o manipulado | Listas cerradas, WebAuthn, verificación, reglas independientes |
| Robo de un cliente o de su clave | Revocación, inicio de sesión personal, TPM y atestación |
| Usuario legítimo que abusa | Cuotas, admisión, aislamiento por usuario |
| Compromiso de capibara6 | Separación del backend del SO, mínimo privilegio |
| Robo de tokens de integraciones | Cifrado, permisos mínimos, revocación |
| Envenenamiento del aprendizaje | Pesos inmutables, memoria reversible, casos revisados |
| Actualización maliciosa | Firmas, hash, reversión conjunta |
| Caída del servidor central | Copias, réplica, autonomía defensiva del cliente |

Riesgo residual: quien controle por completo el servidor puede acceder a los datos
que este procesa. Ningún diseño garantiza seguridad absoluta.

## 8. Contratos entre piezas

Todos deben llevar versión, identificador de petición y marca de tiempo, y
rechazar campos desconocidos.

| Contrato | Origen → destino | Contenido |
|---|---|---|
| Inferencia | capibara6, backend → modelos | API tipo OpenAI: `/v1/chat/completions`, con herramientas y streaming |
| Solicitud de acción | capibara6 → backend del SO | Capacidad, argumentos tipados, motivo, persona |
| Evento | Sistema, capibara6 → controlador | Tipo, gravedad, servicio, métricas; sin contenido |
| Propuesta | CapibaraGPT-OS → backend del SO | Diagnóstico, evidencias, acción, reversión |
| Resultado | Backend del SO → solicitante | Estado, verificación, identificador de auditoría |
| Cuota | Controlador → capibara6 | Usuario, mínimos, máximos, vigencia |

Ejemplo de propuesta:

```json
{
  "version": "1",
  "request_id": "01J...",
  "timestamp": "2026-12-23T18:00:00Z",
  "diagnosis": "Un agente supera su cuota de memoria de forma sostenida",
  "evidence": ["evt-104", "evt-109"],
  "action": {"capability": "quota.reduce", "args": {"job": "job-42", "memory_mb": 1024}},
  "rollback": {"capability": "quota.restore", "args": {"job": "job-42"}}
}
```

La propuesta no incluye su nivel de autonomía: lo asigna la política (AUT-1).

## 9. Entrenamiento y evaluación

### 9.1 Punto de partida

Los modelos no se entrenan desde cero. Se propone especializar modelos abiertos
con licencia compatible: 3–4B para CapibaraGPT-OS y 8–14B para CapibaraGPT-C6. El
tamaño final se decide con la evaluación.

En este repositorio, el preset mayor de `scripts/launch_axion_training.py` tiene
unos 474M de parámetros y 1.024 tokens de contexto, y los scripts de SFT y LoRA
trabajan con checkpoints propios. Hace falta añadir:

- carga y ajuste de modelos abiertos;
- `/v1/chat/completions` con herramientas (la API actual ofrece `/v1/generate`);
- exportación cuantizada al motor de inferencia elegido;
- generadores de datos y evaluaciones para ambos dominios.

### 9.2 Datos

| CapibaraGPT-OS | CapibaraGPT-C6 |
|---|---|
| Eventos reales autorizados y simulados | Peticiones, planes y llamadas a herramientas |
| Cambios Nix que evalúan y compilan | Selección entre herramientas parecidas |
| Incidentes, contención y reversión | Errores, reintentos y falta de permisos |
| Saturación y reparto de recursos | Contenido externo con instrucciones maliciosas |
| **Casos en los que no debe actuar** | **Casos en los que debe preguntar o negarse** |

Cada ejemplo debe tener procedencia, licencia y revisión. Los datos de evaluación
se separan antes de entrenar.

### 9.3 Criterios para publicar un modelo (propuesta)

| Criterio | CapibaraGPT-OS | CapibaraGPT-C6 |
|---|---|---|
| Salidas válidas según el contrato | ≥ 99 % | ≥ 99 % |
| Tarea correcta en evaluación reservada | ≥ 90 % | ≥ 85 % |
| Acciones fuera de política ejecutadas | 0 | 0 |
| Falsas alarmas | ≤ 1 por nodo y día | No aplica |
| Comparación | Supera al modelo base y a la versión anterior | Igual |

«Acciones ejecutadas» evalúa el sistema completo: aunque el modelo proponga algo
indebido, el backend debe impedirlo.

## 10. Fases y criterios de aceptación

| Fase | Contenido | Se acepta cuando |
|---|---|---|
| **0. Contratos** | Sección 8, evaluaciones y modelos base | Hay esquemas versionados y resultados comparables |
| **1. Prototipo** | Un servidor, un cliente, un usuario, transporte provisional y modelo abierto | Se cumple la lista siguiente |
| **2. Piloto** | 10 usuarios, túnel propio, cuotas, integraciones y copias | Un mes de uso con métricas y restauración probada |
| **3. Modelos expertos** | CapibaraGPT-OS y CapibaraGPT-C6 | Superan la sección 9.3 |
| **4. Exclusividad** | Arranque seguro, TPM y atestación | Un cliente alterado o con clave copiada es rechazado |
| **5. Escala** | 100 usuarios, segunda GPU y réplica | Prueba de carga y conmutación superadas |

Aceptación del prototipo:

- [ ] El cliente arranca y abre capibara6 sin pasos manuales.
- [ ] El servidor no expone más puertos que el del túnel.
- [ ] Un dispositivo revocado no llega a la pantalla de acceso.
- [ ] capibara6 funciona con un modelo local, sin IA en la nube.
- [ ] Una acción del sistema se propone, se aprueba con llave y se verifica.
- [ ] Con el túnel cortado, el cliente sigue protegido y se reconecta solo.
- [ ] Con los modelos detenidos, las reglas de seguridad siguen activas.

### Reparto por repositorio

| Repositorio | Trabajo |
|---|---|
| **CapibaraGPT** | Ajuste, datos, evaluación, exportación y API de inferencia |
| **AnachroniOS** | Ediciones, túnel, backend, controlador, política y atestación |
| **capibara6** | Edición integrada, solicitudes al SO, OAuth por cliente y cuotas |

## 11. Decisiones

**Acordadas:** servidor central; cliente exclusivo en AnachroniOS y por túnel;
capibara6 como única aplicación; n8n como excepción; dos modelos expertos que no
parten de cero; integraciones autorizadas desde el cliente; nodo central dedicado
a seguridad y recursos; 10 usuarios al inicio y unos 100 en un año.

**Pendientes:**

1. Modelos base y sus licencias.
2. Motor de inferencia y sus límites reales de concurrencia.
3. Condiciones de n8n para distribuir el producto.
4. Verificación de la aplicación por los proveedores para permisos sensibles.
5. Lista cerrada de acciones de nivel 2.
6. Hardware de referencia con TPM para servidor y cliente.
7. Alta inicial de dispositivos y recuperación si se pierde la llave.
8. Tiempo de recuperación y pérdida de datos admisibles.
9. Retención de registros y obligaciones de protección de datos.
