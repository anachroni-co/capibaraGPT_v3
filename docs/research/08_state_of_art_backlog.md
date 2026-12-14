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
