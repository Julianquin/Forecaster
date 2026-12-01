# ADR 0005 — Ingesta con DuckDB a Parquet (data/interim)

- **Estado:** aceptada · 2026-12-01

## Contexto
Los datasets del usuario suman 12 GB en CSV. Favorita (5 GB, ~125M filas) y M5 (59M filas
en formato largo) no caben cómodamente en pandas en una máquina de 15 GB de RAM, y releer
CSV en cada experimento es lento.

## Decisión
- Un `ingest_*` por dataset en `forecaster/data/loaders.py` que usa **DuckDB** (SQL sobre CSV,
  UNPIVOT, joins, agregación) con `memory_limit=8GB` y volcado a disco, y escribe
  **Parquet zstd** en `data/interim/<dataset>/`. Idempotente (no rehace si existe).
- Un `load_*` por dataset que lee el Parquet con filtros (tiendas, categorías, fechas) y
  aplica limpieza de dominio (recortar series antes del lanzamiento del ítem, rellenar días
  sin venta, excluir días de tienda cerrada).
- `data/raw` queda intacto. DuckDB y py7zr van en el extra opcional `[data]`.

## Consecuencias
- (+) 12 GB de CSV → ~220 MB de Parquet; M5 ingerido en ~5,5 min, Favorita en ~1,3 min.
- (+) Cargar una tienda de M5 toma segundos.
- (−) Dependencia extra (DuckDB) solo para ingesta; el núcleo no la necesita.
- Para clientes reales el mismo patrón aplica: ingest (una vez) → interim → load con filtros.
