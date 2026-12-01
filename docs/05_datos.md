# Catálogo de datos

`data/raw/` es inmutable y **no se versiona en git**. Este archivo es la fuente de verdad
de qué datos existen, de dónde vienen y cómo se mapean.

## Esquema canónico (formato largo)

| Columna | Tipo | Obligatoria | Descripción |
|---|---|---|---|
| `unique_id` | str | sí | identificador de serie; jerarquías con `/` (`region/tienda/sku`) |
| `ds` | datetime (o int si irregular) | sí | fecha/hora |
| `y` | float | sí | variable a pronosticar (unidades, COP, visitantes…) |
| `price` | float | no | precio de venta (COP) — habilita what-if y promos |
| `promo` | 0/1 | no | ítem en promoción |
| `region`, `store`, `item` | str | no | niveles de jerarquía / features estáticas |
| `festivo`, `puente`, `quincena`, `prima` | 0/1 | no | se generan con `data.calendar` |

Mapear un archivo del cliente:
```python
from forecaster.data.io import load_dataset, to_nixtla_format, save_dataset
raw = load_dataset("data/raw/cliente_ventas.xlsx")
df = to_nixtla_format(raw, id_cols=["tienda", "sku"], time_col="fecha", target_col="unidades")
save_dataset(df, "data/interim/cliente_ventas_2026-12-01.parquet")
```

## Datasets

### Sintéticos (generados, regenerables con `make demo-data`)
| Archivo | Series | Frecuencia | Periodo | Uso |
|---|---|---|---|---|
| `retail_sintetico.parquet` | 42 (3 regiones · 6 tiendas · 7 ítems) | diaria | 2024-01-01 → 2026-10-31 | demanda, intermitente, precios, what-if, promos, jerárquico, anomalías (con etiquetas `is_anomaly`) |
| `trafico_sintetico.parquet` | 6 tiendas | horaria (8–21 h) | 2025-06-01 → 2026-10-31 | tráfico |
| `irregular_sintetico.parquet` | 5 clientes B2B | días hábiles aleatorios | 2025 → 2026-10 | timestamps irregulares |

Verdad conocida (para validar): elasticidades por ítem en `df.attrs["elasticities"]`,
canibalización 0.5 en `df.attrs["cannibalization"]`.

### Datasets públicos de referencia (aportados por el usuario, 2026-12-01)
Ubicación: `data/raw/DATA FORECAST/` (12 GB, inmutable). Ingesta con
`forecaster.data.loaders` → `data/interim/<dataset>/` (Parquet, ~220 MB en total).
Comando: `forecaster ingest <dataset>` (o `all`).

| Dataset | Series | Frecuencia | Periodo | Casos de uso principales | Data card |
|---|---|---|---|---|---|
| M5 (Walmart 2020) | 30.490 | diaria | 2011-01 → 2016-05 | demanda, intermitente, jerárquico, precio/what-if | [m5](datasets/m5.md) |
| Favorita (Ecuador) | 1.729 tienda×familia | diaria | 2013-01 → 2017-08 | demanda, promociones, tráfico, señales — **el más cercano a Colombia** | [favorita](datasets/favorita.md) |
| Walmart 2014 | 3.331 | semanal | 2010-02 → 2012-10 | jerárquico, markdowns, señales exógenas | [walmart2014](datasets/walmart2014.md) |
| Electricidad (UCI) | 370 | horaria | 2011 → 2014 | tráfico/carga horaria, anomalías | [electricidad](datasets/electricidad.md) |
| M4 | 100.000 (H/D/W ingeridos) | mixta | — | benchmark estadístico estándar | [m4](datasets/m4.md) |

También en esa carpeta: notebooks previos del usuario (`FORE_LOAD_DATA.ipynb`: cargadores de
estos 5 datasets, base de `loaders.py`; `EMB PROMOS.ipynb`: embeddings Word2Vec de
combinaciones de promociones → idea en backlog).

> Ninguno es de un cliente colombiano. Antes de vender, conseguir al menos un dataset real
> de retail colombiano (piloto). Las licencias de Kaggle son de competencia: uso para I+D.

### Datasets de clientes (pendiente)
| Nombre | Origen | Archivo en `data/raw/` | Series | Frecuencia | Periodo | Casos de uso | Data card |
|---|---|---|---|---|---|---|---|
| _(pendiente)_ | | | | | | | |
