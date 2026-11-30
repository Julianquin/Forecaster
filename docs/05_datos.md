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

### Datasets del usuario (pendiente — P0)
> El usuario tiene varios conjuntos de datos que aún no están en el repo. Registrar cada uno
> aquí al incorporarlo, con la plantilla `docs/templates/data_card.md`.

| Nombre | Origen | Archivo en `data/raw/` | Series | Frecuencia | Periodo | Casos de uso | Data card |
|---|---|---|---|---|---|---|---|
| _(pendiente)_ | | | | | | | |
