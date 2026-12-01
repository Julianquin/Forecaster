# Data card — Corporación Favorita (Ecuador, Kaggle 2017)

| Campo | Valor |
|---|---|
| Archivo | `data/raw/DATA FORECAST/favorita-grocery-sales-forecasting/` (train.csv ya extraído, resto .7z) |
| Origen | https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting — licencia de la competencia |
| Confidencialidad | pública |
| Granularidad original | tienda × ítem × día, ~125M filas (5 GB) |
| Granularidad de trabajo | **tienda × familia × día**: 54 tiendas × 33 familias → 1.729 series con ventas |
| Periodo | 2013-01-01 → 2017-08-15 |
| Variable objetivo | unidades (devoluciones negativas recortadas a 0 al agregar) |
| Exógenas | `promo_share` (% de ítems en promo; datos desde 2014-04-01), `oil` (WTI diario, ffill), `festivo` (nacional Ecuador, no trasladado) |
| Tráfico | `transactions` por tienda/día → caso de tráfico |
| Jerarquía | (ciudad/estado/cluster en `stores`) → tienda → familia |
| Interim | `data/interim/favorita/*.parquet` · `load_favorita()`, `load_favorita_transactions()` |

## Calidad / EDA
- Kaggle omite filas sin venta → `load_favorita` rellena días faltantes con 0.
- 25-dic: tiendas cerradas → se excluye (no es demanda cero).
- Terremoto de Ecuador (2016-04-16): choque conocido; útil para probar anomalías.
- Pagos públicos el 15 y fin de mes (quincena) — **análogo directo de Colombia**.

## Casos de uso
Es el dataset **más cercano al mercado colombiano** (LatAm, supermercado, quincenas,
festivos trasladables): demanda, promociones, tráfico, señales (petróleo), jerárquico.
