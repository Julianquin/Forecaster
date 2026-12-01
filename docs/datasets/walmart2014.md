# Data card — Walmart Recruiting Store Sales (Kaggle 2014)

| Campo | Valor |
|---|---|
| Archivo | `data/raw/DATA FORECAST/walmart-recruiting-store-sales-forecasting/` |
| Origen | https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting |
| Granularidad | tienda × departamento × semana (viernes) · 45 tiendas · 81 deptos |
| Periodo | 2010-02-05 → 2012-10-26 (143 semanas) |
| Series / filas | 3.331 / 421.570 |
| Variable objetivo | ventas semanales (USD) |
| Exógenas | `MarkDown1-5` (descuentos; solo desde 2011-11-11, antes NA→0), `Temperature`, `Fuel_Price`, `CPI`, `Unemployment`, `holiday` |
| Estáticas | `store_type` (A/B/C), `store_size` |
| Interim | `data/interim/walmart/walmart_long.parquet` · `load_walmart()` |

## Calidad / EDA
- 2.660 series completas (143 semanas); 340 con < 52 semanas; 605 con semanas faltantes.
- 1.285 filas con ventas negativas (devoluciones) → decidir por caso (recortar o modelar).
- Concentración: el 20% de las series hace el 67% de las ventas → priorizar precisión ponderada (WAPE).
- Clases de demanda: 2.604 smooth, 617 erratic, 39 lumpy, 23 intermittent, 48 sin demanda.
- Markdowns con NA antes de nov-2011: el 0 imputado NO significa "sin descuento" → cuidado en what-if.

## Casos de uso
Jerárquico (tienda→depto), señales en historia (clima, CPI, combustible), efecto de
markdowns (promociones), festivos de alto impacto (Super Bowl, Thanksgiving, Navidad).
