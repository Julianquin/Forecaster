# Data card — ElectricityLoadDiagrams 2011-2014 (UCI)

| Campo | Valor |
|---|---|
| Archivo | `data/raw/DATA FORECAST/ELECTRICIDAD/LD2011_2014.txt` (sep `;`, decimal `,`) |
| Origen | https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014 (CC BY 4.0) |
| Granularidad original | 370 clientes (Portugal), kW cada 15 min |
| Granularidad de trabajo | kWh por hora (suma de kW/4; la marca de tiempo es el fin del intervalo) |
| Periodo | 2011-01-01 → 2014-12-31 |
| Series / filas | 370 / 10.484.119 (tras recortar ceros iniciales) |
| Interim | `data/interim/electricity/electricity_h.parquet` · `load_electricity()` |

## Calidad / EDA
- Clientes que se conectan tarde: ceros iniciales recortados (longitud mínima 4.008 h, mediana 26.304 h).
- 9 clientes con > 5% de horas en cero dentro de su historia → cortes / anomalías reales.
- 4 series con > 50% ceros.

## Casos de uso
Análogo a **tráfico horario** (doble estacionalidad hora/día), **anomalías online** y de
control de proceso con anomalías reales (cortes), pronósticos acotados (≥ 0). Sirve para
probar escalado (10M filas).
