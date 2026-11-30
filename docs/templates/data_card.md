# Data card — <nombre del dataset>

| Campo | Valor |
|---|---|
| Archivo | `data/raw/<archivo>` |
| Origen / dueño | |
| Fecha de recepción | |
| Confidencialidad | pública · interna · cliente (NDA) · contiene datos personales (Ley 1581) |
| Granularidad | p.ej. tienda × SKU × día |
| Periodo | |
| Nº de series / filas | |
| Variable objetivo | unidades · COP · visitantes |
| Exógenas disponibles | precio, promo, … (¿conocidas a futuro?) |
| Jerarquía | región → tienda → SKU |

## Mapeo al esquema canónico
`unique_id = ...`, `ds = ...`, `y = ...`

## Calidad (salida de `make validate`)
- Duplicados, nulos, negativos, series irregulares, % intermitentes.

## Observaciones del EDA
- Estacionalidades, quiebres estructurales, cambios de código SKU, outliers conocidos.

## Usos previstos / casos de uso
## Limitaciones y riesgos
