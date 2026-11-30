# ADR 0004 — `price_index` relativo al precio regular reciente

- **Estado:** aceptada · 2026-12-01

## Contexto
La primera versión dividía el precio por su mediana histórica fija. Con inflación (~8%
anual), `price_index` crecía en el tiempo sin que la demanda respondiera (el consumidor
compara contra el precio reciente, no contra el de hace 3 años). El modelo aprendía una
elasticidad casi nula: estimada −0.1 a −0.3 vs real −0.6 a −2.3.

## Decisión
`price_index = precio / mediana móvil de los 91 días anteriores` (sin el día actual,
sin leakage). Para el futuro se usa la última referencia conocida fija, de modo que un
escenario "+10%" ⇒ `price_index ≈ 1.10`.

## Consecuencias
- (+) Elasticidades con signo y orden correctos (arroz −0.59 vs −0.6 real; PDP global −1.1).
- (−) Un cambio de precio permanente se "normaliza" tras ~3 meses (deja de verse como
  cambio). Es coherente con cómo percibe el consumidor, pero hay que explicarlo al cliente.
- Sigue habiendo atenuación en ítems muy elásticos (backlog: restricciones monótonas).
