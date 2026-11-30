# ADR 0003 — Intervalos conformales por defecto

- **Estado:** aceptada · 2026-12-01

## Contexto
Retail usa los intervalos para inventario de seguridad: deben tener la cobertura que
prometen. Los intervalos "normales sobre residuos in-sample" suponen errores gaussianos e
independientes y subestiman la incertidumbre (sobre todo en modelos ML que sobreajustan).

## Decisión
Por defecto `intervals="conformal"`: se hace un backtest de `conformal_windows` ventanas y
se toman cuantiles de |error| por serie, modelo y paso del horizonte. Con pocas ventanas
se suavizan combinando pasos vecinos (±3 pasos) para tener suficientes errores.
`intervals="residual"` queda como opción rápida (y para timestamps irregulares).

## Consecuencias
- (+) Sin supuestos de distribución; cobertura medida en sintético: 77% (nominal 80) y 90% (nominal 95).
- (−) Cuesta un backtest extra por pronóstico.
- Pendiente: más ventanas cuando haya historia suficiente (backlog P1) para acercar la cobertura del 95%.
