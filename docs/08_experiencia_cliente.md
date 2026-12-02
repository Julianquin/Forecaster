# Experiencia del cliente (portal)

Prototipo navegable: `app/prototype/portal.html` (+ `sources.json` y `demo_data_<fuente>.json`,
se regeneran con `.venv/bin/python scripts/build_client_demo.py [favorita|m5|walmart]`).
Publicado como artifact privado:
https://claude.ai/artifact/Ft4YMC1qwRT6H2WqSWygRr

Para verlo local: `cd app/prototype && python3 -m http.server 8080` → http://localhost:8080/portal.html

## Usuario objetivo
**Comprador / planeador de demanda** de una cadena retail. Cada semana decide cuánto
pedir por tienda y familia, planea promociones y responde por quiebres y sobreinventario.
No es científico de datos: necesita la decisión, el rango de riesgo y el porqué.

## Fuentes de la demo (selector en la barra superior)
| Fuente | Qué muestra | "Hoy" · horizonte | Simulador |
|---|---|---|---|
| Favorita (Ecuador) | 6 tiendas × 12 familias, diario; quincenas y festivos | 30-jul-2017 · 16 días | promociones (% de la familia) |
| M5 (Walmart EE.UU.) | 3 tiendas × 24 productos top, diario, con precios | 24-abr-2016 · 28 días | precio (−30% a +30%) |
| Walmart 2014 | 6 tiendas × 12 departamentos, semanal en USD | 31-ago-2012 · 8 semanas | descuentos (markdowns) |

Todas son ventas reales; el inventario es simulado (en un cliente viene de su ERP). Los textos
del portal (días/semanas, unidades/USD, familia/producto/departamento) salen de los datos.

## Recorrido (6 pantallas)
| Pantalla | Pregunta del usuario | Qué ve / hace |
|---|---|---|
| **Resumen** | ¿Qué viene y qué tengo que hacer? | Titular con el hallazgo; demanda esperada; error de la quincena pasada vs su método actual; quiebres antes del despacho; alertas; gráfico de la cadena con bandas 80/95, festivo y quincenas; cambio por familia. Interruptor "ver lo que realmente pasó" (modo demo). |
| **Pronóstico** | ¿Cuánto venderá esta tienda-familia y por qué? | Selector tienda/familia, gráfico con bandas, modelo elegido y su precisión, factores que suman/restan unidades (SHAP), detalle diario. |
| **Pedido sugerido** | ¿Cuánto pido hoy? | Inventario, demanda hasta el despacho y en la cobertura, stock de seguridad según nivel de servicio (90/95/98%) y días de cobertura (7/14); cantidades editables; aprobar/deshacer. Urgentes primero. |
| **Simulador** | ¿Qué pasa si cambio la promoción / el precio / los descuentos? | Curva de respuesta del modelo global según la fuente, deslizador, ventas esperadas vs no hacer nada; advertencias de extrapolación. |
| **Alertas** | ¿Pasó algo raro? | Solo desvíos que NO explican calendario, eventos ni promoción + ventas en cero en productos que normalmente venden. Agrupa incidentes de tienda (≥3 líneas el mismo día) y días seguidos sin venta. Revisar / descartar / deshacer. |
| **Mis datos** | ¿Están bien mis datos? ¿Cómo cargo más? | Salud del histórico; carga de CSV con reconocimiento de columnas (producto, fecha, unidades). |

## Decisiones de producto tomadas al construirlo
1. **Precisión honesta**: el KPI usa la *quincena pasada* evaluada con el mismo procedimiento sin
   ver esos días (9,1% vs 19,5% del método actual), no el backtest de selección de modelos,
   que es optimista (9,0% vs 21,8%). En las 2 semanas siguientes reales fue 13,9% vs 18,8%.
2. **Alertas útiles**: el detector crudo marcaba los picos de quincena (29 alertas, 2 reales en
   sintético); `retail_alerts` filtra lo explicado y agrega "venta en cero" → 4 de 7 reales.
3. **Mostrar los límites**: útiles escolares en Quito Norte vendió 6.300 vs < 1.000 previstas
   (98% de la familia en promo por inicio de clases, sin precedente). Se dice en el portal.
4. **Elasticidad creíble**: el precio se modela por producto (no por departamento) y con la
   regla "más precio nunca sube la demanda" (restricción monótona) — EXP-006.
5. **Lenguaje de negocio**: "rango probable 80%", "nivel de servicio", "stock de seguridad";
   nada de WAPE sin explicar en las vistas operativas.

## Pendiente (ver backlog E4)
- Pasar del prototipo estático a la app real conectada a la API (login, carga real, jobs).
- Validar el recorrido con 3–5 compradores reales (entrevistas E6) antes de construirlo.
- Exportar pedido a Excel/ERP, historial de pedidos y comparación pedido vs venta.
