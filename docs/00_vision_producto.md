# Visión de producto

> Documento vivo. Las cifras de mercado y precios son **hipótesis a validar** con
> entrevistas a clientes (ver roadmap, fase 2), no datos verificados.

## Problema
Las cadenas y distribuidores colombianos planean compras, inventario, personal y
promociones con hojas de cálculo y promedios móviles. Consecuencias típicas:
- quiebres de stock en quincenas, primas y puentes festivos;
- sobreinventario en SKUs de cola larga (demanda intermitente);
- promociones que "venden más" pero destruyen margen o canibalizan otros productos;
- nadie confía en un pronóstico que no puede explicar.

## Propuesta de valor
**Pronósticos confiables, explicables y con contexto colombiano, sin montar un equipo de
data science.**

1. **Calendario Colombia de fábrica**: festivos (Ley Emiliani y puentes), quincenas,
   primas de junio/diciembre como señales del modelo.
2. **Selección automática por serie** con backtest honesto: cada SKU usa el modelo que
   mejor predijo su propio pasado (estadístico, intermitente o ML global).
3. **Decisiones, no solo números**: what-if de precios, simulación de promociones con
   canibalización, intervalos de confianza para inventario de seguridad.
4. **Explicable**: "este pronóstico sube por la quincena (+30%) y la promo (+12%)" (SHAP).
5. **Coherente en toda la jerarquía**: país → región → tienda → SKU suman igual.

## Clientes objetivo (hipótesis)
| Segmento | Dolor principal | Casos de uso de entrada |
|---|---|---|
| Cadenas regionales de supermercados | quiebres y mermas en perecederos | demanda, jerárquico, anomalías |
| Droguerías y farmacias en cadena | cola larga de SKUs | intermitente, demanda |
| Retail de moda / electrodomésticos | promociones y temporadas | promociones, what-if, intermitente |
| Distribuidores / mayoristas (B2B) | pedidos irregulares | timestamps irregulares, precios |
| Tiendas con alto flujo (centros comerciales) | personal por turno | tráfico horario |

## Oferta (hipótesis)
- **Piloto** (4–6 semanas): con datos del cliente, backtest vs su método actual. Entregable:
  reporte de precisión y ahorro estimado. Es la puerta de entrada comercial.
- **Suscripción SaaS**: pronósticos recurrentes vía dashboard/API, precio por número de
  series y frecuencia.
- **Servicios**: integración con ERP/POS, modelos a medida, capacitación.

## Diferenciadores frente a alternativas
| Alternativa | Limitación | Nuestro ángulo |
|---|---|---|
| Excel / promedios | sin estacionalidad ni incertidumbre | backtest demostrable en el piloto |
| Módulos de forecasting de ERP | cajas negras, poco ajuste local | calendario CO + explicabilidad |
| APIs globales (TimeGPT, cloud forecast) | costo en USD por llamada, datos fuera del país, poca personalización | núcleo propio, despliegue local posible, precio en COP |
| Consultoras | proyectos únicos, caros | producto repetible + servicio |

## Métricas de éxito del producto
- Precisión: WAPE menor que el método actual del cliente en el backtest del piloto.
- Sesgo (bias) cercano a 0 (evita quiebres y sobrestock sistemáticos).
- Cobertura de intervalos cercana a la nominal (80% → ~80%).
- Negocio: reducción de quiebres / inventario medida en el piloto.

## Riesgos
- **Calidad de datos del cliente** (huecos, cambios de código SKU, devoluciones) → módulo
  de validación + EDA en el piloto.
- **What-if extrapola** si el precio nunca se movió en el rango del escenario → advertir y
  acotar escenarios al rango histórico.
- **Protección de datos** (Ley 1581 de 2012, habeas data): las ventas agregadas por SKU no
  suelen ser datos personales, pero los datos de clientes/fidelización sí → anonimizar y
  acuerdo de tratamiento de datos en cada contrato.
