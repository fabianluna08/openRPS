# Validación de OpenRPS

Este documento dice **qué se ha contrastado, contra qué, con qué tolerancia y con qué resultado**, y también **qué no se ha validado**. La suite dedicada `tests/validation/` se redactó originalmente para los módulos base de la versión 1.3.0 y sigue ejecutándose completa sobre OpenRPS 1.9.0; además, las versiones 1.5.0–1.9.0 añadieron contrastes adicionales en `tests/test_v1_5.py`–`tests/test_v1_9.py` (difracción UTD simple y doble frente a ITU-R P.526 / Fresnel–Kirchhoff, losas de muro ITU-R P.2040 frente a matriz de transferencia e integración numérica de máscaras 802.11).

## Resumen

* **Sí:** las fórmulas y la geometría de OpenRPS coinciden con las Recomendaciones ITU-R P.525, P.529, P.1407 y P.2040, con el informe final de COST 231, con ejemplos numéricos de libros de texto y con dos bibliotecas de terceros (`tmm` para los coeficientes de Fresnel y `pyroomacoustics` para la geometría del método de imágenes). Son 66 tests (uno omitido, el de Sionna RT) que registran 69 diferencias; las tablas de abajo dan la máxima de cada comprobación.
* **No:** no hay **ninguna comparación con mediciones de campo**, ni con el RPS original, ni con otro trazador de rayos de radio. Se intentó con Sionna RT y con DiffeRT y **no se pudieron ejecutar** en la máquina disponible (sección [Nivel 2](#nivel-2--herramientas-de-terceros)).
* **Bugs encontrados:** ninguno. Sí aparecieron tres diferencias de definición o de alcance que conviene conocer (sección [Hallazgos](#hallazgos)).

Que un modelo coincida con su fórmula publicada demuestra que está **bien implementado**, no que **prediga bien un entorno real**. Lo segundo solo se demuestra midiendo.

## Cómo reproducirlo

```bash
PYTHONPATH=src python3 -m unittest discover -s tests            # toda la suite (incluye tests/validation)
PYTHONPATH=src python3 -m unittest discover -s tests/validation -t tests -v   # solo la validación (~2 s)

# Volcar las diferencias medidas (es la fuente de las tablas de este documento):
OPENRPS_VALIDATION_REPORT=/tmp/validacion.json PYTHONPATH=src python3 -m unittest discover -s tests
```

Los tests solo dependen de numpy y no usan internet. Los valores de referencia están escritos en cada test junto a su fuente; los resultados de las herramientas de terceros están guardados en `tests/validation/reference_data/*.json` y se regeneran con los scripts de `tools/` (que no forman parte del paquete ni de la suite).

## Tres niveles de evidencia

| Nivel | Qué es | Qué demuestra | Dónde |
|---|---|---|---|
| 1 | Soluciones analíticas y valores publicados, reescritos en el test a partir de la fuente | Que las fórmulas, constantes, unidades y convenios son los de la literatura | `test_free_space`, `test_fresnel`, `test_two_ray`, `test_image_method`, `test_hata`, `test_channel_metrics` |
| 2 | Resultados de programas de terceros | Lo mismo, con una implementación ajena | `test_third_party` |
| 3 | OpenRPS contra sí mismo (dos modos de cálculo) | Solo que no hay errores de programación entre modos. **No es validación externa** | `test_internal_consistency` |

En las tablas, la columna **Tipo** distingue:

* **Indep.**: la referencia es un valor numérico publicado, otra formulación o un cálculo por otro camino (minimización, campos vectoriales). Una coincidencia aquí es evidencia real.
* **Constr.**: la referencia es *la misma fórmula* que implementa el código, tecleada otra vez desde la fuente. Coincide «por construcción»: detecta erratas y errores de unidades, nada más.

## Nivel 1 — Referencias analíticas y publicadas

### Espacio libre (Friis)

| Comprobación | Referencia | Tipo | Tolerancia | Diferencia máxima |
|---|---|---|---|---|
| `FreeSpacePathLoss` = 20 log(4πd/λ), 72 pares (f, d) de 30 MHz a 60 GHz y de 1 m a 35 786 km | ITU-R P.525-4, ec. (3) | Constr. | 1e-9 dB | 0 dB |
| Ídem con la fórmula práctica 32.4 + 20 log f + 20 log d | ITU-R P.525-4, ec. (4) | Indep. | 0.05 dB | 0.048 dB (constante en todos los puntos) |
| Ídem pasando por la intensidad de campo | ITU-R P.525-4, ecs. (7) y (9) | Indep. | 0.06 dB | 0.048 dB |
| 50 W, 900 MHz, ganancia unidad: −24.5 dBm a 100 m y −64.5 dBm a 10 km | Rappaport, *Wireless Communications*, 2.ª ed., Example 4.2 | Indep. | 0.05 dB | 0.043 dB |
| El rayo directo del trazador (`trace_paths`, `trace_points`) da esos mismos valores | Ídem | Indep. | 0.05 dB | 0.043 dB |
| Pérdida de espacio libre a 900 MHz y 50 km: 125.5 dB | Rappaport, Example 4.10 | Indep. | 0.05 dB | 0.012 dB |
| Ruido térmico `thermal_noise_dbm` = kTB (−173.98 dBm/Hz) | Constante de Boltzmann del SI, T = 290 K | Constr. | 1e-9 dB | 0 dB |

Los 0.048 dB no son un error de OpenRPS: la UIT redondea a 32.4 la constante 20 log(4π·10⁹/c) = 32.4478. Los 0.043 dB del ejemplo de Rappaport son el redondeo del libro (da una décima de dB y usa λ = 0.333 m).

### Coeficientes de Fresnel

| Comprobación | Referencia | Tipo | Tolerancia | Diferencia máxima |
|---|---|---|---|---|
| Γ complejo, TE y TM, 7 medios (hormigón, suelos, agua de mar, dieléctrico sin pérdidas), 361 ángulos de 0° a 89.99° | ITU-R P.2040-3, ecs. (31a), (31b), (33) con ε″ = σ/(ε₀ω), ec. (11) | Constr. (otra forma algebraica: ley de Snell e índice √η) | 1e-8 | 1.3e-10 |
| Ídem con la constante práctica de la UIT, σ = 0.05563 ε″ f(GHz) | ITU-R P.2040-3, ec. (12) | Indep. | 1e-4 | 1.2e-5 (redondeo de la constante) |
| Rayo de muro del trazador con `eps_r` (hormigón de la Tabla 3, 1 GHz, antenas a la misma altura) = R_TE × espacio libre | ITU-R P.2040-3, ec. (31a) y Tabla 3 | Indep. | 1e-8 | 1.6e-11 |
| Incidencia normal: reflectancia ((n−1)/(n+1))², 4 % para n = 1.5; signos R_TE < 0, R_TM > 0 | Óptica clásica (Hecht, *Optics*; Born y Wolf) | Indep. | 1e-12 | 1e-17 |
| Ángulo de Brewster: 26.56° desde la superficie para ε_r = 4; 56.31° desde la normal para n = 1.5; solo en polarización vertical | Rappaport, cap. 4 (ejemplo de Brewster); ley de Brewster | Indep. | 1e-12 | 6e-17 |
| Incidencia rasante: Γ → −1 en las dos polarizaciones, cualquier medio | Rappaport, cap. 4 (ejemplo de incidencia rasante) | Indep. | 1e-6 | 3.5e-8 |
| Identidad R_TM(45°) = R_TE(45°)², con y sin pérdidas | Álgebra de las ecuaciones de Fresnel | Indep. | 1e-12 | 3e-16 |
| Conductor perfecto: Γ_TE = −1, Γ_TM = +1; medio pasivo: \|Γ\| ≤ 1 | Límites conocidos | Indep. | 1e-5 | — |

Convenio de signo: OpenRPS y la UIT usan el mismo (Γ_TM → −1 en incidencia rasante). Rappaport define el campo reflejado paralelo en sentido contrario (Γ∥ → +1) y lo advierte en el propio ejemplo; con él solo se comparan módulos.

### Modelo de dos rayos

| Comprobación | Referencia | Tipo | Tolerancia | Diferencia máxima |
|---|---|---|---|---|
| `TwoRayGroundReflection`, 2 polarizaciones × 5 escenarios × 700 distancias (1 m–100 km) | Fórmula de Goldsmith, *Wireless Communications*, cap. 2 («Two-Ray Model»), evaluada aparte | Constr. | 1e-5 dB | 9.2e-7 dB (en nulos profundos; ~1e-12 fuera) |
| Trazador de rayos con suma coherente (`trace_points` y `trace_paths`), mismos casos | Ídem | Constr. | 1e-5 dB | 9.2e-7 dB |
| Modelo y trazador contra una **evaluación vectorial** (campos E y H, condiciones de contorno en la interfaz, antenas isótropas de polarización θ), 8 geometrías de rasante a casi normal | Cálculo independiente escrito en el test | Indep. | 1e-6 dB | 2e-11 dB |
| Móvil a 5 km, 900 MHz, 50 m / 1.5 m: −92.68 dBm (el libro aproxima Γ = −1 y sen x ≈ x) | Rappaport, Example 4.6 | Indep. | 0.2 dB (pol. horizontal), 0.5 dB (vertical) | 0.14 dB / 0.38 dB |
| Ídem con Γ = −1 y corrigiendo el libro por sen(x)/x | Ídem | Indep. | 0.01 dB | 0.0004 dB |
| Último máximo en d_c = 4·h_t·h_r/λ (4 escenarios) | Goldsmith; Rappaport | Indep. | 0.5 % (Γ = −1), 1 % (suelo real, pol. horizontal) | 0.33 % / 0.61 % |
| Pendiente entre 10·d_c y 100·d_c: 40 dB/década | Asíntota P_r ∝ (h_t h_r)²/d⁴ | Indep. | 0.1 (horizontal), 0.5 (vertical) dB/década | 0.054 / 0.31 dB/década |
| Pendiente entre 100·d_c y 1000·d_c, pol. vertical | Ídem | Indep. | 0.05 dB/década | 0.027 dB/década |
| Nivel a 100·d_c frente a 40 log d − 20 log(h_t h_r), pol. horizontal | Ídem | Indep. | 0.01 dB | 0.001 dB |

Los residuos del ejemplo de Rappaport están explicados término a término en el test: −0.117 dB por la aproximación sen x ≈ x (x = 0.283 rad) y el resto porque el suelo real no refleja con Γ = −1 exacto (|Γ| = 0.995 en horizontal y 0.92 en vertical a 0.59° de ángulo rasante). La pendiente de 40 dB/década es un límite: a 10·d_c todavía faltan 0.036 dB incluso con suelo perfecto, y con polarización vertical Γ converge a −1 más despacio.

### Método de imágenes y pérdida de penetración

| Comprobación | Referencia | Tipo | Tolerancia | Diferencia máxima |
|---|---|---|---|---|
| Suelo: caminos de 13 m y 15 m, retardos, ángulos de salida y llegada, punto de rebote en x = d·h_t/(h_t+h_r) | Triángulos (5, 12, 13) y (9, 12, 15) resueltos a mano | Indep. | 1e-9 m / 1e-9° | 2e-15 m / 0° |
| Muro: camino de 10 m, incidencia = reflexión = 53.13°, impacto en (3, 4) | Triángulo (6, 8, 10) resuelto a mano | Indep. | 1e-9 | 9e-16 m |
| Amplitud y fase del rayo de muro con `reflectivity` = 0.5 | Friis + 20 log 0.5, a mano | Indep. | 1e-9 dB | 0 dB |
| Camino del rayo de muro = mínimo de \|Tx−P\| + \|P−Rx\| sobre el plano, 5 muros oblicuos en 3D | Principio de Fermat, minimización por fuerza bruta (sin imágenes) | Indep. | 1e-9 m (longitud), 1e-5 m (punto) | 2.3e-13 m / 1e-6 m |
| Ídem para el rayo de suelo | Ídem | Indep. | 1e-9 m | 1.4e-14 m |
| Ley de la reflexión r = i − 2(i·n)n con las direcciones de salida y llegada que da el trazador | Ley de Snell de la reflexión | Indep. | 1e-9 | 4e-16 |
| `transmission_loss_db` = L resta exactamente L dB; dos muros suman; `inf` bloquea; un muro detrás del receptor no actúa | Definición de pérdida de penetración | Constr. | 1e-9 dB | 1.4e-14 dB |

### Okumura-Hata y COST-231 Hata

| Comprobación | Referencia | Tipo | Tolerancia | Diferencia máxima |
|---|---|---|---|---|
| `OkumuraHata("urban_medium")`, 500 puntos en todo el rango de validez | ITU-R P.529-3, Anexo 1, ec. (1) (formulación en **intensidad de campo** para 1 kW de p.r.a.), convertida a pérdida con ITU-R P.525-4, ec. (9) | Indep. | 0.03 dB | 0.022 dB (constante) |
| Ídem | Informe final de COST 231, ecs. (4.4.1)–(4.4.2) | Constr. | 1e-9 dB | 0 dB |
| `Cost231Hata("urban_medium")` y `("suburban")`, 800 puntos | Informe final de COST 231, ecs. (4.4.3)–(4.4.4), C_m = 0 dB | Constr. | 1e-9 dB | 0 dB |
| `Cost231Hata("urban_large")` con móvil a 1.5 m | Ídem, C_m = 3 dB | Indep. (otra a(h)) | 0.05 dB | 0.048 dB |
| 900 MHz, 40 m, 5 m, 10 km, ciudad media: a(h) = 8.95 dB, L = 150.14 dB | Beard y Stallings, *Wireless Communication Networks and Systems* (2016), cap. 6, ejemplo de Okumura-Hata | Indep. | 0.05 dB | 0.019 dB |
| 900 MHz, 15 m, 1.5 m, 10 km: A = 130.6, B = 37.2, a(h) = −9.2e-4 / 0.016, L₅₀ = 167.8 dB, P_r = −107.8 dBm | METU EE 524, solución del examen final de 2012, problema 5 | Indep. | 0.05 dB | 0.040 dB |
| 880 MHz, 40 m, 2 m, ciudad grande, 1 W + 3 dB: −90 dBm a 1 km | WSU EE 432, Lecture 5, Example 1 (redondeado al dB) | Indep. | 0.5 dB | 0.39 dB |
| Correcciones de ciudad grande, suburbana y zona abierta de `OkumuraHata` | Fórmulas de Hata (1980) tal como las reproducen los libros de texto | Constr. | 1e-9 dB | 3e-14 dB |

Los 0.022 dB frente a la UIT son el redondeo de sus constantes (69.82, 167.2 y los 2.15 dB del dipolo); la dependencia con la frecuencia, las alturas y la distancia coincide exactamente (la diferencia es la misma en los 500 puntos). El ejemplo de METU usa una antena base de 15 m, fuera del rango de Hata: el test comprueba además que OpenRPS emite `ModelRangeWarning`.

### Métricas del canal

| Comprobación | Referencia | Tipo | Tolerancia | Diferencia máxima |
|---|---|---|---|---|
| Perfil de 4 componentes (0 dB a 5 µs, −10 dB a 1 y 2 µs, −20 dB a 0 µs): retardo medio 4.38 µs, segundo momento 21.07 µs², dispersión RMS 1.37 µs | Rappaport, Example 5.4 | Indep. | 0.005 µs | 0.0002 µs / 0.004 µs |
| `mean_excess_delay(relative_to_first=True)` y `rms_delay_spread` (CIR y versión vectorizada), 100 perfiles aleatorios | ITU-R P.1407-1, ecs. (2b) y (4) | Constr. | 1e-9 ns | 5e-13 ns |
| Dos rayos (S = Δ/2; S = Δ√p/(1+p)) y perfil exponencial discreto (S = Δ√r/(1−r)) | Soluciones cerradas a mano | Indep. | 1e-6 ns | 0 ns |
| Dispersión angular, perfiles simétricos (incluidos los que cruzan ±180°) | ITU-R P.1407-1, ecs. (9)–(11) | Indep. | 1e-9° | 7e-15° |
| Dos rayos iguales en ±Δ: media en el centro, dispersión Δ; invariancia al girar el perfil | A mano | Indep. | 1e-9° | — |
| Dispersión angular, perfiles **asimétricos**: σ²(OpenRPS) = σ²(P.1407) + (media circular − media lineal)² | ITU-R P.1407-1 + identidad | Indep. | 1e-8 grados² | 1e-12 grados² |

En perfiles asimétricos OpenRPS **no** da exactamente el valor de la UIT (ver [Hallazgos](#hallazgos)).

## Nivel 2 — Herramientas de terceros

### Lo que sí se pudo ejecutar

| Comprobación | Herramienta | Qué valida | Tolerancia | Diferencia máxima |
|---|---|---|---|---|
| `fresnel_reflection_coefficient`, TE y TM, 5 medios × 14 ángulos (140 valores complejos) | `tmm` 0.2.0 (S. J. Byrnes; matriz de transferencia para óptica de capas), `coh_tmm` con dos medios semiinfinitos | Coeficientes de Fresnel con pérdidas, módulo y fase | 1e-9 | 5e-11 |
| Rayo de muro del trazador (hormigón, 1 GHz), 13 ángulos | Ídem, polarización s | Reflexión TE en muros con `eps_r` | 1e-9 | 7e-12 |
| Longitud de camino del rayo de suelo y de dos rayos de muro, 2 salas × 3 receptores (18 rayos), `trace_paths` y `trace_points` | `pyroomacoustics` 0.10.1 (acústica de salas por el método de las imágenes), `image_source_model` | **Solo geometría**: posición de la imagen, longitud del camino, retardo | 1e-9 m | 1.4e-14 m |
| Dirección de llegada de esos rayos = dirección receptor → imagen | Ídem | Solo geometría | 1e-9 | 6e-16 |

Convenios controlados: `tmm` usa exp(−iωt) (índice n′ + i n″) y OpenRPS exp(+jωt), así que se compara con el conjugado; r_s ↔ `"horizontal"` (TE) y r_p ↔ `"vertical"` (TM), con el mismo signo en ambos. `pyroomacoustics` es un simulador **acústico**: sus fuentes imagen son las mismas que las de un trazador de radio, pero no dice nada sobre potencias, polarización ni coeficientes de reflexión de RF.

Estas dos herramientas cubren por separado dos ingredientes del trazador (el coeficiente de reflexión y la geometría). **No sustituyen a la comparación con un trazador de rayos de radio completo**, que no se pudo hacer.

### Lo que no se pudo ejecutar: trazadores de rayos de radio

| Herramienta | Qué se intentó | Resultado |
|---|---|---|
| **Sionna RT** 2.2.0 (NVIDIA; Mitsuba 3.9.1, Dr.Jit 1.5.0) | `pip install sionna-rt` en un entorno virtual aislado con Python 3.14: **se instala**. `import drjit` | **No se ejecuta.** El proceso muere con `SIGILL` («Instrucción ilegal») en el inicializador estático de `libdrjit-core.so`, en la instrucción `vpxor %xmm0,%xmm0,%xmm0` (codificación VEX, exige AVX). La CPU disponible es un Intel Celeron J6412, que solo llega a SSE4.2: no tiene AVX ni AVX2. No depende del backend (escalar, LLVM o CUDA): falla al cargar la biblioteca |
| Sionna RT bajo emulación | Se descargó `qemu-user-static` (paquete firmado de Fedora, sin instalarlo) para emular una CPU con AVX2 | **No se llegó a ejecutar**: el sistema de permisos de la sesión denegó lanzar el emulador y no se insistió |
| Sionna RT compilado sin AVX | — | **No se intentó**: compilar Dr.Jit y Mitsuba 3 desde el código fuente en una máquina de 4 núcleos lentos y ~4 GB de RAM libre lleva horas y es probable que agote la memoria |
| **DiffeRT** 0.12.0 (trazado de rayos de radio sobre JAX) | `pip install differt` en otro entorno aislado: se instala. `import jax` | **No se ejecuta.** `RuntimeError: This version of jaxlib was built using AVX instructions, which your CPU and/or operating system do not support.` |
| **PyLayers** | `pip install pylayers` | No existe en PyPI: `ERROR: No matching distribution found for pylayers` |
| `raytracing`, `rtx` (PyPI) | Se revisó qué son | No sirven: `raytracing` es óptica matricial (ABCD) y `rtx` es una biblioteca de interfaz para Discord |
| ns-3 (modelos Friis, Two-Ray, Okumura-Hata, COST-231) | `pip install ns3` | No hay distribución para Python 3.14 |

**Estado de la comparación con Sionna RT:** pendiente. Queda preparado, pero **sin ejecutar ni depurar**:

* `tools/gen_sionna_reference.py` genera `tests/validation/reference_data/sionna_rt.json` para tres escenarios (espacio libre; suelo + directo; un muro de hormigón) con antenas isótropas de polarización vertical, un solo rebote y superficies modeladas como láminas gruesas con pérdidas (Sionna modela láminas; OpenRPS, semiespacios). Está escrito contra el código fuente de sionna-rt 2.2.0, pero nunca se ha ejecutado: puede necesitar ajustes.
* `SionnaRtComparison` en `tests/validation/test_third_party.py` compara, por escenario, amplitud y retardo de cada trayecto y la suma coherente. Mientras el JSON no exista, el test se **omite** (aparece como `skipped`). Su lógica solo se ha probado con datos sintéticos generados por el modelo vectorial de `test_two_ray.py`, que **no son resultados de Sionna** y no se guardan en el repositorio. Sus tolerancias (0.01 dB, 1e-5 en retardo, 0.05 dB en la suma coherente) son provisionales.

Para completarlo hace falta una máquina x86-64 con AVX2 (cualquier PC de sobremesa o portátil de los últimos diez años) o con GPU NVIDIA:

```bash
python3 -m venv /tmp/venv-sionna && /tmp/venv-sionna/bin/pip install sionna-rt
/tmp/venv-sionna/bin/python tools/gen_sionna_reference.py
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_third_party.py" -v
```

## Nivel 3 — Consistencia interna (no es validación externa)

OpenRPS comparado consigo mismo. Detecta errores de programación entre modos; si dos modos compartieran un error de concepto, coincidirían igualmente.

| Comprobación | Tolerancia | Diferencia máxima |
|---|---|---|
| Mapa empírico con FSPL = potencia del rayo directo del trazador en la misma grilla | 1e-9 dB | 1.4e-14 dB |
| Mapa de trazado coherente sin muros = mapa del modelo Two-Ray | 1e-6 dB | 2e-12 dB |
| Simulación vectorizada = simulación punto a punto (suelo + muro de Fresnel, suma coherente e incoherente; potencia y dispersión de retardo) | 1e-6 dB / ns | 7e-13 |
| Potencia incoherente = Σ\|a_k\|²; coherente = \|Σa_k\|² | 1e-18 mW | — |
| Log-Distance con n = 2 y d₀ = 1 m = FSPL | 1e-9 dB | 3e-14 dB |

El resto de la suite (`tests/test_*.py`) contiene más comprobaciones de este tipo y regresiones entre versiones; tampoco son validación externa.

## Hallazgos

La validación **no encontró errores** en el código: la versión sigue siendo 1.3.0 y ningún resultado anterior cambia. Encontró tres diferencias que no son fallos pero que hay que conocer:

1. **`Cost231Hata("urban_large")` no sigue al pie de la letra el informe COST 231 cuando el móvil no está a ~1.5 m.** El informe (ec. 4.4.3) usa siempre la corrección de altura del móvil de ciudad pequeña o media, ec. (4.4.2), también con C_m = 3 dB. OpenRPS aplica en `"urban_large"` la corrección de *ciudad grande* de Hata, variante que aparece en libros de texto y que el docstring de la clase declara. La diferencia es a_media(h) − a_grande(h): **0.04 dB a 1.5 m, 0.4 dB a 2 m, 1.7 dB a 3 m, 5.1 dB a 5 m y 15.8 dB a 10 m** (a 1800 MHz; OpenRPS predice más pérdida). Con la altura por defecto (1.5 m) es irrelevante. `"urban_medium"` y `"suburban"` coinciden exactamente con el informe. Se deja como está, documentado y cubierto por un test; si se prefiere la lectura literal del informe, es un cambio de una línea que alteraría esos resultados.
2. **La dispersión angular de OpenRPS no es exactamente la de ITU-R P.1407.** La UIT mide las desviaciones alrededor de la media *lineal* de los ángulos referidos a la señal principal; OpenRPS, alrededor de la media *circular* (dirección del vector resultante). Coinciden en perfiles simétricos; en los asimétricos OpenRPS da un valor igual o mayor: como mucho **0.0004° en perfiles contenidos en ±15°** y **0.25° en perfiles de hasta ±60°** (300 perfiles aleatorios de 2 a 6 rayos en cada caso). La definición circular no depende de qué rayo se tome como «principal».
3. **El error de la reflexión TE en muros está ahora cuantificado.** El README ya advertía que usar el coeficiente TE en muros con `eps_r` es una aproximación fuera de la propagación horizontal. Frente a la evaluación vectorial (hormigón a 1 GHz, 1500 geometrías aleatorias): exacta (4e-11) con Tx y Rx a la misma altura; **≤ 0.06 dB si el rayo sale a menos de 5° de la horizontal, ≤ 0.23 dB hasta 10°, ≤ 0.92 dB hasta 20°**, y de varios dB con rayos muy inclinados (2.7 dB en esa muestra; se observaron casi 9 dB en una muestra mayor). El rayo de suelo, en cambio, es exacto en cualquier geometría para antenas de polarización vertical.

Dos notas menores: (a) la constante de `FreeSpacePathLoss` es la exacta (32.4478), no la redondeada de la UIT (32.4); (b) ITU-R P.529-3 dice que la ecuación de Hata «también es válida hasta 2 GHz», mientras que COST-231 usa otros coeficientes en 1.5–2 GHz: entre `OkumuraHata` extrapolado y `Cost231Hata` hay de 1.4 dB (1500 MHz) a 2.3 dB (2000 MHz). Son dos modelos publicados distintos, no un error.

## Lo que NO está validado

* **Mediciones de campo.** No hay ninguna comparación con datos medidos, ni propios ni publicados. No se sabe cuánto se desvía OpenRPS de la realidad en ningún entorno concreto.
* **Entornos urbanos reales.** Ningún escenario con edificios, calles, vegetación o relieve reales. Los modelos de Hata y COST-231 están verificados como fórmulas; su error frente a medidas, que la literatura sitúa en varios dB de desviación típica, no se ha evaluado aquí.
* **Otro trazador de rayos de radio.** Ni Sionna RT, ni DiffeRT, ni PyLayers, ni el RPS original, ni herramientas comerciales. La potencia recibida por rayo solo se ha comprobado contra fórmulas y contra cálculos independientes escritos para esta validación.
* **Difracción (1.5.0–1.6.0).** `tests/validation/` se centró en los módulos hasta 1.3.0, pero desde 1.5.0/1.6.0 la difracción UTD simple y doble está contrastada en `tests/test_v1_5.py` y `tests/test_v1_6.py` frente a ITU-R P.526 (filo de cuchillo) y al cálculo numérico de Fresnel–Kirchhoff de dos filos, además de pruebas de reciprocidad y continuidad en bordes de sombra.
* **Rebotes múltiples y transmisión física (1.5.0–1.9.0).** Las reflexiones dobles muro–muro y muro–suelo (1.5.0) y las losas de pared con espesor (`slab_loss_db`, ITU-R P.2040, 1.9.0) se verifican en `tests/test_v1_5.py` y `tests/test_v1_9.py` (incluida comparación con matriz de transferencia e incidencia normal), y las máscaras Wi-Fi en `tests/test_v1_8.py`. No se modelan dispersión difusa ni propagación real con mobiliario sin dibujar.
* **Reflexión en muros fuera del caso TE**, salvo la cuantificación del hallazgo 3 para un material y una frecuencia. Con `reflectivity` constante el coeficiente es una elección del usuario, no un modelo físico.
* **Posición exacta de los nulos de la suma coherente** en un entorno real: depende de fases calculadas sobre una geometría perfecta.
* **Diagrama de antena sectorial** (parábola de 3GPP TR 36.814 / TR 38.901): solo lo cubren los tests propios de `tests/test_v1_2.py`; no se ha cotejado aquí con el documento de 3GPP.
* **Sombra log-normal y SINR.** Solo tests propios (reproducibilidad, estadística, valores calculados a mano) y el ruido térmico kTB. No hay comparación con un simulador de sistema ni con medidas.
* **Modelo `LogDistancePathLoss`** más allá de su reducción a FSPL con n = 2 (el exponente lo elige el usuario).
* **Hata fuera de rango y la publicación original de Hata (1980).** La extrapolación (frecuencias, alturas o distancias fuera del rango) no tiene referencia. La publicación original no se ha consultado directamente: la fórmula urbana está cotejada con ITU-R P.529-3 y con el informe COST 231, y las correcciones suburbana y de zona abierta solo con su forma habitual en libros de texto.
* **Okumura** (curvas originales) y cualquier modelo que OpenRPS no implementa.

## Fuentes

Consultadas en el documento original:

* Rec. ITU-R P.525-4 (08/2019), *Calculation of free-space attenuation*: ecs. (3), (4), (7), (9).
* Rec. ITU-R P.529-3 (10/1999), *Prediction methods for the terrestrial land mobile service in the VHF and UHF bands*: Anexo 1, ec. (1).
* Rec. ITU-R P.1407-1 (04/2003), *Multipath propagation and parameterization of its characteristics*: ecs. (2b), (4), (9)–(11).
* Rec. ITU-R P.2040-3 (08/2023), *Effects of building materials and structures on radiowave propagation above about 100 MHz*: ecs. (9b)–(12), (28), (31a), (31b), (33) y Tabla 3.
* COST Action 231, *Digital mobile radio towards future generation systems — Final report*, EUR 18957, 1999: cap. 4, apdo. 4.4.1, ecs. (4.4.1)–(4.4.4).
* S. Koç, *EE 524*, Middle East Technical University, solución del examen final de 2012 (problema 5).
* S. Hudson, *EE 432 RF Engineering for Telecommunications*, Washington State University, Lecture 5 (Example 1).

Ejemplos de libros de texto, cotejados en material docente público que los reproduce (no con el libro delante; la numeración de ejemplos y ecuaciones puede variar según la edición):

* T. S. Rappaport, *Wireless Communications: Principles and Practice*, 2.ª ed., Prentice Hall, 2002: ejemplos de Friis (4.2), ángulo de Brewster, incidencia rasante, dos rayos (4.6), término de espacio libre del ejemplo de Okumura (4.10) y perfil potencia-retardo (5.4). El resultado del ejemplo 5.4 (4.38 µs, 21.07 µs², 1.37 µs) está cotejado; el perfil en sí se cita de memoria y reproduce exactamente esas tres cifras.
* C. Beard y W. Stallings, *Wireless Communication Networks and Systems*, Pearson, 2016: cap. 6, ejemplo del modelo Okumura-Hata (transparencias del capítulo publicadas por la Universidad de Pittsburgh).

Citadas sin cotejar el texto (solo se usan fórmulas estándar que además se comprueban por otra vía):

* A. Goldsmith, *Wireless Communications*, Cambridge University Press, 2005: cap. 2, «Two-Ray Model» (la fórmula se contrasta además con la evaluación vectorial independiente).
* E. Hecht, *Optics*; M. Born y E. Wolf, *Principles of Optics*: reflectancia a incidencia normal y ley de Brewster.
* M. Hata, «Empirical formula for propagation loss in land mobile radio services», *IEEE Trans. Veh. Technol.*, VT-29(3), 1980.

Herramientas de terceros: `tmm` 0.2.0, `pyroomacoustics` 0.10.1 (con numpy 2.5.4 y scipy 1.18.1), instaladas en un entorno virtual aparte. No son dependencias de OpenRPS, que sigue necesitando solo numpy.
