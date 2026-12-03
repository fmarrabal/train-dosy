# TRAIn-DOSY: protocolo de validación independiente a 30 puntos

Estado: diseño previo a la ejecución. El piloto de 90 casos es exploratorio:
no reutilizar geometrías, observaciones ni semillas, ni interpretar su conteo
de picos como comparación confirmatoria. No se incluyen todavía datos reales,
rampas de 23 puntos ni conversión de D a masa molar.

Fuentes: [artículo, §§ 4–5 y tabla 2](https://doi.org/10.3390/math14224130);
[código DREAM](https://github.com/Vetor7/Uncertainty-Laplace-NMR).
Base TRAIn-DOSY a892936a0315d98b57dbfde8a9cd7fdd6abd8991; DREAM
9913be5b42b355736fb87622b3611723d0408d92, checkpoint DOSY last.ckpt,
SHA-256 b52fcf490bd281fac2fce8096bd2e8c26a6097f951dac73c0f1f87bb319f429d.
Repetir la verificación M6 antes de puntuar el panel.

## 1. Qué estima cada método

| Método | Estimando | Tope y tratamiento |
| --- | --- | --- |
| RAI-S, DOME-S | Tasas compartidas discretas y amplitudes por ppm; selector común de orden y soporte | `max_components=4` en la API, incluido el modelo nulo. Guardar órdenes candidatos elegibles, orden seleccionado, tope alcanzado y diagnóstico. El tope no se fija conociendo la verdad. |
| TRAIn-MF firmado | Perfiles no negativos compartidos y amplitudes por ppm, `Y≈KSA`; `X=SA` es masa de señal por nodo | `max_components=4` llega a `r_max` del solucionador MATLAB. Guardar rango nominal, activo, candidatos y convergencia. Un factor puede ser ancho o multimodal: rango no es número de especies. |
| MF-AUTO | Referencia congelada y regularizada del artículo; factores resueltos | La API solo acepta el valor 4. MATLAB fija un techo interno de 4 y lo reduce según la evidencia de rango en las filas de validación. Registrar el techo efectivo; no presentarlo como un barrido configurable. |
| DREAM | Mapa D–ppm e incertidumbre aprendida, no orden químico | Pesos oficiales congelados. Sin tope de especies. El postproceso analítico no impone artificialmente cuatro picos. |
| Tikhonov positivo | Distribución por canal con penalización de curvatura, sin acoplamiento espectral | Sin tope de especies; seleccionar regularización en desarrollo. No llamarlo CONTIN. |

Verificación de código: `models.py`, `inversion.py`, `_frozen/support.py`,
`run_mf_api.m`, `+trainmf/solve.m` y `reference/DOSY_MF_Auto.m`.
RAI de densidad y RAI-Net son métodos distintos de RAI-S. No se les
atribuirán los resultados de la vía atómica. RAI-S y DOME-S son dos
comparadores emparejados, no dos replicaciones independientes.

## 2. Observaciones, particiones y ruido

Usar 30 valores uniformes en b, 0 a 0,8 × 10⁹ s/m². DREAM ve su malla nativa
sin interpolación; todos los métodos reciben esos mismos 30 valores y el
mismo bloque de canales. No se pasan al ajuste los 29 puntos medios del
intervalo, ni tres puntos de estrés fuera del rango (0,9; 1,0; 1,1 × 10⁹).
Puntuar interpolación y extrapolación por separado contra atenuaciones
sin ruido. Cualquier validación interna de un método sale solo de sus 30
entradas y conserva su protocolo nativo.

Generar 96 canales en 2–8 ppm, con geometrías espectrales variables. Normalizar
por el máximo de la señal limpia a b=0 de cada geometría no nula antes de
añadir ruido; para blancos usar la misma escala unitaria. Ruido principal:
gaussiano i.i.d. en observaciones firmadas, con sigma=1/SNR y
SNR 30, 80, 200 y 500. No rectificar los datos para comparadores de
observaciones firmadas. Para DREAM, tratar la normalización por primer punto
como parte del adaptador: validar finitud, documentar una protección
calibrada en desarrollo y marcar los canales sin puntuación, sin convertir un
fallo en ausencia de señal. Toda reconstrucción física y corrección de amplitud
usa solo las 30 filas de entrada.

Asignar semillas independientes mediante SeedSequence con raíz 202612021,
clave (panel, partición, geometría, nivel de ruido, réplica) y espacio separado
para la geometría limpia. Cuatro realizaciones de ruido por geometría y SNR.
Particionar por geometría completa: variar ruido sobre la misma señal no crea
nuevas geometrías. Bloquear desarrollo y test por separado, con archivos de
entrada sin verdad sintética, identificadores cegados, hashes de datos y
configuraciones y puntuador separado. Al terminar el test no retocar el
adaptador, los umbrales, el presupuesto ni el estimando. Todo cambio requerirá
otra partición de prueba.

## 3. Panel discreto: detección antes que ajuste

Primarios: RAI-S, DOME-S y DREAM con lector de picos calibrado. Tikhonov
positivo como referencia de distribución; se le aplica el mismo tipo de
lector de picos que a DREAM. Incluir 24 geometrías de desarrollo (cuatro por
estrato) y 48 de test (ocho por estrato), repartidas en seis estratos:
blanco, una tasa, dos tasas comparables, dos tasas con minoritario, tres
tasas con minoritario, y cuatro tasas. Total: 384 realizaciones de desarrollo
y 768 de test. Centros positivos entre 0,5 y 10 × 10⁻⁹ m²/s; estratificar
razones de tasas vecinas en 1,12–1,35 y 1,6–2,6 donde resulte factible;
fracciones minoritarias de masa de señal de 2–5 % y 8–15 %. Variar perfiles
ppm separados, parcialmente solapados y proporcionales. Registrar los
estratos que el diseño no puede cruzar y no extrapolar sus conclusiones.

Dos lecturas: (a) orden y tasas nativos, sin alterar la salida atómica;
(b) detección operacional mediante candidatos y umbrales fijados en
desarrollo. En DREAM y Tikhonov extraer máximos de densidad por log D en
rejilla común, a partir de reproyección conservativa; usar prominencia
local y masa integrada entre valles. En RAI-S y DOME-S usar masas de
señal de los candidatos nativos; no ensancharlos para fabricar picos.
Estimar la tasa global y la evidencia por canales; no sumar indiscriminadamente
canales sin señal. Definir ventana de ppm antes de generar la verdad, o
calibrar una máscara a partir de filas observadas y aplicarla por igual.
Declarar ambas políticas si se publican ambos resultados.

Comparar detección a un punto de operación común: mayor sensibilidad en
desarrollo sin superar 5 % de positivos por matriz en blancos y 10 % de
matrices con algún pico extra en casos de una tasa. Resolver empates por
menor número de picos extra y después por mayor umbral. Si no alcanza el
punto de operación sin abstenerse siempre, declararlo no alcanzado y
mostrar la sensibilidad frente a falsos positivos; no mover el umbral en
test. Para comparaciones de distribución guardar además la salida sin lector.

Emparejar 1:1 maximizando primero el número de coincidencias válidas y
minimizando después el error absoluto en log D. Ventana por tasa:
min(0,12, 0,45 × separación al vecino más cercano en log D); para una sola
tasa usar 0,12. Primarios: sensibilidad del minoritario, proporción de
matrices con alguna detección falsa y recuperación exacta del conjunto
(todas las tasas y ninguna extra). Secundarios: error de tasas emparejadas,
orden nativo, fuga espectral y error de predicción reservado. Medir blancos
por falsa detección y masa espuria, no por W₁.

## 4. Panel continuo: forma de la distribución antes que picos

Primarios: TRAIn-MF firmado, DREAM, Tikhonov positivo; MF-AUTO como referencia
separada congelada si se puede ejecutar MATLAB. RAI-S y DOME-S pueden figurar
en apéndice como control de imponer átomos, no en la clasificación principal
de recuperación de forma. No se les exige devolver anchuras físicas.

Usar 16 geometrías de desarrollo y 32 de test, respectivamente cuatro y ocho
por estrato: lognormal unimodal estrecha, unimodal ancha, unimodal sesgada
no lognormal y perfil con hombro. Total: 256 y 512 realizaciones,
respectivamente. Construir perfiles con cuadratura fina en log D y verificar
numéricamente la topología real: no aceptar una mezcla como «hombro» solo
por sus parámetros. Generar perfiles con una envolvente ppm (un factor puede
ser multimodal) y con dos envolventes distintas para probar acoplamiento,
incluidos solapamientos parciales. Evitar truncación inadvertida: declarar
soporte y normalizar masa antes de generar las observaciones; el rango de
ajuste es común y no revela el de cada caso.

Primario: W₁ en log D, por ventana ppm fija agregada y por canal con pesos
de masa verdadera en el puntuador; por separado error relativo de masa total.
Para comparar anchura usar error del intervalo entre los cuantiles 10 y 90
de masa de señal, y error de la mediana de log D. Reportar falsos hombros
en unimodales y detección de hombros verdaderos con una regla de curvatura
y suavizado calibrada en desarrollo y congelada. No convertir estas
etiquetas morfológicas en número de especies. No comparar columnas de S
sin comprobar identificabilidad; la salida comparable es X en D–ppm.

Integrar densidades y convertirlas a masas por celda antes de W₁.
Preservar masa al cambiar de rejilla y declarar por separado masa en
fronteras o en D no físico. No normalizar una columna nula como si fuese
una distribución: contar abstención y, en el resumen de todos los intentos,
asignar el diámetro de la rejilla log D como penalización predeclarada.
Error de predicción en las filas reservadas, estado de optimización y
coste computacional son secundarios y se reportan aparte.

## 5. Verificación, análisis y criterio de avance

- Antes de correr: comprobar masa y unidades con casos de una tasa, perfiles
  normalizados y conversión a log D; ordenar juntos ppm y columnas antes
  de pasar cada entrada a los métodos y comprobar esa canonicalización
  con una permutación de entrada; particiones disjuntas; y que alterar
  observaciones reservadas no cambia
  ninguna salida. Probar no detección, falsas tasas, emparejamiento ambiguo
  y perfiles iguales/desplazados del puntuador.
- Probar cap 2 y 4 en desarrollo para RAI-S, DOME-S y TRAIn-MF; verificar
  candidatos y diagnósticos, no solo el campo de respuesta. En test conservar
  cap 4 como comparación primaria; nunca usar el número verdadero por caso.
  MF-AUTO se ejecuta solo con techo interno y no participa en el barrido.
- Registrar resultados por método, geometría, SNR, ruido y réplica, incluido
  cada fallo o abstención. En detección, una abstención no recupera señal.
  Para errores de predicción, publicar resultados calculables junto a su
  cobertura sin inventar predicciones para métodos fallidos.
- Estimar diferencias pareadas: remuestrear geometrías completas dentro de
  estratos, manteniendo juntas sus réplicas y niveles de ruido. Reportar
  totales, por SNR y por estrato; no tratar matrices repetidas como réplicas
  químicas. Para incertidumbre DREAM, evaluar curva riesgo–cobertura fuera
  de desarrollo y distinguir incertidumbre aleatoria de sesgo por dominio.
- Confirmar que MATLAB resuelve un caso firmado y uno MF-AUTO, y que reporta
  estado numérico. Si no se dispone de MATLAB, la parte continua queda
  incompleta; no se sustituye el método por una reimplementación ni se
  declara superioridad general. En este entorno no se localizó MATLAB.
- No pasar a 23 puntos ni a SEC hasta congelar resultados de test, informar
  fallos, comprobar falsos positivos y distinguir claramente predicción de
  identificabilidad. Esta fase es solo el diseño; no hay resultados nuevos.
