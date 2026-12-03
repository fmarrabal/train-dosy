# Piloto continuo TRAIn-DOSY / DREAM

Exploratorio, no incorpora datos reales ni el panel independiente de 512 casos.
48 matrices emparejadas: tres perfiles, cuatro SNR (30, 80, 200, 500) y cuatro
realizaciones por celda. Un único perfil latente por geometría, compartido por
ocho canales proporcionales con amplitud 0.53–1.00. Gaussianas sobre log D
(centro 3e-9, sigma 0.12 o 0.38); el perfil con hombro combina 83% en 3e-9
(sigma 0.21) y 17% en 4.5e-9 (sigma 0.12). El diseño favorece compartir
información espectral; no comprueba factores solapados ni canales vacíos.

Malla de ajuste: 30 b equiespaciados de 0 a 0.8e9 s/m². Ruido iid con
sigma=1/SNR a escala unitaria. Predicción contra la señal limpia en 29
puntos medios no usados por los ajustes. Las métricas de distribución se
calculan sobre la distribución agregada normalizada por su masa. W1 en
log D; anchura = desviación estándar de log D; masa en el lado rápido
D ≥ 3e-9 exp(0.27) ≈ 3.93e-9 m²/s. Esta masa incluye parte del perfil
principal: no es un estimador de la masa del componente del hombro ni prueba
de resolución de dos máximos.

| Método | W1 medio | Error absoluto de anchura | RMSE reservado / sigma | Error absoluto masa, perfil con hombro |
|---|---:|---:|---:|---:|
| TRAIn-MF firmado v2.2 | 0.04779 | 0.05116 | 0.20544 | 4.91 puntos porcentuales |
| Tikhonov positivo fijo | 0.08038 | 0.14420 | 0.30428 | 7.43 puntos |
| DREAM con adaptador declarado | 0.47473 | 0.55293 | 6.00904 | 11.43 puntos |

TRAIn-MF estimó 23.10% de masa rápida en el perfil con hombro (verdad
23.05%; Tikhonov 15.62%; DREAM 33.49%). El promedio de TRAIn-MF enmascara
variación entre realizaciones: el error absoluto medio fue 4.91 puntos.
En el perfil estrecho, Tikhonov estimó mejor la masa espuria en el lado
rápido, aunque TRAIn-MF tuvo menor error de anchura y W1 medios.

TRAIn-MF devolvió una distribución finita en 48/48 y pasó el chequeo de
compatibilidad con el ruido en 48/48; 36/48 alcanzaron el objetivo
numérico. Los 12 avisos fueron por estancamiento antes del objetivo
(0/12, 1/12, 3/12 y 8/12 por SNR ascendente). En los 12 avisos el RMSE
reservado fue 0.120–0.256 sigma y W1 fue 0.011–0.085. Dos realizaciones
seleccionaron dos factores; no es una inferencia de especies. Los casos con
aviso no se excluyeron del promedio. No se recomienda cambiar la tolerancia
ni aprobar una salida por residuo solo. Próximo candidato: medir
estacionariedad directamente, conservar chequeos de ruido y de frontera,
y comprobar estabilidad de anchura y masa con realizaciones nuevas antes de
cambiar el criterio de éxito. DREAM a SNR 30/80/200/500 dio RMSE absoluto
medio 0.0360/0.0224/0.0284/0.0310 en escala unitaria; no mejoró de forma
monótona en estas geometrías. No se evaluó calibración de incertidumbre.

## Reproducción

- Base TRAIn-DOSY a892936a0315d98b57dbfde8a9cd7fdd6abd8991; MATLAB
  R2026a Update 2 Windows, Optimization Toolbox verificada. Tope 4, validación
  interna nativa. Desde MATLAB, añadir esta carpeta al path y ejecutar
  `dot_continuous`. Produce un JSON por caso (usar carpeta limpia si cambian los datos).
- `python pilot.py inputs` regenera entradas; SHA-256
  2999d20f0d78a773434ebf3bee0d937f4c60c60121bfdc08073be3ec0c8ce054.
  NumPy 2.3.5 y SciPy 1.17.0; semilla raíz 202612031, clave geometría,
  SNR, réplica. MATLAB leyó el binario sin redondeo de texto.
- `python pilot.py tik`: NNLS independiente por canal, 80 puntos log D de
  0.05 a 14 en unidades de 1e-9, matriz aumentada con 0.1 × segunda
  diferencia (penalización cuadrática 0.01), sin recalibrar contra test.
- `DREAM_UPSTREAM=/path/to/upstream python pilot.py dream`: commit
  9913be5b42b355736fb87622b3611723d0408d92, pesos DOSY oficiales comprobados
  por hash, Torch 2.6.0 CPU, Lightning 2.5.0.post0. Normalización por b=0,
  valores negativos de salida truncados a cero, nodo D=0 excluido,
  amplitud por mínimos cuadrados usando solo entradas. Sin interpolación,
  sin umbral por picos ni ajuste con verdad. El adaptador no equivale al
  umbralado y escalado específicos del ejemplo oficial M6.
- `python pilot.py mf` vuelve a puntuar los JSON de MATLAB. `summarize.py`
  reúne las 144 filas registradas, utilizando el archivo de métricas de
  MATLAB exportado como mf_rows.json. Las métricas pueden reproducirse con
  los JSON individuales; para pasar su salida al resumen, guardar
  mf_metrics.json como mf_rows.json.
