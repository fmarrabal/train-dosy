# Validación continua independiente: resultado final

512 matrices de test (32 geometrías, 4 SNR, 4 réplicas) y 256 matrices
de desarrollo. 512/512 salidas finitas puntuadas por método. MATLAB
leyó exactamente el binario verificado por SHA-256; regenerar la
verdad en Windows para la puntuación produjo una diferencia máxima
de 5.55e-16 entre matrices reconstruidas, sin sustituir el binario
usado en los ajustes.

| Método | W1 medio log D agregado | W1 por canal ponderado | RMSE en puntos medios / sigma | Error de anchura q90–q10 |
|---|---:|---:|---:|---:|
| TRAIn-MF firmado, tope 4 | 0.04583 | 0.09550 | 0.22145 | 0.10392 |
| Tikhonov positivo, lambda = 0.3 | 0.07663 | 0.14601 | 0.26750 | 0.10197 |
| DREAM, pesos oficiales y adaptador declarado | 0.30662 | 0.37178 | 1.33537 | 0.77467 |

La diferencia pareada W1 de TRAIn-MF menos Tikhonov fue −0.03079
(intervalo percentil al 95% de bootstrap por geometrías estratificadas:
−0.03453 a −0.02709). TRAIn-MF obtuvo menor W1 medio en los cuatro
estratos y SNR; TRAIn-MF tuvo menor error de anchura q90–q10 en perfiles
anchos (0.07053 vs 0.09719), pero Tikhonov fue mejor en sesgados
(0.10560 vs 0.06906) y con hombro (0.08241 vs 0.02825). No se afirma
superioridad en cada métrica o caso. Las diferencias de predicción
interior y extrapolada se conservan por separado en resultados.

TRAIn-MF: 429 convergencias numéricas, 83 estancamientos y 428 casos
que pasaron todas las comprobaciones; 509 compatibles con ruido y
cero errores de ejecución. Los resultados con aviso permanecen en
los promedios. Rango seleccionado 1/2/3/4: 426/74/10/2. En la
comprobación de tope 2 frente a 4 (16 casos a SNR 80, uno por geometría
de desarrollo), todos seleccionaron rango 1 con ambos topes. Este
chequeo no mide el efecto del tope en casos que requieren rango > 2.

DREAM redujo su RMSE absoluto medio al mejorar SNR 30→80→200→500:
0.02312→0.00877→0.00586→0.00555, con meseta de W1 a partir de SNR
200. No se verificó calibración de su incertidumbre en esta fase.

Hombros: la regla de detección de máximos locales con suavizado y
prominencia no detectó ningún hombro verdadero de TRAIn-MF en la malla
probada de desarrollo, por lo que no se fijó punto de operación para
ese método (no es prueba de que todos sus perfiles carezcan de hombros).
Con las reglas congeladas, DREAM y Tikhonov detectaron ambos 5/128
hombros; falsos positivos 21/384 y 5/384, respectivamente. Detección
pobre, incluso con buena distancia global.

En los 32 casos con hombro a SNR 500, las anchuras medianas de los
intervalos de masa relativa fueron 0.906 por encima de 4e-9 y 0.533
por encima de 5e-9 m²/s; los 32 valores verdaderos cayeron dentro de
cada banda. Son límites con positividad, malla fija y tolerancia de
ruido simultánea, sin imponer forma o suavidad. No son intervalos de
un solver concreto ni prueba de que deba cambiar su criterio de parada.

**Decisión:** conservar el solver de referencia. TRAIn-MF es el mejor
comparador de recuperación global de este panel, pero no se justifica
usar su salida como prueba de resolución o cuantificación del hombro.
Separar la estimación de forma de cualquier afirmación de
identificabilidad; comparar anchura y masa por ventanas con incertidumbre
en una fase futura. MF-AUTO congelado no se incluyó en esta comparación
de tres métodos. No se ensayaron datos reales ni rampas de 23 puntos.

Referencia: Valdivieso, González-Lázaro, Fernández y Arrabal-Campos,
[*Mathematics* 2026, 14(22), 4130](https://www.mdpi.com/2227-7390/14/22/4130).
