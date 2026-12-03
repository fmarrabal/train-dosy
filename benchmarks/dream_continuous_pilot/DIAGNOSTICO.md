# Diagnóstico de parada con rango fijo

Referencia publicada: V. Valdivieso, M. González-Lázaro, I. Fernández y
F. M. Arrabal-Campos, “Positive Joint Laplace Inversion: Spectral Support
Selection and Identifiability in Diffusion-Ordered Spectroscopy”,
[Mathematics 2026, 14(22), 4130](https://www.mdpi.com/2227-7390/14/22/4130).
El artículo ya describe la formulación multifrecuencia y dificultades de
estacionariedad. Este anexo explora el comportamiento de la implementación
firmada v2.2 del piloto, no introduce TRAIn-MF ni sustituye la referencia
congelada MF-AUTO.

En MATLAB R2026a Update 2, repetimos los 48 casos originales y añadimos 48
realizaciones nuevas (mismas tres geometrías; semillas MATLAB 202612041+i,
i de 0 a 47). Sobre el ajuste devuelto hicimos tres barridos adicionales,
a rango nominal fijo: NNLS en amplitudes, seguida de una actualización
condicional NNLS por perfil con renormalización de masa compensada en su
amplitud. Esto busca una reducción factible de SSE; no es una certificación
de estacionariedad conjunta ni una corrección aplicada al resultado base.
No se retocó ningún umbral, ni se consultaron los puntos reservados durante
el ajuste. Se guardó la anchura, masa en la ventana rápida, W1 en log D y
predicción en los 29 puntos medios, antes y después.

| Casos con aviso | Originales | Ruido nuevo |
|---|---:|---:|
| Frecuencia | 12/48 | 17/48 |
| Avisos por SNR 30/80/200/500 | 0/1/3/8 | 0/4/5/8 |
| Reducción mediana SSE con barridos | 0.64% | 0.85% |
| W1 medio antes → después | 0.0289 → 0.1796 | 0.0236 → 0.2133 |
| RMSE reservado/sigma antes → después | 0.1912 → 0.1910 | 0.2033 → 0.2102 |
| Cambio absoluto mediano de masa rápida | 18.0 puntos porcentuales | 13.4 puntos porcentuales |

96/96 fueron compatibles con el chequeo de ruido de v2.2. Las reducciones
medianas de SSE equivalieron solo a 1.72 y 2.03 unidades de SSE/sigma²
(no son contrastes ni valores p). Con ruido nuevo, en el perfil con hombro,
el error absoluto medio de masa base fue 4.26, 2.26, 1.78 y 2.46 puntos
por SNR ascendente; el rango entre cuatro réplicas fue 8.56, 6.05, 2.76
y 3.48 puntos, respectivamente. Esto describe estabilidad para el mismo
perfil, no para geometrías nuevas ni datos reales.

**Decisión:** descartar el barrido sin regularización como corrección
automática. Conservar separado el aviso numérico, la predicción y la
estabilidad de forma. Para investigar robustez formal de la masa, ensayar
límites de masa por ventana entre distribuciones positivas que ajusten
dentro de una tolerancia de ruido predeclarada, y validar cobertura en
geometrías nuevas antes de integrar un criterio de aceptación. No es
suficiente minimizar el residuo.

Reproducción: añadir este directorio al path MATLAB y ejecutar
`dot_mf_diag`; usa el inputs.bin original y escribe diag_*.json por caso.
Las 96 filas verificadas están en diagnostic_rows.jsonl (cohort 0 original,
1 nuevo; profile 1 estrecho, 2 ancho, 3 hombro).
