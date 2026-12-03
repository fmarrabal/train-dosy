# Ampliación del panel continuo

Diseño aprobado: 16 geometrías de desarrollo (256 matrices), 32 distintas
de test (512), cuatro niveles SNR, cuatro realizaciones por celda, 96
canales ppm y 30 b nativos. Los perfiles iniciales del piloto de 48 casos
no se usan en calibración o test. La topología agregada se verifica antes
de añadir ruido; «hombro» aquí significa que hay un segundo máximo
somero en el lado rápido, no una especie resuelta.

`generate.py` escribe entradas en binario filas×canales por caso en
orden MATLAB, doble little-endian, y la verdad por separado. SHA-256 de
las entradas 7b734e64057890eb21cdf56a7159ac8a6207a6e1f9bab845d2cc8a06c02a0a19.
Si cambian las entradas, crear directorios de ejecución limpios. Todos
los métodos reciben las mismas matrices. La máscara común usa solo
filas observadas 1, 2, 4 y 5: media > 2 sigma. DREAM exige además
b=0 > 3 sigma por canal; en los demás canales usa una atenuación
positiva fija para no dividir por cero y omite esas salidas del mapa.
No se utiliza la verdad, los puntos reservados ni el conjunto de
validación para fijar la máscara o la regularización. La cobertura
espectral y los avisos se guardan por separado.

- `run_python.py dream` usa el checkpoint congelado (entorno del piloto).
  Definir DREAM_UPSTREAM. `run_python.py tik` calibra regularización en
  desarrollo y puntúa test sin recalibrar. Ambos guardan JSONL por caso.
- `run_expanded_mf` (MATLAB R2026a Update 2) lee solo entradas y guarda
  cada caso de forma independiente. Tope 4; comparativa a 2 en 16
  casos de desarrollo, un caso por geometría. No relanza checkpoints
  existentes. MF-AUTO es una referencia separada, no reemplaza TRAIn-MF.
- `score_matlab.py <directorio>` lee los 768 ajustes y calibra la regla de
  hombro en desarrollo. `report.py` informa errores de distribución,
  atenuación externa, cobertura y bootstrap pareado por geometría.
- `bounds.py` estudia masa relativa por encima de 4 y 5 × 10⁻⁹ m²/s con
  límites de programación lineal dentro de bandas simultáneas de
  observación. Es un análisis separado, en rejilla y con ruido iid
  conocido. El promedio fijo de los 96 canales evita seleccionar sobre
  el ruido. No identifica especies ni demuestra resolución del hombro.

El código y datos de esta ampliación son locales. No se accede a las rampas
reales de 23 puntos ni se publica nada.
