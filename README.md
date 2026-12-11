# Recuperación de resonancias magnéticas cerebrales con ResNet18 y MobileNetV4, red siamesa y normalización L2

Trabajo del curso IS-481 Metodología de la Investigación Científica, Universidad Nacional de San Cristóbal de Huamanga.
Autora Angélica Gabriela Gómez Tineo. Docente asesor Dr. José Elias Yauri Vidalón.

## Qué hace

Un sistema de recuperación de imágenes médicas por contenido que, dada una resonancia cerebral con tumor, devuelve las más parecidas del archivo. Usa ResNet18 o MobileNetV4 con pesos de ImageNet (últimos 2 bloques ajustados), normalización L2 de los vectores y una red siamesa 400-200-2 entrenada con pérdida contrastiva. La recuperación usa distancia euclidiana en dos dimensiones. Se evalúa con mAP y Prec@10 en cinco pliegues, por imagen y por paciente. La línea base es GoogLeNet con red siamesa (Deepak y Ameer, 2020), ejecutada en MATLAB con los mismos pliegues.

## Resultados principales (mAP %, media de cinco pliegues)

| Modelo | Por imagen | Por paciente |
|---|---|---|
| Línea base GoogLeNet | 97.34 | por evaluar |
| ResNet18 sin L2 | 89.29 | 83.21 |
| ResNet18 con L2 | 98.10 | 93.16 |
| MobileNetV4 sin L2 | 51.75 | 48.75 |
| MobileNetV4 con L2 | 95.95 | 91.75 |

## Contenido

- `codigo/experimento_resnet18_mobilenetv4.py` es el código en Python que produjo los resultados. Las cuatro corridas usan el mismo código y solo cambian `PROTOCOLO` ("imagen" o "paciente") y `NORMALIZAR_L2` (True o False). Cada carpeta de resultados guarda además su copia exacta en `codigo_usado.py`.
- `resultados/` contiene las cuatro corridas finales con tablas (CSV), gráficos (PNG), `config.json` y `registro.txt`. No incluye los modelos entrenados (.pt) por su tamaño.
- `linea_base_googlenet/` contiene el código MATLAB de la línea base GoogLeNet y sus resultados. Ver `LEEME.txt`.
- `pacientes_pid.csv` indica el paciente de cada imagen.

## Datos

Conjunto público de Cheng (2017), 3 064 resonancias T1 con contraste de 233 pacientes (meningioma, glioma y pituitario). Descarga en Figshare, https://doi.org/10.6084/m9.figshare.1512427.v5. Las imágenes no se incluyen en este repositorio.

## Entorno

Python 3.11, PyTorch 2.14, timm 1.0, torchvision, scikit-learn, scipy, h5py, matplotlib y Pillow. Se ejecutó en CPU (Intel i5-1135G7, sin GPU). Antes de ejecutar, ajustar las rutas `PROYECTO` y `SALIDA` al inicio del código.

## Referencia principal

Deepak, S. y Ameer, P. M. (2020). Retrieval of brain MRI with tumor using contrastive loss based similarity on GoogLeNet encodings. Computers in Biology and Medicine, 125, 103993.