# Datos

Los datos no se incluyen en el repositorio por su tamaño (~45 MB) y por las reglas de uso de Kaggle.

## Descarga

1. Aceptar las reglas de la competencia en
   https://www.kaggle.com/competitions/playground-series-s6e9
2. Descargar desde la pestaña **Data**, o con la API de Kaggle:

```bash
kaggle competitions download -c playground-series-s6e9
unzip playground-series-s6e9.zip -d data/
```

## Archivos

| Archivo | Contenido |
|---|---|
| `train.csv` | 668.665 filas: `id`, 13 predictores y `Will_Buy_EV` (Yes/No) |
| `test.csv` | Mismos predictores, sin la variable objetivo (para enviar predicciones) |

El análisis usa solo `train.csv`, que se divide en entrenamiento, validación y test (60/20/20).
