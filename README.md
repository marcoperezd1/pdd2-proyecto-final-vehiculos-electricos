# PDD2 · Predicción de compra de vehículos eléctricos

Proyecto final del curso **PDD2** sobre la competencia de Kaggle [Predicting Electric Vehicle Purchases (Playground Series S6E9)](https://www.kaggle.com/competitions/playground-series-s6e9). Estimamos la probabilidad de que un cliente compre un vehículo eléctrico (`Will_Buy_EV`) para que un equipo comercial con capacidad limitada decida **a quién contactar primero**.

**Autores:** Consuelo Rodríguez Q. y Marco Pérez D., Universidad de O'Higgins.
**Presentación:** 16 de noviembre de 2026.

## Resumen

- Comparamos cinco familias de modelos con el mismo protocolo: **regresión logística, SVM lineal, XGBoost, red neuronal (MLP) y CatBoost**.
- **XGBoost** obtuvo el mayor ROC-AUC en validación (**0,9413**) y **0,9414** en test. CatBoost queda **empatado** (0,9412; el intervalo bootstrap de la diferencia incluye el cero). Los modelos lineales y la red quedan unas 3 milésimas por debajo.
- Según **SHAP**, dos variables explican casi toda la decisión: **conciencia ambiental** y **subsidio disponible**.
- **Recomendación de negocio:** ordenar la base por el score del modelo y contactar al **20–30 %** superior. Con el 20 % se llega al **76 %** de los compradores, con una tasa de compra 3,8 veces la base.

## Datos

| | |
|---|---|
| Fuente | `train.csv` de la competencia (datos **sintéticos** generados por Kaggle) |
| Filas | 668.665 clientes potenciales (una fila = un cliente) |
| Predictores | 13: 7 numéricos y 6 categóricos |
| Objetivo | `Will_Buy_EV` (Yes/No); **17,5 %** de Yes |
| Faltantes y duplicados | Ninguno (el pipeline igual imputa por robustez) |

Los archivos de datos **no se incluyen** en el repositorio por su tamaño y por las reglas de la competencia. Ver [`data/README.md`](data/README.md) para descargarlos.

## Metodología

1. **Partición estratificada 60/20/20** (semilla 42): 401.199 filas de entrenamiento, 133.733 de validación y 133.733 de test, con 17,46 % de Yes en cada conjunto. Los cinco modelos usan **exactamente las mismas filas**.
2. **Preprocesamiento sin fuga de información:** imputación (mediana/moda), one-hot y estandarización, ajustados **solo con train**. CatBoost recibe las 13 columnas originales y codifica las categóricas internamente (`cat_features`).
3. **Desbalance:** pesos de clase balanceados en todos los modelos.
4. **Métrica rectora: ROC-AUC en validación**, la métrica oficial de la competencia. Como complemento se reportan AP, F1, recall y precisión de la clase Yes.
5. **Umbral:** se fija en validación maximizando el F1 de Yes y se aplica a test sin reajustar. **Test se evalúa una sola vez**, al final.
6. **Robustez de la comparación:** bootstrap pareado (300 remuestreos) de la diferencia de ROC-AUC entre los dos mejores modelos.
7. **Interpretación:** SHAP con `TreeExplainer` sobre 5.000 clientes de validación, con los valores one-hot agregados por variable original.
8. **Análisis complementario:** PCA y k-means para buscar segmentos de clientes (la compra queda fuera del ajuste).

**Alternativas descartadas:** PCA al 95 % como preprocesamiento (no mejoró ningún modelo y a XGBoost le restó 0,016 de AP), accuracy como métrica (un modelo que siempre dice "No" logra 82,5 %) y SVM con kernel (inviable con 400 mil filas).

## Resultados

### Comparación de modelos

| Modelo | ROC-AUC val | ROC-AUC test | AP test | F1 Yes test | Recall Yes test | Precisión Yes test |
|---|---|---|---|---|---|---|
| **XGBoost** | **0,9413** | **0,9414** | 0,755 | 0,714 | 0,805 | 0,642 |
| CatBoost | 0,9412 | 0,9413 | 0,754 | 0,715 | 0,813 | 0,638 |
| Regresión logística | 0,9379 | 0,9379 | 0,740 | 0,704 | 0,808 | 0,624 |
| Red neuronal | 0,9379 | 0,9381 | 0,739 | 0,707 | 0,790 | 0,640 |
| SVM lineal | 0,9378 | 0,9379 | 0,740 | 0,704 | 0,802 | 0,627 |

- **XGBoost vs. CatBoost:** diferencia de +0,00005; IC 95 % bootstrap [−0,00009; +0,00019]. Empate.
- **Elegimos XGBoost** por la regla declarada (mayor ROC-AUC en validación) y porque entrena unas 18 veces más rápido que CatBoost (6 s frente a 109 s).
- **En test**, con umbral 0,714, XGBoost detecta **18.803 de 23.356 compradores (80,5 %)**; de cada 10 clientes marcados, unos 6 compran.

### Interpretación (SHAP)

| Variable | Media de \|SHAP\| (log-odds) |
|---|---|
| Environmental_Concern_Level | 1,76 |
| Subsidy_Available | 1,67 |
| Annual_Income_USD | 0,58 |
| Range_Anxiety_Level | 0,19 |
| Resto (9 variables) | < 0,11 |

- La tasa de compra va de **0,6 %** (conciencia ambiental 1) a **51,8 %** (nivel 5).
- Sin subsidio compra el **0,6 %**; con subsidio, el **27,5 %**.
- Los falsos negativos son compradores de perfil intermedio (conciencia media 3,3). Los falsos positivos tienen el perfil típico del comprador pero no compraron; con estas 13 variables no es posible distinguirlos.

### Segmentación (k-means)

- k = 3 es el valor más estable (ARI 0,998), pero la **separación es débil** (silueta 0,163). PC1 + PC2 explican solo el 25,7 % de la varianza.
- Los segmentos se forman por el **acceso a carga y la ansiedad por autonomía**, no por la propensión a comprar: dos de los tres segmentos compran casi igual (18,1 % y 19,5 %).
- El tercer segmento (10 % de los clientes, sin carga en casa y con ansiedad media) compra solo el **4,0 %**.
- **Conclusión:** la segmentación sirve para adaptar el mensaje, no para decidir a quién contactar. Para eso el score del modelo es mucho más eficaz.

## Recomendaciones de negocio

| Contactar al… | Compradores capturados | Tasa de compra entre contactados | Lift |
|---|---|---|---|
| 10 % superior | 45,9 % | 80,2 % | 4,6× |
| **20 % superior** | **76,4 %** | **66,7 %** | **3,8×** |
| **30 % superior** | **92,2 %** | **53,7 %** | **3,1×** |
| 40 % superior | 97,2 % | 42,4 % | 2,4× |

1. **Usar el modelo para ordenar la lista de contacto** y llamar al 20–30 % superior, según la capacidad del equipo.
2. **Hacer del subsidio el principal argumento de venta** e informar del beneficio a los clientes que califican.
3. **Adaptar el argumento** según la conciencia ambiental del cliente.
4. **Pilotear con una prueba A/B** (lista priorizada frente a contacto habitual) antes de escalar, usando el costo por contacto y el margen por venta reales.

## Limitaciones

- **Datos sintéticos:** las asociaciones no son causales ni transferibles sin validar con datos reales.
- **Scores no calibrados:** por los pesos de clase, sirven para ordenar, no como probabilidades. Por eso el umbral óptimo es 0,714 y no 0,5.
- **Sin búsqueda de hiperparámetros** y con una sola partición. El intervalo bootstrap no incluye la variación por semilla ni por partición.
- **Riesgo de equidad:** el modelo prioriza ingresos altos; hay que revisarlo antes de usarlo.

## Estructura del repositorio

```
pdd2-proyecto-final-vehiculos-electricos/
├── README.md
├── requirements.txt
├── data/
│   └── README.md                       # Cómo descargar los datos de Kaggle
├── notebooks/
│   └── Vehicle_analisis_final.ipynb    # Análisis completo, con salidas
├── src/
│   ├── celdas_catboost.py              # Sección 7: CatBoost y comparación por ROC-AUC
│   ├── celdas_shap.py                  # Sección 8: interpretación con SHAP
│   ├── celdas_clustering.py            # Sección 9: PCA y k-means
│   └── figuras_presentacion.py         # Figuras de la presentación (uso auxiliar)
├── resultados/                         # Tablas generadas por el notebook
└── presentacion/
    ├── Presentacion_EV_Beamer.tex      # Presentación (Beamer, 16:9)
    ├── Presentacion_EV_Beamer.pdf
    ├── guion_presentacion.md           # Guion de 13 minutos
    ├── guion_presentacion.pdf
    └── figuras/
```

Los archivos de `src/` contienen las mismas celdas que ya están en el notebook (separadas con marcas `# %%`). Se incluyen para revisar el código sin abrir el notebook.

## Cómo reproducir

### Google Colab (recomendado)

1. Abrir `notebooks/Vehicle_analisis_final.ipynb` en Colab.
2. **Entorno de ejecución → Ejecutar todas.** Cuando la celda de carga lo pida, subir `train.csv`.
3. Si la primera celda instala versiones fijas y pide reiniciar, reiniciar y volver a ejecutar todo.
4. La última celda descarga `resultados_ev.zip` con las tablas y figuras.

Tiempo aproximado en Colab gratuito (2 núcleos): 10–15 minutos. CatBoost tarda unos 2 minutos y la selección de k del clustering, varios más.

### Local

```bash
git clone https://github.com/marcoperezd1/pdd2-proyecto-final-vehiculos-electricos.git
cd pdd2-proyecto-final-vehiculos-electricos
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Copiar train.csv junto al notebook y abrirlo:
jupyter notebook notebooks/Vehicle_analisis_final.ipynb
```

### Compilar la presentación

```bash
cd presentacion
pdflatex Presentacion_EV_Beamer.tex && pdflatex Presentacion_EV_Beamer.tex
```

Requiere una distribución LaTeX con `beamer` y `babel-spanish`.

## Referencias

- Chen, T. & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*.
- Prokhorenkova, L. et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS*.
- Lundberg, S. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Lundberg, S. et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1).
- Hanley, J. A. & McNeil, B. J. (1982). The meaning and use of the area under a ROC curve. *Radiology*, 143(1).
- Davis, J. & Goadrich, M. (2006). The relationship between precision-recall and ROC curves. *ICML*.
- Efron, B. & Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *J. Comput. Appl. Math.*, 20.
- Kohavi, R., Tang, D. & Xu, Y. (2020). *Trustworthy Online Controlled Experiments*. Cambridge University Press.
