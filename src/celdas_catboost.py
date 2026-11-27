# %% [C1] Instalar/importar CatBoost
# Colab no trae CatBoost; se instala solo si falta (subprocess y sys vienen de la primera celda).
try:
    from catboost import CatBoostClassifier
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', 'catboost'])
    from catboost import CatBoostClassifier
import catboost
print('CatBoost', catboost.__version__, '— no requiere reiniciar la sesión.')

# %% [C2] Datos para CatBoost: mismas filas, columnas originales
# CatBoost no usa one-hot ni escalado: recibe las 13 columnas originales y codifica
# las categóricas internamente (target statistics ordenadas) usando solo las filas de train.
def preparar_catboost(X):
    X_cb = X[FEATURES].copy()
    # cat_features debe ser texto sin NA; 'NA' es una constante fija, no se aprende de los datos.
    X_cb[COLUMNAS_CATEGORICAS] = X_cb[COLUMNAS_CATEGORICAS].fillna('NA').astype(str)
    return X_cb  # los NA numéricos se dejan: CatBoost los maneja de forma nativa

X_train_cb = preparar_catboost(X_train)
X_val_cb = preparar_catboost(X_val)
X_test_cb = preparar_catboost(X_test)

# Mismo protocolo: se reutilizan exactamente las filas de la partición de la sección 4.
assert X_train_cb.index.equals(X_train.index) and X_val_cb.index.equals(X_val.index)
assert X_test_cb.index.equals(X_test.index)
print('CatBoost recibe:', X_train_cb.shape, '| categóricas:', COLUMNAS_CATEGORICAS)

# %% [C3] Entrenar CatBoost (configuración inicial sencilla)
catboost_inicial = CatBoostClassifier(
    iterations=500, depth=6, learning_rate=0.08,  # valores de partida, sin búsqueda
    loss_function='Logloss',
    auto_class_weights='Balanced',  # mismo criterio que class_weight='balanced' del resto
    random_seed=SEED, thread_count=2, verbose=100,  # Colab gratuito tiene 2 núcleos
)
inicio = time.perf_counter()
# Sin eval_set: la validación no interviene en el ajuste, igual que en los otros modelos.
catboost_inicial.fit(X_train_cb, y_train, cat_features=COLUMNAS_CATEGORICAS)
segundos_cb = time.perf_counter() - inicio
print(f'CatBoost entrenado en {segundos_cb:.1f} s')

# %% [C4] Probabilidad de Will_Buy_EV = Yes y métricas
# predict_proba ordena las columnas según classes_; se verifica que la columna 1 sea Yes (=1).
assert list(catboost_inicial.classes_) == [0, 1]
score_val_cb = catboost_inicial.predict_proba(X_val_cb)[:, 1]
score_test_cb = catboost_inicial.predict_proba(X_test_cb)[:, 1]

# Umbral elegido en validación con la misma regla que el resto (máximo F1 de Yes).
umbral_cb = mejor_umbral_f1(y_val, score_val_cb)
display(pd.Series(metricas(y_val, score_val_cb, score_val_cb >= umbral_cb),
                  name='CatBoost (validación)').round(4))

# %% [C5] Tabla comparativa de los cinco modelos, ordenada por ROC-AUC de validación
# Se usa la versión 'Sin PCA' de los cuatro modelos previos: todos entrenados con X_train.
CLAVES_PREVIAS = {
    'Regresión logística': 'Regresion logistica | Sin PCA',
    'SVM lineal': 'SVM lineal | Sin PCA',
    'XGBoost': 'XGBoost | Sin PCA',
    'Red neuronal': 'Red neuronal | Sin PCA',
}
scores_cmp_val = {n: scores_val[c] for n, c in CLAVES_PREVIAS.items()}
scores_cmp_test = {n: scores_test[c] for n, c in CLAVES_PREVIAS.items()}
umbrales_cmp = {n: umbrales[c] for n, c in CLAVES_PREVIAS.items()}
scores_cmp_val['CatBoost'] = score_val_cb
scores_cmp_test['CatBoost'] = score_test_cb
umbrales_cmp['CatBoost'] = umbral_cb

filas = []
for nombre, score in scores_cmp_val.items():
    m = metricas(y_val, score, score >= umbrales_cmp[nombre])
    filas.append({'Modelo': nombre,
                  'ROC_AUC_val': m['ROC_AUC'],
                  'ROC_AUC_test': roc_auc_score(y_test, scores_cmp_test[nombre]),
                  'AP_val': m['AP'], 'F1_Yes_val': m['F1_Yes'],
                  'Recall_Yes_val': m['Recall_Yes'], 'Precision_Yes_val': m['Precision_Yes']})

tabla_roc = (pd.DataFrame(filas).set_index('Modelo')
             .sort_values('ROC_AUC_val', ascending=False))
tabla_roc.insert(1, 'Dif_vs_mejor_val', tabla_roc['ROC_AUC_val'] - tabla_roc['ROC_AUC_val'].iloc[0])
display(tabla_roc.round(4))
print('Orden por ROC-AUC de validación; test solo confirma. AP y F1 son complementarios.')
print('F1, recall y precisión usan el umbral elegido en validación (ligeramente optimistas).')

# %% [C6] Gráfico de ROC-AUC (validación y test)
# Puntos en vez de barras: las diferencias son pequeñas y el eje no parte en 0.
orden = tabla_roc.index[::-1]  # el mejor queda arriba
pos = np.arange(len(orden))
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.hlines(pos, tabla_roc.loc[orden, ['ROC_AUC_val', 'ROC_AUC_test']].min(axis=1),
          tabla_roc.loc[orden, ['ROC_AUC_val', 'ROC_AUC_test']].max(axis=1), color='lightgray')
ax.scatter(tabla_roc.loc[orden, 'ROC_AUC_val'], pos, s=60, label='Validación', zorder=3)
ax.scatter(tabla_roc.loc[orden, 'ROC_AUC_test'], pos, s=60, marker='D', label='Test', zorder=3)
for p, valor in zip(pos, tabla_roc.loc[orden, 'ROC_AUC_val']):
    ax.annotate(f'{valor:.4f}', (valor, p), xytext=(0, 8), textcoords='offset points',
                ha='center', fontsize=8)
ax.set_yticks(pos, orden)
ax.set(xlabel='ROC-AUC (eje recortado)', title='ROC-AUC por modelo — misma partición')
ax.legend(loc='lower right')
plt.tight_layout()
# PNG para la presentación; queda dentro del zip que descarga la última celda.
Path('resultados_ev').mkdir(exist_ok=True)
fig.savefig(Path('resultados_ev') / 'roc_auc_modelos.png', dpi=200, bbox_inches='tight')
plt.show()

# %% [C7] ¿La diferencia entre los dos primeros es sólida? Bootstrap pareado en validación
# Se remuestrean las mismas filas para ambos modelos; así se mide la diferencia, no cada AUC aislado.
primero, segundo = tabla_roc.index[:2]
y_val_np = y_val.to_numpy()
s1, s2 = scores_cmp_val[primero], scores_cmp_val[segundo]
rng_boot = np.random.default_rng(SEED)
difs = []
for _ in range(300):
    idx = rng_boot.integers(0, len(y_val_np), len(y_val_np))
    difs.append(roc_auc_score(y_val_np[idx], s1[idx]) - roc_auc_score(y_val_np[idx], s2[idx]))
dif_obs = tabla_roc.loc[primero, 'ROC_AUC_val'] - tabla_roc.loc[segundo, 'ROC_AUC_val']
ic_bajo, ic_alto = np.percentile(difs, [2.5, 97.5])
print(f'{primero} − {segundo}: {dif_obs:+.4f} (IC 95% bootstrap: {ic_bajo:+.4f} a {ic_alto:+.4f})')

# %% [C8] Texto para la presentación (se genera con los resultados de esta ejecución)
dif_test = tabla_roc.loc[primero, 'ROC_AUC_test'] - tabla_roc.loc[segundo, 'ROC_AUC_test']
excluye_cero = ic_bajo > 0
display(Markdown(
    f'**{primero}** obtuvo el mayor ROC-AUC en validación '
    f'({tabla_roc.loc[primero, "ROC_AUC_val"]:.4f}), superando a **{segundo}** por '
    f'{dif_obs:.4f} puntos ({dif_test:+.4f} en test). '
    + (f'El intervalo bootstrap de la diferencia ({ic_bajo:+.4f} a {ic_alto:+.4f}) excluye el cero, '
       'así que la ventaja no se explica por el azar del conjunto de validación; aun así, '
       'proviene de una sola partición y de configuraciones sin ajuste fino. '
       if excluye_cero else
       f'El intervalo bootstrap de la diferencia ({ic_bajo:+.4f} a {ic_alto:+.4f}) incluye el cero, '
       'por lo que ambos modelos deben considerarse empatados con esta evidencia. ')
    + f'Todos los modelos quedan entre {tabla_roc.ROC_AUC_val.min():.4f} y '
      f'{tabla_roc.ROC_AUC_val.max():.4f}: la capacidad de ordenar clientes es muy similar.'
))
# Se guarda en la misma carpeta que luego comprime la última celda.
Path('resultados_ev').mkdir(exist_ok=True)
tabla_roc.round(4).to_csv(Path('resultados_ev') / 'comparacion_roc_auc.csv')
