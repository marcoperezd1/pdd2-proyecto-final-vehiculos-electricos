# %% [S1] Instalar/importar SHAP
try:
    import shap
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', 'shap'])
    import shap
print('SHAP', shap.__version__)

# %% [S2] Modelo a explicar: el ganador por ROC-AUC de validación
# Se explica el modelo ya cerrado (XGBoost | Sin PCA); SHAP no participa en la selección.
modelo_shap_nombre = tabla_roc.index[0]
modelo_shap = (catboost_inicial if modelo_shap_nombre == 'CatBoost'
               else entrenados[CLAVES_PREVIAS[modelo_shap_nombre]])
print('Modelo explicado:', modelo_shap_nombre)

# Muestra de validación de 5.000 filas: basta para el patrón global y es rápida en Colab.
N_SHAP = 5000
idx_shap = np.random.default_rng(SEED).choice(len(X_val), size=N_SHAP, replace=False)
X_muestra_orig = X_val.iloc[idx_shap]                       # columnas originales (13)
X_muestra_esc = X_val_esc[idx_shap]                         # columnas codificadas (24)

# %% [S3] SHAP exacto para árboles, en log-odds de Yes
explicador = shap.TreeExplainer(modelo_shap)
if modelo_shap_nombre == 'CatBoost':
    shap_cod = explicador.shap_values(preparar_catboost(X_muestra_orig))
    columnas_cod = FEATURES
else:
    shap_cod = explicador.shap_values(X_muestra_esc)
    columnas_cod = list(nombres_codificados)
valor_base = float(np.ravel(explicador.expected_value)[-1])
shap_cod = np.asarray(shap_cod)
if shap_cod.ndim == 3:                                       # una salida por clase
    shap_cod = shap_cod[:, :, 1]

# Aditividad: base + suma de SHAP debe reproducir el log-odds que predice el modelo.
p = modelo_shap.predict_proba(X_muestra_esc if modelo_shap_nombre != 'CatBoost'
                              else preparar_catboost(X_muestra_orig))[:, 1]
assert np.allclose(valor_base + shap_cod.sum(axis=1), np.log(p / (1 - p)), atol=1e-3)
print(f'Valor base (log-odds medio de Yes): {valor_base:.3f}  →  P = {1/(1+np.exp(-valor_base)):.3f}')

# %% [S4] Agregar las columnas one-hot a las 13 variables originales
# Sumar los SHAP de los indicadores de una categórica da la contribución de esa variable
# (propiedad aditiva de SHAP). Así el gráfico se lee en términos del negocio.
def variable_origen(col):
    for v in FEATURES:
        if col == v or col.endswith('__' + v) or ('__' + v + '_') in col:
            return v
    raise KeyError(col)

shap_orig = pd.DataFrame(shap_cod, columns=columnas_cod).T.groupby(variable_origen).sum().T
shap_orig = shap_orig[FEATURES]

# Para colorear el beeswarm: numéricas con su valor; categóricas con un código ordinal.
CODIGOS_CAT = {c: {k: i for i, k in enumerate(sorted(X_train[c].dropna().unique()))}
               for c in COLUMNAS_CATEGORICAS}
datos_color = X_muestra_orig.copy()
for c, mapa in CODIGOS_CAT.items():
    datos_color[c] = datos_color[c].map(mapa)
exp_shap = shap.Explanation(values=shap_orig.to_numpy(), base_values=np.full(N_SHAP, valor_base),
                            data=datos_color.to_numpy(dtype=float), feature_names=FEATURES)
print('Códigos de categorías para la escala de color:')
for c, mapa in CODIGOS_CAT.items():
    print(f'  {c}: {mapa}')

# %% [S5] Importancia global y gráficos (barras + beeswarm)
importancia_shap = (pd.Series(np.abs(exp_shap.values).mean(axis=0), index=FEATURES)
                    .sort_values(ascending=False))
display(importancia_shap.round(3).to_frame('Media_|SHAP|_logodds'))
Path('resultados_ev').mkdir(exist_ok=True)
importancia_shap.to_csv(Path('resultados_ev') / 'shap_importancia.csv')

plt.figure(figsize=(7.5, 4.0))
shap.plots.bar(exp_shap, max_display=13, show=False)
plt.title(f'SHAP global — {modelo_shap_nombre} (media de |SHAP|, log-odds de Yes)', fontsize=10)
plt.tight_layout(); plt.savefig(Path('resultados_ev') / 'shap_barras.pdf', bbox_inches='tight'); plt.show()

plt.figure(figsize=(9.5, 4.2))
shap.plots.beeswarm(exp_shap, max_display=10, show=False)
plt.title(f'SHAP beeswarm — {modelo_shap_nombre} (validación, n={N_SHAP})', fontsize=10)
plt.tight_layout(); plt.savefig(Path('resultados_ev') / 'shap_beeswarm.pdf', bbox_inches='tight'); plt.show()

# %% [S6] Dependencia de las dos variables más importantes
top2 = importancia_shap.index[:2].tolist()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, var in zip(axes, top2):
    shap.plots.scatter(exp_shap[:, var], ax=ax, show=False)
    ax.set_title(f'Efecto de {var} sobre el log-odds de Yes')
plt.tight_layout(); plt.savefig(Path('resultados_ev') / 'shap_dependencia.pdf', bbox_inches='tight'); plt.show()

# %% [S7] Casos locales: el peor falso negativo y el peor falso positivo de test
def explicar_caso(pos):
    fila_orig = X_test.iloc[[pos]]
    if modelo_shap_nombre == 'CatBoost':
        v = np.asarray(explicador.shap_values(preparar_catboost(fila_orig)))
    else:
        v = np.asarray(explicador.shap_values(X_test_esc[[pos]]))
    v = v[:, :, 1] if v.ndim == 3 else v
    v_orig = pd.DataFrame(v, columns=columnas_cod).T.groupby(variable_origen).sum().T[FEATURES]
    # Etiqueta legible: 'Variable = valor' para que el gráfico se explique solo.
    etiquetas = [f'{c} = {fila_orig[c].iloc[0]}' for c in FEATURES]
    return shap.Explanation(values=v_orig.to_numpy()[0], base_values=valor_base,
                            feature_names=etiquetas)

score_test_shap = scores_cmp_test[modelo_shap_nombre]
umbral_shap = umbrales_cmp[modelo_shap_nombre]
y_test_np = y_test.to_numpy()
fn_mask = (y_test_np == 1) & (score_test_shap < umbral_shap)
fp_mask = (y_test_np == 0) & (score_test_shap >= umbral_shap)
pos_fn = int(np.argmin(np.where(fn_mask, score_test_shap, np.inf)))
pos_fp = int(np.argmax(np.where(fp_mask, score_test_shap, -np.inf)))

for pos, nombre, archivo in [(pos_fn, 'Falso negativo: real Yes con menor P(Yes)', 'shap_local_fn.pdf'),
                             (pos_fp, 'Falso positivo: real No con mayor P(Yes)', 'shap_local_fp.pdf')]:
    print(f'\n{nombre} | id = {df.loc[X_test.index[pos], "id"]} | '
          f'P(Yes) = {score_test_shap[pos]:.4f} | umbral = {umbral_shap:.3f}')
    plt.figure(figsize=(8.5, 4.2))
    shap.plots.waterfall(explicar_caso(pos), max_display=10, show=False)
    plt.title(nombre, fontsize=11)
    plt.tight_layout(); plt.savefig(Path('resultados_ev') / archivo, bbox_inches='tight'); plt.show()

# %% [S8] Lectura de errores en test: ¿qué tipo de caso falla?
# Compara FN, FP y aciertos en las variables más importantes según SHAP.
pred_test_shap = (score_test_shap >= umbral_shap).astype(int)
tipo = np.select([(y_test_np == 1) & (pred_test_shap == 1), (y_test_np == 1) & (pred_test_shap == 0),
                  (y_test_np == 0) & (pred_test_shap == 1)],
                 ['VP', 'FN', 'FP'], default='VN')
analisis_errores = X_test.assign(Tipo=tipo, P_Yes=score_test_shap)
resumen_errores = analisis_errores.groupby('Tipo').agg(
    n=('P_Yes', 'size'), P_Yes_media=('P_Yes', 'mean'),
    Concern_medio=('Environmental_Concern_Level', 'mean'),
    Ingreso_medio=('Annual_Income_USD', 'mean'),
    Carga_casa_Yes=('Home_Charging_Possible', lambda s: (s == 'Yes').mean()),
    Subsidio_Yes=('Subsidy_Available', lambda s: (s == 'Yes').mean()),
).loc[['VP', 'FN', 'FP', 'VN']]
display(resumen_errores.round(3))
resumen_errores.round(4).to_csv(Path('resultados_ev') / 'analisis_errores_test.csv')
