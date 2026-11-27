# Figuras y cifras para la presentación Beamer. Se ejecuta con el estado del notebook cargado.
from sklearn.metrics import confusion_matrix, roc_curve
FIG = Path('figuras'); FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 11})
cifras = {}

# --- Clases
vc = df[target].value_counts()
fig, ax = plt.subplots(figsize=(4, 3.2))
ax.bar(['No', 'Yes'], [vc['No'], vc['Yes']], color=['#9aa5b1', '#2a9d8f'])
for i, v in enumerate([vc['No'], vc['Yes']]):
    ax.text(i, v, f'{v:,}\n({100*v/len(df):.1f}%)', ha='center', va='bottom', fontsize=9)
ax.set(ylabel='Registros', title='Will_Buy_EV en train.csv'); ax.set_ylim(0, vc['No'] * 1.25)
plt.tight_layout(); plt.savefig(FIG / 'clases.pdf'); plt.close()
cifras['n_total'] = int(len(df)); cifras['n_yes'] = int(vc['Yes']); cifras['n_no'] = int(vc['No'])
cifras['pct_yes'] = float(100 * vc['Yes'] / len(df))

# --- EDA: Cohen d y tasa de Yes por categoría
fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6), gridspec_kw={'width_ratios': [1, 1.2]})
cd = cohen_df.sort_values('Cohen_d')
axes[0].barh(cd.Variable.str.replace('_', ' '), cd.Cohen_d, color='#2a9d8f')
axes[0].axvline(0, color='k', lw=0.8); axes[0].set(title="d de Cohen (Yes vs No)", xlabel='d')
tasas = pd.concat([
    df.groupby(c)[target].apply(lambda s: 100 * (s == 'Yes').mean()).rename('Yes').to_frame()
      .assign(Var=c).rename_axis('Cat').reset_index()
    for c in ['Environmental_Concern_Level', 'Subsidy_Available', 'Home_Charging_Possible']])
tasas['Etiqueta'] = tasas.Var.str.replace('Environmental_Concern_Level', 'Concern').str.replace(
    'Subsidy_Available', 'Subsidio').str.replace('Home_Charging_Possible', 'Carga en casa') + ' = ' + tasas.Cat.astype(str)
axes[1].barh(tasas.Etiqueta, tasas.Yes, color='#e76f51')
axes[1].axvline(cifras['pct_yes'], ls='--', color='gray', label=f'Base {cifras["pct_yes"]:.1f}%')
axes[1].set(title='% de Yes por categoría', xlabel='% Yes'); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / 'eda_principal.pdf'); plt.close()
cifras['tasa_concern'] = tasas[tasas.Var == 'Environmental_Concern_Level'].set_index('Cat').Yes.round(1).to_dict()
cifras['tasa_subsidio'] = tasas[tasas.Var == 'Subsidy_Available'].set_index('Cat').Yes.round(1).to_dict()
cifras['tasa_carga'] = tasas[tasas.Var == 'Home_Charging_Possible'].set_index('Cat').Yes.round(1).to_dict()
cifras['cohen'] = cohen_df.set_index('Variable').Cohen_d.round(3).to_dict()

# --- ROC-AUC comparativo (copia de la figura del notebook)
import shutil; shutil.copy(Path('resultados_ev') / 'roc_auc_modelos.png', FIG / 'roc_auc_modelos.png')

# --- Curvas ROC y PR en test de los cinco modelos
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4))
for nombre, s in scores_cmp_test.items():
    fpr, tpr, _ = roc_curve(y_test, s)
    axes[0].plot(fpr, tpr, lw=1.3, label=f'{nombre} ({roc_auc_score(y_test, s):.4f})')
    pr, rc, _ = precision_recall_curve(y_test, s)
    axes[1].plot(rc, pr, lw=1.3, label=f'{nombre} (AP {average_precision_score(y_test, s):.3f})')
axes[0].plot([0, 1], [0, 1], 'k--', lw=0.8); axes[0].set(title='ROC en test', xlabel='Tasa de falsos positivos', ylabel='Recall de Yes')
axes[1].axhline(y_test.mean(), ls='--', color='gray', lw=0.8); axes[1].set(title='Precision–recall en test', xlabel='Recall de Yes', ylabel='Precisión de Yes')
for ax in axes: ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / 'roc_pr.pdf'); plt.close()

# --- Matriz de confusión del ganador en test
ganador = tabla_roc.index[0]
s_test = scores_cmp_test[ganador]; u = umbrales_cmp[ganador]
pred = (s_test >= u).astype(int)
cm = confusion_matrix(y_test, pred)
fig, ax = plt.subplots(figsize=(4, 3.4))
ConfusionMatrixDisplay(cm, display_labels=['No', 'Yes']).plot(ax=ax, cmap='Blues', colorbar=False, values_format=',d')
ax.set(title=f'{ganador} en test, umbral {u:.3f}')
plt.tight_layout(); plt.savefig(FIG / 'confusion.pdf'); plt.close()
VN, FP, FN, VP = cm.ravel()
cifras.update(ganador=ganador, umbral=float(u), VN=int(VN), FP=int(FP), FN=int(FN), VP=int(VP),
              test_metricas={k: float(v) for k, v in metricas(y_test, s_test, pred).items()},
              test_roc_auc_todos={k: float(roc_auc_score(y_test, s)) for k, s in scores_cmp_test.items()},
              umbral_05=metricas(y_test, s_test, (s_test >= 0.5).astype(int)))
cifras['umbral_05'] = {k: float(v) for k, v in cifras['umbral_05'].items()}
cifras['cm_05'] = [int(x) for x in confusion_matrix(y_test, (s_test >= 0.5).astype(int)).ravel()]

# --- Curva de capacidad: si contactamos al k% con mayor P(Yes), ¿qué capturamos?
orden = np.argsort(-s_test); y_ord = y_test.to_numpy()[orden]
n = len(y_ord); acum = np.cumsum(y_ord); k = np.arange(1, n + 1)
recall_k = acum / y_ord.sum(); prec_k = acum / k; pct = 100 * k / n
plt.rcParams.update({'font.size': 9})
fig, ax = plt.subplots(figsize=(7.2, 3.5))
ax.plot(pct, 100 * recall_k, lw=2, label='Compradores capturados (recall)', color='#2a9d8f')
ax.plot(pct, 100 * prec_k, lw=2, label='Tasa de compra entre contactados', color='#e76f51')
ax.plot(pct, pct, 'k--', lw=0.8, label='Contacto aleatorio')
ax.axhline(cifras['pct_yes'], ls=':', color='gray', lw=0.8)
for q in [10, 20, 30]:
    i = int(n * q / 100) - 1
    ax.annotate(f'{q}% → captura {100*recall_k[i]:.0f}%',
                (q, 100 * recall_k[i]), xytext=(8, -14), textcoords='offset points', fontsize=9)
    ax.scatter([q], [100 * recall_k[i]], color='#2a9d8f', s=25, zorder=3)
ax.set(xlabel='% de clientes contactados (ordenados por score)', ylabel='%', xlim=(0, 100), ylim=(0, 102),
       title=f'{ganador} en test')
ax.title.set_fontsize(10); ax.legend(fontsize=8, loc='center right'); plt.tight_layout(); plt.savefig(FIG / 'capacidad.pdf'); plt.close()
cifras['capacidad'] = {q: {'recall': float(100 * recall_k[int(n*q/100)-1]), 'precision': float(100 * prec_k[int(n*q/100)-1]),
                           'lift': float(prec_k[int(n*q/100)-1] / y_ord.mean())} for q in [5, 10, 20, 30, 40, 50]}

# --- Tablas
cifras['tabla_roc'] = tabla_roc.round(4).reset_index().to_dict(orient='records')
cifras['bootstrap'] = {'primero': primero, 'segundo': segundo, 'dif': float(dif_obs), 'ic': [float(ic_bajo), float(ic_alto)]}
cifras['particiones'] = particiones.to_dict(orient='records')
cifras['pca'] = {'componentes': int(pca.n_components_), 'varianza': float(pca.explained_variance_ratio_.sum()),
                 'efecto': efecto_pca.round(4).to_dict(orient='records')}
cifras['entrenamiento'] = tabla_entrenamiento.round(1).to_dict(orient='records')
cifras['segundos_cb'] = float(segundos_cb)
cifras['shap_importancia'] = importancia_shap.round(3).to_dict()
cifras['valor_base'] = float(valor_base)
cifras['caso_fn'] = {'id': int(df.loc[X_test.index[pos_fn], 'id']), 'p': float(score_test_shap[pos_fn]),
                     'valores': X_test.iloc[pos_fn].to_dict(), 'shap': explicar_caso(pos_fn).values.round(3).tolist()}
cifras['caso_fp'] = {'id': int(df.loc[X_test.index[pos_fp], 'id']), 'p': float(score_test_shap[pos_fp]),
                     'valores': X_test.iloc[pos_fp].to_dict(), 'shap': explicar_caso(pos_fp).values.round(3).tolist()}
cifras['errores'] = resumen_errores.round(3).reset_index().to_dict(orient='records')
cifras['codigos_cat'] = CODIGOS_CAT
cifras['comparacion_val_completa'] = comparacion_val.round(4).reset_index().to_dict(orient='records')
cifras['comparacion_test_completa'] = comparacion_test.round(4).reset_index().to_dict(orient='records')
import json as _json
Path('cifras.json').write_text(_json.dumps(cifras, ensure_ascii=False, indent=1, default=str))
for f in ['shap_beeswarm', 'shap_barras', 'shap_local_fn', 'shap_local_fp', 'shap_dependencia']:
    shutil.copy(Path('resultados_ev') / f'{f}.pdf', FIG / f'{f}.pdf')
print('FIGURAS LISTAS', sorted(p.name for p in FIG.iterdir()))
