# %% [K1] Datos para el clustering: mismos clientes de train, sin la variable objetivo
# Cada fila es un cliente potencial. Se reutiliza X_train_esc (imputada, one-hot y
# estandarizada con parámetros de train). Will_Buy_EV queda FUERA del ajuste.
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

X_cl = np.asarray(X_train_esc)
y_cl = np.asarray(y_train)
print('Clientes:', X_cl.shape[0], '| columnas estandarizadas:', X_cl.shape[1])

# %% [K2] PCA en 2D solo para visualizar
# k-means se ajusta en el espacio completo: el plano PCA conserva poca varianza.
pca_cl = PCA(n_components=2, random_state=SEED).fit(X_cl)
Z_cl = pca_cl.transform(X_cl)
var_cl = pca_cl.explained_variance_ratio_
print(f'Varianza PC1 + PC2: {var_cl.sum():.1%} ({var_cl[0]:.1%} + {var_cl[1]:.1%})')

# %% [K3] Elegir k con silueta y estabilidad (muestra de 60.000 clientes)
# Estabilidad: ARI entre ajustes hechos en dos mitades disjuntas de la muestra.
rng_cl = np.random.default_rng(SEED)
X_muestra_cl = X_cl[rng_cl.choice(len(X_cl), 60_000, replace=False)]
idx_sil = rng_cl.choice(len(X_muestra_cl), 20_000, replace=False)  # silueta es O(n²)

filas_k = []
for k in range(2, 9):
    km_k = KMeans(k, n_init=5, random_state=SEED).fit(X_muestra_cl)
    sil = silhouette_score(X_muestra_cl[idx_sil], km_k.labels_[idx_sil])
    a = KMeans(k, n_init=3, random_state=1).fit(X_muestra_cl[:30_000])
    b = KMeans(k, n_init=3, random_state=2).fit(X_muestra_cl[30_000:])
    ari = adjusted_rand_score(a.predict(X_muestra_cl[idx_sil]), b.predict(X_muestra_cl[idx_sil]))
    filas_k.append({'k': k, 'silueta': sil, 'ARI_estabilidad': ari})
seleccion_k = pd.DataFrame(filas_k).set_index('k').round(3)
display(seleccion_k)
print('Silueta < 0,25 indica separación débil entre grupos.')

# %% [K4] Ajuste final y perfil de cada segmento en las variables originales
k_final = int(seleccion_k.sort_values(['silueta', 'ARI_estabilidad'], ascending=False).index[0])
km_final = KMeans(k_final, n_init=5, random_state=SEED).fit(X_cl)
segmento = km_final.labels_

perfil_cl = X_train.assign(segmento=segmento, compra=y_cl)  # la compra se compara DESPUÉS
numericas_cl = [c for c in FEATURES if c not in COLUMNAS_CATEGORICAS]
perfiles = perfil_cl.groupby('segmento').agg(
    n=('compra', 'size'), tasa_compra=('compra', 'mean'),
    **{c: (c, 'mean') for c in numericas_cl}).round(3)
for c in COLUMNAS_CATEGORICAS:
    perfiles[c] = perfil_cl.groupby('segmento')[c].agg(
        lambda s: f'{s.mode()[0]} ({(s == s.mode()[0]).mean():.0%})')
print('k elegido:', k_final)
display(perfiles)

Path('resultados_ev').mkdir(exist_ok=True)
seleccion_k.to_csv(Path('resultados_ev') / 'clustering_seleccion.csv')
perfiles.to_csv(Path('resultados_ev') / 'clustering_perfiles.csv')

# %% [K5] Visualización: segmentos en PCA 2D y tasa de compra por segmento
idx_plot = rng_cl.choice(len(Z_cl), 25_000, replace=False)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={'width_ratios': [1.3, 1]})
for s in range(k_final):
    m = segmento[idx_plot] == s
    axes[0].scatter(Z_cl[idx_plot][m, 0], Z_cl[idx_plot][m, 1], s=2, alpha=0.3,
                    label=f'Seg. {s} ({perfiles.loc[s, "tasa_compra"]:.0%} compra)')
axes[0].set(xlabel=f'PC1 ({var_cl[0]:.1%})', ylabel=f'PC2 ({var_cl[1]:.1%})',
            title=f'Clientes en PCA 2D por segmento (k={k_final})')
axes[0].legend(markerscale=6, fontsize=8)
orden_cl = perfiles.tasa_compra.sort_values(ascending=False)
axes[1].bar([f'Seg. {i}' for i in orden_cl.index], 100 * orden_cl.values, color='#2a9d8f')
axes[1].axhline(100 * y_cl.mean(), ls='--', color='gray', label=f'Base {100 * y_cl.mean():.1f}%')
axes[1].set(ylabel='% compra (fuera del ajuste)', title='Tasa de compra por segmento')
axes[1].legend()
plt.tight_layout()
fig.savefig(Path('resultados_ev') / 'clustering_pca.pdf', bbox_inches='tight')
plt.show()
