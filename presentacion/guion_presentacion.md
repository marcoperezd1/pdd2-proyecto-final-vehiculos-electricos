# Guion: Predicting Electric Vehicle Purchases

**Duración:** 13 minutos · **Láminas principales:** 18 + cierre · **Anexos:** solo para preguntas

> Cómo usarlo: no hay que leerlo. Cada lámina tiene una **idea central** (lo que el público debe recordar), un **texto sugerido** para decir en voz alta y las **cifras que hay que nombrar** (las mismas que van en azul en la lámina). Si el tiempo se acorta, basta con decir la idea central y las cifras.

**Reparto sugerido** (ajústenlo a su gusto): Consuelo, láminas 1–8 (problema, datos y método); Marco, láminas 9–18 (resultados, SHAP y recomendación). El cambio de voz en la lámina 9 marca el paso del *cómo* al *qué encontramos*.

| Bloque | Láminas | Tiempo acumulado |
|---|---|---|
| Problema y datos | 1–3 | 2:05 |
| Método | 4–8 | 6:05 |
| Resultados | 9–11 | 8:35 |
| Interpretación | 12–13 | 10:15 |
| Proceso | 14–15 | 11:20 |
| Negocio y cierre | 16–18 | 13:00 |

---

## 1. Portada (0:00–0:20 · 20 s)

**Idea central:** queremos saber a quién contactar primero para vender más autos eléctricos.

> "Buenas tardes. Nuestro proyecto responde una pregunta comercial: si un equipo de ventas no puede llamar a todos, ¿a quién debería contactar primero para vender más autos eléctricos? Comparamos cinco modelos, elegimos uno, lo explicamos y terminamos con una recomendación concreta."

---

## 2. Caso de negocio (0:20–1:20 · 60 s)

**Idea central:** los errores no cuestan lo mismo; perder un comprador es peor que hacer una llamada de más.

> "Pensemos en un concesionario con un equipo de ventas limitado. La decisión que queremos mejorar es el orden de contacto.
> Usar el modelo es barato: solo necesita trece datos que ya existen en la base de clientes.
> Lo importante es que los dos errores no pesan igual. Un falso positivo es llamar a alguien que no compra: perdemos el costo de una llamada. Un falso negativo es no llamar a alguien que sí habría comprado: perdemos una venta. Como el margen de una venta es mucho mayor que el costo de una llamada, priorizamos capturar compradores. Por eso evaluamos el modelo según la capacidad de contacto del equipo."

---

## 3. Datos (1:20–2:05 · 45 s)

**Cifras:** **668.665** clientes · **13** predictores · **17,5 %** compra.

> "Trabajamos con los datos de la competencia de Kaggle: 668.665 clientes, cada uno con trece características: edad, ingreso, trayecto diario, si puede cargar en casa, si tiene subsidio y su nivel de conciencia ambiental, entre otras.
> Solo el 17,5 % compra. Ese desbalance condiciona todo lo que sigue: un modelo que diga siempre 'no compra' acertaría el 82,5 % de las veces y no serviría para nada.
> Una advertencia desde el inicio: los datos son sintéticos, así que hablamos de asociaciones, no de causas."

---

## 4. Metodología declarada (2:05–3:10 · 65 s)

**Idea central:** todo el proceso quedó definido antes de mirar los resultados finales.

> "Definimos el método antes de mirar el resultado final.
> Primero preparamos los datos: imputamos, codificamos y estandarizamos, siempre aprendiendo esos parámetros solo con los datos de entrenamiento, para que no se filtre información.
> Comparamos cinco familias de modelos, todas con corrección por desbalance.
> La métrica rectora es el **ROC-AUC**, que es la métrica oficial de la competencia y mide lo que el negocio necesita: qué tan bien ordena el modelo a los clientes.
> Nuestro criterio de éxito fue encontrar el modelo con las mejores métricas y que además se pudiera explicar, para sostener el caso de negocio.
> También descartamos alternativas: PCA porque no mejoró nada, accuracy porque el modelo trivial ya da 82,5 %, y SVM con kernel porque es inviable con 400 mil filas."

---

## 5. Partición (3:10–3:55 · 45 s)

**Cifras:** **401.199** / **133.733** / **133.733** · **17,46 %** en los tres conjuntos.

> "Dividimos los datos en 60 % para entrenar, 20 % para validar y 20 % para test, manteniendo el 17,46 % de compradores en los tres conjuntos.
> Validación sirve para elegir el modelo y el umbral. Test se abre una sola vez, al final.
> Los cinco modelos usan exactamente las mismas filas, así que la comparación es justa.
> ¿Por qué no validación cruzada? Porque con 134 mil filas de validación el error de muestreo del ROC-AUC es de una diezmilésima: una sola partición basta para ordenar los modelos."

---

## 6. Exploración (3:55–4:40 · 45 s)

**Cifras:** conciencia ambiental **d = 1,38**, de **0,6 %** a **51,8 %** · subsidio **27,5 %** vs **0,6 %** · ingreso **d = 0,61**.

> "Antes de modelar ya vemos que dos variables dominan.
> La conciencia ambiental: en el nivel más bajo compra el 0,6 %; en el más alto, el 51,8 %.
> El subsidio: con subsidio disponible compra el 27,5 %; sin subsidio, apenas el 0,6 %.
> El ingreso ayuda algo y el resto casi no separa. Ojo: esto es una variable a la vez; el modelo las combina todas."

---

## 7. Cinco modelos (4:40–5:25 · 45 s)

**Cifras:** **1 a 6 s** de entrenamiento · CatBoost **109 s**.

> "Comparamos dos modelos lineales (regresión logística y SVM), dos de boosting (XGBoost y CatBoost) y una red neuronal.
> CatBoost lo agregamos por recomendación del profesor; su ventaja es que trabaja directamente con las variables categóricas.
> No hicimos búsqueda de hiperparámetros: usamos configuraciones iniciales razonables, y lo declaramos como limitación.
> Todos entrenan entre uno y seis segundos, salvo CatBoost, que tarda 109."

---

## 8. Métrica y umbral (5:25–6:05 · 40 s)

**Cifras:** umbral **0,714**.

> "El ROC-AUC tiene una lectura muy intuitiva: si tomo un comprador y un no comprador al azar, es la probabilidad de que el modelo le dé más puntaje al comprador. Es justo lo que necesita una lista de contactos ordenada.
> Después de elegir el modelo fijamos el umbral en validación. Quedó en 0,714 y no en 0,5, porque al corregir el desbalance los puntajes se desplazan: sirven para ordenar, pero no son probabilidades calibradas."

---

## 9. Comparación en validación (6:05–7:00 · 55 s) · *cambio de presentador*

**Cifras:** XGBoost **0,9413** · CatBoost **0,9412** · diferencia con los lineales **+0,0034**.

> "Este es el resultado central. XGBoost obtiene 0,9413 y CatBoost 0,9412. La diferencia es de una diezmilésima, y el intervalo bootstrap incluye el cero: están **empatados**.
> Los otros tres quedan tres milésimas más abajo. Es poco, pero se repite en todas las métricas, así que los árboles sí aportan algo.
> Elegimos XGBoost por la regla que declaramos (mayor ROC-AUC en validación) y porque entrena dieciocho veces más rápido que CatBoost."

---

## 10. Test (7:00–7:50 · 50 s)

**Cifras:** recall **80,5 %** · **18.803** compradores detectados · precisión **64,2 %** · ROC-AUC **0,9414**.

> "En el test, que no tocamos hasta ahora, XGBoost detecta 18.803 de los 23.356 compradores: el 80,5 %. De cada diez clientes que marca, seis compran.
> El ROC-AUC de test es 0,9414, prácticamente igual al de validación: el modelo no se sobreajustó a la partición.
> El criterio de éxito se cumple: es el mejor de los cinco y, como veremos, lo podemos explicar. Siendo honestos, la ventaja sobre el modelo lineal es modesta."

---

## 11. Lectura de errores (7:50–8:35 · 45 s)

**Cifras:** los falsos negativos tienen conciencia media **3,3** y puntaje medio **0,47**; los falsos positivos, conciencia **4,3**.

> "¿A quién se le escapa el modelo? Los compradores que no detecta tienen un perfil intermedio: conciencia ambiental de 3,3 en promedio y un puntaje medio de 0,47, bajo el umbral. Son compradores que no se parecen al comprador típico.
> Los falsos positivos son lo contrario: tienen todo el perfil del comprador (conciencia alta, subsidio, buen ingreso), pero no compraron. Con estas trece variables no hay cómo distinguirlos; haría falta otra información, como la intención declarada."

---

## 12. SHAP global (8:35–9:30 · 55 s)

**Cifras:** importancia media: conciencia **1,76** · subsidio **1,67** · ingreso **0,58**.

> "SHAP reparte cada predicción entre las variables. Cada punto es un cliente: hacia la derecha, la variable empuja a comprar; el color dice si el valor es alto o bajo.
> Dos variables dominan con un peso casi igual: la conciencia ambiental y el subsidio. Más lejos viene el ingreso, y la ansiedad por autonomía alta resta un poco. Las otras nueve casi no mueven la predicción.
> Esto confirma la exploración, pero ahora dentro del modelo. Y recordemos: SHAP explica qué usa el modelo, no qué causa la compra."

---

## 13. SHAP local (9:30–10:15 · 45 s)

**Cifras:** puntaje **0,0016** · sin subsidio **−3,36** · conciencia 1 **−3,18** · ingreso **+0,28**.

> "Un caso concreto: este cliente compró, pero el modelo le dio un puntaje de 0,0016, casi cero.
> ¿Por qué? No tenía subsidio, lo que resta 3,36, y tenía la conciencia ambiental más baja, que resta 3,18. Su buen ingreso apenas suma 0,28.
> Para el modelo era un 'no comprador' de libro, y aun así compró. Nos recuerda que estas dos variables pueden ocultar motivos que los datos no capturan."

---

## 14. Cambios respecto a lo declarado (10:15–10:50 · 35 s)

**Cifras:** XGBoost perdió **0,016** de AP con PCA.

> "Reportamos lo que cambió en el camino. Pasamos de elegir por AP a elegir por ROC-AUC, para alinearnos con la competencia; el orden de los modelos es el mismo con ambas.
> Probamos PCA y lo descartamos: a XGBoost le quitó 0,016 de AP y a los demás no los mejoró.
> CatBoost entró por la retroalimentación del profesor y **empató** con XGBoost.
> Todo sale de una sola ejecución reproducible del notebook."

---

## 15. Avance entre sesiones (10:50–11:20 · 30 s)

**Idea central:** la retroalimentación de la sesión 2 cambió dos cosas visibles.

> "Tuvimos cuatro sesiones de avance: propusimos el dataset, exploramos los datos y los modelos candidatos, mostramos modelos preliminares y, por último, los modelos finales con sus visualizaciones.
> En la segunda sesión nos recomendaron probar CatBoost y reforzar el caso de negocio. Hicimos las dos cosas: CatBoost está en la comparación final y el caso de negocio abre y cierra esta presentación."

---

## 16. Recomendación por capacidad (11:20–12:00 · 40 s)

**Cifras:** contactar al **20 %** captura el **76 %** · al **30 %** captura el **92 %** · **3,8×** más ventas por contacto.

> "Así se traduce el modelo en una decisión. Ordenamos a los clientes por puntaje y contactamos a los primeros.
> Con el 20 % superior llegamos al 76 % de los compradores, y dos de cada tres contactados compran: 3,8 veces más que llamando al azar. Con el 30 %, llegamos al 92 %.
> Después del 40 % cada llamada adicional rinde poco. La ganancia exacta depende del costo por llamada y del margen por venta, que debe aportar el negocio."

---

## 17. Recomendaciones para la gerencia (12:00–12:30 · 30 s)

**Cifras:** **20–30 %** → **76–92 %** · **3 a 4 veces** · subsidio **0,6 %** vs **27,5 %** · conciencia **52 %** vs **0,6 %**.

> "Si lo resumimos para un gerente, son cuatro recomendaciones:
> Uno: usar el modelo para ordenar a quién llamar.
> Dos: poner el subsidio al centro del mensaje y verificar la elegibilidad antes de llamar.
> Tres: adaptar el argumento al cliente: lo ambiental para quien le importa, y costo y conveniencia para el resto.
> Cuatro: hacer un piloto antes de escalar, porque el retorno exacto **aún no está estimado**."

---

## 18. Conclusión (12:30–13:00 · 30 s)

**Cifras:** ROC-AUC **0,9414** · los modelos lineales, **0,003** por debajo.

> "En resumen: XGBoost ordena bien a los clientes, con un ROC-AUC de 0,9414 en test; CatBoost es equivalente, y los modelos lineales quedan apenas tres milésimas atrás. La conciencia ambiental y el subsidio explican casi toda la decisión.
> Las limitaciones: datos sintéticos, puntajes sin calibrar, sin ajuste fino y un posible sesgo hacia ingresos altos. Los siguientes pasos son calibrar, pilotear con una prueba A/B y validar con datos reales. Muchas gracias."

---

## Preguntas probables y respuestas cortas

**¿Por qué no eligieron la regresión logística, si es más explicable y queda casi igual?**
> "Es una alternativa legítima: queda a 0,003. Elegimos XGBoost porque nuestro criterio priorizaba las mejores métricas, y con SHAP recuperamos la explicabilidad. Si el negocio exige un modelo auditable sin herramientas adicionales, la logística sería la elección razonable."

**¿Una diferencia de 0,003 en ROC-AUC importa?**
> "Estadísticamente es real (con 134 mil filas el error es de una diezmilésima), pero en la práctica es pequeña. Por eso no la vendemos como una gran ventaja."

**¿Por qué no usaron validación cruzada?**
> "Con 134 mil filas por conjunto, el intervalo del ROC-AUC tiene un ancho de una diezmilésima. La validación cruzada no cambiaría el orden de los modelos y multiplicaría el costo."

**¿Por qué el umbral es 0,714 y no 0,5?**
> "Porque entrenamos con pesos de clase y los puntajes quedan desplazados hacia 'compra'. El anexo muestra 0,5: sube el recall a 91 %, pero suma unos siete mil contactos que no compran. Por eso recomendamos por capacidad y no por umbral fijo."

**¿El subsidio causa la compra?**
> "No lo podemos afirmar: es una asociación en datos sintéticos. Por eso proponemos una prueba A/B antes de tomar decisiones basadas en el subsidio."

**¿El modelo discrimina?**
> "Prioriza ingresos altos, porque el ingreso es la tercera variable más importante. Antes de usarlo habría que revisar la equidad, sobre todo si se aplica a beneficios públicos."

**¿Probaron clustering o segmentación?**
> "Sí, como análisis exploratorio. Los segmentos se forman por el acceso a carga y la ansiedad por autonomía, no por la propensión a comprar; dos de los tres grupos compran casi igual. Sirven para adaptar el mensaje, no para decidir a quién llamar." *(Solo si deciden mencionarlo.)*

**¿Qué harían con más tiempo?**
> "Búsqueda de hiperparámetros, calibración de puntajes, una estimación con costos y márgenes reales y una validación con datos de un concesionario."
