# UrbanMarket · Purchase Predictor
Aplicación docente y empresarial para modelos logísticos binomiales de jamovi.

## Publicar
1. Descomprime el ZIP. Crea un repositorio en https://github.com/new (preferiblemente privado hasta revisar los datos).
2. Sube el contenido de la carpeta, incluida `.streamlit`, no el ZIP. Confirma los cambios en `main`.
3. En https://share.streamlit.io inicia sesión, conecta GitHub, crea una app y selecciona repositorio, rama `main` y `app.py`. Pulsa Deploy.
4. Revisa los permisos de acceso antes de compartir el enlace.

## Ejecutar localmente
Python 3.11 o 3.12 recomendado. `pip install -r requirements.txt` y `streamlit run app.py`.

## Uso
El corte global está en la barra lateral y afecta a todas las predicciones y métricas. El botón Youden utiliza todos los umbrales observados. La clasificación es positiva si p >= corte. Exactitud es la medida denominada Precisión en el output de jamovi; VPP es otra medida.

## Reutilizar
Edita el JSON en Configurar modelo, descárgalo e impórtalo en la barra lateral. Cada variable numérica requiere name, label, type=numeric, coef, min, max, step, default. Cada categórica requiere name, label, type=category, levels (mapa categoría: contribución al logit), default (clave), opcional reference y labels. La referencia tiene contribución cero con codificación dummy. Elimina o actualiza fit y p al cambiar el modelo. Los nombres de columnas deben coincidir exactamente. Para interacciones o transformaciones, calcula previamente las columnas y configúralas como predictores numéricos; la app no las genera automáticamente. No admite logística multinomial ni importación directa OMV. Para evaluar otro modelo carga un CSV con observado (0/1) y probabilidad, ambas clases presentes. No se reutiliza la evaluación de UrbanMarket al importar otro modelo.

## Datos y limitaciones
`evaluacion.csv` contiene únicamente probabilidades calculadas con coeficientes redondeados y clase observada, ordenadas por clase y probabilidad, sin ID ni predictores. Son datos derivados de los 1000 casos originales: confirma autorización antes de publicar, incluso sin identificadores. Si no puedes compartirlos, elimina el archivo y cambia la rama de carga en app.py para permitir evaluación únicamente por subida. Los ejemplos son ficticios. Las métricas originales son de entrenamiento; no acreditan generalización. Descuento se interpreta en puntos porcentuales y satisfacción en su escala original. No se reestima el modelo. No se guardan las cargas de usuario en el repositorio.

## Comprobación
`python test_motor.py` verifica matriz de jamovi, AUC, Youden y modelo categórico. La interfaz requiere instalar Streamlit.
