import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image  # Librería para cargar y procesar imágenes reales

# Configuración del tamaño estándar para el análisis (puedes aumentarlo si deseas más detalle)
ALTO = 60
ANCHO = 60
DIMENSION_VECTOR = ALTO * ANCHO
carpeta_actual = os.path.dirname(os.path.abspath(__file__))
# ==========================================
# 1. FUNCIÓN PARA PROCESAR E INGRESAR UNA IMAGEN REAL
# ==========================================
def cargar_y_preparar_imagen(ruta_archivo):
    try:
        # Abrimos la imagen real (.jpg, .png, etc.)
        img = Image.open(ruta_archivo)
        
        # Pasos cruciales para el Álgebra Lineal:
        img_gris = img.convert('L')                 # 1. Convertir a escala de grises (Matriz 2D)
        img_redimensionada = img_gris.resize((ANCHO, ALTO)) # 2. Forzar tamaño estándar
        
        # 3. Convertir a arreglo numérico y normalizar los píxeles entre 0.0 y 1.0
        matriz_pixeles = np.array(img_redimensionada) / 255.0
        
        # 4. Aplanar la matriz (de 2D de 60x60 a un Vector 1D de 3600 elementos)
        vector_imagen = matriz_pixeles.flatten()
        return vector_imagen
    except Exception as e:
        print(f"Error al cargar la imagen {ruta_archivo}: {e}")
        return None

# ==========================================
# 2. CARGAR LA BASE DE DATOS (Simulación con rutas)
# ==========================================
# Reemplaza estos nombres por las rutas de imágenes reales que tengas en tu carpeta
rutas_imagenes = [
    os.path.join(carpeta_actual, "1.jpg"),
    os.path.join(carpeta_actual, "2.jpg"),
    os.path.join(carpeta_actual, "3.jpg")
]


datos_rostros = []
for ruta in rutas_imagenes:
    vector = cargar_y_preparar_imagen(ruta)
    if vector is not None:
        datos_rostros.append(vector)

# Verificamos que tengamos al menos imágenes cargadas para calcular la covarianza
if len(datos_rostros) < 2:
    print("Por favor, asegúrate de colocar imágenes reales válidas en la misma carpeta del script.")
    # Datos de respaldo (fallback) automáticos por si no tienes imágenes a la mano:
    X = np.random.rand(3, DIMENSION_VECTOR) 
    print("Ejecutando con datos simulados de 60x60 píxeles por falta de archivos locales...")
else:
    X = np.array(datos_rostros)

# ==========================================
# 3. ALGORITMO EIGENFACES (Vectores, Valores Propios y Diagonalización)
# ==========================================
# Calcular Rostro Promedio y Normalizar
rostro_promedio = np.mean(X, axis=0)
X_normalizada = X - rostro_promedio

# Calcular la Matriz de Covarianza entre los píxeles
matriz_covarianza = np.cov(X_normalizada, rowvar=False)

# Encontrar Valores y Vectores Propios usando el polinomio característico interno
valores_propios, vectores_propios = np.linalg.eigh(matriz_covarianza)

# Ordenar de mayor a menor importancia (Rasgos más significativos primero)
indices_ordenados = np.argsort(valores_propios)[::-1]
eigenfaces = vectores_propios[:, indices_ordenados].T 

# ==========================================
# 4. RECONSTRUCCIÓN POR DIAGONALIZACIÓN
# ==========================================
# Tomamos la primera imagen de la base de datos para la prueba
rostro_original = X[0]
rostro_normalizado_ejemplo = X_normalizada[0]

# Proyectamos usando solo las primeras 2 Eigenfaces (Reducción extrema de dimensiones)
componentes_principales = eigenfaces[:2, :]
coeficientes = rostro_normalizado_ejemplo @ componentes_principales.T

# Reconstruimos la imagen combinando el promedio y los vectores propios ponderados
rostro_reconstruido = rostro_promedio + (coeficientes @ componentes_principales)

# ==========================================
# 5. VISUALIZACIÓN DE IMÁGENES REALES PROCESSADAS
# ==========================================
fig, axes = plt.subplots(1, 4, figsize=(14, 4))

# Mostramos los resultados reconstruyendo los vectores planos a matrices 2D (60x60)
axes[0].imshow(rostro_original.reshape(ALTO, ANCHO), cmap='gray')
axes[0].set_title("Tu Imagen Real (Original)")

axes[1].imshow(rostro_promedio.reshape(ALTO, ANCHO), cmap='gray')
axes[1].set_title("Rostro Promedio Base")

# La Eigenface resalta los bordes y rasgos más variables detectados en tus imágenes
axes[2].imshow(eigenfaces[0].reshape(ALTO, ANCHO), cmap='coolwarm')
axes[2].set_title("Eigenface Extraída\n(Vector Propio 1)")

axes[3].imshow(rostro_reconstruido.reshape(ALTO, ANCHO), cmap='gray')
axes[3].set_title("Imagen Comprimida y\nReconstruida")

for ax in axes:
    ax.axis('off')

plt.tight_layout()
plt.show()
