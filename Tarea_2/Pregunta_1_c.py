from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import numpy as np
from scipy.integrate import quad
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


######## Definir configuración inicial ##########
N = 3000 #Numero de señales
Nt = 1000 #Numero de puntos
t_intervalo = (0, 10) #Intervalo de tiempo
sigma = 0.02 #Desviación estándar del ruido gaussiano
m = 1 #masa
t_vector = np.linspace(t_intervalo[0], t_intervalo[1], Nt) #Vector de tiempo
# Se fija una semilla aleatoria para asegurar reproducibilidad
np.random.seed(42)
torch.manual_seed(42) # Semilla para reproducibilidad en PyTorch
####### Definir las distribuciones uniformes #########
#Se generan N señales para gamma y k desde distribuciones uniformes
gamma_valores = np.random.uniform(0.05, 1, N) 
k_valores = np.random.uniform(1, 5, N)
########## Ecuación diferencial ######################
#Realizar la función de la ecuación diferencial
def calcular_movimiento(t, estado_actual, gamma, k):
    posicion = estado_actual[0]
    velocidad = estado_actual[1]
    #Por definicion el cambio de posición es la velocidad
    cambio_posicion = velocidad
    #Despejar la aceleración de la ecuación
    aceleracion = -gamma * velocidad - k * posicion
    #Entregar los valores 
    return [cambio_posicion, aceleracion]
########## Crear las variables para guardar los datos ##########
datos_entrada_IA = np.zeros((N, Nt)) 
resultados_IA = np.zeros((N, 2)) #el dos es por el gamma y el k
######### Generar las 3000 señales sin ruido ###########
#Bucle para que se repita N veces
for i in range(N):
    gamma_actual = gamma_valores[i]
    k_actual = k_valores[i]
    #Condiciones iniciales de la posición
    estado_inicial = [1, 0]
    #Resolver la ecuación diferencial usando solve_ivp
    solucion = solve_ivp(fun=calcular_movimiento, t_span=t_intervalo, y0=estado_inicial, t_eval=t_vector, args=(gamma_actual, k_actual), method='DOP853', rtol=1e-10,atol=1e-12)
    #Definir la trayectoria
    trayectoria_sin_ruido = solucion.y[0]
    #Guardar la señal sin ruido
    datos_entrada_IA[i, :] = trayectoria_sin_ruido
    #Guardar los valores de gamma y k para que la IA pueda aprender a predecirlos
    resultados_IA[i, 0] = gamma_actual
    resultados_IA[i, 1] = k_actual
########## Agregar ruido gaussiano a las señales ##########
matriz_datos_con_ruido = np.random.normal(loc=0, scale=sigma, size=(N, Nt)) #Generar una matriz de ruido gaussiano
#Agregar el ruido a cada señal
datos_entrada_IA_con_ruido = datos_entrada_IA + matriz_datos_con_ruido



########################################## PREGUNTA 1 (c) #######################################################################3
########### Separación de datos en entrenamiento y validación ##########
X_entrenamiento, X_validacion, y_entrenamiento, y_validacion = train_test_split(datos_entrada_IA_con_ruido, resultados_IA, test_size=0.2, random_state=42)

############# MODELO DE REGRESIÓN RANDOM FOREST REGRESSOR ###########
# evalua 300 puntos de tiempo y evita que memorice el ruido 
random_forest_modelo = RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_split=5, max_features=300, n_jobs=-1, random_state=42)
random_forest_modelo.fit(X_entrenamiento, y_entrenamiento)

#Predicciones del modelo de Random Forest
random_forest_predicciones = random_forest_modelo.predict(X_validacion)



############# MODELO DE REGRESIÓN PyTorch ###########
# Para que converga PyTorch se realizan las siguientes variables
scaler = StandardScaler()
X_entrenamiento_escalado = scaler.fit_transform(X_entrenamiento)
X_validacion_escalado = scaler.transform(X_validacion)

#Convertir las matrices a tensores de PyTorch
X_entrenamiento_tensor = torch.tensor(X_entrenamiento_escalado, dtype=torch.float32)
y_entrenamiento_tensor = torch.tensor(y_entrenamiento, dtype=torch.float32)
X_validacion_tensor = torch.tensor(X_validacion_escalado, dtype=torch.float32)
y_validacion_tensor = torch.tensor(y_validacion, dtype=torch.float32)

#Definir la arquitectura de la red neuronal
modelo_pytorch = nn.Sequential(nn.Linear(Nt, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))
#me dice que la entrada tiene 1000 puntos de tiempo y 128 neuronas, la capa oculta 128 a 64 neuronas y la capa de salida 64 a 2 neuronas para gamma y k

#Definir funcion de perdida y optimizador
criterio_loss = nn.MSELoss() #Función de pérdida MSE
optimizador = optim.Adam(modelo_pytorch.parameters(), lr=0.001) #Optimizador Adam

#Entrenar la red neuronal
epocas = 2000 #numero de veces que se recorrerá todos los datos, ir cambiando hasta que obtener un mejor RMSE
for epoca in range(epocas):
    predicciones = modelo_pytorch(X_entrenamiento_tensor) #Hacer predicciones con el modelo
    loss = criterio_loss(predicciones, y_entrenamiento_tensor) #Calcular la pérdida

    #Limpiar los gradientes acumulados, calcular los gradientes y actualizar los pesos del modelo
    optimizador.zero_grad() #Limpiar los gradientes acumulados
    loss.backward() #Calcular los gradientes
    optimizador.step() #Actualizar los pesos del modelo
    
#Predicciones del modelo de PyTorch
modelo_pytorch.eval() #Poner el modelo en modo evaluación, apaga algunos calculos para no alterar pesos
with torch.no_grad(): #No calcular gradientes durante la predicción
    pytorch_predicciones_tensor = modelo_pytorch(X_validacion_tensor) 
    pytorch_predicciones = pytorch_predicciones_tensor.numpy() #Convertir las predicciones a numpy



###################### Realizar los desempeños de cada modelos ######################
def calcular_rmse(y_real, y_predicho):
    mse = mean_squared_error(y_real, y_predicho)
    rmse = np.sqrt(mse)
    return rmse

#RMSE para Random Forest
rmse_random_forest_gamma = calcular_rmse(y_validacion[:, 0], random_forest_predicciones[:, 0])
rmse_random_forest_k = calcular_rmse(y_validacion[:, 1], random_forest_predicciones[:, 1])

#RMSE para PyTorch
rmse_pytorch_gamma = calcular_rmse(y_validacion[:, 0], pytorch_predicciones[:, 0])
rmse_pytorch_k = calcular_rmse(y_validacion[:, 1], pytorch_predicciones[:, 1])

#Mostrar los resultados de RMSE 
print("Reporte de desempeño para el modelo de Random Forest Regressor:")
print(f"RMSE para gamma: {rmse_random_forest_gamma:.4f}")
print(f"RMSE para k: {rmse_random_forest_k:.4f}")

print("Reporte de desempeño para el modelo de PyTorch:")
print(f"RMSE para gamma: {rmse_pytorch_gamma:.4f}")
print(f"RMSE para k: {rmse_pytorch_k:.4f}")