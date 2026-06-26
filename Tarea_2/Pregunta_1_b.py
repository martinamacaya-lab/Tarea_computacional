from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import numpy as np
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

print("Se generaron las 3000 señales con sus parámetros físicos correspondientes de gamma y k.")

########## Agregar ruido gaussiano a las señales ##########
matriz_datos_con_ruido = np.random.normal(loc=0, scale=sigma, size=(N, Nt)) #Generar una matriz de ruido gaussiano

#Agregar el ruido a cada señal
datos_entrada_IA_con_ruido = datos_entrada_IA + matriz_datos_con_ruido

print("Se generaron las 3000 señales con sus parámetros físicos correspondientes de gamma y k y el ruido gaussiano.")

############ Graficar las señales generadas ############

#Buscar indices de las señales para graficar, se usarán valores extremos para que el analisis sea más facil
indice_k_alto = np.argmax(k_valores) #Indice del valor más alto de k
indice_k_bajo = np.argmin(k_valores) #Indice del valor más bajo de k
indice_gamma_alto = np.argmax(gamma_valores) #Indice del valor más alto de gamma
indice_gamma_bajo = np.argmin(gamma_valores) #Indice del valor

plt.figure(figsize=(12, 8))

#Graficar el contraste de k
plt.plot(t_vector, datos_entrada_IA_con_ruido[indice_k_alto], label=f'Señal con k alto: {k_valores[indice_k_alto]:.2f}, $\gamma$={gamma_valores[indice_k_alto]:.2f}', color='red')
plt.plot(t_vector, datos_entrada_IA_con_ruido[indice_k_bajo], label=f'Señal con k bajo: {k_valores[indice_k_bajo]:.2f}, $\gamma$={gamma_valores[indice_k_bajo]:.2f}', color='blue')

#Graficar el contraste de gamma
plt.plot(t_vector, datos_entrada_IA_con_ruido[indice_gamma_alto], label=f'Señal con $\gamma$ alto: {gamma_valores[indice_gamma_alto]:.2f}, k={k_valores[indice_gamma_alto]:.2f}', color='green')
plt.plot(t_vector, datos_entrada_IA_con_ruido[indice_gamma_bajo], label=f'Señal con $\gamma$ bajo: {gamma_valores[indice_gamma_bajo]:.2f}, k={k_valores[indice_gamma_bajo]:.2f}', color='orange')

plt.axhline(0, color='black', linestyle='--', linewidth=0.5)
plt.title('Señales generadas para diferentes valores de k y gamma')
plt.xlabel('Tiempo (s)')
plt.ylabel('Posición')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()






