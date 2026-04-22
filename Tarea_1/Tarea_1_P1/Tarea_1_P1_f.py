import numpy as np
import time
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

def hamiltoniano(J,B,N):
    #definir la matriz de pauli
    sigma_x = np.array([[0,1],[1,0]])
    sigma_z = np.array([[1,0],[0,-1]])
    identidad = np.array([[1,0],[0,1]])

    #crear el hamiltoniano en blanco y la dimensión
    dimension = 2**N
    H = np.zeros((dimension, dimension))

    #definir el operador, primero definir la posición
    def operador_sigma(j,matriz_pauli):
        if j == 0:
           operador = matriz_pauli
        else:
            operador = identidad
        
        #multiplición tensorial
        for k in range(1, N):
            if k == j:
                operador = np.kron(operador, matriz_pauli)
            else:
                operador = np.kron(operador, identidad)
        return operador

    
    #calcular la sumatoria de interaccion
    for i in range(N-1):
        sigma_i = operador_sigma(i, sigma_x)
        sigma_i_1 = operador_sigma(i+1, sigma_x)
        #calcular H parte interaccion
        H = H + J * (sigma_i @ sigma_i_1)

    #calcular la sumatoria campo transversal
    for i in range(N):
        sigma_i_b = operador_sigma(i, sigma_z)
        #calcular H parte campo transversal
        H = H + B * sigma_i_b

#Devolver hamiltoniano
    return H
#agregar más valores de N para obtener una mejor grafica 
valores_N = [4, 5, 6, 7, 8]
#repeticiones para promediar el tiempo
repeticiones = 3
#Lista para almacenar los tiempos
tiempos_promedio = []
#Recorrer los valores de N
for N in valores_N:
    #Definir J y B
    J = 1
    B = 1
    #Lista para almacenar los tiempos
    tiempos = []
    #for para la repeticion
    for n in range(repeticiones):
        #comenzar con la medicion del tiempo
        inicio_tiempo = time.perf_counter()
        #Calcular el hamiltoniano
        H = hamiltoniano(J, B, N)
        #Calcular diagonalizacion del hamiltoniano
        autovalores, autovectores = np.linalg.eigh(H)
        #Terminar la medicion del tiempo
        fin_tiempo = time.perf_counter()
        #Calcular el tiempo que transcurre
        tiempo = fin_tiempo - inicio_tiempo
        #agregar el tiempo a la lista
        tiempos.append(tiempo)

    #Calcular el tiempo promedio
    tiempo_promedio = np.mean(tiempos)
    #Agregar el tiempo promedio a la lista
    tiempos_promedio.append(tiempo_promedio)


#######################Pregunta f ##########################################
#Realizar ajuste de la curva: al diagonalizar se tiene un costo t=c*2^3N 
def ajuste (N, c):
    return c * 2**(3*N)
#Calcular los valores
parametros, covarianza = curve_fit(ajuste, valores_N, tiempos_promedio, p0=[1e-8])
c_opt = parametros[0]
#Definir datos de la curva
N_fit = np.linspace(min(valores_N), max(valores_N), 100)
T_fit = ajuste(N_fit, c_opt)
#Graficar 
plt.figure(figsize=(8, 6))
plt.plot(valores_N, tiempos_promedio, color='red')
plt.plot(N_fit, T_fit, 'r--', label=f'Ajuste $t(N) = {c_opt:.2e} * 2^(3N)$')
plt.xlabel('Cadena de (N) espines')
plt.ylabel('Tiempo de ejecución (s)')
plt.legend()
plt.grid(True, linestyle="--")
plt.show()

#Ya teniendo el ajuste se puede estimar para otros valores de N 
N1 = 20
tiempo_estimado_N1 = ajuste(N1, c_opt)
print(f"Tiempo estimado para N={N1}: {tiempo_estimado_N1:.2e} segundos")
N2 = 50
tiempo_estimado_N2 = ajuste(N2, c_opt)
print(f"Tiempo estimado para N={N2}: {tiempo_estimado_N2:.2e} segundos")
N3 = 100
tiempo_estimado_N3 = ajuste(N3, c_opt)
print(f"Tiempo estimado para N={N3}: {tiempo_estimado_N3:.2e} segundos")
