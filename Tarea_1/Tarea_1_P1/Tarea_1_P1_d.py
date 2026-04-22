import numpy as np
import time
#Pregunta 1 (b)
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


################Pregunta d########################################## 

valores_N = [4, 5, 6, 7, 8]
#Recorrer los valores de N
for N in valores_N:
    #Definir J y B
    J = 1
    B = 1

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

    print(f"Para un sistema con tamaño {N} se mide un tiempo de {tiempo} s")
