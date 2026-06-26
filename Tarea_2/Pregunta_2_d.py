import numpy as np
import matplotlib.pyplot as plt

########## PREGUNTA (d) #############

######## Función de la ecuación de Bethe-Bloch ########
def bethe_bloch_proton_agua(E_MeV):
    #E_MeV es la energia cinetica del protón en MeV
    if E_MeV <= 0.1:
        return 0.0  # Para energías muy bajas, la pérdida de energía es insignificante
    
    # Definición de constantes
    mp = 938.272  # Masa del protón en MeV/c^2
    me_c2 = 0.511  # Masa del electrón en MeV/c^2  
    K = 0.307075 #Constante de Bethe-Bloch en MeV cm^2/g
    #Constantes del medio de agua
    Z_A = 0.5551 
    rho = 1 #densidad del agua 
    I = 75e-6 #potencial medio de excitación para el agua en MeV
    
    #Desde la relatividad se define
    gamma = 1 + E_MeV/mp
    beta2= 1 - 1/gamma**2 #velocidad relativa del protón

    #Energia cinetica mexima que el protón puede transferir
    Tmax = (2*me_c2*beta2*gamma**2)/(1 + 2*gamma*me_c2/mp + (me_c2/mp)**2)
    #El argumento del logaritmo en la ecuación de Bethe-Bloch
    arg = 2*me_c2*beta2*gamma**2*Tmax/I**2 

    if arg <= 1 or beta2 <= 0:
        return 0.0  # Evitar valores que no tienen sentido físico
    
    #Se obtiene la ecuación de Bethe-Bloch pero asegurando que el resultado no sea negativo
    return max(K*rho*Z_A/beta2*(0.5*np.log(arg) - beta2), 0.0)

##### Definir la función de la fluctuación estadistica ###########
def fluctuacion_estadistica(E_MeV, delta_x):
    #E_MeV es la energia cinetica del protón en MeV
    if E_MeV < 0.1:
        return 0.0  # Para energías muy bajas, la pérdida de energía es insignificante
    
    #Definir las constantes
    me_c2 = 0.511  # Masa del electrón en MeV/c^2  
    re = 2.81794e-13 #radio clásico del electrón
    z = 1 #carga del protón
    mp = 938.272  # Masa del protón en MeV/c^2

    #Desde la relatividad se define
    gamma = 1 + E_MeV/mp
    beta2= 1 - 1/gamma**2 #velocidad relativa del protón

    if beta2 <= 0:
        return 0.0  # Evitar valores con error matematico

    #variables necesarias para calcular Ne
    rho = 1 #densidad del agua 
    Z_A = 0.5551 #Carga/masa
    N_A = 6.02214e23  # Número de Avogadro 
    #Utilizar formula para calcular Ne
    Ne = N_A*rho*Z_A #densidad volumetrica de electrones 

    #Calcular la ecuación de aproximación gaussiana de Bohr 
    sigma_E_cuadrado = 4*np.pi*(re**2)*(me_c2**2)*Ne*(z**2 / beta2)*delta_x
    return sigma_E_cuadrado

#Definir valores iniciales 
E_inicial = 150 #energia inicial en MeV
dx = 0.01 #paso en cm
N_protones = 10000 #numero protones 

###################### Realizar simulación sin straggling como en (c) ###################### 
#Condiciones iniciales 
E = E_inicial
z = 0
#Crear un arreglo de numeros
dosis_sin_straggling = []
z_sin_straggling = []

#Aplicar bucle 
while E > 0.5: #mientras el protón tenga energía cinética significativa
    
    #Calcular la perdida de energia 
    dEdx = bethe_bloch_proton_agua(E)
    if dEdx <= 0:
        break #si la perdida de energia es cero o negativa, se detiene la simulación
    # Calcular la dosis depositada en los pasos dx
    delta_E = dEdx * dx

    #Para asegurar que no se deposite más energía de la que tiene el protón
    if delta_E > E:
        delta_E = E

    #guardar las posiciones 
    z_sin_straggling.append(z)

    #Calcular la dosis total depositada por los N_protones en el paso dx
    dosis_N_sin_straggling = N_protones * delta_E
    dosis_sin_straggling.append(dosis_N_sin_straggling)

    #Actualizar para la iteración
    E = E - delta_E
    z = z + dx
#Para que se genere la caida en el pico de Bragg
z_sin_straggling.append(z)
dosis_sin_straggling.append(0)


############ Realizar simulación con straggling ############
#Variables para medir las dosis
z_max = 20 #se sabe que en b llega maximo a 16 cm aproximadamente, se entrega un margen mayor
z_bins = np.arange(0, z_max + dx, dx) #arreglo desde 0 hasta 20 + dx con pasos de dx
z_centros = 0.5 * (z_bins[:-1] + z_bins[1:]) #calcular los centros de los bins para graficar
dosis_con_straggling = np.zeros(len(z_centros)) #arreglo para almacenar 
posiciones_detienen = [] #por straggling cada protón se detiene en un punto diferente

#Simulación cada protón individualmente
for i in range(N_protones):
    #condiciones iniciales
    E = E_inicial
    z = 0

    while E > 0.5: #mientras el protón tenga energía cinética significativa
        #Calcular la perdida de energia
        dEdx = bethe_bloch_proton_agua(E)

        if dEdx <= 0:
            break #si la perdida de energia es cero o negativa, se detiene la simulación

        dE_medio = dEdx * dx
        fluctuacion = np.sqrt(fluctuacion_estadistica(E, dx))

        #Aplicar Monte Carlo
        delta_E_r = np.random.normal(dE_medio, fluctuacion)
        delta_E_real = min(delta_E_r, E) #asegurar que la perdida de energia no sea mayor

        #Guardar datos
        indice_bin = int(round(z / dx)) #calcular el indice del bin correspondiente a la posición z
        if indice_bin < len(dosis_con_straggling):
            dosis_con_straggling[indice_bin] = dosis_con_straggling[indice_bin] + delta_E_real #acumular la dosis en el bin
        
        #Actualizar para la iteración
        E = E - delta_E_real
        z = z + dx

    #guardar la posición donde se detiene el protón
    posiciones_detienen.append(z) 


############### Calcular el ensanchamiento del pico de Bragg ##############
rango_medio = np.mean(posiciones_detienen)
sigma_R = np.std(posiciones_detienen)

print("Análisis del ensanchamiento del pico de Bragg debido al straggling:")
print(f"Rango CSDA (sin straggling): {z_sin_straggling[-1]} cm")
print(f"Rango medio (con straggling): {rango_medio} cm")
print(f"Ensanchamiento del pico de Bragg (sigma_R): {sigma_R} cm")


############ Graficar resultados ###################
plt.figure(figsize=(10, 5))
#Curva sin straggling
plt.plot(z_sin_straggling, dosis_sin_straggling, label='Sin Straggling', color='blue')
#Curva con straggling
plt.plot(z_centros, dosis_con_straggling, label='Con Straggling', color='orange')

plt.xlabel('Profundidad $z$ (cm)')
plt.ylabel('Dosis depositada total (MeV)')
plt.title('Comparación de dosis depositada con y sin straggling para E0=150 MeV')
plt.grid(alpha=0.3)
plt.legend(fontsize=10)
plt.tight_layout()
plt.show()