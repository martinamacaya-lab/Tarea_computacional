import numpy as np
import matplotlib.pyplot as plt

########## PREGUNTA (c) #############

######## Función de la ecuación de Bethe-Bloch ########
def bethe_bloch_proton_agua(E_MeV):
    #E_MeV es la energia cinetica del protón en MeV
    if E_MeV < 0.1:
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

#Definir valores iniciales 
E_inicial = 150 #energia inicial en MeV
dx = 0.01 #paso en cm
N_protones = 10000 #numero protones 

#Condiciones iniciales 
E=E_inicial
z = 0

#Para almacenar los datos se crean listas vacias
posiciones_z = []
dosis_D = []

#Aplicar bucle para la simulación
while E > 0.5: #mientras el protón tenga energía cinética significativa
    #guardar las posiciones 
    posiciones_z.append(z)
    #Calcular la perdida de energia 
    dEdx = bethe_bloch_proton_agua(E)
    if dEdx <= 0:
        break #si la perdida de energia es cero o negativa, se detiene la simulación
    # Calcular la dosis depositada en los pasos dx
    delta_E = dEdx * dx

    #Para asegurar que no se deposite más energía de la que tiene el protón
    if delta_E > E:
        delta_E = E

    #Calcular la dosis total depositada por los N_protones en el paso dx
    dosis_N = N_protones * delta_E
    dosis_D.append(dosis_N)

    #Actualizar para la iteración
    E = E - delta_E
    z = z + dx
#Para que se genere la caida en el pico de Bragg
posiciones_z.append(z)
dosis_D.append(0)


####### Pico de Bragg ###########
posiciones_z = np.array(posiciones_z)
dosis_D = np.array(dosis_D)

#Determinar el indice donde la dosis es maxima para econtrar la posicion del pico 
indice_pico = np.argmax(dosis_D)
posicion_pico = posiciones_z[indice_pico]

print(f"Posición del pico de Bragg para E0=150 MeV: {posicion_pico}")
print("Comparando con el valor obtenido con RCSDA para 150 MeV, que es 15.767, verificamos que coinciden aproximadamente ambos valores")


########## Graficar ###########
plt.figure(figsize=(10, 6))
plt.plot(posiciones_z, dosis_D, label='Dosis D(z)', color='blue')
#linea vertical que indique el pico de Bragg
plt.axvline(x=posicion_pico, color='red', linestyle='--', alpha=0.7, label=f'Pico de Bragg: {posicion_pico}')
plt.xlabel('Profundidad $z$ (cm)')
plt.ylabel('Dosis depositada total (MeV)')
plt.title('Dosis depositada por 10000 protones con E0=150 MeV')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
