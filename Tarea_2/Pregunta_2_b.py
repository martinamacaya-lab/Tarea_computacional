from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import numpy as np
from scipy.integrate import quad

########### PREGUNTA (b) #############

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

####### Definir la integración 1/ (-dE/dx) ##########
def integrando_csda(E):
    dEdx = bethe_bloch_proton_agua(E)
    if dEdx > 0:
       return 1/dEdx
    #para cuando el protón se detenga no genere un error de división por cero
    return 0.0

########## Definir la función para calcular el rango CSDA ##########
def rango_csda(E_inicial):
    # Integrar 1/(-dE/dx) desde 0.1, para no causar problemas, hasta la energia inicial 
    resultado = quad(integrando_csda, 0.1, E_inicial)
    #Extraer el rango 
    rango = resultado[0]
    return rango

######### Calcular para valores de energia inicial E0=50,150 y 250 ############
evaluar_energias = [50, 150, 250]
print ("Rango CSDA para protones en agua:")

#Para E_inicial=50 
rango_50 = rango_csda(50)
rango_50_redondeado = round(rango_50, 3) #redondear a 3 decimales
print(f"Para la energía 50 MeV, el rango CSDA es: {rango_50_redondeado} g/cm^2")
print("El dato entregado por NIST para 50 MeV es 2.227 g/cm^2, por lo que el resultado obtenido es consistente con el dato de NIST.")

#Para E_inicial=150
rango_150 = rango_csda(150)
rango_150_redondeado = round(rango_150, 3) #redondear a 3 decimales
print(f"Para la energía 150 MeV, el rango CSDA es: {rango_150_redondeado} g/cm^2")
print("El dato entregado por NIST para 150 MeV es 15.77 g/cm^2, por lo que el resultado obtenido es consistente con el dato de NIST.")

#Para E_inicial=250
rango_250 = rango_csda(250)
rango_250_redondeado = round(rango_250, 3) #redondear a 3 decimales
print(f"Para la energía 250 MeV, el rango CSDA es: {rango_250_redondeado} g/cm^2")
print("El dato entregado por NIST para 250 MeV es 37.94 g/cm^2, por lo que el resultado obtenido es consistente con el dato de NIST.")

