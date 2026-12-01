# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 15:05:04 2026

@author: juan_munoz
"""

import streamlit as st
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
#import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import plotly.express as px
# 1. LA ETIQUETA CACHE
@st.cache_data
def procesar_todo():
    
    # CARGA DE ARCHIVOS (Asegúrate de que estén en GitHub con estos nombres exactos)
    df_occ = pd.read_csv("datos_occidente.csv")
    
    # ... (Aquí pegas TODA tu limpieza de df_occ, mapas de HP, Torque, etc.) ...
    # ... (Aquí pegas la carga de df_costo, df_costo_personal y df_arrendamiento) ...

    # (Para no hacer el mensaje kilométrico, asumo que pegas tu código de limpieza aquí)
    
    
    # --- LÓGICA DE LIMPIEZA ---
    df_occ["costo_viaje"] = df_occ["costo_viaje"].astype(str)
    df_occ["costo_viaje"] = df_occ["costo_viaje"].str.replace('$', '', regex=False).str.strip()
    df_occ["costo_viaje"] = df_occ["costo_viaje"].str.replace('.', '', regex=False)
    df_occ["costo_viaje"] = df_occ["costo_viaje"].str.replace(',', '.', regex=False)
    df_occ["costo_viaje"] = pd.to_numeric(df_occ["costo_viaje"], errors="coerce").fillna(0)

    # (Pega tus mapas aquí...)
    # df_occ["HP"] = df_occ["MODELO"].map(mapa_hp).fillna("NULL")
    df_occ["costo_viaje"] = pd.to_numeric(df_occ["costo_viaje"], errors="coerce").fillna(0)
    mapa_hp = {
        "FREIGHTLINER M2 EURO V": 322,
        "KENWORTH T370 EURO V": 300,
        "T480 EURO V": 320,
        "KENWORTH T380 EURO V": 300,
        "FREIGHTLINER M2 52K": 322,
        "M2106 52K 6X2 EURO": 322,
        "KENWORTH T370": 300,
        "TORTON T480 EURO V": 320,
        "TORTON M2106 52K 6X2": 322,
        "TRACTO KENWORTH T680": 455,
        "KENWORTH T480": 320,
        "TRACTO NEWCASEUROV DD16": 600,
        "TRACTOCAMION T680": 455,
        "M2106 52K 6X2": 322,
        "KENWORTH T480 EURO V": 320,
        "TRACTOR T680 NEXT GEN EURO V": 455,
        "TRACTOR KENWORTH T680": 455,
        "TRACTO T680 NEXT GEN EURO V": 455,
        "TRACTOCAMION NEWCASEUROV": 505,
        "TORTON MV 6X2": 300,
        "MV 4X2 AUTOMATIZADA": 300,
        "FREIGHTLINER M2 25K": 240,
        "LIGERA M2106 25K EUROV": 240,
        "SPRINTER CARGO VAN 517 X": 163,
        "LIGERA": 240,
        "MV 4X2 ESTÁNDAR": 300,
        "FORWARD 1400Q": 237,
        "KENWORTH T380EURO V": 300,
        "TORTON INTERNATIONAL": 300,
        "TORTON MV 6X2 ISB": 300,
        "TORTON REFRIGERADO KENWORTH 480 EURO V": 320,
        "TORTON": 320,
        "TRACTO T680 NEXT GEN": 455,
        "T680 NEXT GEN EURO V": 455,
        "TRACTO KENWORTH T680 NEXT GEN EURO V": 455,
        "TRACTOCAMION KENWORTH T680": 455
    }

    # 2. (Opcional pero MUY recomendado) Limpiamos la columna por si hay espacios
    df_occ["MODELO"] = df_occ["MODELO"].str.strip().str.upper()

    # 3. Mapeamos los valores. Si el modelo no está en el diccionario, pone "NULL"
    df_occ["HP"] = df_occ["MODELO"].map(mapa_hp).fillna("NULL")

    # 4. Mostramos los resultados
    #print(df_occ[["MODELO", "HP"]].head(10))
    mapa_torque = {
        "FREIGHTLINER M2 EURO V": 959,
        "KENWORTH T370 EURO V": 811,
        "T480 EURO V": 996,
        "KENWORTH T380 EURO V": 811,
        "FREIGHTLINER M2 52K": 959,
        "M2106 52K 6X2 EURO": 959,
        "KENWORTH T370": 811,
        "TORTON T480 EURO V": 996,
        "TORTON M2106 52K 6X2": 959,
        "TRACTO KENWORTH T680": 1650,
        "KENWORTH T480": 996,
        "TRACTO NEWCASEUROV DD16": 2050,
        "TRACTOCAMION T680": 1650,
        "M2106 52K 6X2": 959,
        "KENWORTH T480 EURO V": 996,
        "TRACTOR T680 NEXT GEN EURO V": 1650,
        "TRACTOR KENWORTH T680": 1650,
        "TRACTO T680 NEXT GEN EURO V": 1650,
        "TRACTOCAMION NEWCASEUROV": 1850,
        "TORTON MV 6X2": 660,
        "MV 4X2 AUTOMATIZADA": 660,
        "FREIGHTLINER M2 25K": 660,
        "LIGERA M2106 25K EUROV": 660,
        "SPRINTER CARGO VAN 517 X": 266,
        "LIGERA": 660,
        "MV 4X2 ESTÁNDAR": 660,
        "FORWARD 1400Q": 520,
        "KENWORTH T380EURO V": 811,
        "TORTON INTERNATIONAL": 660,
        "TORTON MV 6X2 ISB": 660,
        "TORTON REFRIGERADO KENWORTH 480 EURO V": 996,
        "TORTON": 996,
        "TRACTO T680 NEXT GEN": 1650,
        "T680 NEXT GEN EURO V": 1650,
        "TRACTO KENWORTH T680 NEXT GEN EURO V": 1650,
        "TRACTOCAMION KENWORTH T680": 1650
    }

    df_occ["Torque"] = df_occ["MODELO"].map(mapa_torque).fillna("NULL")

    #print(df_occ[["MODELO","Torque"]].head(10))


    mapa_motor = {
        "FREIGHTLINER M2 EURO V": 7.2,
        "KENWORTH T370 EURO V": 6.7,
        "T480 EURO V": 8.9,
        "KENWORTH T380 EURO V": 6.7,
        "FREIGHTLINER M2 52K": 7.2,
        "M2106 52K 6X2 EURO": 7.2,
        "KENWORTH T370": 6.7,
        "TORTON T480 EURO V": 8.9,
        "TORTON M2106 52K 6X2": 7.2,
        "TRACTO KENWORTH T680": 12.9,
        "KENWORTH T480": 8.9,
        "TRACTO NEWCASEUROV DD16": 15.6,
        "TRACTOCAMION T680": 12.9,
        "M2106 52K 6X2": 7.2,
        "KENWORTH T480 EURO V": 8.9,
        "TRACTOR T680 NEXT GEN EURO V": 12.9,
        "TRACTOR KENWORTH T680": 12.9,
        "TRACTO T680 NEXT GEN EURO V": 12.9,
        "TRACTOCAMION NEWCASEUROV": 14.8,
        "TORTON MV 6X2": 6.7,
        "MV 4X2 AUTOMATIZADA": 6.7,
        "FREIGHTLINER M2 25K": 5.1,
        "LIGERA M2106 25K EUROV": 5.1,
        "SPRINTER CARGO VAN 517 X": 2.1,
        "LIGERA": 5.1,
        "MV 4X2 ESTÁNDAR": 6.7,
        "FORWARD 1400Q": 7.8,
        "KENWORTH T380EURO V": 6.7,
        "TORTON INTERNATIONAL": 6.7,
        "TORTON MV 6X2 ISB": 6.7,
        "TORTON REFRIGERADO KENWORTH 480 EURO V": 8.9,
        "TORTON": 8.9,
        "TRACTO T680 NEXT GEN": 12.9,
        "T680 NEXT GEN EURO V": 12.9,
        "TRACTO KENWORTH T680 NEXT GEN EURO V": 12.9,
        "TRACTOCAMION KENWORTH T680": 12.9
    }

    df_occ["Motor"] = df_occ["MODELO"].map(mapa_motor).fillna("NULL")
    #print(df_occ[["MODELO", "Motor"]].head(10))
    mapa_pbv = {
         "FREIGHTLINER M2 EURO V": 23587,
         "KENWORTH T370 EURO V": 15875,
         "T480 EURO V": 29937,
         "KENWORTH T380 EURO V": 14969,
         "FREIGHTLINER M2 52K": 23587,
         "M2106 52K 6X2 EURO": 23587,
         "KENWORTH T370": 15875,
         "TORTON T480 EURO V": 29937,
         "TORTON M2106 52K 6X2": 23587,
         "TRACTO KENWORTH T680": 36287,
         "KENWORTH T480": 29937,
         "TRACTO NEWCASEUROV DD16": 36287,
         "TRACTOCAMION T680": 36287,
         "M2106 52K 6X2": 23587,
         "KENWORTH T480 EURO V": 29937,
         "TRACTOR T680 NEXT GEN EURO V": 36287,
         "TRACTOR KENWORTH T680": 36287,
         "TRACTO T680 NEXT GEN EURO V": 36287,
         "TRACTOCAMION NEWCASEUROV": 36287,
         "TORTON MV 6X2": 23586,
         "MV 4X2 AUTOMATIZADA": 14969,
         "FREIGHTLINER M2 25K": 11339,
         "LIGERA M2106 25K EUROV": 11339,
         "SPRINTER CARGO VAN 517 X": 5000,
         "LIGERA": 11339,
         "MV 4X2 ESTÁNDAR": 14969,
         "FORWARD 1400Q": 17000,
         "KENWORTH T380EURO V": 14969,
         "TORTON INTERNATIONAL": 23586,
         "TORTON MV 6X2 ISB": 23586,
         "TORTON REFRIGERADO KENWORTH 480 EURO V": 29937,
         "TORTON": 29937,
         "TRACTO T680 NEXT GEN": 36287,
         "T680 NEXT GEN EURO V": 36287,
         "TRACTO KENWORTH T680 NEXT GEN EURO V": 36287,
         "TRACTOCAMION KENWORTH T680": 36287
     }  
    df_occ["PBV"] = df_occ["MODELO"].map(mapa_pbv).fillna("NULL")
    #print(df_occ[["MODELO", "PBV"]].head(10))
    #print(df_occ["BUSCARV"].nunique())
    #print(df_occ["BUSCARV"].value_counts())



    df_occ["BUSCARV"] = df_occ["BUSCARV"].str.strip()


    rutas = {
        "AGUASCALIENTES":[70, 15,15],
        "BAJA CALIFORNIA SUR":[40, 25, 35],
        "BAJA CALIFORNIA": [45,20,35],
        "COLIMA": [35,35,30],
        "DURANGO": [40,35,25],
        "GUANAJUATO": [75,10,15],
        "GUERRERO": [30,35,35],
        "JALISCO": [55,20,25],
        "MICHOACAN": [45,25,30],
        "NAYARIT": [40,25,35],
        "SINALOA": [55,20,25],
        "SONORA": [65,15,20],
        "ZACATECAS":[60,25,15]
        }
    df_occ["Rutas"] = df_occ["Estado"].str.strip().map(rutas)

    df_occ["Plana_%"] = df_occ["Rutas"].str[0]
    #print(df_occ[["MODELO", "Estado", "Plana_%"]].head(10))
    df_occ["Plana_%"] = df_occ["Rutas"].str[0]
    df_occ["Pendiente_%"] = df_occ["Rutas"].str[1]
    df_occ["Curva_%"] = df_occ["Rutas"].str[2]
    
    
    def toneladas(row): 
        caja1 = str(row["Caja 1"]).upper()
        caja2 = str(row["Caja 2"]).upper()
        
        valida_caja1 = any(caja in caja1 for caja in ["CAJA_40_SECA", "CAJA_40_REFRIGERADA", "CAJA_53_SECA"])
        valida_caja2 = any(caja in caja2 for caja in ["CAJA_40_SECA", "CAJA_40_REFRIGERADA", "CAJA_53_SECA"])
        
        # 1. TORTON
        if row["BUSCARV"] in ["Torton", "Torton/R", "Torton/M"]:
            return row["Cap Utilizada Camion"] * 42.24
        
        # 2. TRACTOR (Full y Sencillo anidados)
        elif row["BUSCARV"] == "Tractor":
            # A. Si es Full (ambas cajas tienen algo)
            if valida_caja1 and valida_caja2:
                return row["Cap Utilizada Camion"] * 116.16
            
            # B. Si es Sencillo (una caja tiene algo y la otra no)
            elif (valida_caja1 and not valida_caja2) or (not valida_caja1 and valida_caja2):
                return row["Cap Utilizada Camion"] * 79.1
        
        # 3. LIGERA
        elif row["BUSCARV"] in ["LIGERA-RABON", "Ligera", "Ligera/R"]:
            return row["Cap Utilizada Camion"] * 2.5
        
        # 4. Si no es ninguna
        else:
            return "NULL"

    df_occ["volumen_m3"] = df_occ.apply(toneladas, axis=1) 


    def peso(row):
        if row["Cap Utilizada Camion"] <0.25:
            return "carga ligera"
        elif row["Cap Utilizada Camion"] >0.25 and row["Cap Utilizada Camion"] <0.5:
            return "carga media"
        elif row["Cap Utilizada Camion"] >0.5 and row["Cap Utilizada Camion"] <0.75:
            return "carga medio pesada"
        elif row["Cap Utilizada Camion"]>0.75:
            return "carga pesada"
        else:
            return "NULL"

    df_occ["clasificacion_peso"]= df_occ.apply(peso, axis=1)

    df_occ["HP"] = pd.to_numeric(df_occ["HP"], errors="coerce").fillna(0)
    df_occ["Torque"] = pd.to_numeric(df_occ["Torque"], errors="coerce").fillna(0)
    df_occ["Motor"] = pd.to_numeric(df_occ["Motor"], errors="coerce").fillna(0)
    df_occ["PBV"] = pd.to_numeric(df_occ["PBV"], errors="coerce").fillna(0)
    df_occ["volumen_m3"] = pd.to_numeric(df_occ["volumen_m3"], errors="coerce").fillna(0)

    df_occ["PBV_ton"] = df_occ["PBV"]/1000

    df_occ["esfuerzo_carga"] = (df_occ["volumen_m3"]/df_occ["PBV_ton"])*100
    #print(df_occ[["PBV", "Cap Utilizada Camion", "volumen_m3", "BUSCARV", "esfuerzo_carga"]].head(10))
    #----------------------------------------------------------------------

    df_costo = pd.read_excel('Libro10.xlsx')
    df_costo["Destino_mayus"] = df_costo["Destino"].str.strip().str.upper()
    def renombre(row):
        if row["Destino_mayus"] == "MICHOACÁN":
            return "MICHOACAN"
        else:
            return row["Destino_mayus"]
            
    df_costo["Destino_mayus"] = df_costo.apply(renombre, axis=1)

    df_costo["IMPORTE"] = df_costo["IMPORTE"].astype(str)
    df_costo["IMPORTE"] = df_costo["IMPORTE"].str.replace("$", "", regex =False).str.strip()
    df_costo["IMPORTE"] = df_costo["IMPORTE"].str.replace(".", "", regex=False)
    df_costo["IMPORTE"] = df_costo["IMPORTE"].str.replace(',', '.', regex=False)

    df_costo["IMPORTE"] = pd.to_numeric(df_costo["IMPORTE"], errors="coerce")
    #*
    michoacan = df_costo[df_costo["Destino_mayus"]== "MICHOACAN"]

    micho_torton = michoacan[michoacan["Clasificacion"]=="Torton"]
    #print(micho_torton[["Clasificacion", "Destino_mayus", "IMPORTE"]].info())
    #print(micho_torton["IMPORTE"].median())

    def aguascalientes(row):
        if row["Estado"] == "AGUASCALIENTES":
            if row["BUSCARV"] == "Torton/R" and row["costo_viaje"]==0:
                return 35516.30
            elif row["BUSCARV"] == "Tractor" and row["costo_viaje"]==0:
                return 16200.10
        return row["costo_viaje"]
    df_occ["costo_viaje"] = df_occ.apply(aguascalientes, axis=1)

    #michoacan, costo viaje torton 
    def michoacan(row):
        if row["Estado"] == "MICHOACAN":
            if row["BUSCARV"] in ["Torton", "Torton/R"] and row["costo_viaje"]==0:
                return 28655.58
        else:
            return row["costo_viaje"]

    df_occ["costo_viaje"] = df_occ.apply(michoacan, axis=1)

    #michoacan costo viaje tracto
    def mich_tracto(row):
        if row["Estado"] == "MICHOACAN" and row["BUSCARV"] == "Tractor":
            if row["costo_viaje"] ==0:
                return 108156.28
        else:
            return row["costo_viaje"]
        
    df_occ["costo_viaje"] = df_occ.apply(mich_tracto, axis=1)

    #sonora costo viaje trcato, solo hay costos de tracto
    def sonora_tracto(row):
        if row["Estado"] == "SONORA" and row["BUSCARV"] == "Tractor":
            if row["costo_viaje"] == 0:
                return 185780.44
        else:
            return row["costo_viaje"]
    df_occ["costo_viaje"] = df_occ.apply(sonora_tracto, axis=1)

    #culiacan sinaloa: trcto $138.237,96 , solo hay tarifa de tracto, luego checar los mochis y al final mazatlan
    def culiacan_tracto(row):
        if row["Destino_tarifa"] == "CULIACAN" and row["BUSCARV"] == "Tractor":
            if row["costo_viaje"] == 0:
                return 138237.96
        else:
            return row["costo_viaje"]
    df_occ["costo_viaje"] = df_occ.apply(culiacan_tracto, axis=1)

    #mochis
    mochis = df_costo[df_costo["Destino_mayus"]== "LOS MOCHIS"]
    mochis_torton = mochis[mochis["Clasificacion"]=="Torton"]
    #print(f"maximo: {mochis_torton["IMPORTE"].max()}")
    #print(f"minimo: {mochis_torton["IMPORTE"].min()}")
    #print(f"mediana: {mochis_torton["IMPORTE"].median()}")
    #print(f"tarifa y tipo unidad: {mochis_torton[["IMPORTE", "Clasificacion"]]}")

    #aplica funcion de logartimo
    def log_mochis(row):
        if (row["IMPORTE"]<0):
            return np.log(row["IMPORTE"])
        else:
            return np.log(row["IMPORTE"]+1)
        
    #aplica la funcion
    mochis_torton["IMPORTE"] = mochis_torton.apply(log_mochis, axis=1)
    #saca el promedio de la funcion logaritmica
    promedio = mochis_torton["IMPORTE"].mean()
    #saca el promedio real con funcion exponenecial
    promedio_real = np.exp(promedio)-1
    #print(promedio_real)

    #devuelve a la normalidad
    def antilog_mochis(row):
        if row["IMPORTE"] >= 0:
            return np.exp(row["IMPORTE"]) - 1
        else:
            return np.exp(row["IMPORTE"])
    #aplica la funcion para devolver a la normalidad
    mochis_torton["IMPORTE"] = mochis_torton.apply(antilog_mochis, axis=1)

    #aplica ahora para tracto a los mochis
    mochis_tracto = mochis[mochis["Clasificacion"] == "Tracto"]
    #print(f"maximo: {mochis_tracto["IMPORTE"].max()}")
    #print(f"minimo: {mochis_tracto["IMPORTE"].min()}")
    #print(f"mediana: {mochis_tracto["IMPORTE"].median()}")
    #print(f"promedio: {mochis_tracto["IMPORTE"].mean()}")
    #print(f"tarifa y tipo unidad: {mochis_tracto[["IMPORTE", "Clasificacion"]]}")

    #aplicamos la funcion de logaritmo que se habia hecho para mochis_tracto
    mochis_tracto["IMPORTE"] =  mochis_tracto.apply(log_mochis, axis=1)

    #sacamos el promedio que se obtuvo:
    promedio_m_tracto = mochis_tracto["IMPORTE"].mean()

    #sacamos el promedio real usando antilogaritmico a mochis tracto
    promedio_real_m_tracto = np.exp(promedio_m_tracto) - 1
    mediana_tractor = mochis_tracto["IMPORTE"].median()
    #print(promedio_real_m_tracto)
    #print(mediana_tractor)
    #print(mochis_tracto["IMPORTE"].mean())

    #regresa a la normalidad 
    mochis_tracto["IMPORTE"] = mochis_tracto.apply(antilog_mochis, axis=1)
    #print(f"tarifa y tipo unidad: {mochis_tracto[["IMPORTE", "Clasificacion"]]}")


    #para mochis torton es 147045.86
    def mochis_torton(row):
        # 1. Evaluamos si es Los Mochis
        if row["Destino_tarifa"] == "LOS MOCHIS":
            
            # 2. Si es Torton y su costo es 0, asignamos la tarifa
            if row["BUSCARV"]in ["Torton", "Torton/R"] and row["costo_viaje"] == 0:
                return 147045.86
                
            # 3. Si es Tractor y su costo es 0, asignamos la otra tarifa
            elif row["BUSCARV"] == "Tractor" and row["costo_viaje"] == 0:
                return 131315.59

        # 4. EL SALVADOR: Si no es Los Mochis, o si ya tenía un costo, 
        # devolvemos su costo original. (Esto va afuera de todos los if)
        return row["costo_viaje"]

    df_occ["costo_viaje"] = df_occ.apply(mochis_torton, axis=1)


    #mazatlan 
    mazatlan = df_costo[df_costo["Destino_mayus"]== "MAZATLAN"]

    mazatlan_torton = mazatlan[mazatlan["Clasificacion"] == "Torton"]
    #print(mazatlan_torton["IMPORTE"].max())
    #print(mazatlan_torton["IMPORTE"].min())
    #print(mazatlan_torton["IMPORTE"].mean())
    #print(mazatlan_torton["IMPORTE"].median())

    #mazatlan tractor
    mazatlan_tracto = mazatlan[mazatlan["Clasificacion"] == "Tracto"]
    #print(mazatlan_tracto["IMPORTE"].max())
    #print(mazatlan_tracto["IMPORTE"].min())
    #print(mazatlan_tracto["IMPORTE"].mean())
    #print(mazatlan_tracto["IMPORTE"].median())

    #para mazatlan tracto si aplicamos funcioj log y exp, hay datos atipicos
    mazatlan_tracto["IMPORTE"] = mazatlan_tracto.apply(log_mochis, axis=1)

    promedio_mazatlan_tracto = mazatlan_tracto["IMPORTE"].mean()

    promedio_real_mazatlan = np.exp(promedio_mazatlan_tracto)- 1
    #print(promedio_real_mazatlan)

    #regresa a la normalidad
    mazatlan_tracto["IMPORTE"] = mazatlan_tracto.apply(antilog_mochis, axis=1)
    #para mazatlan tracto son 86527.72, para mazatlan torton son 76237.56
    def mazatlan(row):
        if row["Destino_tarifa"] == "MAZATLAN":
            if row["BUSCARV"] == "Tractor" and row["costo_viaje"] == 0:
                return 85627.72
            elif row["BUSCARV"] in ["Torton", "Torton/R"] and row["costo_viaje"] == 0:
                return 76237.56
        return row["costo_viaje"]
    df_occ["costo_viaje"] = df_occ.apply(mazatlan, axis=1)

    viajes = df_occ[df_occ["costo_viaje"]==0]

    viajes_0 = viajes[["costo_viaje", "BUSCARV", "Destino_tarifa"]]
    #print(viajes_0.value_counts())

    #tra = df_occ[df_occ["BUSCARV"]== "Tractor"]
    #tor = df_occ[df_occ["BUSCARV"]=="Torton"]
    #------------------------------------------------------------------------------

    df_costo_personal = pd.read_csv('PAGO_OPERADOR.csv')
    df_costo_personal.head()

    #print(df_costo_personal.info())

    df_costo_personal["INICIO"] = pd.to_datetime(df_costo_personal["INICIO"], format = "%d/%m/%Y")
    df_costo_personal = df_costo_personal[df_costo_personal["INICIO"]>= "2026-01-01"]

    #Limpiamos columna de economico tracto 
    #df_costo_personal["ECONOMICO_TRACTO"] = df_costo_personal["ECONOMICO_TRACTO"].fillna(0)
    #df_costo_personal["ECONOMICO_TORTON"] = df_costo_personal["ECONOMICO_TORTON"].fillna(0)
    #El ".str.plit('.').str[1] hace que corte hasta el '.', en MASTER.7476, como ejemplo"
    df_costo_personal["ECONOMICO_TRACTO"] = df_costo_personal["ECONOMICO_TRACTO"].str.split('.').str[1]

    #Hacemos una funcion para que si en ECONOMICO_TRACTO  y ECONOMICO_TORTON estan llenos, nos quedamos con el numero de 
    #ECONOMICO_TRACTO
    def economico(row):
        torton = pd.notna(row["ECONOMICO_TORTON"])  and  row["ECONOMICO_TORTON"] != ""
        tracto = pd.notna(row["ECONOMICO_TRACTO"])  and  row["ECONOMICO_TRACTO"] != ""
        if torton and tracto:
            return row["ECONOMICO_TRACTO"]
        else:
            return row["ECONOMICO_TORTON"]

    df_costo_personal["ECONOMICO_TORTON_TRACTO"] = df_costo_personal.apply(economico, axis=1)

    # 1. Cortamos por la "/" y tomamos la segunda parte ("TOCCIDENTE.2830048")
    # 2. Cortamos por el "." y tomamos la primera parte ("TOCCIDENTE")
    df_costo_personal['SHIPMENT_GID'] = df_costo_personal['SHIPMENT_GID'].str.split('/').str[1].str.split('.').str[0]

    #Filtramos por occidente
    df_costo_personal = df_costo_personal[df_costo_personal["SHIPMENT_GID"]=="TOCCIDENTE"]

    #Hacemos una funcion para agrupar el pago por km. Lo agrupamos por economico y fecha el pago
    df_costo_personal["pago_operador_por_dia"] = df_costo_personal.groupby(["ECONOMICO_TORTON_TRACTO", "INICIO"])["COST"].transform("sum")
        

    suma = df_costo_personal.groupby(["ECONOMICO_TORTON_TRACTO", "INICIO"])["COST"].sum()

    #-----------------------------------------------------------------------
    df_arrendamiento = pd.read_excel('Arrendamiento_TRATE SEPTIMEBRE 2026.xlsx', sheet_name = "Banorte ")
    df_arrendamiento = df_arrendamiento.iloc[185:]
    #filtrar arrendamiento por A, pero primero renobrar columnas
    df_arrendamiento = df_arrendamiento.rename(columns={"Unnamed: 0": "orden", "Unnamed: 1":"Estado", "Unnamed: 2":"status",
                                                         "Unnamed: 3":"num_economico", "Unnamed: 4":"placa", "Unnamed: 5":"empresa",
                                                         "Unnamed: 6":"año_de_arrendamiento", "Unnamed: 7":"tipo_unidad", "Unnamed: 8":"no_serie_vin",
                                                         "Unnamed: 9": "marca", "Unnamed: 10":"arrendada-propia", "Unnamed: 11":"num_anexo",
                                                         "Unnamed: 12": "moi", "Unnamed: 13": "ponderado", "Unnamed: 14":"renta_unidad",
                                                         "Unnamed: 15":"toc", "Unnamed: 17": "descripcion", "Unnamed: 18":"ct", "Unnamed: 19":"ubicacion_2026", 
                                                         "Unnamed: 20":"dimension_2026", "Unnamed: 21":"ubicacion_2026", "Unnamed: 22":"dimension_2025"})
    df_arrendamiento = df_arrendamiento.shift(-2)
    df_arrendmiento_a = df_arrendamiento.copy()
    df_arrendamiento_a = df_arrendamiento[df_arrendamiento["status"]=="A"]

    #agregamos el costo de arrendamiento de la unidad al df_occ con su respectivo numero economico
    renta_unidad = df_arrendamiento_a.set_index("num_economico")["renta_unidad"].to_dict()
    df_occ["costo_renta_unidad"] = df_occ["ECONOMICO"].map(renta_unidad)

    #print(df_occ.columns.to_list())
    #se ingresan features numericas y catgoricas, usando one hot para las categricas
  



    df_occ["lts_diesel"] = df_occ["Combustible INTERNO"]/26.99
    df_occ["lts_diesel"] = df_occ["lts_diesel"].fillna(0)
    df_occ = df_occ.rename(columns={"Combustible INTERNO": "costo_combustible_interno"})

    #print(df_occ[["costo_viaje", "costo_renta_unidad", "Pago Chofer", "Pago Ayudante", "costo_combustible_interno"]].info())


    def renta(row):
        if round(row["costo_renta_unidad"], 2) == 3164.27:
            return 25176.80
        else:
            return row["costo_renta_unidad"]
    df_occ["costo_renta_unidad"] = df_occ.apply(renta, axis=1)


    
    # --- FEATURES Y ENTRENAMIENTO ---
    df_occ["costo_combustible_interno"] = pd.to_numeric(df_occ["costo_combustible_interno"], errors="coerce").fillna(0)
    df_occ["costo_total"] = df_occ["costo_viaje"] + df_occ["costo_renta_unidad"] + df_occ["Pago Chofer"] + df_occ["Pago Ayudante"] + df_occ["costo_combustible_interno"]
    df_occ["costo_total"] = df_occ["costo_total"].fillna(0)
    
    features = ["Estado", "BUSCARV", "MODELO", "Min Viaje", "Rendimiento", "HP","Torque", "Motor", "PBV", "volumen_m3","costo_viaje",
                "Plana_%", "Pendiente_%", "Curva_%", "clasificacion_peso", "Cap Utilizada Camion","Pago Chofer", "Pago Ayudante", "costo_renta_unidad"]
    
    x = df_occ[features]
    x = pd.get_dummies(x, columns=["Estado", "BUSCARV", "MODELO", "clasificacion_peso"])
    y = df_occ["costo_total"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state = 42)

    modelo = XGBRegressor(n_estimators=100, max_depth=10, min_child_weight=5, gamma=2, random_state=42)
    modelo.fit(x_train, y_train)
    
    
    #se enseña el modelo con .fit y luego se predice con .predict, solo usar x_test en .predict
    modelo_fit_regresion = modelo.fit(x_train, y_train)
    y_pred = modelo_fit_regresion.predict(x_test)

    error_prom = mean_absolute_error(y_test, y_pred)
    aciertos = r2_score(y_test, y_pred)

    #print(f"El error promedio del error es: {error_prom}")
    #print(f"El numero de ciertos es: {aciertos}")

    viaje_encoded =x.reindex(columns = x_train.columns, fill_value=0)

    df_occ["costo_predichos"] = modelo_fit_regresion.predict(viaje_encoded)


    # 1. Calculamos el promedio agrupando por las 3 variables
    promedios_estrictos = df_occ.groupby(["Estado", "MODELO"])["costo_predichos"].mean().to_dict()

    # 2. Función de veredicto
    def veredicto_estricto(row):
        #  FILTRO DE SEGURIDAD: Si el costo es 1 o menor, no lo evaluamos
        if row["costo_predichos"] <= 1:
            return "⚪ Sin datos / Inválido"
            
        llave = (row["Estado"], row["MODELO"])
        
        # Buscamos el promedio de ese modelo específico en esa ruta
        if llave in promedios_estrictos:
            promedio = promedios_estrictos[llave]
        else:
            # Si el modelo no ha ido a esa ruta, usamos el promedio general de la ruta
            promedio_general = df_occ[(df_occ["Estado"] == row["Estado"]) & (df_occ["clasificacion_peso"] == row["clasificacion_peso"])]["costo_predichos"].mean()
            promedio = promedio_general

        # Evaluamos el semáforo normal
        if row["costo_predichos"] <= (promedio * 0.90):
            return "🟢 óptimo"
        elif row["costo_predichos"] > (promedio * 1.10):
            return "🔴 no viable"
        else:
            return "🟡 viable"

    # 3. Aplicamos
    df_occ["veredicto"] = df_occ.apply(veredicto_estricto, axis=1)
    
    # Devolvemos el DataFrame y el modelo entrenado
    return df_occ, modelo, x_train.columns


# 2. EJECUTAMOS LA FUNCIÓN
df_occ, modelo, columnas_entrenamiento = procesar_todo()

# 3. DEFINIMOS FEATURES AFUERA PARA LA INTERFAZ
features2 = ["Estado", "BUSCARV", "MODELO", "Min Viaje", "Rendimiento", "HP", "Torque", "Motor", "PBV", "volumen_m3",
             "Plana_%", "Pendiente_%", "Curva_%", "clasificacion_peso", "Cap Utilizada Camion", "Pago Chofer", "Pago Ayudante", "costo_renta_unidad"]

# ========================================================
# 4. PÁGINA WEB (INTERFAZ)
# ========================================================
st.title("Simulador de Flota - Occidente")
st.write("Selecciona una ruta y un modelo para ver su costo estimado y su veredicto.")

# Menús para el usuario
estado = st.selectbox("Elige el Estado:", df_occ["Estado"].dropna().unique())
modelo_elegido = st.multiselect("Elige los Modelos:", df_occ["MODELO"].dropna().unique())

# Filtramos el DataFrame original (que YA tiene la columna 'costo_predichos' calculada)
df_filtrado = df_occ[(df_occ["Estado"] == estado) & (df_occ["MODELO"].isin(modelo_elegido))].copy()

if len(df_filtrado) > 0:
    # Mostrar la tabla en la web
    st.subheader("Resultados de la Simulación")
    
    # Seleccionamos las columnas que queremos mostrar al usuario
    columnas_mostrar = ["MODELO", "costo_total", "costo_predichos", "veredicto"]
    st.dataframe(df_filtrado[columnas_mostrar], use_container_width=True)

    # 1. Importa Plotly al inicio de tu app.py (junto a tus otros imports)


    # 2. Reemplaza tus 3 líneas del gráfico por esto:
    st.subheader("Comparativa de Costos Promedio")
    grafico_data = df_filtrado.groupby("MODELO")["costo_predichos"].mean().reset_index()

    # 3. Crear el gráfico con Plotly
    fig = px.bar(grafico_data, 
             x="MODELO", 
             y="costo_predichos",
             text_auto='.2s', # Muestra el número arriba de la barra
             color="MODELO",  # Pone un color distinto a cada modelo
             title="Costo Promedio por Modelo")

    # 4. AQUÍ ESTÁ LA MAGIA: Girar los textos 45 grados
    fig.update_xaxes(tickangle=45)

    # 5. Mostrarlo en Streamlit
    st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("No hay datos para esta combinación de Estado y Modelo.")
