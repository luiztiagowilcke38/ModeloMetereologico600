
import numpy as np
import sys
import os

# Adicionar diretório pai ao path para importar core
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.constantes import LATITUDE_MIN, LATITUDE_MAX, LONGITUDE_MIN, LONGITUDE_MAX

class GeoProcessador:
    @staticmethod
    def filtrar_por_regiao(df, lat_min=LATITUDE_MIN, lat_max=LATITUDE_MAX, lon_min=LONGITUDE_MIN, lon_max=LONGITUDE_MAX):
        """Filtrar dataframe por caixa delimitadora geográfica."""
        mascara = (df['latitude'] >= lat_min) & (df['latitude'] <= lat_max) & \
                  (df['longitude'] >= lon_min) & (df['longitude'] <= lon_max)
        return df[mascara]

    @staticmethod
    def adicionar_rotulos_regiao(df):
        """Adicionar rótulos de região baseados em coordenadas (Simplificação)."""
        # Lógica Norte/Sul/Leste/Oeste específica para o centro aproximado do Paraná
        lat_centro = (LATITUDE_MIN + LATITUDE_MAX) / 2
        lon_centro = (LONGITUDE_MIN + LONGITUDE_MAX) / 2
        
        condicoes = [
            (df['latitude'] > lat_centro) & (df['longitude'] > lon_centro),
            (df['latitude'] > lat_centro) & (df['longitude'] <= lon_centro),
            (df['latitude'] <= lat_centro) & (df['longitude'] > lon_centro),
            (df['latitude'] <= lat_centro) & (df['longitude'] <= lon_centro)
        ]
        escolhas = ['NE', 'NO', 'SE', 'SO']
        
        df['regiao'] = np.select(condicoes, escolhas, default='Desconhecido')
        return df
