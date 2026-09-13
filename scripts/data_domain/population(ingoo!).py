import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf

file_gender = '행정구역_시군구별__성별_인구수_1525.csv'
file_house = '행정구역_시군구별__주민등록세대수_1525.csv'
file_old = '인구총조사_고령인구비율_시도_시_군_구__15-25.csv'

df_gender = pd.read_csv(file_gender, encoding='utf-8-sig')
df_household = pd.read_csv(file_house, encoding='utf-8-sig')
df_old = pd.read_csv(file_old, encoding='cp949')

#고령인구비율에서 전체인구수만 빼냄.. 고령인구필요없는거 맞겟지..?
row_old = df_old.iloc[0]
col_names = df_old.columns
valid_indices = [0,1]
year_mapping = {'행정구역별(1)': '시도', '행정구역별(2)':'시군구'}

for i in range(2, len(col_names)):
    if '전체인구' in str(row_old.iloc[i]):
        year = col_names[i].split('.')[0]
        valid_indices.append(i)
        year_mapping[col_names[i]] = f"{year}_전체인구"

df_old_filtered = df_old.iloc[1:, valid_indices].copy()
df_old_filtered.rename(columns=year_mapping, inplace=True)
df_old_filtered['지역명'] = df_old_filtered['시도'].str.strip() + ' ' + df_old_filtered['시군구'].str.strip()
                                         
# 성별
row_gender = df_gender.iloc[0]