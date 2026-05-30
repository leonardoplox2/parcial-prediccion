import pandas as pd
fn='data/peru_dengue.csv'
df=pd.read_csv(fn, sep=';', low_memory=False)
cols=[c.strip().lower() for c in df.columns]
col_map={c.strip().lower():c for c in df.columns}
print('headers:', df.columns.tolist())
print('cols(lower):', cols)

def find_col(cols, keywords):
    for k in keywords:
        for c in cols:
            if k in c:
                return c
    return None

for name,keys in [('edad',['edad','age']),('sexo',['sexo','sex']),('dept',['departamento','department','region']),('week',['semana','week','sem_epi','semana_epi']),('year',['ano','año','year'])]:
    lc=find_col(cols,keys)
    print(name,lc,'->',col_map.get(lc))
print('target candidates check:')
for cand in ["diagnostico","diagnóstico","tipo_diagnostico","resultado","clasificacion","descripcion","enfermedad"]:
    print(cand, 'in cols?', cand in cols, 'mapped->', col_map.get(cand))

# print sample values
print('\nSample enfermad/diagnostic values:')
print(df['enfermedad'].astype(str).str.lower().unique()[:10])
print(df['diagnostic'].astype(str).str.lower().unique()[:10])
