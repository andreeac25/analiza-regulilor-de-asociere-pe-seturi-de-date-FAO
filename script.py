import pandas as pd

# 1. Încărcarea datelor FAO
file_path = 'consumption_user.csv'  # verifică să fie numele exact al fișierului tău
df = pd.read_csv(file_path, low_memory=False)

# 2. Păstrăm doar coloanele necesare
col_id = 'SUBJECT'
col_day = 'SURVEY_DAY'
col_food = 'INGREDIENT_ENG'

# Verificare rapidă că există coloanele
print("Dimensiune inițială:", df.shape)
df_clean = df.dropna(subset=[col_id, col_day, col_food]).copy()

# 3. Curățăm numele ingredientelor pentru Weka (fără virgule, ghilimele sau apostrofuri)
df_clean[col_food] = (
    df_clean[col_food]
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace(r'[^a-zA-Z0-9]+', '_', regex=True)
    .str.strip('_')
)

# Eliminăm eventualele string-uri goale rămase după curățare
df_clean = df_clean[df_clean[col_food] != '']

# 4. Definim tranzacția = o persoană într-o anumită zi
df_clean['TRANSACTION_ID'] = (
    df_clean[col_id].astype(str) + "_" + df_clean[col_day].astype(str)
)

# 5. Construim matricea binară (One-Hot / Coș alimentar)
basket = pd.crosstab(df_clean['TRANSACTION_ID'], df_clean[col_food])
basket = (basket > 0).astype(int)

# 6. Filtrare: păstrăm doar ingredientele care apar în cel puțin 2% din zile (poți ajusta la 0.01 sau 0.05)
min_support_filter = 0.02
min_freq = int(min_support_filter * len(basket))
basket_filtered = basket.loc[:, basket.sum() >= min_freq]

print(f"Total tranzacții (persoană-zi): {len(basket_filtered)}")
print(f"Total ingrediente unice înainte de filtrare: {basket.shape[1]}")
print(f"Total ingrediente păstrate (>= {min_support_filter*100:.0f}%): {basket_filtered.shape[1]}")
print("\nTop 10 cele mai consumate ingrediente:")
print(basket_filtered.sum().sort_values(ascending=False).head(10))

# 7. Export în format ARFF sparse {t} și ? (stil supermarket.arff pentru Weka)
def save_arff_sparse_tq(df_bin, filename, relation_name="fao_ingredients"):
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(f"@RELATION {relation_name}\n\n")
        for col in df_bin.columns:
            f.write(f"@ATTRIBUTE {col} {{t}}\n")
        f.write("\n@DATA\n")
        for row in df_bin.itertuples(index=False, name=None):
            formatted_row = ["t" if val == 1 else "?" for val in row]
            f.write(",".join(formatted_row) + "\n")

output_file = 'fao_weka_ingredients.arff'
save_arff_sparse_tq(basket_filtered, output_file)
print(f"\nGata! Fișierul '{output_file}' a fost creat pentru Weka.")
