import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# =========================
# CONFIGURAÇÕES
# =========================
N_SAMPLES = 5000
N_FEATURES = 20
TEST_SIZE = 0.2
RANDOM_STATE = 42

TRAIN_PATH = "train.pkl"
TEST_PATH = "test.pkl"

# =========================
# GERAÇÃO DO DATASET
# =========================
X, y = make_classification(
    n_samples=N_SAMPLES,
    n_features=N_FEATURES,
    n_informative=int(N_FEATURES * 0.6),
    n_redundant=0,
    n_classes=2,
    random_state=RANDOM_STATE,
)

# Converte para DataFrame
columns = [f"feature_{i}" for i in range(N_FEATURES)]
df = pd.DataFrame(X, columns=columns)
df["label"] = y

# =========================
# SPLIT TRAIN / TEST
# =========================
df_train, df_test = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df["label"]
)

# =========================
# SALVAR PICKLE
# =========================
df_train.to_pickle(TRAIN_PATH)
df_test.to_pickle(TEST_PATH)

print("Arquivos gerados com sucesso:")
print(f" - {TRAIN_PATH} ({len(df_train)} linhas)")
print(f" - {TEST_PATH} ({len(df_test)} linhas)")