import os

# Pobiera ścieżkę do folderu, w którym znajduje się config.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, "predictions"), exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, "plots"), exist_ok=True)


# DANE WEJŚCIOWE

RECOMBINED_FASTA = os.path.join(DATA_DIR, "recombined.fasta")
BACKGROUND_FASTA = os.path.join(DATA_DIR, "background_2000bp_no_overlap.fa")
METHYL_BED = os.path.join(DATA_DIR, "hmm_refined_meth_segments.bed")
GENES_BED = os.path.join(DATA_DIR, "genes.bed")
VCF_FILE = os.path.join(DATA_DIR, "clair3_phased_only.vcf")
GFF_TE = os.path.join(DATA_DIR, "Updated_RepeatMasker_Darmor10.gff")


INPUT_FASTA_DIR = os.path.join(DATA_DIR, "input_fasta_to_predict")


# ZAPISYWANE MODELE I CECHY

MODEL_PATH = os.path.join(MODELS_DIR, "rf_model_fast.joblib")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler_fast.joblib")
FEATURES_PATH = os.path.join(MODELS_DIR, "feature_list_fast.json")


# WYNIKI PREDYKCJI (Output z 02_predict, Input dla 03_visualize)

PREDICTIONS_DIR = os.path.join(RESULTS_DIR, "predictions")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
REAL_CROSSOVERS_BED = os.path.join(DATA_DIR, "crossovers.bed")


# PARAMETRY GLOBALNE UCZENIA I ANALIZY
N_JOBS = -1
RANDOM_STATE = 42
MAX_RECORDS = None
THRESHOLDS = [0.70, 0.80, 0.90]
BIN_SIZE = 500_000
MAX_GAP = 10000