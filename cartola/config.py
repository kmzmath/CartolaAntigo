import os

# =============================================================================
# CAMINHOS PADRÃO
# =============================================================================

def get_default_paths(base_dir: str = None):
    """Retorna caminhos padrão para os arquivos."""
    if base_dir is None:
        base_dir = os.getcwd()
    return {
        "csv": os.path.join(base_dir, "player_games_with_odds.csv"),
        "odds": os.path.join(base_dir, "OddsCasas.txt"),
        "output": os.path.join(base_dir, "cartola_predictions.xlsx"),
        "models": os.path.join(base_dir, "cartola_models.pkl"),
        "logs_dir": os.path.join(base_dir, "logs"),
    }


# =============================================================================
# COLUNAS ESPERADAS NO CSV
# =============================================================================

REQUIRED_CSV_COLUMNS = [
    "rodada_id", "atleta_id", "pontuacao", "entrou_em_campo", "scout_json",
    "posicao_id", "clube_id", "opponent_id", "is_home",
    "p_team_win", "p_draw", "p_team_lose",
]


# =============================================================================
# MAPEAMENTOS
# =============================================================================

STATUS_ORD = {"Provável": 0, "Dúvida": 1}

POSICOES = {1: "GOL", 2: "LAT", 3: "ZAG", 4: "MEI", 5: "ATA", 6: "TEC"}

SHEET_BY_POS = {
    1: "Goleiros",
    2: "Laterais",
    3: "Zagueiros",
    4: "Meias",
    5: "Atacantes",
    6: "Tecnicos"
}


# =============================================================================
# SCOUTS
# =============================================================================

ALL_SCOUTS = [
    "G", "A", "FT", "FD", "FF", "FS", "PS", "I", "SG", "DP", "DE", "DS",
    "FC", "CA", "CV", "GC", "GS", "PC"
]

POSITIVE_SCOUTS = ["G", "A", "FT", "FD", "FF", "FS", "PS", "SG", "DP", "DE", "DS"]
NEGATIVE_SCOUTS = ["I", "FC", "CA", "CV", "GC", "GS", "PC"]


# =============================================================================
# HIPERPARÂMETROS DE TREINO
# =============================================================================

RANDOM_SEED = 42
MIN_GAMES = 3

# Backtest
BACKTEST_RODADAS = 19
TOP_K_VALUES = [5, 10, 15, 20, 30]

# Calibração Conformal (CQR) para intervalo p10-p90 -> alpha = 0.20 (80% coverage)
CALIB_ROUNDS = 6
CONFORMAL_ALPHA = 0.20

# Time decay
HALF_LIFE_ROUNDS = 35

# Optuna + Early stopping
OPTUNA_TRIALS = 500
EARLY_STOPPING_ROUNDS = 100
MAX_ESTIMATORS_TUNE = 70000

# Ensemble
ENSEMBLE_SEEDS = [42, 52, 62, 72, 82, 92, 102, 112, 122]


# =============================================================================
# POISSON
# =============================================================================

POISSON_MAX_GOALS = 10
