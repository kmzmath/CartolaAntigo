from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict

import numpy as np
import pandas as pd

from training_logger import LOGGER

from .config import ALL_SCOUTS, MIN_GAMES
from .io import safe_int, parse_bool, MatchOdds


class TemporalFeatureEngineer:
    """
    Feature engineering temporal sem vazamento de dados.
    Todas as features são calculadas com base em dados
    disponíveis ANTES da rodada de previsão.
    """
    
    def __init__(self, df: pd.DataFrame):
        self.df = df[df["entrou_em_campo"] == True].copy()
        self.df["rodada_id"] = self.df["rodada_id"].apply(safe_int)
        self.df["atleta_id"] = self.df["atleta_id"].apply(safe_int)

        if "opponent_id" not in self.df.columns:
            raise ValueError("Histórico precisa de opponent_id.")

        self.df["opponent_id"] = self.df["opponent_id"].apply(safe_int)
        self.df["posicao_id"] = self.df["posicao_id"].apply(safe_int)
        self.df["clube_id"] = self.df["clube_id"].apply(safe_int)
        self.df["is_home"] = self.df["is_home"].apply(parse_bool)

        self.max_round = int(self.df["rodada_id"].max())
        self._build_temporal_tables()

        self._player_cache: Dict[Tuple[int, int], Optional[Dict[str, float]]] = {}
        self._scout_cache: Dict[Tuple[int, int], Dict[str, float]] = {}

    def _build_temporal_tables(self):
        LOGGER.debug("Construindo tabelas temporais (sem vazamento + as-of)...")

        pos_opp_round = (
            self.df.groupby(["posicao_id", "opponent_id", "rodada_id"], dropna=True)["pontuacao"]
            .mean()
            .reset_index()
            .sort_values(["posicao_id", "opponent_id", "rodada_id"])
        )

        pos_opp_round["pos_opp_mean_asof"] = (
            pos_opp_round.groupby(["posicao_id", "opponent_id"])["pontuacao"]
            .transform(lambda s: s.expanding().mean().shift(1))
        )

        pos_round = (
            self.df.groupby(["posicao_id", "rodada_id"], dropna=True)["pontuacao"]
            .mean()
            .reset_index()
            .sort_values(["posicao_id", "rodada_id"])
        )
        pos_round["pos_mean_asof"] = (
            pos_round.groupby("posicao_id")["pontuacao"]
            .transform(lambda s: s.expanding().mean().shift(1))
        )

        self.pos_opp_series: Dict[Tuple[int, int], pd.Series] = {}
        for (pos_id, opp_id), g in pos_opp_round.groupby(["posicao_id", "opponent_id"]):
            s = pd.Series(g["pos_opp_mean_asof"].values, index=g["rodada_id"].values).sort_index()
            s = s.reindex(range(1, self.max_round + 2), method="ffill")
            self.pos_opp_series[(int(pos_id), int(opp_id))] = s

        self.pos_series: Dict[int, pd.Series] = {}
        for pos_id, g in pos_round.groupby("posicao_id"):
            s = pd.Series(g["pos_mean_asof"].values, index=g["rodada_id"].values).sort_index()
            s = s.reindex(range(1, self.max_round + 2), method="ffill")
            self.pos_series[int(pos_id)] = s

        team_round = (
            self.df.groupby(["clube_id", "rodada_id"], dropna=True)["pontuacao"]
            .mean()
            .reset_index()
            .sort_values(["clube_id", "rodada_id"])
        )
        team_round["team_mean_asof"] = (
            team_round.groupby("clube_id")["pontuacao"]
            .transform(lambda s: s.expanding().mean().shift(1))
        )
        self.team_series: Dict[int, pd.Series] = {}
        for club_id, g in team_round.groupby("clube_id"):
            s = pd.Series(g["team_mean_asof"].values, index=g["rodada_id"].values).sort_index()
            s = s.reindex(range(1, self.max_round + 2), method="ffill")
            self.team_series[int(club_id)] = s

        opp_round_scout_sum = defaultdict(lambda: defaultdict(float))
        opp_round_scout_cnt = defaultdict(lambda: defaultdict(int))

        for _, row in self.df.iterrows():
            opp = safe_int(row["opponent_id"])
            rd = safe_int(row["rodada_id"])
            if opp is None or rd is None:
                continue
            scouts = row.get("scout_dict", {}) or {}
            for sc, v in scouts.items():
                if sc not in ALL_SCOUTS:
                    continue
                try:
                    fv = float(v)
                except Exception:
                    continue
                opp_round_scout_sum[(opp, rd)][sc] += fv
                opp_round_scout_cnt[(opp, rd)][sc] += 1

        opp_scout_series: Dict[Tuple[int, str], pd.Series] = {}

        opp_to_rounds = defaultdict(set)
        for (opp, rd) in opp_round_scout_sum.keys():
            opp_to_rounds[opp].add(rd)

        for opp, rounds in opp_to_rounds.items():
            rounds_sorted = sorted(rounds)
            per_scout_round_mean = {sc: {} for sc in ALL_SCOUTS}
            for rd in rounds_sorted:
                sums = opp_round_scout_sum[(opp, rd)]
                cnts = opp_round_scout_cnt[(opp, rd)]
                for sc in ALL_SCOUTS:
                    if cnts.get(sc, 0) > 0:
                        per_scout_round_mean[sc][rd] = sums[sc] / cnts[sc]

            for sc in ALL_SCOUTS:
                if not per_scout_round_mean[sc]:
                    s = pd.Series(dtype=float)
                else:
                    rr = sorted(per_scout_round_mean[sc].keys())
                    vals = [per_scout_round_mean[sc][r] for r in rr]
                    raw = pd.Series(vals, index=rr).sort_index()
                    asof = raw.expanding().mean().shift(1)
                    s = asof

                s = s.reindex(range(1, self.max_round + 2), method="ffill")
                opp_scout_series[(int(opp), sc)] = s

        self.opp_scout_series = opp_scout_series

        LOGGER.debug("   ✓ Tabelas temporais prontas")

    def _get_pos_vs_opp_mean_asof(self, posicao_id: int, opponent_id: int, rodada_id: int) -> float:
        s = self.pos_opp_series.get((posicao_id, opponent_id))
        if s is not None and rodada_id in s.index and pd.notna(s.loc[rodada_id]):
            return float(s.loc[rodada_id])
        return self._get_pos_mean_asof(posicao_id, rodada_id)

    def _get_pos_mean_asof(self, posicao_id: int, rodada_id: int) -> float:
        s = self.pos_series.get(posicao_id)
        if s is not None and rodada_id in s.index and pd.notna(s.loc[rodada_id]):
            return float(s.loc[rodada_id])
        return 3.0

    def _get_team_mean_asof(self, clube_id: int, rodada_id: int) -> float:
        s = self.team_series.get(clube_id)
        if s is not None and rodada_id in s.index and pd.notna(s.loc[rodada_id]):
            return float(s.loc[rodada_id])
        return 0.0

    def _get_opp_concedes_scout_asof(self, opponent_id: int, scout: str, rodada_id: int) -> float:
        s = self.opp_scout_series.get((opponent_id, scout))
        if s is not None and rodada_id in s.index and pd.notna(s.loc[rodada_id]):
            return float(s.loc[rodada_id])
        return 0.0

    def get_player_features(self, atleta_id: int, rodada_id: int) -> Optional[Dict[str, float]]:
        key = (atleta_id, rodada_id)
        if key in self._player_cache:
            return self._player_cache[key]

        hist = self.df[(self.df["atleta_id"] == atleta_id) & (self.df["rodada_id"] < rodada_id)]
        if len(hist) < MIN_GAMES:
            self._player_cache[key] = None
            return None

        pts = hist["pontuacao"].values.astype(float)
        f: Dict[str, float] = {}

        f["player_games"] = float(len(pts))
        f["player_mean"] = float(np.mean(pts))
        f["player_std"] = float(np.std(pts)) if len(pts) > 1 else 0.0
        f["player_median"] = float(np.median(pts))
        f["player_max"] = float(np.max(pts))
        f["player_min"] = float(np.min(pts))
        f["player_cv"] = float(f["player_std"] / (abs(f["player_mean"]) + 0.01))

        for n in [3, 5, 10]:
            last_n = pts[-n:] if len(pts) >= n else pts
            f[f"player_last{n}_mean"] = float(np.mean(last_n))
            f[f"player_last{n}_std"] = float(np.std(last_n)) if len(last_n) > 1 else 0.0

        f["player_last_score"] = float(pts[-1])

        if len(pts) >= 3:
            x = np.arange(min(len(pts), 10))
            y = pts[-len(x):]
            f["player_trend"] = float(np.polyfit(x, y, 1)[0])
        else:
            f["player_trend"] = 0.0

        mean_pts = float(np.mean(pts))

        pos_streak = 0
        for p in reversed(pts):
            if p > mean_pts:
                pos_streak += 1
            else:
                break
        neg_streak = 0
        for p in reversed(pts):
            if p < mean_pts:
                neg_streak += 1
            else:
                break
        f["player_pos_streak"] = float(pos_streak)
        f["player_neg_streak"] = float(neg_streak)

        f["player_form"] = float(f["player_last5_mean"] - f["player_mean"])

        home = hist[hist["is_home"] == True]["pontuacao"].values.astype(float)
        away = hist[hist["is_home"] == False]["pontuacao"].values.astype(float)
        f["player_home_avg"] = float(np.mean(home)) if len(home) > 0 else float(f["player_mean"])
        f["player_away_avg"] = float(np.mean(away)) if len(away) > 0 else float(f["player_mean"])
        f["player_home_advantage"] = float(f["player_home_avg"] - f["player_away_avg"])

        self._player_cache[key] = f
        return f

    def get_scout_features(self, atleta_id: int, rodada_id: int) -> Dict[str, float]:
        from .config import POSITIVE_SCOUTS, NEGATIVE_SCOUTS
        
        key = (atleta_id, rodada_id)
        if key in self._scout_cache:
            return self._scout_cache[key]

        hist = self.df[(self.df["atleta_id"] == atleta_id) & (self.df["rodada_id"] < rodada_id)]

        f: Dict[str, float] = {}
        if len(hist) == 0:
            for s in ALL_SCOUTS:
                f[f"scout_{s}_avg"] = 0.0
            f["scout_positive_ratio"] = 0.5
            f["profile_finisher"] = 0.0
            f["profile_playmaker"] = 0.0
            f["profile_defender"] = 0.0
            self._scout_cache[key] = f
            return f

        all_scouts = defaultdict(list)
        for _, row in hist.iterrows():
            scouts = row.get("scout_dict", {}) or {}
            for sc, v in scouts.items():
                if sc in ALL_SCOUTS:
                    try:
                        all_scouts[sc].append(float(v))
                    except Exception:
                        pass

        for s in ALL_SCOUTS:
            f[f"scout_{s}_avg"] = float(np.mean(all_scouts[s])) if all_scouts[s] else 0.0

        pos_total = sum(f[f"scout_{s}_avg"] for s in POSITIVE_SCOUTS)
        neg_total = sum(f[f"scout_{s}_avg"] for s in NEGATIVE_SCOUTS)
        f["scout_positive_ratio"] = float(pos_total / (pos_total + neg_total + 0.01))

        f["profile_finisher"] = float(f["scout_G_avg"] * 2 + f["scout_FD_avg"] + f["scout_FT_avg"])
        f["profile_playmaker"] = float(f["scout_A_avg"] * 2 + f["scout_DS_avg"])
        f["profile_defender"] = float(f["scout_DS_avg"] * 2 + f["scout_SG_avg"])

        self._scout_cache[key] = f
        return f

    def get_opponent_features(self, opponent_id: int, posicao_id: int, rodada_id: int) -> Dict[str, float]:
        f: Dict[str, float] = {}

        for s in ALL_SCOUTS:
            f[f"opp_concedes_{s}"] = self._get_opp_concedes_scout_asof(opponent_id, s, rodada_id)

        f["pos_vs_opp_mean"] = self._get_pos_vs_opp_mean_asof(posicao_id, opponent_id, rodada_id)
        return f

    def get_team_features(self, clube_id: int, rodada_id: int) -> Dict[str, float]:
        return {"team_avg": self._get_team_mean_asof(clube_id, rodada_id)}

    def calculate_all_features(
        self,
        atleta_id: int,
        posicao_id: int,
        clube_id: int,
        opponent_id: int,
        match_odds: MatchOdds,
        is_home: bool,
        rodada_id: int,
    ) -> Optional[Dict[str, float]]:

        player_f = self.get_player_features(atleta_id, rodada_id)
        if player_f is None:
            return None

        f = dict(player_f)

        f.update(match_odds.get_xg_features(is_home))
        f.update(self.get_scout_features(atleta_id, rodada_id))
        f.update(self.get_opponent_features(opponent_id, posicao_id, rodada_id))
        f.update(self.get_team_features(clube_id, rodada_id))

        f["is_home"] = 1.0 if is_home else 0.0
        f["posicao_id"] = float(posicao_id)

        f["player_x_xG"] = float(f["player_mean"] * f["team_xG"])
        f["finisher_x_opp_goals"] = float(f["profile_finisher"] * f.get("opp_concedes_G", 0.0))
        f["defender_x_clean_sheet"] = float(f["profile_defender"] * f["p_clean_sheet"])
        f["home_x_player_home"] = float(f["is_home"] * f["player_home_avg"])

        if posicao_id == 1:
            f["pos_xg_relevance"] = float(f["p_clean_sheet"])
        elif posicao_id in [2, 3]:
            f["pos_xg_relevance"] = float(f["p_clean_sheet"] * 0.7 + f["p_team_scores_1plus"] * 0.3)
        elif posicao_id == 4:
            f["pos_xg_relevance"] = float(f["team_xG"])
        elif posicao_id == 5:
            f["pos_xg_relevance"] = float(f["p_team_scores_2plus"])
        else:
            f["pos_xg_relevance"] = float(f["team_xG"])

        return f
