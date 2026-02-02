"""
CARTOLA EVALUATION - Backtest e Métricas
========================================
RankingBacktester e funções de avaliação.
Não mistura treino/predição com avaliação.
"""

from __future__ import annotations
import time
import warnings
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
from .features import TemporalFeatureEngineer


# Suprimir warnings de feature names do sklearn/lightgbm
warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import numpy as np
import pandas as pd

from training_logger import LOGGER, TrainingLogger, POSICOES

from .config import TOP_K_VALUES
from .io import safe_int, parse_bool, ensure_probability_simplex, OddsCache
from .models import RankingMetrics, PositionModels

# Variáveis globais de logging - injetadas pelo main
TRAIN_LOGGER: Optional[TrainingLogger] = None


class RankingBacktester:
    def __init__(self, df: pd.DataFrame, fe: TemporalFeatureEngineer):
        self.df = df
        self.fe = fe

    def _extract_probs(self, row: pd.Series) -> Optional[Tuple[float, float, float]]:
        if "p_team_win" not in row or pd.isna(row.get("p_team_win", np.nan)):
            return None
        p_win = float(row["p_team_win"])
        p_draw = float(row.get("p_draw", 1 / 3) if not pd.isna(row.get("p_draw", np.nan)) else 1 / 3)
        p_lose = row.get("p_team_lose", None)

        if p_lose is None or (isinstance(p_lose, float) and np.isnan(p_lose)):
            p_lose = max(0.0, 1.0 - p_win - p_draw)

        p_lose = float(p_lose)

        is_home = parse_bool(row.get("is_home", False))
        if is_home:
            p_home, p_away = p_win, p_lose
        else:
            p_home, p_away = p_lose, p_win

        return ensure_probability_simplex(p_home, p_draw, p_away)

    def run(
        self,
        start_rodada: int,
        end_rodada: int,
        global_params: Optional[Dict[str, Any]] = None,
        k_pos: int = 5,
        rank_by: str = "score",  # "score" (recomendado) ou "rank"
    ) -> Dict[str, Any]:
        """
        rank_by="score": ordena recomendações pela previsão de pontos (regressor)
        rank_by="rank": ordena recomendações pelo ranker
        """
        global TRAIN_LOGGER

        LOGGER.info("=" * 80)
        LOGGER.info(f"BACKTEST (POSICIONAL): Rounds {start_rodada} to {end_rodada} | k_pos={k_pos} | rank_by={rank_by}")
        LOGGER.info("=" * 80)

        results = []

        for rd in range(start_rodada, end_rodada + 1):
            round_start = time.time()
            r = self._backtest_round(
                rodada=rd,
                global_params=global_params,
                k_pos=k_pos,
                rank_by=rank_by
            )
            if r:
                round_duration = time.time() - round_start
                results.append(r)

                # resumo rápido (agregado por posição, ponderado)
                m = r["metrics_weighted"]
                k = int(k_pos)

                nd = m.get(f"ndcg@{k}", np.nan)
                hr = m.get(f"hit_rate@{k}", np.nan)
                lift = m.get(f"lift@{k}", np.nan)
                regret = m.get(f"regret@{k}", np.nan)
                pct = m.get(f"pick_percentile_mean@{k}", np.nan)
                cov = m.get("interval_coverage", np.nan)

                print(
                    f"   R{rd}: n={r['n']} | "
                    f"NDCG@{k}={nd:.3f} | Hit@{k}={hr:.3f} | "
                    f"Lift@{k}={lift:.2f} | Regret@{k}={regret:.2f} | "
                    f"PctMean@{k}={pct:.1f} | Cobertura={cov:.1%}"
                )

                if TRAIN_LOGGER:
                    TRAIN_LOGGER.log_backtest_round(
                        rodada=rd,
                        n_predictions=r["n"],
                        metrics=m,  # metrics_weighted (flat)
                        duration_s=round_duration,
                        metrics_by_pos=r.get("metrics_by_pos"),
                        n_by_pos=r.get("n_by_pos"),
                        metrics_macro=r.get("metrics_macro"),
                    )

        agg = self._aggregate(results)

        if TRAIN_LOGGER:
            TRAIN_LOGGER.log_backtest_summary({
                "overall_weighted": agg.get("overall_weighted", {}),
                "by_pos": agg.get("by_pos", {}),
                "n_rodadas": agg.get("n_rodadas", 0),
                "total": agg.get("total", 0),
            })

        return agg

    def _backtest_round(
        self,
        rodada: int,
        global_params: Optional[Dict[str, Any]] = None,
        k_pos: int = 5,
        rank_by: str = "score",
    ) -> Optional[Dict[str, Any]]:
        train = self.df[(self.df["rodada_id"] < rodada) & (self.df["entrou_em_campo"] == True)].copy()
        test = self.df[(self.df["rodada_id"] == rodada) & (self.df["entrou_em_campo"] == True)].copy()

        if len(train) < 500 or len(test) < 40:
            return None

        OddsCache.clear()

        features_by_pos = defaultdict(lambda: ([], [], []))
        all_f, all_t, all_g = [], [], []

        # monta treino
        for _, row in train.iterrows():
            probs = self._extract_probs(row)
            if probs is None:
                continue

            p_home, p_draw, p_away = probs
            match_odds = OddsCache.get_or_create(p_home, p_draw, p_away)

            atleta_id = safe_int(row["atleta_id"])
            pos_id = safe_int(row["posicao_id"])
            clube_id = safe_int(row["clube_id"])
            opp_id = safe_int(row["opponent_id"])
            rd = safe_int(row["rodada_id"])
            if None in [atleta_id, pos_id, clube_id, opp_id, rd]:
                continue

            feats = self.fe.calculate_all_features(
                atleta_id, pos_id, clube_id, opp_id, match_odds, parse_bool(row.get("is_home", False)), rd
            )
            if not feats:
                continue

            features_by_pos[pos_id][0].append(feats)
            features_by_pos[pos_id][1].append(float(row["pontuacao"]))
            features_by_pos[pos_id][2].append(int(rd))

            all_f.append(feats)
            all_t.append(float(row["pontuacao"]))
            all_g.append(int(rd))

        if len(all_f) < 500:
            return None

        # treina modelos
        models = PositionModels()
        models.train_all(
            dict(features_by_pos), all_f, all_t, all_g,
            optimize_global=False,
            global_params=global_params,
        )

        # previsões por jogador (para métricas por posição)
        rows = []
        for _, row in test.iterrows():
            probs = self._extract_probs(row)
            if probs is None:
                continue

            p_home, p_draw, p_away = probs
            match_odds = OddsCache.get_or_create(p_home, p_draw, p_away)

            atleta_id = safe_int(row["atleta_id"])
            pos_id = safe_int(row["posicao_id"])
            clube_id = safe_int(row["clube_id"])
            opp_id = safe_int(row["opponent_id"])
            rd = safe_int(row["rodada_id"])
            if None in [atleta_id, pos_id, clube_id, opp_id, rd]:
                continue

            feats = self.fe.calculate_all_features(
                atleta_id, pos_id, clube_id, opp_id, match_odds, parse_bool(row.get("is_home", False)), rd
            )
            if not feats:
                continue

            rank_sc, score_pr, p10, p90 = models.predict(pos_id, feats)

            rows.append({
                "rodada": int(rodada),
                "posicao_id": int(pos_id),
                "atleta_id": int(atleta_id),
                "rank_score": float(rank_sc[0]),
                "score_pred": float(score_pr[0]),
                "p10": float(p10[0]),
                "p90": float(p90[0]),
                "actual": float(row["pontuacao"]),
            })

        if len(rows) < 40:
            return None

        dfp = pd.DataFrame(rows)

        pred_col = "score_pred" if rank_by == "score" else "rank_score"

        def _topk_idx_desc(x: np.ndarray, k: int) -> np.ndarray:
            k = min(int(k), len(x))
            if k <= 0:
                return np.array([], dtype=int)
            return np.argsort(x)[::-1][:k]

        def _percentile_0_100(values: np.ndarray, v: float) -> float:
            """
            Percentil empírico (0..100) dentro da posição:
            0 = pior, 100 = melhor.
            Usa <= para lidar com empates (otimista leve).
            """
            n = len(values)
            if n <= 1:
                return 100.0
            c = float(np.sum(values <= v))
            return 100.0 * (c - 1.0) / (n - 1.0)

        metrics_by_pos: Dict[int, Dict[str, float]] = {}
        n_by_pos: Dict[int, int] = {}

        for pos_id, g in dfp.groupby("posicao_id"):
            pred = g[pred_col].to_numpy(dtype=float)
            act = g["actual"].to_numpy(dtype=float)
            sp  = g["score_pred"].to_numpy(dtype=float)
            p10 = g["p10"].to_numpy(dtype=float)
            p90 = g["p90"].to_numpy(dtype=float)

            n = int(len(g))
            n_by_pos[int(pos_id)] = n
            if n < 2:
                continue

            k = min(int(k_pos), n)
            idx_pred = _topk_idx_desc(pred, k)
            idx_oracle = _topk_idx_desc(act, k)

            # métricas clássicas (por posição)
            mpos = RankingMetrics.calculate_all(
                rank_pred=pred,
                actual=act,
                score_pred=sp,
                p10=p10,
                p90=p90,
                k_values=[k],
                overlap_k=k,
                compute_spearman=False,
            )

            # métricas "práticas" (por posição)
            mean_pick = float(np.mean(act[idx_pred])) if len(idx_pred) else 0.0
            mean_all = float(np.mean(act)) if len(act) else 0.0
            mean_oracle = float(np.mean(act[idx_oracle])) if len(idx_oracle) else 0.0

            lift = mean_pick - mean_all
            regret = mean_oracle - mean_pick  # quanto menor, melhor (0 = perfeito)

            pick_percentiles = [ _percentile_0_100(act, float(act[i])) for i in idx_pred ]
            pick_pct_mean = float(np.mean(pick_percentiles)) if pick_percentiles else 0.0
            pick_pct_min = float(np.min(pick_percentiles)) if pick_percentiles else 0.0
            pick_pct_median = float(np.median(pick_percentiles)) if pick_percentiles else 0.0

            pct_above_mean = float(np.mean(act[idx_pred] >= mean_all)) if len(idx_pred) else 0.0

            mpos.update({
                f"mean_pick@{k}": mean_pick,
                "mean_all": mean_all,
                f"mean_oracle@{k}": mean_oracle,
                f"lift@{k}": float(lift),
                f"regret@{k}": float(regret),
                f"pick_percentile_mean@{k}": pick_pct_mean,
                f"pick_percentile_median@{k}": pick_pct_median,
                f"pick_percentile_min@{k}": pick_pct_min,
                f"pct_picks_above_mean@{k}": pct_above_mean,
            })

            metrics_by_pos[int(pos_id)] = mpos

        total_n = sum(n_by_pos.values())
        if total_n <= 0 or not metrics_by_pos:
            return None

        # agregado ponderado por n (posições com mais atletas pesam mais)
        weighted: Dict[str, float] = {}
        keys = set()
        for mp in metrics_by_pos.values():
            keys.update(mp.keys())

        for k in keys:
            num = 0.0
            den = 0.0
            for pos_id, mp in metrics_by_pos.items():
                if k not in mp:
                    continue
                w = float(n_by_pos.get(pos_id, 0))
                if w <= 0:
                    continue
                num += w * float(mp[k])
                den += w
            weighted[k] = (num / den) if den > 0 else 0.0

        # agregado macro (cada posição pesa igual)
        macro: Dict[str, float] = {}
        for k in keys:
            vals = []
            for mp in metrics_by_pos.values():
                if k in mp:
                    vals.append(float(mp[k]))
            macro[k] = float(np.mean(vals)) if vals else 0.0

        return {
            "rodada": int(rodada),
            "n": int(len(dfp)),
            "n_by_pos": n_by_pos,
            "metrics_by_pos": metrics_by_pos,
            "metrics_weighted": weighted,
            "metrics_macro": macro,
        }


    def _aggregate(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not results:
            return {}

        agg: Dict[str, Any] = {
            "n_rodadas": int(len(results)),
            "total": int(sum(r["n"] for r in results)),
            "overall_weighted": {},
            "by_pos": {},
        }

        # 1) Agregado geral (por rodada, já ponderado por posição)
        overall_keys = set()
        for r in results:
            overall_keys.update(r.get("metrics_weighted", {}).keys())

        for k in sorted(overall_keys):
            vals = [r["metrics_weighted"].get(k, np.nan) for r in results]
            vals = [v for v in vals if v == v]  # remove nan
            if not vals:
                continue
            agg["overall_weighted"][k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }

        # 2) Agregado por posição
        # collect per-position metrics across rounds where that position exists
        pos_ids = set()
        for r in results:
            pos_ids.update((r.get("metrics_by_pos") or {}).keys())

        for pos_id in sorted(pos_ids):
            # gather per-round dicts for this position
            per_round = []
            for r in results:
                mp = (r.get("metrics_by_pos") or {}).get(pos_id)
                if mp is not None:
                    per_round.append(mp)

            if not per_round:
                continue

            keys = set()
            for mp in per_round:
                keys.update(mp.keys())

            agg_pos = {}
            for k in sorted(keys):
                vals = [mp.get(k, np.nan) for mp in per_round]
                vals = [v for v in vals if v == v]
                if not vals:
                    continue
                agg_pos[k] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                }

            agg["by_pos"][int(pos_id)] = agg_pos

        return agg