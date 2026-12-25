"""NetworkX rolling correlation graph engine for peer confirmation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import networkx as nx
import pandas as pd

from config import settings


Direction = Literal["LONG", "SHORT"]


@dataclass
class PeerConfirmation:
    """Result of checking correlated graph neighbors for directional confirmation."""

    symbol: str
    direction: Direction
    confirmed: bool
    confirming_peers: List[str]
    neighbor_correlations: Dict[str, float]


class CorrelationGraphEngine:
    """Builds a rolling Pearson correlation graph over watchlist closed-bar returns."""

    def __init__(self, correlation_threshold: float = settings.GRAPH_CORRELATION_THRESHOLD) -> None:
        self.correlation_threshold = correlation_threshold
        self.graph: nx.Graph = nx.Graph()

    def build_graph(self, returns_df: pd.DataFrame) -> nx.Graph:
        """Build an undirected weighted graph where edges represent correlation >= threshold."""
        g = nx.Graph()
        if returns_df.empty or len(returns_df.columns) == 0:
            self.graph = g
            return g

        for sym in returns_df.columns:
            g.add_node(str(sym))

        if len(returns_df) < 3:
            self.graph = g
            return g

        corr_matrix = returns_df.corr().fillna(0.0)
        symbols = list(corr_matrix.columns)
        for i in range(len(symbols)):
            for j in range(i + 1, len(symbols)):
                u, v = str(symbols[i]), str(symbols[j])
                corr_val = float(corr_matrix.iloc[i, j])
                if corr_val >= self.correlation_threshold:
                    g.add_edge(u, v, weight=round(corr_val, 3))

        self.graph = g
        return g

    def check_peer_confirmation(
        self,
        symbol: str,
        direction: Direction,
        returns_df: pd.DataFrame,
        min_move_pct: float = 0.0,
    ) -> PeerConfirmation:
        """Rebuild/evaluate correlation graph and verify >=1 neighbor moves in trade direction."""
        sym = symbol.upper()
        self.build_graph(returns_df)

        if sym not in self.graph or returns_df.empty:
            return PeerConfirmation(
                symbol=sym,
                direction=direction,
                confirmed=False,
                confirming_peers=[],
                neighbor_correlations={},
            )

        latest_returns = returns_df.iloc[-1]
        confirming: List[str] = []
        neighbor_corrs: Dict[str, float] = {}

        for neighbor in self.graph.neighbors(sym):
            weight = float(self.graph[sym][neighbor]["weight"])
            neighbor_corrs[neighbor] = weight
            peer_ret = float(latest_returns.get(neighbor, 0.0))
            if direction == "LONG" and peer_ret > min_move_pct:
                confirming.append(neighbor)
            elif direction == "SHORT" and peer_ret < -min_move_pct:
                confirming.append(neighbor)

        return PeerConfirmation(
            symbol=sym,
            direction=direction,
            confirmed=len(confirming) >= 1,
            confirming_peers=sorted(confirming),
            neighbor_correlations=neighbor_corrs,
        )

    def get_snapshot(self) -> Dict[str, object]:
        """Return JSON-serializable summary of nodes and edges."""
        edges: List[Dict[str, object]] = []
        for u, v, data in self.graph.edges(data=True):
            edges.append({"source": u, "target": v, "correlation": data.get("weight", 0.0)})
        return {
            "nodes": sorted(list(self.graph.nodes())),
            "edges": edges,
            "threshold": self.correlation_threshold,
        }
