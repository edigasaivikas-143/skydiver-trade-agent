"""Unit tests for NetworkX rolling correlation graph peer confirmation."""

import numpy as np
import pandas as pd

from graph_engine import CorrelationGraphEngine


def test_graph_peer_confirmation_positive_and_negative():
    # Create 20 bars of correlated returns for TCS and INFY, uncorrelated for SBIN
    tcs = np.array([0.002, -0.001, 0.003, 0.004, -0.002, 0.001, 0.005, -0.003] * 2 + [0.002, 0.003, -0.001, 0.006])
    infy = tcs * 0.9 + 0.0002
    sbin = np.array([-0.003, 0.002, -0.001, -0.004, 0.003, -0.002, -0.001, 0.002] * 2 + [-0.002, -0.001, 0.002, -0.003])

    returns_df = pd.DataFrame({"TCS": tcs, "INFY": infy, "SBIN": sbin})
    engine = CorrelationGraphEngine(correlation_threshold=0.6)

    # TCS LONG should be confirmed by INFY (last return > 0)
    conf_long = engine.check_peer_confirmation("TCS", "LONG", returns_df)
    assert conf_long.confirmed is True
    assert "INFY" in conf_long.confirming_peers
    assert "SBIN" not in conf_long.confirming_peers

    # TCS SHORT should NOT be confirmed because INFY's last return is positive
    conf_short = engine.check_peer_confirmation("TCS", "SHORT", returns_df)
    assert conf_short.confirmed is False
    assert conf_short.confirming_peers == []
