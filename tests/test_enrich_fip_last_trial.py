"""Regression test: the last trial of each session keeps its FIP data."""
import unittest

import numpy as np
import pandas as pd

from aind_dynamic_foraging_data_utils import enrich_dfs


def _session(ses_idx, cues, fip_end):
    ts = np.arange(-1, fip_end, 0.02)
    df_fip = pd.DataFrame(
        {"timestamps": ts, "data": np.random.rand(len(ts)), "event": "G_0", "ses_idx": ses_idx}
    )
    df_trials = pd.DataFrame(
        {
            "ses_idx": ses_idx,
            "goCue_start_time_in_session": cues,
            "goCue_start_time_in_trial": 0.0,
        }
    )
    return df_fip, df_trials


class TestLastTrialFipWindow(unittest.TestCase):
    def test_last_trial_window_reaches_end_of_recording(self):
        fa, ta = _session("A", [0, 5, 10, 15, 20], 21.5)
        fb, tb = _session("B", [0, 4, 8, 12, 16], 16.5)
        df_fip = pd.concat([fa, fb], ignore_index=True)
        df_trials = pd.concat([ta, tb], ignore_index=True)

        df_fip_z, df_trials_fip = enrich_dfs.enrich_fip_in_df_trials(df_fip, df_trials.copy())
        df_fip_final, _, _ = enrich_dfs.remove_tonic_df_fip(
            df_fip_z, df_trials.copy(), df_trials_fip
        )

        for ses_idx, df_ses in df_trials_fip.groupby("ses_idx"):
            last = df_ses["timestamps_in_session_G_0"].iloc[-1]
            self.assertGreater(len(last), 0, f"{ses_idx}: last trial has no FIP samples")
        for ses_idx, df_ses in df_fip.groupby("ses_idx"):
            end = df_fip_final.loc[df_fip_final["ses_idx"] == ses_idx, "timestamps"].max()
            self.assertAlmostEqual(end, df_ses["timestamps"].max())


if __name__ == "__main__":
    unittest.main()
