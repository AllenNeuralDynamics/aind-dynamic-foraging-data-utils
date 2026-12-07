"""
Regression test: the last trial of each session keeps its FIP data.

`enrich_dfs.enrich_fip_in_df_trials` gives each trial a FIP window running from
1 s before its go cue to 1 s before the next trial's go cue. The last trial has
no next go cue, so its window should end at the end of the FIP recording.

The bug: the last timestamp was assigned with `df_trials.loc[mask, col] =
last_timestamps`, a Series indexed by `ses_idx`. pandas aligns on index labels,
which never match `df_trials`'s integer index, so the value became NaN and the
last trial's window was empty. `remove_tonic_df_fip` rebuilds `df_fip` from the
per-trial windows, so `df_fip` ended about 1 s before the last go cue and the
last trial was missing.
"""
import unittest

import numpy as np
import pandas as pd

from aind_dynamic_foraging_data_utils import enrich_dfs


def _session(ses_idx, cues, fip_end):
    """
    Build one synthetic session.

    Args:
        ses_idx (str): session identifier
        cues (list of float): go cue times in session time (s), one per trial
        fip_end (float): last FIP timestamp (s); FIP is sampled at 50 Hz from t=-1

    Returns:
        (df_fip, df_trials): one FIP channel "G_0" with random data, and a minimal
        df_trials holding the columns enrich_fip_in_df_trials needs.
    """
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
    """Tests for the FIP window of the last trial in enrich_fip_in_df_trials."""

    def test_last_trial_window_reaches_end_of_recording(self):
        """
        Two sessions of five trials, with FIP running past the last go cue (1.5 s in
        session A, 0.5 s in B). Checks that (1) the last trial of each session has FIP
        samples in its window, and (2) after remove_tonic_df_fip, df_fip for each
        session ends at the last raw FIP timestamp. Both fail without the fix.
        """
        fa, ta = _session("A", [0, 5, 10, 15, 20], 21.5)
        fb, tb = _session("B", [0, 4, 8, 12, 16], 16.5)
        df_fip = pd.concat([fa, fb], ignore_index=True)
        df_trials = pd.concat([ta, tb], ignore_index=True)

        df_fip_z, df_trials_fip = enrich_dfs.enrich_fip_in_df_trials(df_fip, df_trials.copy())
        df_fip_final, _, _ = enrich_dfs.remove_tonic_df_fip(
            df_fip_z, df_trials.copy(), df_trials_fip
        )

        # 1. the last trial of every session has samples in its window
        for ses_idx, df_ses in df_trials_fip.groupby("ses_idx"):
            last = df_ses["timestamps_in_session_G_0"].iloc[-1]
            self.assertGreater(len(last), 0, f"{ses_idx}: last trial has no FIP samples")
        # 2. the rebuilt df_fip ends where the raw recording ends
        for ses_idx, df_ses in df_fip.groupby("ses_idx"):
            end = df_fip_final.loc[df_fip_final["ses_idx"] == ses_idx, "timestamps"].max()
            self.assertAlmostEqual(end, df_ses["timestamps"].max())


if __name__ == "__main__":
    unittest.main()
