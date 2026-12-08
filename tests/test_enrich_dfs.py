"""
Tests for enrich_dfs: the FIP window of the last trial (enrich_fip_in_df_trials) and the
RPE / Q-value / probability / kernel columns (enrich_df_trials_fm).

TestLastTrialFipWindow is a regression test. `enrich_fip_in_df_trials` gives each trial a
FIP window running from 1 s before its go cue to 1 s before the next trial's go cue. The
last trial has no next go cue, so its window should end at the end of the FIP recording.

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

NAN = np.nan


def _fip_session(ses_idx, cues, fip_end):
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
        fa, ta = _fip_session("A", [0, 5, 10, 15, 20], 21.5)
        fb, tb = _fip_session("B", [0, 4, 8, 12, 16], 16.5)
        df_fip = pd.concat([fa, fb], ignore_index=True)
        df_trials = pd.concat([ta, tb], ignore_index=True)

        df_fip_z, df_trials_fip = enrich_dfs.enrich_fip_in_df_trials(
            df_fip, df_trials.copy(), zscore_pre_gocue_sec=None
        )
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


class TestZscoreFip(unittest.TestCase):
    """Tests for the pre-go-cue trimming in zscore_fip."""

    def setUp(self):
        """
        Session A: 1 Hz, 0-1000 s, first go cue at 500 s. Session B: first go cue at 100 s.
        Two channels each. Data has a large offset in the first 300 s.
        """
        rng = np.random.default_rng(0)
        t = np.arange(0, 1000.0)
        frames = []
        for ses in ["A", "B"]:
            for ev in ["G_0", "R_0"]:
                data = rng.standard_normal(len(t)) + (t < 300) * 5
                frames.append(
                    pd.DataFrame({"timestamps": t, "data": data, "event": ev, "ses_idx": ses})
                )
        self.df_fip = pd.concat(frames, ignore_index=True)
        self.df_trials = pd.DataFrame(
            {"ses_idx": ["A", "A", "B"], "goCue_start_time_in_session": [500.0, 520.0, 100.0]}
        )

    def _check(self, out, cutoffs):
        """
        Checks all rows are kept, samples before each session's cutoff are NaN, and the
        remaining samples are standardized within each session and channel.
        """
        self.assertEqual(len(out), len(self.df_fip))
        early = out["timestamps"] < out["ses_idx"].map(cutoffs)
        self.assertTrue(out.loc[early, "data_z"].isna().all())
        self.assertFalse(out.loc[~early, "data_z"].isna().any())
        for _, g in out[~early].groupby(["ses_idx", "event"]):
            self.assertAlmostEqual(g["data_z"].mean(), 0)
            self.assertAlmostEqual(g["data_z"].std(ddof=1), 1)

    def test_default_starts_180_s_before_first_go_cue(self):
        """Default cutoff is 180 s before each session's first go cue (A: 320 s, B: -80 s)."""
        out = enrich_dfs.zscore_fip(self.df_fip, df_trials=self.df_trials)
        self._check(out, {"A": 320.0, "B": -80.0})
        self.assertEqual(out["data_z"].isna().sum(), 320 * 2)

    def test_custom_pre_gocue(self):
        """pre_gocue_sec changes the default window."""
        out = enrich_dfs.zscore_fip(self.df_fip, df_trials=self.df_trials, pre_gocue_sec=60)
        self._check(out, {"A": 440.0, "B": 40.0})

    def test_session_without_trials_not_trimmed(self):
        """A session absent from df_trials keeps all its samples."""
        df_trials = self.df_trials[self.df_trials["ses_idx"] == "A"]
        out = enrich_dfs.zscore_fip(self.df_fip, df_trials=df_trials)
        self._check(out, {"A": 320.0, "B": -np.inf})

    def test_default_requires_df_trials(self):
        """The go-cue-relative default needs df_trials."""
        with self.assertRaises(ValueError):
            enrich_dfs.zscore_fip(self.df_fip)

    def test_no_trim(self):
        """pre_gocue_sec=None z-scores the whole recording (df_trials not needed)."""
        out = enrich_dfs.zscore_fip(self.df_fip, pre_gocue_sec=None)
        self._check(out, {"A": 0.0, "B": 0.0})


def _fm_session(ses_idx, with_kernel=True):
    """
    Build one synthetic session of four trials for a single fitted model.

    Trials: left choice, right choice, ignored, left choice.

    Args:
        ses_idx (str): session identifier
        with_kernel (bool): include the L_kernel / R_kernel columns

    Returns:
        pd.DataFrame: df_trials_fm with the columns enrich_df_trials_fm reads.
    """
    df = pd.DataFrame(
        {
            "ses_idx": ses_idx,
            "model_name": "model_a",
            "animal_response": [0, 1, 2, 0],
            "earned_reward": [1, 0, 0, 1],
            "extra_reward": [0.5, 0, 0, 0.5],
            "Q_left": [0.1, 0.2, 0.3, 0.4],
            "Q_right": [0.5, 0.6, 0.7, 0.8],
            "L_prob": [0.3, 0.4, 0.5, 0.6],
            "R_prob": [0.7, 0.6, 0.5, 0.4],
        }
    )
    if with_kernel:
        df["L_kernel"] = [0.1, 0.2, 0.3, 0.4]
        df["R_kernel"] = [0.9, 0.8, 0.7, 0.6]
    return df


class TestEnrichDfTrialsFm(unittest.TestCase):
    """Tests for enrich_df_trials_fm."""

    def _assert_col(self, df, col, expected):
        """Assert a column equals the expected values (NaN equals NaN)."""
        np.testing.assert_allclose(df[col].values, expected, atol=1e-9, err_msg=col)

    def test_value_and_probability_columns(self):
        """
        Chosen/unchosen Q and probability columns follow the animal's choice, are NaN on
        the ignored trial, and the sum, delta and change columns are derived from them.
        """
        out = enrich_dfs.enrich_df_trials_fm(_fm_session("A"))

        self._assert_col(out, "Q_chosen", [0.1, 0.6, NAN, 0.4])
        self._assert_col(out, "Q_unchosen", [0.5, 0.2, NAN, 0.8])
        self._assert_col(out, "Q_sum", [0.6, 0.8, 1.0, 1.2])
        self._assert_col(out, "Q_Delta", [-0.4, 0.4, NAN, -0.4])
        # change starts at 0 and propagates NaN across the ignored trial
        self._assert_col(out, "Q_change", [0, 0.5, NAN, NAN])

        self._assert_col(out, "P_chosen", [0.3, 0.6, NAN, 0.6])
        self._assert_col(out, "P_unchosen", [0.7, 0.4, NAN, 0.4])
        self._assert_col(out, "P_sum", [1.0, 1.0, 1.0, 1.0])
        self._assert_col(out, "P_Delta", [-0.4, 0.2, NAN, 0.2])
        self._assert_col(out, "P_change", [0, 0.3, NAN, NAN])

    def test_stay_probability(self):
        """
        Cprobstay is the probability of repeating the chosen side on the next trial:
        NaN for the ignored trial and for the last trial.
        """
        out = enrich_dfs.enrich_df_trials_fm(_fm_session("A"))
        self._assert_col(out, "Cprobstay", [0.4, 0.5, NAN, NAN])

    def test_rpe(self):
        """RPE_earned and RPE_all are reward minus the chosen value, NaN when ignored."""
        out = enrich_dfs.enrich_df_trials_fm(_fm_session("A"))
        self._assert_col(out, "RPE_earned", [0.9, -0.6, NAN, 0.6])
        self._assert_col(out, "RPE_all", [1.4, -0.6, NAN, 1.1])

    def test_kernel_columns(self):
        """With L_kernel and R_kernel present, the K_* columns are added."""
        out = enrich_dfs.enrich_df_trials_fm(_fm_session("A"))
        self._assert_col(out, "K_chosen", [0.1, 0.8, NAN, 0.4])
        self._assert_col(out, "K_unchosen", [0.9, 0.2, NAN, 0.6])
        self._assert_col(out, "K_sum", [1.0, 1.0, 1.0, 1.0])
        self._assert_col(out, "K_Delta", [-0.8, 0.6, NAN, -0.2])
        self._assert_col(out, "K_change", [0, 0.7, NAN, NAN])

    def test_no_kernel_columns(self):
        """Without kernel columns the K_* columns are not created."""
        out = enrich_dfs.enrich_df_trials_fm(_fm_session("A", with_kernel=False))
        self.assertFalse([c for c in out.columns if c.startswith("K_")])
        self._assert_col(out, "Q_chosen", [0.1, 0.6, NAN, 0.4])

    def test_sessions_enriched_independently(self):
        """Each session is enriched on its own, so the change columns restart at 0."""
        df = pd.concat([_fm_session("A"), _fm_session("B")], ignore_index=True)
        out = enrich_dfs.enrich_df_trials_fm(df)
        self.assertEqual(len(out), 8)
        for ses_idx in ["A", "B"]:
            df_ses = out[out["ses_idx"] == ses_idx]
            self._assert_col(df_ses, "Q_chosen", [0.1, 0.6, NAN, 0.4])
            self.assertEqual(df_ses["Q_change"].iloc[0], 0)


if __name__ == "__main__":
    unittest.main()
