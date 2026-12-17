"""Tests for nwb_utils.create_df_events and nwb_utils.create_df_fip, using the test NWBs."""

import contextlib
import io
import os
import unittest
import warnings
from types import SimpleNamespace

import numpy as np

from aind_dynamic_foraging_data_utils import nwb_utils

NWB_DIR = os.path.join(os.path.dirname(__file__), "nwb")
# a session with no FIP photometry streams (only FIP_rising_time / FIP_falling_time)
NWB_NO_FIP = os.path.join(NWB_DIR, "697062_2023-11-14_11-12-44.nwb")
# a session with G_1, G_2, Iso_*, R_* and their *_preprocessed streams
NWB_WITH_FIP = os.path.join(NWB_DIR, "behavior_717531_2024-08-07_09-01-02.nwb")


def _capture(func, *args, **kwargs):
    """Call func, returning (its result, what it printed, the warnings it raised)."""
    buf = io.StringIO()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(buf):
            result = func(*args, **kwargs)
    return result, buf.getvalue(), caught


class TestCreateDfEvents(unittest.TestCase):
    """Tests for create_df_events."""

    @classmethod
    def setUpClass(cls):
        """Load the NWB once and build the default df_events."""
        warnings.simplefilter("ignore")
        cls.nwb = nwb_utils.load_nwb_from_filename(NWB_NO_FIP)
        cls.df = nwb_utils.create_df_events(cls.nwb, verbose=False)

    def test_columns_and_session_index(self):
        """The tidy frame has the expected columns and the session's ses_idx."""
        self.assertEqual(
            list(self.df.columns),
            ["timestamps", "data", "event", "raw_timestamps", "trial", "ses_idx"],
        )
        self.assertEqual(set(self.df["ses_idx"]), {nwb_utils.get_nwb_ses_idx(self.nwb)})

    def test_sorted_and_no_fip_events(self):
        """Events are time sorted, and FIP streams are never included."""
        self.assertTrue(self.df["timestamps"].is_monotonic_increasing)
        self.assertFalse(self.df["event"].str.startswith("FIP_").any())

    def test_go_cue_events_match_trials(self):
        """Every trial has a goCue event, the first is at t=0, and each indexes its own trial."""
        gocues = self.df[self.df["event"] == "goCue_start_time"]
        self.assertEqual(len(gocues), len(self.nwb.trials))
        self.assertAlmostEqual(gocues["timestamps"].iloc[0], 0.0)
        self.assertEqual(list(gocues["trial"]), list(range(len(self.nwb.trials))))

    def test_adjust_time_false_keeps_raw_timestamps(self):
        """Without adjust_time, timestamps equal the raw timestamps."""
        df = nwb_utils.create_df_events(self.nwb, adjust_time=False, verbose=False)
        np.testing.assert_allclose(df["timestamps"], df["raw_timestamps"])

    def test_adjust_time_true_offsets_by_first_go_cue(self):
        """With adjust_time, timestamps are raw minus the first go cue time."""
        t0 = self.nwb.trials["goCue_start_time"][0]
        np.testing.assert_allclose(self.df["timestamps"], self.df["raw_timestamps"] - t0)

    def test_ignore_removes_event_types(self):
        """Event types listed in `ignore` are dropped."""
        self.assertIn("left_lick_time", set(self.df["event"]))
        df = nwb_utils.create_df_events(self.nwb, ignore=["left_lick_time"], verbose=False)
        self.assertNotIn("left_lick_time", set(df["event"]))

    def test_default_and_opt_in_event_filters(self):
        """The default preserves other events; None opts in to lick and reward events."""
        acquisitions = dict(self.nwb.acquisition)
        acquisitions["optogenetics_time"] = acquisitions["left_lick_time"]
        acquisitions["sniff_detector"] = acquisitions["left_lick_time"]
        nwb = SimpleNamespace(
            acquisition=acquisitions, trials=self.nwb.trials, session_id=self.nwb.session_id
        )

        default = nwb_utils.create_df_events(nwb, verbose=False)
        old_default = nwb_utils.create_df_events(nwb, ignore=["sniff_detector"], verbose=False)
        self.assertEqual(set(default["event"]), set(old_default["event"]))
        self.assertIn("optogenetics_time", set(default["event"]))
        self.assertNotIn("sniff_detector", set(default["event"]))

        narrow = nwb_utils.create_df_events(nwb, ignore=None, verbose=False)
        self.assertNotIn("optogenetics_time", set(narrow["event"]))
        self.assertNotIn("sniff_detector", set(narrow["event"]))
        self.assertIn("left_lick_time", set(narrow["event"]))
        self.assertIn("goCue_start_time", set(narrow["event"]))

        unfiltered = nwb_utils.create_df_events(nwb, ignore=[], verbose=False)
        self.assertIn("sniff_detector", set(unfiltered["event"]))

    def test_index_trial_on_options(self):
        """Trials can be indexed on trial start, or on any timestamp column of nwb.trials."""
        for index_on in ["trial_start", "goCue_start_time"]:
            df = nwb_utils.create_df_events(self.nwb, index_trial_on=index_on, verbose=False)
            self.assertEqual(len(df), len(self.df))
            self.assertGreaterEqual(df["trial"].min(), -1)
            self.assertLessEqual(df["trial"].max(), len(self.nwb.trials))

    def test_verbose_message(self):
        """verbose prints the time-adjustment message, and nothing is printed otherwise."""
        _, printed, _ = _capture(nwb_utils.create_df_events, self.nwb, verbose=True)
        self.assertIn("Timestamps are adjusted", printed)
        _, printed, _ = _capture(nwb_utils.create_df_events, self.nwb, verbose=False)
        self.assertEqual(printed, "")


class TestCreateDfFip(unittest.TestCase):
    """Tests for create_df_fip."""

    @classmethod
    def setUpClass(cls):
        """Load both NWBs once."""
        warnings.simplefilter("ignore")
        cls.nwb = nwb_utils.load_nwb_from_filename(NWB_WITH_FIP)
        cls.nwb_no_fip = nwb_utils.load_nwb_from_filename(NWB_NO_FIP)

    def test_default_reads_all_fibers_plus_rising_and_falling(self):
        """By default every fiber stream is read, plus FIP_rising_time and FIP_falling_time."""
        df = nwb_utils.create_df_fip(self.nwb, verbose=False)
        events = set(df["event"])
        self.assertTrue({"FIP_rising_time", "FIP_falling_time"} <= events)
        self.assertTrue({"G_1", "G_2", "Iso_1", "R_1"} <= events)
        self.assertEqual(
            list(df.columns), ["timestamps", "data", "event", "raw_timestamps", "ses_idx"]
        )
        self.assertTrue(df["timestamps"].is_monotonic_increasing)
        self.assertEqual(set(df["ses_idx"]), {nwb_utils.get_nwb_ses_idx(self.nwb)})

    def test_interested_channels_limits_streams(self):
        """interested_channels reads only those streams, and does not add rising/falling."""
        df = nwb_utils.create_df_fip(self.nwb, interested_channels=["G_1"], verbose=False)
        self.assertEqual(set(df["event"]), {"G_1"})

    def test_missing_channel_warns_and_is_skipped(self):
        """A requested stream not in the file warns, and the others are still read."""
        df, _, caught = _capture(
            nwb_utils.create_df_fip,
            self.nwb,
            interested_channels=["G_1", "not_a_stream"],
            verbose=False,
        )
        self.assertEqual(set(df["event"]), {"G_1"})
        self.assertTrue(any("not_a_stream" in str(w.message) for w in caught))

    def test_no_requested_channel_found_returns_none(self):
        """If none of the requested streams exist, None is returned."""
        df, _, caught = _capture(
            nwb_utils.create_df_fip, self.nwb, interested_channels=["nope"], verbose=False
        )
        self.assertIsNone(df)
        self.assertTrue(any("nope" in str(w.message) for w in caught))

    def test_adjust_time(self):
        """With adjust_time, timestamps are raw minus the first go cue; without, they are raw."""
        t0 = self.nwb.trials["goCue_start_time"][0]
        df = nwb_utils.create_df_fip(self.nwb, interested_channels=["G_1"], verbose=False)
        np.testing.assert_allclose(df["timestamps"], df["raw_timestamps"] - t0)
        df = nwb_utils.create_df_fip(
            self.nwb, interested_channels=["G_1"], adjust_time=False, verbose=False
        )
        np.testing.assert_allclose(df["timestamps"], df["raw_timestamps"])

    def test_not_tidy_pivots_by_timestamp(self):
        """tidy=False returns one column per stream, indexed by timestamp."""
        df = nwb_utils.create_df_fip(
            self.nwb, tidy=False, interested_channels=["G_1", "G_2"], verbose=False
        )
        self.assertEqual(list(df.columns), ["G_1", "G_2"])
        self.assertEqual(df.index.name, "timestamps")

    def test_session_without_fip_streams(self):
        """A session with no fiber streams only has the rising/falling times by default."""
        df = nwb_utils.create_df_fip(self.nwb_no_fip, verbose=False)
        self.assertEqual(set(df["event"]), {"FIP_rising_time", "FIP_falling_time"})
        df, _, _ = _capture(
            nwb_utils.create_df_fip, self.nwb_no_fip, interested_channels=["G_0"], verbose=False
        )
        self.assertIsNone(df)

    def test_verbose_message(self):
        """verbose prints the time-adjustment message."""
        _, printed, _ = _capture(
            nwb_utils.create_df_fip, self.nwb, interested_channels=["G_1"], verbose=True
        )
        self.assertIn("Timestamps are adjusted", printed)


if __name__ == "__main__":
    unittest.main()
