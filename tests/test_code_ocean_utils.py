"""Tests for the code_ocean_utils helpers that need no external services."""

import contextlib
import io
import os
import tempfile
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from aind_dynamic_foraging_data_utils import code_ocean_utils, nwb_utils

NWB_DIR = os.path.join(os.path.dirname(__file__), "nwb")
NWB_NO_FIP = os.path.join(NWB_DIR, "697062_2023-11-14_11-12-44.nwb")
NWB_WITH_FIP = os.path.join(NWB_DIR, "behavior_717531_2024-08-07_09-01-02.nwb")


def _capture(func, *args, **kwargs):
    """Call func, returning (its result, what it printed, the warnings it raised)."""
    buf = io.StringIO()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(buf):
            result = func(*args, **kwargs)
    return result, buf.getvalue(), caught


class TestAddDataAssetPath(unittest.TestCase):
    """Tests for add_data_asset_path."""

    def test_builds_nwb_path_for_each_row(self):
        """Each row gets /data/<name>/nwb/<session_name>.nwb."""
        results = pd.DataFrame(
            {
                "name": ["behavior_1_2025-01-01_processed_x", "behavior_2_2025-01-02_processed_y"],
                "session_name": ["behavior_1_2025-01-01", "behavior_2_2025-01-02"],
            }
        )
        out = code_ocean_utils.add_data_asset_path(results)
        expected = [
            os.path.abspath(f"/data/{name}/nwb/{session}.nwb")
            for name, session in zip(results["name"], results["session_name"])
        ]
        self.assertEqual(list(out["data_path"]), expected)


class TestCheckDataAssets(unittest.TestCase):
    """Tests for check_data_assets."""

    def _run(self, co_assets, ids):
        """Call check_data_assets, returning (printed output, warnings raised)."""
        buf = io.StringIO()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with contextlib.redirect_stdout(buf):
                code_ocean_utils.check_data_assets(co_assets, ids)
        return buf.getvalue(), caught

    def test_all_ready(self):
        """Reports all ready when every requested asset is ready."""
        assets = [SimpleNamespace(id="a", ready=True), SimpleNamespace(id="b", ready=True)]
        printed, caught = self._run(assets, ["a", "b"])
        self.assertIn("all data assets are ready", printed)
        self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught))

    def test_some_not_ready(self):
        """Reports not ready when a requested asset is not ready."""
        assets = [SimpleNamespace(id="a", ready=True), SimpleNamespace(id="b", ready=False)]
        printed, _ = self._run(assets, ["a", "b"])
        self.assertIn("some data assets are not ready", printed)

    def test_ignores_assets_not_requested(self):
        """An unready asset whose id was not requested does not matter."""
        assets = [SimpleNamespace(id="a", ready=True), SimpleNamespace(id="other", ready=False)]
        printed, _ = self._run(assets, ["a"])
        self.assertIn("all data assets are ready", printed)


class TestGenerateDataAssetAttachParams(unittest.TestCase):
    """Tests for generate_data_asset_attach_params."""

    def test_without_mount_point(self):
        """One params object per id, with no mount."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            params = code_ocean_utils.generate_data_asset_attach_params(["a", "b"])
        self.assertEqual([p.id for p in params], ["a", "b"])
        self.assertTrue(all(p.mount is None for p in params))
        self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught))

    def test_with_mount_point(self):
        """The mount point is set on every params object."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            params = code_ocean_utils.generate_data_asset_attach_params(["a"], mount_point="m")
        self.assertEqual(params[0].mount, "m")

    def test_empty_ids(self):
        """No ids gives an empty list."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(code_ocean_utils.generate_data_asset_attach_params([]), [])


class TestGetAssetsDispatch(unittest.TestCase):
    """Tests for get_assets and get_subject_assets, with the docDB queries patched out."""

    @mock.patch.object(code_ocean_utils, "get_assets_v1", return_value="v1 result")
    def test_v1_dispatch_warns(self, mock_v1):
        """metadata_version 'v1' calls get_assets_v1 and warns it is being phased out."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = code_ocean_utils.get_assets(metadata_version="v1", subjects=["1"])
        self.assertEqual(out, "v1 result")
        mock_v1.assert_called_once_with(subjects=["1"])
        self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught))

    @mock.patch.object(code_ocean_utils, "get_assets_v2", return_value="v2 result")
    def test_v2_dispatch(self, mock_v2):
        """metadata_version 'v2' calls get_assets_v2."""
        out = code_ocean_utils.get_assets(metadata_version="v2", subjects=["1"])
        self.assertEqual(out, "v2 result")
        mock_v2.assert_called_once_with(subjects=["1"])

    def test_unknown_version_raises(self):
        """An unknown metadata_version raises ValueError."""
        with self.assertRaises(ValueError):
            code_ocean_utils.get_assets(metadata_version="v3")

    @mock.patch.object(code_ocean_utils, "get_assets", return_value="assets")
    def test_get_subject_assets_passes_subject(self, mock_get):
        """get_subject_assets queries get_assets with subjects=[subject_id]."""
        out = code_ocean_utils.get_subject_assets(123, metadata_version="v2", task=["t"])
        self.assertEqual(out, "assets")
        mock_get.assert_called_once_with(subjects=[123], metadata_version="v2", task=["t"])

    @mock.patch.object(code_ocean_utils, "get_assets", return_value="assets")
    def test_get_subject_assets_v1_warns(self, mock_get):
        """The default v1 warns about the phase-out before querying."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            code_ocean_utils.get_subject_assets(123)
        self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught))
        mock_get.assert_called_once_with(subjects=[123], metadata_version="v1")


class TestAddS3Location(unittest.TestCase):
    """Tests for add_s3_location, with the S3 file system patched out."""

    @staticmethod
    def _fake_s3(found):
        """A fake S3FileSystem class whose glob returns found[pattern], else []."""
        fs = mock.Mock()
        fs.glob.side_effect = lambda pattern: found.get(pattern, [])
        return mock.Mock(return_value=fs)

    def test_finds_nwb_then_zarr_then_nothing(self):
        """Prefers an .nwb, falls back to .nwb.zarr, and otherwise gives an empty string."""
        found = {
            "bucket/a/**/*.nwb": ["bucket/a/nwb/a.nwb"],
            "bucket/b/*.nwb.zarr": ["bucket/b/b.nwb.zarr"],
        }
        results = pd.DataFrame({"location": ["bucket/a", "bucket/b", "bucket/c"]})
        with mock.patch.object(code_ocean_utils.s3fs, "S3FileSystem", self._fake_s3(found)):
            out, printed, _ = _capture(code_ocean_utils.add_s3_location, results)
        self.assertEqual(
            list(out["s3_nwb_location"]),
            ["s3://bucket/a/nwb/a.nwb", "s3://bucket/b/b.nwb.zarr", ""],
        )
        self.assertIn("could not find s3 NWB location", printed)


class TestAttachData(unittest.TestCase):
    """Tests for attach_data, with the Code Ocean client patched out."""

    ENV = {"CUSTOM_KEY": "token", "CO_CAPSULE_ID": "capsule"}

    def _attach(self, ids, env=None, **kwargs):
        """Call attach_data with the Code Ocean client mocked, returning (result, client)."""
        with mock.patch.dict(os.environ, self.ENV if env is None else env, clear=True):
            with mock.patch.object(code_ocean_utils, "CodeOcean") as co:
                result, _, caught = _capture(code_ocean_utils.attach_data, ids, **kwargs)
        return result, co.return_value, caught

    def test_too_many_assets_returns_none(self):
        """More than 100 ids warns and returns None without calling Code Ocean."""
        result, client, caught = self._attach([str(i) for i in range(101)])
        self.assertIsNone(result)
        self.assertEqual(client.capsules.attach_data_assets.call_count, 0)
        self.assertTrue(any("100 data assets" in str(w.message) for w in caught))

    def test_no_token_returns_none(self):
        """A missing token warns and returns None."""
        result, client, caught = self._attach(["a"], env={})
        self.assertIsNone(result)
        self.assertEqual(client.capsules.attach_data_assets.call_count, 0)
        self.assertTrue(any("no token found" in str(w.message) for w in caught))

    def test_batch_success(self):
        """All assets are attached in one call, and the result is returned."""
        result, client, _ = self._attach(["a", "b"])
        attach = client.capsules.attach_data_assets
        attach.assert_called_once()
        self.assertEqual(attach.call_args.kwargs["capsule_id"], "capsule")
        self.assertEqual([p.id for p in attach.call_args.kwargs["attach_params"]], ["a", "b"])
        self.assertEqual(result, attach.return_value)

    def test_custom_token_name(self):
        """token_name selects which environment variable holds the token."""
        result, client, _ = self._attach(
            ["a"], env={"MY_TOKEN": "t", "CO_CAPSULE_ID": "c"}, token_name="MY_TOKEN"
        )
        self.assertEqual(result, client.capsules.attach_data_assets.return_value)

    def test_batch_failure_falls_back_to_one_by_one(self):
        """If the batch fails each asset is attached on its own."""
        with mock.patch.dict(os.environ, self.ENV, clear=True):
            with mock.patch.object(code_ocean_utils, "CodeOcean") as co:
                attach = co.return_value.capsules.attach_data_assets
                attach.side_effect = [Exception("batch failed"), "r1", "r2"]
                result, printed, _ = _capture(code_ocean_utils.attach_data, ["a", "b"])
        self.assertEqual(attach.call_count, 3)
        self.assertEqual([len(c.kwargs["attach_params"]) for c in attach.call_args_list], [2, 1, 1])
        self.assertEqual(result, "r2")
        self.assertIn("trying individually", printed)


class TestGetAllDfForNwb(unittest.TestCase):
    """Tests for get_all_df_for_nwb, on the test NWBs."""

    @classmethod
    def setUpClass(cls):
        """Build the three frames once for both NWBs, reading only the G_1 stream."""
        warnings.simplefilter("ignore")
        cls.out = code_ocean_utils.get_all_df_for_nwb(
            [NWB_NO_FIP, NWB_WITH_FIP], interested_channels=["G_1"]
        )

    def test_concatenates_sessions(self):
        """Trials and events cover both sessions, with FIP only from the session that has it."""
        df_trials, df_events, df_fip = self.out
        self.assertEqual(len(set(df_trials["ses_idx"])), 2)
        self.assertEqual(len(set(df_events["ses_idx"])), 2)
        self.assertEqual(len(set(df_fip["ses_idx"])), 1)
        n_trials = sum(
            len(nwb_utils.load_nwb_from_filename(f).trials) for f in [NWB_NO_FIP, NWB_WITH_FIP]
        )
        self.assertEqual(len(df_trials), n_trials)

    def test_interested_channels_limits_fip(self):
        """Only the requested FIP stream is read."""
        self.assertEqual(set(self.out[2]["event"]), {"G_1"})

    def test_accepts_open_nwb_objects(self):
        """An already-open NWB object is used as is."""
        nwb = nwb_utils.load_nwb_from_filename(NWB_NO_FIP)
        df_trials, df_events, df_fip = code_ocean_utils.get_all_df_for_nwb(
            [nwb], interested_channels=None
        )
        self.assertEqual(len(df_trials), len(nwb.trials))
        self.assertEqual(set(df_fip["event"]), {"FIP_rising_time", "FIP_falling_time"})

    def test_session_with_failing_trials_is_skipped(self):
        """A session whose df_trials fails is skipped, and the others are kept."""
        real = nwb_utils.create_df_trials

        def flaky(nwb, *args, **kwargs):
            """Raise for the 697062 session, and build df_trials normally for any other."""
            if "697062" in nwb.session_id:
                raise ValueError("bad trials")
            return real(nwb, *args, **kwargs)

        with mock.patch.object(code_ocean_utils.nwb_utils, "create_df_trials", side_effect=flaky):
            (df_trials, _, _), printed, _ = _capture(
                code_ocean_utils.get_all_df_for_nwb,
                [NWB_NO_FIP, NWB_WITH_FIP],
                interested_channels=["G_1"],
            )
        self.assertEqual(len(set(df_trials["ses_idx"])), 1)
        self.assertIn("Skipping", printed)
        self.assertIn("bad trials", printed)


def _docdb_client(records):
    """Patch MetadataDbClient so its queries return records; returns (patcher, client)."""
    patcher = mock.patch.object(code_ocean_utils, "MetadataDbClient")
    client = patcher.start().return_value
    client.retrieve_docdb_records.return_value = records
    return patcher, client


V1_RECORDS = [
    {"name": "behavior_1_2025-01-01_processed_a", "external_links": {"Code Ocean": ["id-1"]}},
    {"name": "behavior_2_2025-01-02_processed_a", "external_links": {}},
]
V2_RECORDS = [
    {"name": "behavior_1_2025-01-01_processed_a", "other_identifiers": {"Code Ocean": ["id-1"]}},
    {"name": "behavior_2_2025-01-02_processed_a", "other_identifiers": {"Code Ocean": []}},
]


class _GetAssetsBase:
    """Behaviour shared by get_assets_v1 and get_assets_v2 (mixed into the test cases)."""

    func = None
    records = None
    modality_key = None

    def setUp(self):
        """Patch the docDB client, with `self.records` as the query result."""
        self.patcher, self.client = _docdb_client([dict(r) for r in self.records])
        self.addCleanup(self.patcher.stop)

    def _call(self, **kwargs):
        """Run the function, quietly; return (result, filter_query, projection)."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with contextlib.redirect_stdout(io.StringIO()):
                result = type(self).func(**kwargs)
        call = self.client.retrieve_docdb_records.call_args
        return result, call.kwargs["filter_query"], call.kwargs["projection"]

    def test_subject_and_level_filters(self):
        """Subjects become strings in an $in filter, and processed picks derived or raw."""
        _, query, _ = self._call(subjects=[1, 2])
        self.assertEqual(query["subject.subject_id"], {"$in": ["1", "2"]})
        self.assertEqual(query["data_description.data_level"], "derived")
        _, query, _ = self._call(subjects=[1], processed=False)
        self.assertEqual(query["data_description.data_level"], "raw")

    def test_modality_filter(self):
        """Each modality is ANDed in, and an empty list adds no modality filter."""
        _, query, _ = self._call(subjects=[1], modality=["behavior", "fib"])
        self.assertEqual(
            query["$and"],
            [{self.modality_key: "behavior"}, {self.modality_key: "fib"}],
        )
        _, query, _ = self._call(subjects=[1], modality=[])
        self.assertNotIn("$and", query)

    def test_empty_result_returns_none(self):
        """No docDB records returns None and says so."""
        self.client.retrieve_docdb_records.return_value = []
        buf = io.StringIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with contextlib.redirect_stdout(buf):
                result = type(self).func(subjects=[7])
        self.assertIsNone(result)
        self.assertIn("No results found", buf.getvalue())

    def test_code_ocean_asset_id_column(self):
        """The Code Ocean asset id is the first link, or empty when there is none."""
        result, _, _ = self._call(subjects=[1])
        self.assertEqual(list(result["code_ocean_asset_id"]), ["id-1", ""])
        self.assertEqual(
            list(result["session_name"]),
            ["behavior_1_2025-01-01", "behavior_2_2025-01-02"],
        )

    def test_projection_depends_on_subjects_and_input_projection(self):
        """
        Regression test for the `&` precedence bug: with no input_projection the default
        projection is used only when there are no subjects, however many subjects are given,
        and an explicit input_projection is always used when subjects are given.
        """
        _, _, projection = self._call(subjects=[])
        self.assertEqual(projection["name"], 1)
        for n in [1, 2, 3, 4]:
            _, _, projection = self._call(subjects=list(range(n)))
            self.assertIsNone(projection, f"{n} subjects")
        for n in [1, 2, 3]:
            _, _, projection = self._call(subjects=list(range(n)), input_projection={"name": 1})
            self.assertEqual(projection, {"name": 1}, f"{n} subjects")

    def test_extra_filter_is_merged(self):
        """extra_filter is merged into the query."""
        _, query, _ = self._call(subjects=[1], extra_filter={"custom": 5})
        self.assertEqual(query["custom"], 5)


class TestGetAssetsV1(_GetAssetsBase, unittest.TestCase):
    """Tests for get_assets_v1."""

    func = staticmethod(code_ocean_utils.get_assets_v1)
    records = V1_RECORDS
    modality_key = "data_description.modality.abbreviation"

    def test_deprecation_warning(self):
        """v1 warns that it is being phased out."""
        _, _, caught = _capture(code_ocean_utils.get_assets_v1, subjects=[1])
        self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught))

    def test_task_and_stage_filters(self):
        """Task defaults to the four dynamic foraging tasks, and stage is filtered when given."""
        _, query, _ = self._call(subjects=[1])
        self.assertEqual(len(query["session.session_type"]["$in"]), 4)
        _, query, _ = self._call(subjects=[1], task=["Coupled Baiting"], stage=["STAGE_3"])
        self.assertEqual(query["session.session_type"], {"$in": ["Coupled Baiting"]})
        stage_key = "session.stimulus_epochs.output_parameters.task_parameters.stage_in_use"
        self.assertEqual(query[stage_key], {"$in": ["STAGE_3"]})

    def test_duplicates_keep_the_last_by_name_and_warn(self):
        """Duplicate sessions keep the latest processing, with a warning."""
        self.client.retrieve_docdb_records.return_value = [
            {"name": "behavior_1_2025-01-01_processed_a", "external_links": {}},
            {"name": "behavior_1_2025-01-01_processed_b", "external_links": {}},
        ]
        result, _, caught = _capture(code_ocean_utils.get_assets_v1, subjects=[1])
        self.assertEqual(list(result["name"]), ["behavior_1_2025-01-01_processed_b"])
        self.assertTrue(any("Duplicate session" in str(w.message) for w in caught))


class TestGetAssetsV2(_GetAssetsBase, unittest.TestCase):
    """Tests for get_assets_v2."""

    func = staticmethod(code_ocean_utils.get_assets_v2)
    records = V2_RECORDS
    modality_key = "data_description.modalities.abbreviation"

    def test_both_acquisition_versions_use_or(self):
        """By default the v1 and v2 acquisition filters are ORed."""
        _, query, _ = self._call(subjects=[1])
        v1, v2 = query["$or"]
        self.assertEqual(len(v1["acquisition.acquisition_type"]["$in"]), 4)
        self.assertEqual(v2["acquisition.acquisition_type"], "AindDynamicForaging")

    def test_single_acquisition_version(self):
        """Selecting one acquisition version uses only that filter."""
        _, query, _ = self._call(subjects=[1], acquisition_version=["v1"])
        self.assertIn("$in", query["acquisition.acquisition_type"])
        _, query, _ = self._call(subjects=[1], acquisition_version=["v2"])
        self.assertEqual(query["acquisition.acquisition_type"], "AindDynamicForaging")
        self.assertNotIn("$or", query)

    def test_task_and_stage_filters(self):
        """Task and stage are filtered for each acquisition version when given."""
        _, query, _ = self._call(subjects=[1], task=["Coupled Baiting"], stage=["STAGE_3"])
        v1, v2 = query["$or"]
        self.assertEqual(v1["acquisition.acquisition_type"], {"$in": ["Coupled Baiting"]})
        self.assertEqual(
            v2["acquisition.stimulus_epochs.training_protocol_name"], {"$in": ["Coupled Baiting"]}
        )
        for version_filter in (v1, v2):
            self.assertEqual(
                version_filter["acquisition.stimulus_epochs.curriculum_status"],
                {"$in": ["STAGE_3"]},
            )


NAN = np.nan


def _fit(n_choices=4, params=None, n_trials=None):
    """
    Build the dataframe get_mle_model_fitting returns for one fitted session.

    The latent variables are small hand-checkable arrays: q_value and choice_kernel have one
    more column than there are choice trials (the value after the last trial), and
    choice_prob has one column per choice trial. Row 0 is left and row 1 is right.
    """
    k = np.arange(n_choices + 1, dtype=float)
    latent = {
        "q_value": [(0.1 * k).tolist(), (0.5 + 0.1 * k).tolist()],
        "choice_kernel": [(0.01 * k).tolist(), (0.9 - 0.01 * k).tolist()],
        "choice_prob": [
            (0.2 + 0.1 * k[:-1]).tolist(),
            (0.8 - 0.1 * k[:-1]).tolist(),
        ],
    }
    return pd.DataFrame(
        {
            "params": [params or {"learn_rate": 0.3, "softmax_inverse_temperature": 4.0}],
            "qvalue_spread": [0.5],
            "latent_variables": [latent],
            "n_trials": [n_trials if n_trials is not None else n_choices],
        }
    )


def _trials(ses_idx="S1", responses=(0, 1, 2, 1, 0)):
    """Build a minimal df_trials for one session (response 2 means ignored)."""
    return pd.DataFrame({"ses_idx": ses_idx, "animal_response": list(responses)})


def _sessions(*ses_idx, finished_trials=4):
    """Build a minimal df_sess with one row per session id."""
    return pd.DataFrame(
        {
            "subject_id": ["1"] * len(ses_idx),
            "session_date": [f"2025-01-0{i + 1}" for i in range(len(ses_idx))],
            "ses_idx": list(ses_idx),
            "finished_trials": finished_trials,
        }
    )


class TestGetForagingModelInfo(unittest.TestCase):
    """Tests for get_foraging_model_info, with the fitted-model lookup patched out."""

    def _run(self, df_trials, df_sess, fits, **kwargs):
        """Call get_foraging_model_info with get_mle_model_fitting returning `fits`."""
        side_effect = fits if callable(fits) else None
        value = None if callable(fits) else fits
        with mock.patch.object(
            code_ocean_utils, "get_mle_model_fitting", side_effect=side_effect, return_value=value
        ) as fitting:
            result, printed, _ = _capture(
                code_ocean_utils.get_foraging_model_info, df_trials, df_sess, **kwargs
            )
        return result, printed, fitting

    def _assert_col(self, df, col, expected):
        """Assert a column equals the expected values (NaN equals NaN)."""
        np.testing.assert_allclose(df[col].values, expected, atol=1e-9, err_msg=col)

    def test_fills_model_columns_on_choice_trials_only(self):
        """Probabilities, Q-values and kernels land on the choice trials; ignored stays NaN."""
        (df_trials_fm, _), _, _ = self._run(_trials(), _sessions("S1"), _fit())
        self._assert_col(df_trials_fm, "L_prob", [0.2, 0.3, NAN, 0.4, 0.5])
        self._assert_col(df_trials_fm, "R_prob", [0.8, 0.7, NAN, 0.6, 0.5])
        self._assert_col(df_trials_fm, "Q_left", [0.0, 0.1, NAN, 0.2, 0.3])
        self._assert_col(df_trials_fm, "Q_right", [0.5, 0.6, NAN, 0.7, 0.8])
        self._assert_col(df_trials_fm, "L_kernel", [0.0, 0.01, NAN, 0.02, 0.03])
        self._assert_col(df_trials_fm, "R_kernel", [0.9, 0.89, NAN, 0.88, 0.87])

    def test_choice_and_model_name_columns(self):
        """choice_name labels each response, and model_name records the model."""
        (df_trials_fm, _), _, _ = self._run(_trials(), _sessions("S1"), _fit())
        self.assertEqual(
            list(df_trials_fm["choice_name"]), ["left", "right", "ignore", "right", "left"]
        )
        self.assertEqual(set(df_trials_fm["model_name"]), {"QLearning_L2F1_CKfull_softmax"})

    def test_input_is_not_modified(self):
        """The caller's df_trials is copied, not changed."""
        df_trials = _trials()
        before = df_trials.copy()
        self._run(df_trials, _sessions("S1"), _fit())
        pd.testing.assert_frame_equal(df_trials, before)

    def test_session_parameters_are_merged_into_df_sess(self):
        """Fitted parameters and qvalue_spread are added to the session table."""
        (_, df_sess_fm), _, _ = self._run(_trials(), _sessions("S1"), _fit())
        self.assertEqual(df_sess_fm["learn_rate"].iloc[0], 0.3)
        self.assertEqual(df_sess_fm["softmax_inverse_temperature"].iloc[0], 4.0)
        self.assertEqual(df_sess_fm["qvalue_spread"].iloc[0], 0.5)

    def test_looks_up_fit_by_subject_date_and_model(self):
        """The fit is requested with string subject id, session date and the model alias."""
        _, _, fitting = self._run(
            _trials(), _sessions("S1"), _fit(), model_name="QLearning_L2F1_CKfull_softmax"
        )
        fitting.assert_called_once_with(
            subject_id="1", session_date="2025-01-01", agent_alias="QLearning_L2F1_CKfull_softmax"
        )

    def test_model_without_choice_kernel_has_no_kernel_columns(self):
        """A model whose name has no CK gets no kernel columns."""
        (df_trials_fm, _), _, _ = self._run(
            _trials(), _sessions("S1"), _fit(), model_name="QLearning_L1F0_softmax"
        )
        self.assertFalse([c for c in df_trials_fm.columns if c.endswith("_kernel")])
        self._assert_col(df_trials_fm, "L_prob", [0.2, 0.3, NAN, 0.4, 0.5])

    def test_session_without_a_fit_is_skipped(self):
        """A session with no fit keeps NaN model columns, and the other session is filled."""
        df_trials = pd.concat([_trials("S1"), _trials("S2")], ignore_index=True)
        fits = lambda **kw: _fit() if kw["session_date"] == "2025-01-01" else None  # noqa: E731
        (df_trials_fm, df_sess_fm), printed, _ = self._run(
            df_trials, _sessions("S1", "S2"), fits
        )
        s1 = df_trials_fm[df_trials_fm["ses_idx"] == "S1"]
        s2 = df_trials_fm[df_trials_fm["ses_idx"] == "S2"]
        self._assert_col(s1, "L_prob", [0.2, 0.3, NAN, 0.4, 0.5])
        self.assertTrue(s2["L_prob"].isna().all())
        self.assertIn("Skipping S2", printed)
        self.assertTrue(pd.isna(df_sess_fm.loc[df_sess_fm["ses_idx"] == "S2", "learn_rate"]).all())

    def test_no_session_with_a_fit_returns_unchanged_sessions(self):
        """
        Regression test: when no session has a fit, the function used to raise
        KeyError('ses_idx') in the final merge. It now returns the model columns as NaN and
        df_sess unchanged.
        """
        df_sess = _sessions("S1", "S2")
        df_trials = pd.concat([_trials("S1"), _trials("S2")], ignore_index=True)
        (df_trials_fm, df_sess_fm), printed, _ = self._run(df_trials, df_sess, None)
        self.assertTrue(df_trials_fm["L_prob"].isna().all())
        self.assertIn("Skipping S1", printed)
        self.assertIn("Skipping S2", printed)
        pd.testing.assert_frame_equal(df_sess_fm, df_sess)
        self.assertIsNot(df_sess_fm, df_sess)

    def test_incomplete_fits_are_skipped(self):
        """A fit missing params, missing latent variables, or with None latents is skipped."""
        good, other = _fit(), _fit()
        no_params = good.drop(columns=["params"])
        no_latent = good.drop(columns=["latent_variables"])
        none_latent = good.copy()
        none_latent["latent_variables"] = [None]
        df_trials = pd.concat([_trials(f"S{i}") for i in range(4)], ignore_index=True)
        fits = iter([no_params, no_latent, none_latent, other])
        (df_trials_fm, _), printed, _ = self._run(
            df_trials, _sessions("S0", "S1", "S2", "S3"), lambda **kw: next(fits)
        )
        for ses in ["S0", "S1", "S2"]:
            self.assertTrue(df_trials_fm[df_trials_fm["ses_idx"] == ses]["L_prob"].isna().all())
            self.assertIn(f"Skipping {ses}", printed)
        self.assertEqual(df_trials_fm[df_trials_fm["ses_idx"] == "S3"]["L_prob"].notna().sum(), 4)

    def test_trial_count_mismatch_is_skipped(self):
        """A fit for a different number of choice trials is skipped with a message."""
        df_trials = pd.concat([_trials("S1"), _trials("S2")], ignore_index=True)
        fits = iter([_fit(n_choices=3), _fit(n_choices=4)])
        (df_trials_fm, _), printed, _ = self._run(
            df_trials, _sessions("S1", "S2"), lambda **kw: next(fits)
        )
        self.assertTrue(df_trials_fm[df_trials_fm["ses_idx"] == "S1"]["L_prob"].isna().all())
        self.assertIn("does not have matching number of trials", printed)
        self.assertEqual(df_trials_fm[df_trials_fm["ses_idx"] == "S2"]["L_prob"].notna().sum(), 4)

    def test_two_fits_for_one_day_uses_the_one_matching_finished_trials(self):
        """With two fits for a day, the one whose n_trials equals finished_trials is used."""
        wrong = _fit(n_choices=4, params={"learn_rate": 0.9}, n_trials=99)
        right = _fit(n_choices=4, params={"learn_rate": 0.1}, n_trials=4)
        fits = pd.concat([wrong, right], ignore_index=True)
        (_, df_sess_fm), _, _ = self._run(
            _trials(), _sessions("S1", finished_trials=4), fits
        )
        self.assertEqual(df_sess_fm["learn_rate"].iloc[0], 0.1)

    def test_loc_saves_csvs_instead_of_returning(self):
        """With loc, df_sess_fm.csv and df_trials_fm.csv are written and nothing is returned."""
        with tempfile.TemporaryDirectory() as tmp:
            loc = tmp + os.sep
            result, _, _ = self._run(_trials(), _sessions("S1"), _fit(), loc=loc)
            self.assertIsNone(result)
            trials = pd.read_csv(loc + "df_trials_fm.csv", index_col=0)
            sess = pd.read_csv(loc + "df_sess_fm.csv", index_col=0)
        self.assertEqual(len(trials), 5)
        self.assertIn("L_prob", trials.columns)
        self.assertEqual(sess["learn_rate"].iloc[0], 0.3)


if __name__ == "__main__":
    unittest.main()
