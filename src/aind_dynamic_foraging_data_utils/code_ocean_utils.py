"""
Important utility functions for formatting the data
    get_subject_assets
    generate_data_asset_attach_params
    attach_data
    check_data_assets
    add_data_asset_path
    get_all_df_for_nwb
    get_foraging_model_info
"""

import os
import warnings
from typing import Literal

import numpy as np
import pandas as pd
import s3fs
from aind_analysis_arch_result_access.han_pipeline import get_mle_model_fitting
from aind_data_access_api.document_db import MetadataDbClient
from codeocean import CodeOcean
from codeocean.data_asset import DataAssetAttachParams

from aind_dynamic_foraging_data_utils import nwb_utils


def get_assets(metadata_version: Literal["v1", "v2"] = "v1", **kwargs):
    """
    Top level function that queries either docdb v1 or v2
    metadata_version (str) either "v1" or "v2"

    Returns the docDB results for a subject. If duplicate entries exist, take the last
    based on processing time. Skips pavlovian task.
    equivalent to get_assets(subjects=[subject_id])

    subject_id (str or int) subject id to get assets for from docDB
    processed (bool) if True, look for processed assets. If False, look for raw assets
    task (list of strings), if empty, include all task variants: Uncoupled Baiting,
        Coupled Baiting, Uncoupled Without Baiting, Coupled Without Baiting.
        If not empty, only include the task variants provided.
    modality (list of strings), required data modality. If empty list, does not filter
        modalities should the data modality abbreviations, for example: behavior,
        behavior-videos, fib, ecephys
    stage (list of strings), if empty, include all training stages. Otherwise, only
        return stages included in this list. Possible stage names include STAGE_1,
        STAGE_1_WARMUP, STAGE_2, STAGE_3, STAGE_4, STAGE_FINAL, GRADUATED, None
    extra_filter (dict), docdb query
    input_projection, what fields to return. If empty, returns everything unless searching
        for all subjects (subjects = [])
    metadata_version (Literal["v1","v2"]) Which version of the AIND metadata to query
        if metadata_version == "v2", can additionally accept kwarg:
            acquisition_version = ["v1","v2"]

    """
    if metadata_version == "v1":
        warnings.warn(
            "Using metadata v1 will be phased out, switch your workflows now to metadata v2",
            category=DeprecationWarning,
            stacklevel=2,
        )
        return get_assets_v1(**kwargs)
    elif metadata_version == "v2":
        return get_assets_v2(**kwargs)
    else:
        raise ValueError(f"Unknown input argument {metadata_version}")


def get_subject_assets(subject_id, metadata_version: Literal["v1", "v2"] = "v1", **kwargs):
    """
    Returns the docDB results for a subject. If duplicate entries exist, take the last
    based on processing time. Skips pavlovian task.

    equivalent to get_assets(subjects=[subject_id])

    subject_id (str or int) subject id to get assets for from docDB
    processed (bool) if True, look for processed assets. If False, look for raw assets
    task (list of strings), if empty, include all task variants: Uncoupled Baiting,
        Coupled Baiting, Uncoupled Without Baiting, Coupled Without Baiting.
        If not empty, only include the task variants provided.
    modality (list of strings), required data modality. If empty list, does not filter
        modalities should the data modality abbreviations, for example: behavior,
        behavior-videos, fib, ecephys
    stage (list of strings), if empty, include all training stages. Otherwise, only
        return stages included in this list. Possible stage names include STAGE_1,
        STAGE_1_WARMUP, STAGE_2, STAGE_3, STAGE_4, STAGE_FINAL, GRADUATED, None
    extra_filter (dict), docdb query
    input_projection, what fields to return. If empty, returns everything unless searching
        for all subjects (subjects = [])
    metadata_version (Literal["v1","v2"]) Which version of the AIND metadata to query
        if metadata_version == "v2", can additionally accept kwarg:
            acquisition_version = ["v1","v2"]

    Example
    results = get_subject_assets(my_id)
    """
    if metadata_version == "v1":
        warnings.warn(
            "Using metadata v1 will be phased out, switch your workflows now to metadata v2",
            category=DeprecationWarning,
            stacklevel=2,
        )
    return get_assets(subjects=[subject_id], metadata_version=metadata_version, **kwargs)


def get_assets_v1(  # NOQA: C901
    subjects=[],
    processed=True,
    task=[],
    modality=["behavior"],
    stage=[],
    extra_filter={},
    input_projection={},
):
    """
    Returns the docDB results for a subject. If duplicate entries exist, take the last
    based on processing time. Skips pavlovian task.

    subjects (a list of strs or ints) subject ids to get assets for from docDB
    processed (bool) if True, look for processed assets. If False, look for raw assets
    task (list of strings), if empty, include all task variants: Uncoupled Baiting,
        Coupled Baiting, Uncoupled Without Baiting, Coupled Without Baiting.
        If not empty, only include the task variants provided.
    modality (list of strings), required data modality. If empty list, does not filter
        modalities should the data modality abbreviations, for example: behavior,
        behavior-videos, fib, ecephys
    stage (list of strings), if empty, include all training stages. Otherwise, only
        return stages included in this list. Possible stage names include STAGE_1,
        STAGE_1_WARMUP, STAGE_2, STAGE_3, STAGE_4, STAGE_FINAL, GRADUATED, None
    extra_filter (dict), docdb query
    input_projection, what fields to return. If empty, returns everything unless searching
        for all subjects (subjects = [])

    Example
    results = get_assets_v1(subjects=[my_id])
    """
    warnings.warn(
        "Using metadata v1 will be phased out, switch your workflows now to metadata v2",
        category=DeprecationWarning,
        stacklevel=2,
    )
    # Create metadata client
    client = MetadataDbClient(
        host="api.allenneuraldynamics.org", database="metadata_index", collection="data_assets"
    )

    # Query based on subject id
    if len(subjects) == 0:
        print("Query will be slow without explicit subject ids")
        subject_filter = {}
    else:
        subjects = [str(x) for x in subjects]
        subject_filter = {"subject.subject_id": {"$in": subjects}}

    # Do we want processed or raw assets
    if processed:
        processed_filter = {"data_description.data_level": "derived"}
    else:
        processed_filter = {"data_description.data_level": "raw"}

    # Filter by data modality
    if len(modality) > 0:
        modality_filter = {"$and": []}
        for m in modality:
            modality_filter["$and"].append({"data_description.modality.abbreviation": m})
    else:
        modality_filter = {}

    # Filter by task
    if len(task) == 0:
        task = [
            "Uncoupled Baiting",
            "Coupled Baiting",
            "Uncoupled Without Baiting",
            "Coupled Without Baiting",
        ]
    task_filter = {"session.session_type": {"$in": task}}

    # Filter by stage:
    if len(stage) > 0:
        stage_filter = {
            "session.stimulus_epochs.output_parameters.task_parameters.stage_in_use": {"$in": stage}
        }
    else:
        stage_filter = {}

    # What information to return
    if len(input_projection) == 0 and len(subjects) == 0:
        projection = {
            "name": 1,
            "_id": 1,
            "session": 1,
            "session_name": 1,
            "external_links": 1,
            "subject.subject_id": 1,
            **input_projection,
        }
    elif len(input_projection) > 0:
        projection = input_projection
    else:
        projection = None

    # Query
    results = pd.DataFrame(
        client.retrieve_docdb_records(
            filter_query={
                **subject_filter,
                **processed_filter,
                **modality_filter,
                **task_filter,
                **stage_filter,
                **extra_filter,
            },
            projection=projection,
        )
    )

    # If nothing is found, return
    if len(results) == 0:
        print("No results found for {}".format(subjects))
        return

    # look for duplicate entries, taking the last by processing time
    results["session_name"] = [x.split("_processed")[0] for x in results["name"]]
    results = results.sort_values(by="name")
    results_no_duplicates = results.drop_duplicates(subset="session_name", keep="last").copy()

    # If there were duplicates, make a warning and print the duplicates
    if len(results) != len(results_no_duplicates):
        duplicated = results[results.duplicated(subset="session_name", keep=False)]
        warnings.warn("Duplicate session entries in docDB")
        for index, row in duplicated.iterrows():
            print("duplicated: {}".format(row["name"]))

    # Make code ocean ID a column
    results_no_duplicates["code_ocean_asset_id"] = [
        link["Code Ocean"][0] if ("Code Ocean" in link) and (len(link["Code Ocean"]) > 0) else ""
        for link in results_no_duplicates["external_links"]
    ]

    return results_no_duplicates.reset_index(drop=True)


def get_assets_v2(  # NOQA C901
    subjects=[],
    processed=True,
    task=[],
    modality=["behavior"],
    stage=[],
    acquisition_version=["v1", "v2"],
    extra_filter={},
    input_projection={},
):
    """
    Returns the docDB v2 results for a subject. If duplicate entries exist, take the last
    based on processing time. Skips pavlovian task.

    subjects (a list of strs or ints) subject ids to get assets for from docDB
    processed (bool) if True, look for processed assets. If False, look for raw assets
    task (list of strings), if empty, include all task variants: Uncoupled Baiting,
        Coupled Baiting, Uncoupled Without Baiting, Coupled Without Baiting.
        If not empty, only include the task variants provided.
    modality (list of strings), required data modality. If empty list, does not filter
        modalities should the data modality abbreviations, for example: behavior,
        behavior-videos, fib, ecephys
    stage (list of strings), if empty, include all training stages. Otherwise, only
        return stages included in this list. Possible stage names include STAGE_1,
        STAGE_1_WARMUP, STAGE_2, STAGE_3, STAGE_4, STAGE_FINAL, GRADUATED, None
    acquisition_version (list of strings), which acquisition version to search for, can be
        "v1" and or "v2"
    extra_filter (dict), docdb query
    input_projection, what fields to return. If empty, returns everything unless searching
        for all subjects (subjects = [])

    Example
    results = get_assets_v2(subjects=[my_id])
    """
    # Create metadata client
    client = MetadataDbClient(host="api.allenneuraldynamics.org", version="v2")

    # Query based on subject id
    if len(subjects) == 0:
        print("Query will be slow without explicit subject ids")
        subject_filter = {}
    else:
        subjects = [str(x) for x in subjects]
        subject_filter = {"subject.subject_id": {"$in": subjects}}

    # Do we want processed or raw assets
    if processed:
        processed_filter = {"data_description.data_level": "derived"}
    else:
        processed_filter = {"data_description.data_level": "raw"}

    # Filter by data modality
    if len(modality) > 0:
        modality_filter = {"$and": []}
        for m in modality:
            modality_filter["$and"].append({"data_description.modalities.abbreviation": m})
    else:
        modality_filter = {}

    # Filter by task and stage
    if "v1" in acquisition_version:
        # Filter by Task
        if len(task) == 0:
            task = [
                "Uncoupled Baiting",
                "Coupled Baiting",
                "Uncoupled Without Baiting",
                "Coupled Without Baiting",
            ]
        task_filter = {"acquisition.acquisition_type": {"$in": task}}

        # Filter by Stage
        if len(stage) > 0:
            stage_filter = {"acquisition.stimulus_epochs.curriculum_status": {"$in": stage}}
        else:
            stage_filter = {}

        # Combine Filters
        v1_filter = {**task_filter, **stage_filter}
    if "v2" in acquisition_version:
        # Filter by Task
        if len(task) > 0:
            task_filter = {
                "acquisition.stimulus_epochs.training_protocol_name": {"$in": task},
                "acquisition.acquisition_type": "AindDynamicForaging",
            }
        else:
            task_filter = {
                "acquisition.acquisition_type": "AindDynamicForaging",
            }

        # Filter by Stage
        if len(stage) > 0:
            stage_filter = {"acquisition.stimulus_epochs.curriculum_status": {"$in": stage}}
        else:
            stage_filter = {}

        # Combine filters
        v2_filter = {**task_filter, **stage_filter}

    # Determine which acquisition system to filter for
    if ("v1" in acquisition_version) & ("v2" in acquisition_version):
        task_filter = {"$or": [v1_filter, v2_filter]}
    elif "v1" in acquisition_version:
        task_filter = v1_filter
    else:
        task_filter = v2_filter

    # What information to return
    if len(input_projection) == 0 and len(subjects) == 0:
        projection = {
            "name": 1,
            "_id": 1,
            "subject.subject_id": 1,
            "other_identifiers": 1,
            **input_projection,
        }
    elif len(input_projection) > 0:
        projection = input_projection
    else:
        projection = None

    # extra_filter,
    results = pd.DataFrame(
        client.retrieve_docdb_records(
            filter_query={
                **subject_filter,
                **processed_filter,
                **modality_filter,
                **task_filter,
                **extra_filter,
            },
            projection=projection,
        )
    )

    # If nothing is found, return
    if len(results) == 0:
        print("No results found for {}".format(subjects))
        return

    # look for duplicate entries, taking the last by processing time
    results["session_name"] = [x.split("_processed")[0] for x in results["name"]]
    results = results.sort_values(by="name")
    results_no_duplicates = results.drop_duplicates(subset="session_name", keep="last").copy()

    # If there were duplicates, make a warning and print the duplicates
    if len(results) != len(results_no_duplicates):
        duplicated = results[results.duplicated(subset="session_name", keep=False)]
        warnings.warn("Duplicate session entries in docDB")
        for index, row in duplicated.iterrows():
            print("duplicated: {}".format(row["name"]))

    # Make code ocean ID a column
    results_no_duplicates["code_ocean_asset_id"] = [
        link["Code Ocean"][0] if ("Code Ocean" in link) and (len(link["Code Ocean"]) > 0) else ""
        for link in results_no_duplicates["other_identifiers"]
    ]

    return results_no_duplicates.reset_index(drop=True)


def generate_data_asset_attach_params(data_asset_IDs, mount_point=None):
    """
    generate_data_asset_attach_params is a helper function for attach_data
    data_asset_IDs:  list of data asset IDs, i.e. the 16 hash string for the data asset in CO.
    mount_point: the mount point (folder) for the data asset. Default is None.
    """
    warnings.warn(
        "generate_data_assets_attach_params is Deprecated. "
        + "We no longer recommend programmatically attaching assets. "
        + "Instead attach manually or use the s3 location directly",
        category=DeprecationWarning,
        stacklevel=2,
    )
    data_assets = []
    for ID in data_asset_IDs:
        if mount_point:
            data_assets.append(DataAssetAttachParams(id=ID, mount=mount_point))
        else:
            data_assets.append(DataAssetAttachParams(id=ID))
    return data_assets


def attach_data(data_asset_IDs, token_name="CUSTOM_KEY"):
    """
    attach_data attaches a list of data_asset_ID to the capsule.
    data_asset_IDs: list of data asset IDs, i.e. the 16 hash string for the data asset in CO.
    token_name: the name of the token in the environment variable. Default is CUSTOM_KEY.
                see more info here:
                https://docs.codeocean.com/user-guide/code-ocean-api/authentication#to-create-an-access-token

    Note that the list of data_asset_IDs should be <100 or you may risk CO crashing.
    Example
    results = get_subject_assets(my_id)
    co_assets = attach_data(results['code_ocean_asset_id'].values)
    """
    warnings.warn(
        "attach_data is Deprecated. "
        + "We no longer recommend programmatically attaching assets. "
        + "Instead attach manually or use the s3 location directly",
        category=DeprecationWarning,
        stacklevel=2,
    )

    # Check for too many assets
    if len(data_asset_IDs) > 100:
        warnings.warn(
            "Attaching more than 100 data assets at one time may crash Code Ocean. "
            + "Please batch data into 100 sessions per call"
        )
        return

    # Get asset attach params
    data_assets = generate_data_asset_attach_params(data_asset_IDs, mount_point=None)

    # Configure api
    token = os.getenv(token_name)
    if not token:
        warnings.warn("no token found. please create token")
        return
    client = CodeOcean(domain="https://codeocean.allenneuraldynamics.org", token=token)
    capsule_id = os.getenv("CO_CAPSULE_ID")

    # Try to attach all assets
    try:
        results = client.capsules.attach_data_assets(
            capsule_id=capsule_id,
            attach_params=data_assets,
        )
        return results
    except Exception as e:
        print(e)
        print("Attaching assets in a batch failed, trying individually")

    # Try to attach assets one by one (slow)
    for asset in data_assets:
        try:
            results = client.capsules.attach_data_assets(
                capsule_id=capsule_id,
                attach_params=[asset],
            )
        except Exception as e:
            print("Could not attach this asset: {}".format(e.data[0]))
    return results


def check_data_assets(co_assets, data_asset_IDs):
    """
    co_assets: a list of DataAssetAttachResults, produced by attach_data()
    data_asset_IDs: a list of code ocean Data Assets, passed into attach_data()
    This function is delicate because CO is strange about "ready",
    but its a useful quick check
    """
    warnings.warn(
        "check_data_assets is Deprecated. "
        + "We no longer recommend programmatically attaching assets. "
        + "Instead attach manually or use the s3 location directly",
        category=DeprecationWarning,
        stacklevel=2,
    )
    if all([x.ready for x in co_assets if x.id in data_asset_IDs]):
        print("all data assets are ready")
    else:
        print("some data assets are not ready")


def add_data_asset_path(results):
    """
    Adds the dataasset filepath to the dataframe
    Example
    results = get_subject_assets(my_id)
    results = add_data_asset_path(results)
    """
    results["data_path"] = [
        os.path.abspath(os.path.join(os.sep, "data", x["name"], "nwb", x["session_name"] + ".nwb"))
        for index, x in results.iterrows()
    ]
    return results


def add_s3_location(results):
    """
    Adds the s3 location of the NWB file to the datafraome
    example:
    results = add_s3_location(results)
    """
    s3_locations = []
    s3_file_system = s3fs.S3FileSystem()
    file_extension = ".nwb"
    for index, row in results.iterrows():
        location = s3_file_system.glob(f"{row['location']}/**/*{file_extension}")
        if len(location) > 0:
            s3_locations.append(f"s3://{location[0]}")
        else:
            # Check a second location for off-pipeline data
            second_file_extension = ".nwb.zarr"
            second_location = s3_file_system.glob(f"{row['location']}/*{second_file_extension}")
            if len(second_location) > 0:
                s3_locations.append(f"s3://{second_location[0]}")
            else:
                print("Warning, could not find s3 NWB location")
                s3_locations.append("")
    results["s3_nwb_location"] = s3_locations
    return results


def get_all_df_for_nwb(filename_sessions, interested_channels=None, ignore_events=None):
    """
    get_all_df_for_nwb gets all the dataframes for the NWB and
    returns the df_trials, df_events, df_fip

    Args:
        filename_sessions: the NWB files to read, as paths or as already-open NWB
            objects (an open object is used as-is, so its file is not re-read)
        interested_channels (list of str): full FIP stream names to keep, e.g.
            ["G_0_dff-bright_mc-iso-IRLS", ...]. Only these are read out of each
            file (see create_df_fip). None or [] reads every fiber stream.
        ignore_events (list): events in nwb.acquistiton to ignore when creating the
            events table. Defaults to ignoring everything but lick and reward times

    Returns:
        df_trials (pd.DataFrame): dataframe with each row a trial from sessions
        df_events (pd.DataFrame): dataframe with each row an event from sessions
        df_fip (pd.DataFrame): dataframe with each row a timepoint for a signal from sessions
    """
    print(f"Saving channels: {interested_channels}")

    # Lists to collect session-level DataFrames
    list_df_trials = []
    list_df_events = []
    list_df_fip = []

    for idx, nwb_file in enumerate(filename_sessions):
        nwb = nwb_utils.load_nwb_from_filename(nwb_file)
        # read from the loaded nwb, not nwb_file, so filename_sessions may hold
        # already-open NWB objects as well as paths
        full_ses_idx = nwb.session_id.replace("behavior_", "")
        ses_idx = full_ses_idx.rsplit("_", 1)[0]
        print(f"CURRENTLY RUNNING {idx+1}/{len(filename_sessions)}: {full_ses_idx}")
        print("--------------------------------------------------")

        # Try to process df_trials, df_fip, df_events, otherwise go to next nwb_file

        # Trials
        try:
            df_ses_trials = nwb_utils.create_df_trials(nwb)
            list_df_trials.append(df_ses_trials)
        except Exception as e:
            print(f"Skipping {ses_idx} due to error in df_trials: {e}")
            continue

        # FIP
        try:
            # narrowed inside create_df_fip so the unwanted streams are never read,
            # rather than read and then dropped
            df_ses_fip = nwb_utils.create_df_fip(
                nwb, tidy=True, interested_channels=interested_channels
            )
            list_df_fip.append(df_ses_fip)
        except Exception as e:
            print(f"Skipping {ses_idx} due to error in df_fip: {e}")
            continue

        # Events
        try:
            df_ses_events = nwb_utils.create_df_events(nwb, ignore=ignore_events)
            df_ses_events["ses_idx"] = ses_idx  # Add session identifier
            list_df_events.append(df_ses_events)
        except Exception as e:
            print(f"Skipping {ses_idx} due to error in df_events: {e}")
            continue

    # Concatenate all collected DataFrames
    df_trials = pd.concat(list_df_trials, axis=0).reset_index(drop=True)
    df_events = pd.concat(list_df_events, axis=0).reset_index(drop=True)
    df_fip = pd.concat(list_df_fip, axis=0).reset_index(drop=True)

    return (df_trials, df_events, df_fip)


def get_foraging_model_info(
    df_trials, df_sess, loc=None, model_name="QLearning_L2F1_CKfull_softmax"
):
    """
    get_foraging_model_info: retrieves fitted foraging_model information
    df_trials: dataframe for trials (1 row per trials) from nwb_utils.create df_trials.
               saved df_trials_fm will have L_prob, R_prob, Q_left, Q_right
               (if choice kernel in model), L_kernel, R_kernel, and choice_name
    df_sess: dataframe for sessions (1 row per session) from nwb_utils.create_df_sessions
               saved df_sess_fm will have parameters fitted for each mouse.
    loc: location to save the updated df_trials, df_sess with suffix `_fm.csv`.
                If given, we will save, otherwise we will return the dataframes
    model_name: model alias to get the model information

    """
    print(f"Retrieving foraging model {model_name}")
    df_trials_fm = df_trials.copy()
    df_trials_fm["choice_name"] = df_trials_fm["animal_response"].map(
        {1: "right", 0: "left", 2: "ignore"}
    )

    df_trials_fm["model_name"] = model_name
    df_trials_fm["L_prob"] = np.nan
    df_trials_fm["R_prob"] = np.nan
    df_trials_fm["Q_left"] = np.nan
    df_trials_fm["Q_right"] = np.nan

    # check if CK is in model_name, if so, add df_trials_fm['L_kernel]
    if "CK" in model_name:
        df_trials_fm["L_kernel"] = np.nan
        df_trials_fm["R_kernel"] = np.nan

    df_sess_params = []
    for index, sess_i in df_sess.iterrows():
        df = get_mle_model_fitting(
            subject_id=str(sess_i["subject_id"]),
            session_date=str(sess_i["session_date"]),
            agent_alias=model_name,
        )
        sess_idx = str(sess_i["ses_idx"])

        # edge case of two sessions in one day
        if df is not None and len(df) > 1:
            num_trials_for_nwb = sess_i.finished_trials
            df = df.query(f"n_trials == {num_trials_for_nwb}").reset_index()

        if (
            df is None
            or df.get("params") is None
            or df.get("latent_variables") is None
            or df["latent_variables"][0] is None
        ):
            print(
                f"Skipping {sess_idx}. Fitted model {model_name}, \
                 params, or latent variables not found for this session"
            )
            continue  # skip if no model fits is found for this session

        # Fitted parameters
        params = df["params"][0]
        params["qvalue_spread"] = float(df["qvalue_spread"].iloc[0])
        params["ses_idx"] = str(sess_i["ses_idx"])
        df_sess_params.append(params)

        # Fitted latent variables
        fitted_latent = df["latent_variables"][0]

        # pull the information
        mouse_choice_idx = df_trials_fm.index[
            (df_trials_fm["ses_idx"] == sess_idx) & (df_trials_fm["animal_response"] < 2)
        ]

        # Add check on mouse_choice_idx and length of choice_prob

        qvals = np.array(fitted_latent["q_value"]).astype(float)
        choice_kernel = np.array(fitted_latent["choice_kernel"]).astype(float)
        choice_prob = np.array(fitted_latent["choice_prob"]).astype(float)

        if len(mouse_choice_idx) != np.shape(choice_prob)[1]:
            print(
                f"Skipping {sess_idx}. Fitted model {model_name} \
                  does not have matching number of trials"
            )
            continue  # skip if the fitted choices do not match number of trials

        df_trials_fm.loc[mouse_choice_idx, "L_prob"] = choice_prob[0, :]
        df_trials_fm.loc[mouse_choice_idx, "R_prob"] = choice_prob[1, :]
        df_trials_fm.loc[mouse_choice_idx, "Q_left"] = qvals[0, :-1]
        df_trials_fm.loc[mouse_choice_idx, "Q_right"] = qvals[1, :-1]

        if "CK" in model_name:
            df_trials_fm.loc[mouse_choice_idx, "L_kernel"] = choice_kernel[0, :-1]
            df_trials_fm.loc[mouse_choice_idx, "R_kernel"] = choice_kernel[1, :-1]

    if df_sess_params:
        df_sess_fm = df_sess.merge(pd.DataFrame(df_sess_params), how="left", on=["ses_idx"])
    else:
        # no session had a fit: an empty frame has no ses_idx column to merge on, so
        # return the sessions unchanged (no fitted-parameter columns)
        df_sess_fm = df_sess.copy()

    if loc:
        df_sess_fm.to_csv(loc + "df_sess_fm.csv")
        df_trials_fm.to_csv(loc + "df_trials_fm.csv")

    else:
        return df_trials_fm, df_sess_fm
