import gzip
import io
import json
import mimetypes
import os
import pickle
from copy import deepcopy
from datetime import datetime
from multiprocessing.pool import ThreadPool
from tempfile import mkdtemp, mkstemp
from threading import Thread
from time import time
from typing import Dict, Union, Optional, Sequence, Callable, TYPE_CHECKING, Any
from urllib.parse import quote, urlparse
from zipfile import ZipFile, ZIP_DEFLATED

import yaml
from PIL import Image
from pathlib2 import Path

from ..backend_api import Session
from ..backend_api.services import tasks
from ..backend_interface.metrics.events import UploadEvent
from ..config import deferred_config, config
from ..config.defs import BLOCK_PICKLED_ARTIFACTS
from ..debugging.log import LoggerRoot
from ..storage.helper import remote_driver_schemes
from ..storage.filepaths import get_common_path
from ..storage.size import format_size
from ..storage.util import get_configured_zip_compression
from ..storage.hashing import sha256sum
from ..utilities.process.mp import SafeEvent, ForkSafeRLock
from ..utilities.proxy_object import LazyEvalWrapper

try:
    import pandas as pd

    DataFrame = pd.DataFrame
except ImportError:
    pd = None
    DataFrame = None
try:
    import numpy as np
except ImportError:
    np = None
try:
    from pathlib import Path as pathlib_Path  # noqa
except ImportError:
    pathlib_Path = None
if TYPE_CHECKING:
    import pandas


class ArtifactIntegrityError(ValueError):
    """
    Raised when the hash of a local file does not match its metadata.
    """

    pass


class BlockedArtifactTypeError(ValueError):
    """
    Raised when an artifact is blocked from being downloaded due to its type.
    """

    def __init__(
        self,
        artifact_filepath: str,
        artifact_type: str,
        content_type: str,
        comment: str = "",
    ):
        super().__init__(
            f"The artifact '{artifact_filepath}' of type '{artifact_type}' and content type '{content_type}' "
            f"cannot be downloaded. "
            f"{comment}"
        )


class BlockedPickledArtifactError(BlockedArtifactTypeError):
    """
    Raised when a pickled artifact is blocked from being downloaded via configuration.
    """

    def __init__(
        self,
        artifact_filepath: str,
        artifact_type: str,
        content_type: str,
        blocked_by_get_argument: bool,
    ):
        super().__init__(
            artifact_filepath=artifact_filepath,
            artifact_type=artifact_type,
            content_type=content_type,
            comment=(
                "Use 'Artifact.get' with the argument 'block_pickled_artifacts=False' to download this artifact."
                if blocked_by_get_argument
                else (
                    "To allow download, set 'sdk.storage.block_pickled_artifacts' configuration option to 'False'"
                    f" or use the environment variable '{BLOCK_PICKLED_ARTIFACTS.key}=False'"
                )
            )
        )


class Artifact:
    """
    Read-Only Artifact object
    """

    _not_set = object()
    _block_pickled_artifacts: bool = (
        BLOCK_PICKLED_ARTIFACTS.get()
        or deferred_config(
            "storage.block_pickled_artifacts",
            False,
        )
    )

    @property
    def url(self) -> str:
        """
        :return: The URL of uploaded artifact.
        """
        return self._url

    @property
    def name(self) -> str:
        """
        :return: The name of artifact.
        """
        return self._name

    @property
    def size(self) -> int:
        """
        :return: The size in bytes of artifact.
        """
        return self._size

    @property
    def type(self) -> str:
        """
        :return: The type (str) of of artifact.
        """
        return self._type

    @property
    def mode(self) -> str:
        # noqa: F821
        """
        :return: The mode (str) of of artifact: "input" or "output".
        """
        return self._mode

    @property
    def hash(self) -> str:
        """
        :return: SHA2 hash (str) of of artifact content.
        """
        return self._hash

    @property
    def timestamp(self) -> datetime:
        """
        :return: Timestamp (datetime) of uploaded artifact.
        """
        return self._timestamp

    @property
    def metadata(self) -> Optional[Dict[str, str]]:
        """
        :return: Key/Value dictionary attached to artifact.
        """
        return self._metadata

    @property
    def preview(self) -> str:
        """
        :return: A string (str) representation of the artifact.
        """
        return self._preview

    def __init__(self, artifact_api_object: "tasks.Artifact") -> None:
        """
        construct read-only object from api artifact object

        :param tasks.Artifact artifact_api_object:
        """
        self._name = artifact_api_object.key
        self._size = artifact_api_object.content_size
        self._type = artifact_api_object.type
        self._mode = artifact_api_object.mode
        self._url = artifact_api_object.uri
        self._hash = artifact_api_object.hash
        self._timestamp = datetime.fromtimestamp(artifact_api_object.timestamp or 0)
        self._metadata = dict(artifact_api_object.display_data) if artifact_api_object.display_data else {}
        self._preview = artifact_api_object.type_data.preview if artifact_api_object.type_data else None
        self._content_type = artifact_api_object.type_data.content_type if artifact_api_object.type_data else None
        self._object = self._not_set

    def get(
        self,
        force_download: bool = False,
        deserialization_function: Optional[Callable[[bytes], Any]] = None,
        block_unsafe_artifacts: bool = False,
    ) -> Any:
        """
        Return an object constructed from the artifact file

        Currently supported types: Numpy.array, pandas.DataFrame, PIL.Image, dict.
        Supported content types are:
            - dict - ``.json``, ``.yaml``
            - pandas.DataFrame - ``.csv.gz``, ``.parquet``, ``.feather``, ``.pickle``
            - numpy.ndarray - ``.npz``, ``.csv.gz``
            - PIL.Image - whatever content types PIL supports
        All other types will return a pathlib2.Path object pointing to a local copy of the artifacts file
        (or directory). In case the content of a supported type could not be parsed, a pathlib2.Path object
        pointing to a local copy of the artifacts file (or directory) will be returned

        :param bool force_download: download file from remote even if exists in local cache
        :param Callable[bytes, object] deserialization_function: A deserialization function that takes one parameter
            of type `bytes`, which represents the serialized object.
            This function should return the deserialized object.
            Useful when the artifact was uploaded using a custom serialization function when calling the
            `Task.upload_artifact` method with the `serialization_function` argument.
        :param bool block_unsafe_artifacts: When set to True, triggers a raised BlockedArtifactTypeError
            if an unsafe file format is attempted to be downloaded. Ignored if set to False (default).
        :return: Usually, one of the following objects:

          - Numpy.array
          - pandas.DataFrame
          - PIL.Image
          - dict (json)
          - pathlib2.Path.

            An object with an arbitrary type may also be returned if it was serialized
            (using pickle or a custom serialization function).
        """
        if self._object is not self._not_set:
            return self._object

        local_file = self.get_local_copy(raise_on_error=True, force_download=force_download)
        pickled_artifacts_are_blocked = block_unsafe_artifacts or self._block_pickled_artifacts

        # noinspection PyBroadException
        try:
            if deserialization_function:
                with open(local_file, "rb") as f:
                    self._object = deserialization_function(f.read())
            elif self.type == "numpy" and np:
                if self._content_type == "text/csv":
                    self._object = np.genfromtxt(local_file, delimiter=",")
                else:
                    if pickled_artifacts_are_blocked:
                        raise BlockedPickledArtifactError(
                            artifact_filepath=local_file,
                            artifact_type=self.type,
                            content_type=self._content_type,
                            blocked_by_get_argument=block_unsafe_artifacts,
                        )
                    self.verify_pickle_file_integrity(local_file=local_file)

                    self._object = np.load(local_file)[self.name]
            elif self.type == Artifacts._pd_artifact_type or self.type == "pandas" and pd:
                if self._content_type == "application/parquet":
                    self._object = pd.read_parquet(local_file)
                elif self._content_type == "application/feather":
                    self._object = pd.read_feather(local_file)
                elif self._content_type == "application/pickle":
                    if pickled_artifacts_are_blocked:
                        raise BlockedPickledArtifactError(
                            artifact_filepath=local_file,
                            artifact_type=self.type,
                            content_type=self._content_type,
                            blocked_by_get_argument=block_unsafe_artifacts,
                        )

                    self.verify_pickle_file_integrity(local_file=local_file)
                    self._object = pd.read_pickle(local_file)
                elif self.type == Artifacts._pd_artifact_type:
                    self._object = pd.read_csv(local_file)
                else:
                    self._object = pd.read_csv(local_file, index_col=[0])
            elif self.type == "image":
                self._object = Image.open(local_file)
            elif self.type == "JSON" or self.type == "dict":
                with open(local_file, "rt") as f:
                    if self.type == "JSON" or self._content_type == "application/json":
                        self._object = json.load(f)
                    else:
                        self._object = yaml.safe_load(f)
            elif self.type == "string":
                with open(local_file, "rt") as f:
                    self._object = f.read()
            elif self.type == "pickle":
                if pickled_artifacts_are_blocked:
                    raise BlockedPickledArtifactError(
                        artifact_filepath=local_file,
                        artifact_type=self.type,
                        content_type=self._content_type,
                        blocked_by_get_argument=block_unsafe_artifacts,
                    )

                self.verify_pickle_file_integrity(local_file=local_file)
                with open(local_file, "rb") as f:
                    self._object = pickle.load(f)
        except Exception as e:
            LoggerRoot.get_base_logger().warning(
                f'Encountered {type(e).__name__}("{e}") when getting artifact '
                f"with type {self.type} and content type {self._content_type}"
            )

        if self._object is self._not_set:
            missing_package = {"pandas": pd, "numpy": np}.get(self.type, True)
            if missing_package is None:
                LoggerRoot.get_base_logger().warning(
                    f"Artifact '{self.name}' is of type '{self.type}', but {self.type} is not installed in this "
                    f"environment - returning a local file path instead of the object. "
                    f"Install {self.type} (e.g. add it to this step's `packages`) to get the deserialized object."
                )
            local_file = Path(local_file)
            self._object = local_file

        return self._object

    def get_local_copy(
        self,
        extract_archive: bool = True,
        raise_on_error: bool = False,
        force_download: bool = False,
    ) -> str:
        """
        :param bool extract_archive: If True and artifact is of type 'archive' (compressed folder),
            the returned path will be a temporary folder containing the archive content
        :param bool raise_on_error: If True and the artifact could not be downloaded,
            raise ValueError, otherwise return None on failure and output log warning.
        :param bool force_download: download file from remote even if exists in local cache
        :raise: Raises error if local copy not found.
        :return: A local path to a downloaded copy of the artifact.
        """
        from clearml.storage import StorageManager

        local_copy = StorageManager.get_local_copy(
            remote_url=self.url,
            extract_archive=extract_archive and self.type == "archive",
            name=self.name,
            force_download=force_download,
        )
        if raise_on_error and local_copy is None:
            raise ValueError(f"Could not retrieve a local copy of artifact {self.name}, failed downloading {self.url}")

        return local_copy

    def verify_pickle_file_integrity(self, local_file: str) -> None:
        """
        Verifies the integrity of the local file by comparing its hash against the hash of the artifact.

        :param str local_file: The path to the local copy of the artifact file
            to be verified.
        :raise ValueError: Raised if the calculated hash of the local file
            does not match the expected hash stored in the artifact metadata,
            indicating a corrupted or tampered file.
        """
        if self.hash:
            file_hash, _ = sha256sum(
                local_file,
                block_size=Artifacts._hash_block_size,
            )
            if self.hash != file_hash:
                raise ArtifactIntegrityError("Incorrect pickle file hash. The artifact file might be corrupted.")

    def __repr__(self) -> str:
        return str(
            {
                "name": self.name,
                "size": self.size,
                "type": self.type,
                "mode": self.mode,
                "url": self.url,
                "hash": self.hash,
                "timestamp": self.timestamp,
                "metadata": self.metadata,
                "preview": self.preview,
            }
        )


class Artifacts:
    max_preview_size_bytes = 65536

    _flush_frequency_sec = 300.0
    _max_tmp_file_replace_attemps = 3
    # notice these two should match
    _save_format = ".csv.gz"
    _compression = "gzip"
    # hashing constants
    _hash_block_size = 65536
    _pd_artifact_type = "data-audit-table"
    _default_pandas_dataframe_extension_name = deferred_config(
        "development.artifacts.default_pandas_dataframe_extension_name", None
    )

    class _ProxyDictWrite(dict):
        """Dictionary wrapper that updates an arguments instance on any item set in the dictionary"""

        def __init__(
            self,
            artifacts_manager: "Artifacts",
            *args: Any,
            **kwargs: Any,
        ) -> None:
            super(Artifacts._ProxyDictWrite, self).__init__(*args, **kwargs)
            self._artifacts_manager = artifacts_manager
            # list of artifacts we should not upload (by name & weak-reference)
            self.artifact_metadata = {}
            # list of hash columns to calculate uniqueness for the artifacts
            self.artifact_hash_columns = {}

        def __setitem__(self, key: Any, value: Any) -> None:
            # check that value is of type pandas
            if pd and isinstance(value, pd.DataFrame):
                super(Artifacts._ProxyDictWrite, self).__setitem__(key, value)

                if self._artifacts_manager:
                    self._artifacts_manager.flush()
            else:
                raise ValueError("Artifacts currently support pandas.DataFrame objects only")

        def unregister_artifact(self, name: str) -> None:
            self.artifact_metadata.pop(name, None)
            self.pop(name, None)

        def add_metadata(self, name: str, metadata: dict) -> None:
            self.artifact_metadata[name] = deepcopy(metadata)

        def get_metadata(self, name: str) -> Optional[Dict[str, str]]:
            return self.artifact_metadata.get(name)

        def add_hash_columns(self, artifact_name: str, hash_columns: Union[bool, Sequence[str]]) -> None:
            self.artifact_hash_columns[artifact_name] = hash_columns

        def get_hash_columns(self, artifact_name: str) -> Optional[Sequence[str]]:
            return self.artifact_hash_columns.get(artifact_name)

    @property
    def registered_artifacts(self) -> Dict[str, Artifact]:
        return self._artifacts_container

    @property
    def summary(self) -> str:
        return self._summary

    def __init__(self, task: Any) -> None:
        self._task = task
        # notice the double link, this is important since the Artifact
        # dictionary needs to signal the Artifacts base on changes
        self._artifacts_container = self._ProxyDictWrite(self)
        self._last_artifacts_upload = {}
        self._unregister_request = set()
        self._thread = None
        self._flush_event = SafeEvent()
        self._exit_flag = False
        self._summary = ""
        self._temp_folder = []
        self._task_artifact_list = []
        self._task_edit_lock = ForkSafeRLock()
        self._storage_prefix = None
        self._task_name = None
        self._project_name = None
        self._temp_files_lookup = {}

    def register_artifact(
        self,
        name: str,
        artifact: DataFrame,
        metadata: Optional[dict] = None,
        uniqueness_columns: Union[bool, Sequence[str]] = True,
    ) -> None:
        """
        :param str name: name of the artifacts. Notice! it will override previous artifacts if name already exists.
        :param pandas.DataFrame artifact: artifact object, supported artifacts object types: pandas.DataFrame
        :param dict metadata: dictionary of key value to store with the artifact (visible in the UI)
        :param list uniqueness_columns: list of columns for artifact uniqueness comparison criteria. The default value
            is True, which equals to all the columns (same as artifact.columns).
        """
        # currently we support pandas.DataFrame (which we will upload as csv.gz)
        if name in self._artifacts_container:
            LoggerRoot.get_base_logger().info(f'Register artifact, overwriting existing artifact "{name}"')
        self._artifacts_container.add_hash_columns(
            name,
            list(artifact.columns if uniqueness_columns is True else uniqueness_columns),
        )
        self._artifacts_container[name] = artifact
        if metadata:
            self._artifacts_container.add_metadata(name, metadata)

    def unregister_artifact(self, name: str) -> None:
        # Remove artifact from the watch list
        self._unregister_request.add(name)
        self.flush()

    def upload_artifact(
        self,
        name: str,
        artifact_object: Optional[Any] = None,
        metadata: Optional[dict] = None,
        preview: Optional[str] = None,
        delete_after_upload: bool = False,
        auto_pickle: Optional[bool] = None,
        wait_on_upload: bool = False,
        extension_name: Optional[str] = None,
        serialization_function: Optional[Callable[[Any], Union[bytes, bytearray]]] = None,
        sort_keys: bool = True,
    ) -> bool:
        if not Session.check_min_api_version("2.3"):
            LoggerRoot.get_base_logger().warning(
                "Artifacts not supported by your ClearML-server version, please upgrade to the latest server version"
            )
            return False

        if name in self._artifacts_container:
            raise ValueError(f"Artifact by the name of {name} is already registered, use register_artifact")

        if auto_pickle is None:
            auto_pickle = bool(config.get("development.artifacts.auto_pickle", False))

        # cast preview to string
        if preview is not None and not (isinstance(preview, bool) and preview is False):
            preview = str(preview)

        # evaluate lazy proxy object
        if isinstance(artifact_object, LazyEvalWrapper):
            # noinspection PyProtectedMember
            artifact_object = LazyEvalWrapper._load_object(artifact_object)

        pathlib_types = (
            (
                Path,
                pathlib_Path,
            )
            if pathlib_Path is not None
            else (Path,)
        )
        local_filename = None

        # try to convert string Path object (it might reference a file/folder)
        # don't try to serialize long texts.
        if isinstance(artifact_object, str) and artifact_object and len(artifact_object) < 2048:
            # noinspection PyBroadException
            try:
                artifact_path = Path(artifact_object)
                if artifact_path.exists():
                    artifact_object = artifact_path
                elif "*" in artifact_object or "?" in artifact_object:
                    # hackish, detect wildcard in tr files
                    folder = Path("").joinpath(*artifact_path.parts[:-1])
                    if folder.is_dir() and folder.parts:
                        wildcard = artifact_path.parts[-1]
                        if list(Path(folder).rglob(wildcard)):
                            artifact_object = artifact_path
            except Exception:
                pass

        store_as_pickle = False
        artifact_type_data = tasks.ArtifactTypeData()
        artifact_type_data.preview = ""
        override_filename_in_uri = None
        override_filename_ext_in_uri = None
        uri = None

        def get_extension(
            extension_name_: Optional[str],
            valid_extensions: Sequence[str],
            default_extension: str,
            artifact_type_: str,
        ) -> str:
            if not extension_name_:
                return default_extension
            if extension_name_ in valid_extensions:
                return extension_name_
            LoggerRoot.get_base_logger().warning(
                f"{artifact_type_} artifact can not be uploaded with extension {extension_name_}. "
                f"Valid extensions are: {', '.join(valid_extensions)}. Defaulting to {default_extension}."
            )
            return default_extension

        if serialization_function:
            artifact_type = "custom"
            # noinspection PyBroadException
            try:
                artifact_type_data.preview = preview or str(artifact_object.__repr__())[: self.max_preview_size_bytes]
            except Exception:
                artifact_type_data.preview = ""
            override_filename_ext_in_uri = extension_name or ""
            override_filename_in_uri = name + override_filename_ext_in_uri
            local_filename = self._push_temp_file(
                prefix=quote(name, safe="") + ".", suffix=override_filename_ext_in_uri
            )
            # noinspection PyBroadException
            try:
                with open(local_filename, "wb") as f:
                    f.write(serialization_function(artifact_object))
            except Exception:
                # cleanup and raise exception
                self._delete_temp_file(local_filename)
                raise
            artifact_type_data.content_type = mimetypes.guess_type(local_filename)[0]
        elif extension_name == ".pkl":
            store_as_pickle = True
        elif np and isinstance(artifact_object, np.ndarray):
            artifact_type = "numpy"
            artifact_type_data.preview = preview or str(artifact_object.__repr__())
            override_filename_ext_in_uri = get_extension(extension_name, [".npz", ".csv.gz"], ".npz", artifact_type)
            override_filename_in_uri = name + override_filename_ext_in_uri
            local_filename = self._push_temp_file(
                prefix=quote(name, safe="") + ".", suffix=override_filename_ext_in_uri
            )
            if override_filename_ext_in_uri == ".npz":
                artifact_type_data.content_type = "application/numpy"
                np.savez_compressed(local_filename, **{name: artifact_object})
            elif override_filename_ext_in_uri == ".csv.gz":
                artifact_type_data.content_type = "text/csv"
                np.savetxt(local_filename, artifact_object, delimiter=",")
            delete_after_upload = True
        elif pd and isinstance(artifact_object, pd.DataFrame):
            artifact_type = "pandas"
            artifact_type_data.preview = preview or str(artifact_object.__repr__())
            # we are making sure self._default_pandas_dataframe_extension_name is not deferred
            extension_name = extension_name or str(self._default_pandas_dataframe_extension_name or "")
            override_filename_ext_in_uri = get_extension(
                extension_name,
                [".csv.gz", ".parquet", ".feather", ".pickle"],
                ".csv.gz",
                artifact_type,
            )
            override_filename_in_uri = name
            local_filename = self._push_temp_file(
                prefix=quote(name, safe="") + ".", suffix=override_filename_ext_in_uri
            )
            if (
                isinstance(artifact_object.index, pd.MultiIndex) or isinstance(artifact_object.columns, pd.MultiIndex)
            ) and not extension_name:
                store_as_pickle = True
            elif override_filename_ext_in_uri == ".csv.gz":
                artifact_type_data.content_type = "text/csv"
                self._store_compressed_pd_csv(artifact_object, local_filename)
            elif override_filename_ext_in_uri == ".parquet":
                try:
                    artifact_type_data.content_type = "application/parquet"
                    artifact_object.to_parquet(local_filename)
                except Exception as e:
                    LoggerRoot.get_base_logger().warning(
                        f"Exception '{e}' encountered when uploading artifact as .parquet. Defaulting to .csv.gz"
                    )
                    artifact_type_data.content_type = "text/csv"
                    self._store_compressed_pd_csv(artifact_object, local_filename)
            elif override_filename_ext_in_uri == ".feather":
                try:
                    artifact_type_data.content_type = "application/feather"
                    artifact_object.to_feather(local_filename)
                except Exception as e:
                    LoggerRoot.get_base_logger().warning(
                        f"Exception '{e}' encountered when uploading artifact as .feather. Defaulting to .csv.gz"
                    )
                    artifact_type_data.content_type = "text/csv"
                    self._store_compressed_pd_csv(artifact_object, local_filename)
            elif override_filename_ext_in_uri == ".pickle":
                artifact_type_data.content_type = "application/pickle"
                artifact_object.to_pickle(local_filename)
            delete_after_upload = True
        elif isinstance(artifact_object, Image.Image):
            artifact_type = "image"
            artifact_type_data.content_type = "image/png"
            desc = str(artifact_object.__repr__())
            artifact_type_data.preview = preview or desc[1 : desc.find(" at ")]

            # noinspection PyBroadException
            try:
                if not Image.EXTENSION:
                    Image.init()
                    if not Image.EXTENSION:
                        raise Exception()
                override_filename_ext_in_uri = get_extension(
                    extension_name, Image.EXTENSION.keys(), ".png", artifact_type
                )
            except Exception:
                override_filename_ext_in_uri = ".png"
                if extension_name and extension_name != ".png":
                    LoggerRoot.get_base_logger().warning(
                        f"image artifact can not be uploaded with extension {extension_name}. Defaulting to .png."
                    )

            override_filename_in_uri = name + override_filename_ext_in_uri
            artifact_type_data.content_type = "image/unknown-type"
            guessed_type = mimetypes.guess_type(override_filename_in_uri)[0]
            if guessed_type:
                artifact_type_data.content_type = guessed_type

            local_filename = self._push_temp_file(
                prefix=quote(name, safe="") + ".", suffix=override_filename_ext_in_uri
            )
            artifact_object.save(local_filename)
            delete_after_upload = True
        elif isinstance(artifact_object, dict):
            artifact_type = "dict"
            override_filename_ext_in_uri = get_extension(extension_name, [".json", ".yaml"], ".json", artifact_type)
            if override_filename_ext_in_uri == ".json":
                artifact_type_data.content_type = "application/json"
                # noinspection PyBroadException
                try:
                    serialized_text = json.dumps(artifact_object, sort_keys=sort_keys, indent=4)
                except Exception:
                    if not auto_pickle:
                        raise
                    LoggerRoot.get_base_logger().warning(
                        f"JSON serialization of artifact '{name}' failed, reverting to pickle"
                    )
                    store_as_pickle = True
                    serialized_text = None
            else:
                artifact_type_data.content_type = "application/yaml"
                # noinspection PyBroadException
                try:
                    serialized_text = yaml.dump(artifact_object, sort_keys=sort_keys, indent=4)
                except Exception:
                    if not auto_pickle:
                        raise
                    LoggerRoot.get_base_logger().warning(
                        f"YAML serialization of artifact '{name}' failed, reverting to pickle"
                    )
                    store_as_pickle = True
                    serialized_text = None

            if serialized_text is not None:
                override_filename_in_uri = name + override_filename_ext_in_uri
                local_filename = self._push_temp_file(
                    prefix=quote(name, safe="") + ".",
                    suffix=override_filename_ext_in_uri,
                )
                with open(local_filename, "w") as f:
                    f.write(serialized_text)
                preview = preview or serialized_text
                if len(preview) < self.max_preview_size_bytes:
                    artifact_type_data.preview = preview
                else:
                    artifact_type_data.preview = (
                        "# full serialized dict too large to store, storing first "
                        f"{self.max_preview_size_bytes // 1024}kb\n{preview[: self.max_preview_size_bytes]}"
                    )
                delete_after_upload = True
        elif isinstance(artifact_object, pathlib_types):
            # check if single file
            artifact_object = Path(artifact_object)

            artifact_object.expanduser().absolute()
            # noinspection PyBroadException
            try:
                create_zip_file = not artifact_object.is_file()
            except Exception:  # Hack for windows pathlib2 bug, is_file isn't valid.
                create_zip_file = True
            else:  # We assume that this is not Windows os
                if artifact_object.is_dir():
                    # change to wildcard
                    artifact_object /= "*"

            if create_zip_file:
                folder = Path("").joinpath(*artifact_object.parts[:-1])
                if not folder.is_dir() or not folder.parts:
                    raise ValueError(f"Artifact file/folder '{artifact_object.as_posix()}' could not be found")

                wildcard = artifact_object.parts[-1]
                files = list(Path(folder).rglob(wildcard))
                override_filename_ext_in_uri = ".zip"
                override_filename_in_uri = folder.parts[-1] + override_filename_ext_in_uri
                zip_file = self._push_temp_file(
                    prefix=quote(folder.parts[-1], safe="") + ".",
                    suffix=override_filename_ext_in_uri,
                )
                try:
                    artifact_type_data.content_type = "application/zip"
                    archive_preview = f"Archive content {artifact_object.as_posix()}:\n"

                    with ZipFile(zip_file, "w", allowZip64=True, compression=get_configured_zip_compression(default=ZIP_DEFLATED)) as zf:
                        for filename in sorted(files):
                            if filename.is_file():
                                relative_file_name = filename.relative_to(folder).as_posix()
                                archive_preview += f"{relative_file_name} - {format_size(filename.stat().st_size)}\n"
                                zf.write(filename.as_posix(), arcname=relative_file_name)
                except Exception as e:
                    # failed uploading folder:
                    LoggerRoot.get_base_logger().warning(f"Exception {folder}\nFailed zipping artifact folder {e}")
                    return False

                artifact_type_data.preview = preview or archive_preview
                artifact_object = zip_file
                artifact_type = "archive"
                artifact_type_data.content_type = mimetypes.guess_type(artifact_object)[0]
                local_filename = artifact_object
                delete_after_upload = True
            else:
                if not artifact_object.is_file():
                    raise ValueError(f"Artifact file '{artifact_object.as_posix()}' could not be found")

                override_filename_in_uri = artifact_object.parts[-1]
                artifact_type_data.preview = (
                    preview
                    or f"{artifact_object.name} - {format_size(artifact_object.stat().st_size)}\n"
                )
                artifact_object = artifact_object.as_posix()
                artifact_type = "custom"
                artifact_type_data.content_type = mimetypes.guess_type(artifact_object)[0]
                local_filename = artifact_object
        elif (
            isinstance(artifact_object, (list, tuple))
            and artifact_object
            and all(isinstance(p, pathlib_types) for p in artifact_object)
        ):
            # find common path if exists
            list_files = [Path(p) for p in artifact_object]
            override_filename_ext_in_uri = ".zip"
            override_filename_in_uri = quote(name, safe="") + override_filename_ext_in_uri
            common_path = get_common_path(list_files)
            zip_file = self._push_temp_file(prefix="artifact_folder.", suffix=override_filename_ext_in_uri)
            try:
                artifact_type_data.content_type = "application/zip"
                archive_preview = "Archive content:\n"

                with ZipFile(zip_file, "w", allowZip64=True, compression=get_configured_zip_compression(default=ZIP_DEFLATED)) as zf:
                    for filename in sorted(list_files):
                        if filename.is_file():
                            relative_file_name = (
                                filename.relative_to(Path(common_path)).as_posix()
                                if common_path
                                else filename.as_posix()
                            )
                            archive_preview += f"{relative_file_name} - {format_size(filename.stat().st_size)}\n"
                            zf.write(filename.as_posix(), arcname=relative_file_name)
                        else:
                            LoggerRoot.get_base_logger().warning(
                                f"Failed zipping artifact file '{filename.as_posix()}', file not found!"
                            )
            except Exception as e:
                # failed uploading folder:
                LoggerRoot.get_base_logger().warning(f"Exception {artifact_object}\nFailed zipping artifact files {e}")
                return False

            artifact_type_data.preview = preview or archive_preview
            artifact_object = zip_file
            artifact_type = "archive"
            artifact_type_data.content_type = mimetypes.guess_type(artifact_object)[0]
            local_filename = artifact_object
            delete_after_upload = True
        elif (
            isinstance(artifact_object, str)
            and len(artifact_object) < 4096
            and urlparse(artifact_object).scheme in remote_driver_schemes
        ):
            # we should not upload this, just register
            local_filename = None
            uri = artifact_object
            artifact_type = "custom"
            artifact_type_data.content_type = mimetypes.guess_type(artifact_object)[0]
            if preview:
                artifact_type_data.preview = preview
        elif isinstance(artifact_object, str) and artifact_object:
            # if we got here, we should store it as text file.
            artifact_type = "string"
            artifact_type_data.content_type = "text/plain"
            if preview:
                artifact_type_data.preview = preview
            elif len(artifact_object) < self.max_preview_size_bytes:
                artifact_type_data.preview = artifact_object
            else:
                artifact_type_data.preview = (
                    "# full text too large to store, storing first "
                    f"{self.max_preview_size_bytes // 1024}kb\n{artifact_object[: self.max_preview_size_bytes]}"
                )
            delete_after_upload = True
            override_filename_ext_in_uri = ".txt"
            override_filename_in_uri = name + override_filename_ext_in_uri
            local_filename = self._push_temp_file(
                prefix=quote(name, safe="") + ".", suffix=override_filename_ext_in_uri
            )
            # noinspection PyBroadException
            try:
                with open(local_filename, "wt") as f:
                    f.write(artifact_object)
            except Exception:
                # cleanup and raise exception
                self._delete_temp_file(local_filename)
                raise
        elif artifact_object is None or (isinstance(artifact_object, str) and artifact_object == ""):
            artifact_type = ""
            store_as_pickle = True
        elif auto_pickle:
            # revert to pickling the object
            store_as_pickle = True
        else:
            raise ValueError(f"Artifact type {type(artifact_object)} not supported")

        # revert to serializing the object with pickle
        if store_as_pickle:
            # if we are here it means we do not know what to do with the object, so we serialize it with pickle.
            artifact_type = "pickle"
            artifact_type_data.content_type = "application/pickle"
            # noinspection PyBroadException
            try:
                artifact_type_data.preview = preview or str(artifact_object.__repr__())[: self.max_preview_size_bytes]
            except Exception:
                artifact_type_data.preview = preview or ""
            delete_after_upload = True
            override_filename_ext_in_uri = ".pkl"
            override_filename_in_uri = name + override_filename_ext_in_uri
            local_filename = self._push_temp_file(
                prefix=quote(name, safe="") + ".", suffix=override_filename_ext_in_uri
            )
            # noinspection PyBroadException
            try:
                with open(local_filename, "wb") as f:
                    pickle.dump(artifact_object, f)
            except Exception:
                # cleanup and raise exception
                self._delete_temp_file(local_filename)
                raise

        # verify preview not out of scope:
        if artifact_type_data.preview and len(artifact_type_data.preview) > (self.max_preview_size_bytes + 1024):
            artifact_type_data.preview = (
                "# full preview too large to store, storing first "
                f"{self.max_preview_size_bytes // 1024}kb\n{artifact_type_data.preview[: self.max_preview_size_bytes]}"
            )

        # remove from existing list, if exists
        for artifact in self._task_artifact_list:
            if artifact.key == name:
                if artifact.type == self._pd_artifact_type:
                    raise ValueError(f"Artifact of name {name} already registered, use register_artifact instead")

                self._task_artifact_list.remove(artifact)
                break

        if not local_filename:
            file_size = None
            file_hash = None
        else:
            # check that the file to upload exists
            local_filename = Path(local_filename).absolute()
            if not local_filename.exists() or not local_filename.is_file():
                LoggerRoot.get_base_logger().warning(
                    f"Artifact upload failed, cannot find file {local_filename.as_posix()}"
                )
                return False

            file_hash, _ = sha256sum(local_filename.as_posix(), block_size=Artifacts._hash_block_size)
            file_size = local_filename.stat().st_size

            uri = self._upload_local_file(
                local_filename,
                name,
                delete_after_upload=delete_after_upload,
                override_filename=override_filename_in_uri,
                override_filename_ext=override_filename_ext_in_uri,
                wait_on_upload=wait_on_upload,
            )

        timestamp = int(time())

        artifact = tasks.Artifact(
            key=name,
            type=artifact_type,
            uri=uri,
            content_size=file_size,
            hash=file_hash,
            timestamp=timestamp,
            type_data=artifact_type_data,
            display_data=[(str(k), str(v)) for k, v in metadata.items()] if metadata else None,
        )

        # update task artifacts
        self._add_artifact(artifact)

        return True

    def flush(self) -> None:
        # start the thread if it hasn't already:
        self._start()
        # flush the current state of all artifacts
        self._flush_event.set()

    def stop(self, wait: bool = True) -> None:
        # stop the daemon thread and quit
        # wait until thread exists
        self._exit_flag = True
        self._flush_event.set()
        if wait:
            if self._thread:
                self._thread.join()
            # remove all temp folders
            for f in self._temp_folder:
                # noinspection PyBroadException
                try:
                    Path(f).rmdir()
                except Exception:
                    pass

    def _start(self) -> None:
        """Start daemon thread if any artifacts are registered and thread is not up yet"""
        if not self._thread and self._artifacts_container:
            # start the daemon thread
            self._flush_event.clear()
            self._thread = Thread(target=self._daemon)
            self._thread.daemon = True
            self._thread.start()

    def _daemon(self) -> None:
        while not self._exit_flag:
            self._flush_event.wait(self._flush_frequency_sec)
            self._flush_event.clear()
            artifact_keys = list(self._artifacts_container.keys())
            for name in artifact_keys:
                try:
                    self._upload_data_audit_artifacts(name)
                except Exception as e:
                    LoggerRoot.get_base_logger().warning(str(e))

        # create summary
        self._summary = self._get_statistics()

    def _add_artifact(self, artifact: "tasks.Artifact") -> None:
        if not self._task:
            raise ValueError("Task object not set")
        with self._task_edit_lock:
            if artifact not in self._task_artifact_list:
                self._task_artifact_list.append(artifact)
            # noinspection PyProtectedMember
            self._task._add_artifacts(self._task_artifact_list)

    def _upload_data_audit_artifacts(self, name: str) -> None:
        logger = self._task.get_logger()
        pd_artifact = self._artifacts_container.get(name)
        pd_metadata = self._artifacts_container.get_metadata(name)

        # remove from artifacts watch list
        if name in self._unregister_request:
            try:
                self._unregister_request.remove(name)
            except KeyError:
                pass
            self._artifacts_container.unregister_artifact(name)

        if pd_artifact is None:
            return

        override_filename_ext_in_uri = self._save_format
        override_filename_in_uri = name
        local_csv = self._push_temp_file(prefix=quote(name, safe="") + ".", suffix=override_filename_ext_in_uri)
        local_csv = Path(local_csv)
        self._store_compressed_pd_csv(pd_artifact, local_csv.as_posix(), index=False)
        current_sha2, file_sha2 = sha256sum(local_csv.as_posix(), skip_header=32, block_size=Artifacts._hash_block_size)
        if name in self._last_artifacts_upload:
            previous_sha2 = self._last_artifacts_upload[name]
            if previous_sha2 == current_sha2:
                # nothing to do, we can skip the upload
                # noinspection PyBroadException
                try:
                    self._delete_temp_file(local_csv)
                except Exception:
                    pass
                return
        self._last_artifacts_upload[name] = current_sha2

        # If old clearml-server, upload as debug image
        if not Session.check_min_api_version("2.3"):
            logger.report_image(
                title="artifacts",
                series=name,
                local_path=local_csv.as_posix(),
                delete_after_upload=True,
                iteration=self._task.get_last_iteration(),
                max_image_history=2,
            )
            return

        # Find our artifact
        artifact = None
        for an_artifact in self._task_artifact_list:
            if an_artifact.key == name:
                artifact = an_artifact
                break

        file_size = local_csv.stat().st_size

        # upload file
        uri = self._upload_local_file(
            local_csv,
            name,
            delete_after_upload=True,
            override_filename=override_filename_in_uri,
            override_filename_ext=override_filename_ext_in_uri,
        )

        # update task artifacts
        with self._task_edit_lock:
            if not artifact:
                artifact = tasks.Artifact(key=name, type=self._pd_artifact_type)
            artifact_type_data = tasks.ArtifactTypeData()

            artifact_type_data.data_hash = current_sha2
            artifact_type_data.content_type = "text/csv"
            artifact_type_data.preview = (
                str(pd_artifact.__repr__()) + "\n\n" + self._get_statistics({name: pd_artifact})
            )

            artifact.type_data = artifact_type_data
            artifact.uri = uri
            artifact.content_size = file_size
            artifact.hash = file_sha2
            artifact.timestamp = int(time())
            artifact.display_data = [(str(k), str(v)) for k, v in pd_metadata.items()] if pd_metadata else None

            self._add_artifact(artifact)

    def _upload_local_file(
        self,
        local_file: str,
        name: str,
        delete_after_upload: bool = False,
        override_filename: Optional[str] = None,
        override_filename_ext: Optional[str] = None,
        wait_on_upload: bool = False,
    ) -> str:
        """
        Upload local file and return uri of the uploaded file (uploading in the background)
        """
        from clearml.storage import StorageManager

        local_file = self._pop_temp_file(local_file)

        upload_uri = self._task.output_uri or self._task.get_logger().get_default_upload_destination()
        if not isinstance(local_file, Path):
            local_file = Path(local_file)
        ev = UploadEvent(
            metric="artifacts",
            variant=name,
            image_data=None,
            upload_uri=upload_uri,
            local_image_path=local_file.as_posix(),
            delete_after_upload=delete_after_upload,
            override_filename=override_filename,
            override_filename_ext=override_filename_ext,
            override_storage_key_prefix=self._get_storage_uri_prefix(),
        )
        _, uri = ev.get_target_full_upload_uri(upload_uri, quote_uri=False)

        # send for upload
        # noinspection PyProtectedMember
        if wait_on_upload:
            StorageManager.upload_file(local_file.as_posix(), uri, wait_for_upload=True, retries=ev.retries)
            if delete_after_upload:
                try:
                    self._delete_temp_file(local_file)
                except OSError:
                    LoggerRoot.get_base_logger().warning(f"Failed removing temporary {local_file}")
        else:
            self._task._reporter._report(ev)

        _, quoted_uri = ev.get_target_full_upload_uri(upload_uri)

        return quoted_uri

    def _get_statistics(self, artifacts_dict: Optional[Dict[str, Artifact]] = None) -> str:
        summary = ""
        artifacts_dict = artifacts_dict or self._artifacts_container
        thread_pool = ThreadPool()

        try:
            # build hash row sets
            artifacts_summary = []
            for a_name, a_df in artifacts_dict.items():
                hash_cols = self._artifacts_container.get_hash_columns(a_name)
                if not pd or not isinstance(a_df, pd.DataFrame):
                    continue

                if hash_cols is True:
                    hash_col_drop = []
                else:
                    hash_cols = set(hash_cols)
                    missing_cols = hash_cols.difference(a_df.columns)
                    if missing_cols == hash_cols:
                        LoggerRoot.get_base_logger().warning(
                            f"Uniqueness columns {list(missing_cols)} not found in artifact {a_name}. "
                            "Skipping uniqueness check for artifact."
                        )
                        continue
                    elif missing_cols:
                        # missing_cols must be a subset of hash_cols
                        hash_cols.difference_update(missing_cols)
                        LoggerRoot.get_base_logger().warning(
                            f"Uniqueness columns {list(missing_cols)} not found in artifact {a_name}. "
                            f"Using {list(hash_cols)}."
                        )

                    hash_col_drop = [col for col in a_df.columns if col not in hash_cols]

                a_unique_hash = set()

                def hash_row(r: Any) -> None:
                    a_unique_hash.add(hash(bytes(r)))

                a_shape = a_df.shape
                # parallelize
                a_hash_cols = a_df.drop(columns=hash_col_drop)
                thread_pool.map(hash_row, a_hash_cols.values)
                # add result
                artifacts_summary.append(
                    (
                        a_name,
                        a_shape,
                        a_unique_hash,
                    )
                )

            # build intersection summary
            for i, (name, shape, unique_hash) in enumerate(artifacts_summary):
                percentage = 100 * len(unique_hash) / float(shape[0])
                summary += (
                    f"[{name}]: shape={shape}, {len(unique_hash)} unique rows, "
                    f"{percentage:.1f}% uniqueness\n"
                )
                for name2, shape2, unique_hash2 in artifacts_summary[i + 1 :]:
                    intersection = len(unique_hash & unique_hash2)
                    percentage2 = 100 * intersection / float(len(unique_hash2))
                    summary += (
                        f"\tIntersection with [{name2}] {intersection} rows: "
                        f"{percentage2:.1f}%\n"
                    )
        except Exception as e:
            LoggerRoot.get_base_logger().warning(str(e))
        finally:
            thread_pool.close()
            thread_pool.terminate()
        return summary

    def _get_temp_folder(self, force_new: bool = False) -> str:
        if force_new or not self._temp_folder:
            new_temp = mkdtemp(prefix="artifacts_")
            self._temp_folder.append(new_temp)
            return new_temp
        return self._temp_folder[0]

    def _get_storage_uri_prefix(self) -> str:
        project_name = self._task.get_project_name() or "unknown"
        if (
            not self._storage_prefix
            or self._task_name != self._task.name
            or self._project_name != project_name
        ):
            # noinspection PyProtectedMember
            self._storage_prefix = self._task._get_output_destination_suffix()
            self._task_name = self._task.name
            self._project_name = project_name
        return self._storage_prefix

    def _store_compressed_pd_csv(
        self,
        artifact_object: "pandas.DataFrame",
        local_filename: str,
        **kwargs: Any,
    ) -> None:
        # bugfix: to make pandas csv.gz consistent file hash we must pass mtime=0
        # (otherwise it is encoded and creates new hash every time)
        if self._compression == "gzip":
            with gzip.GzipFile(local_filename, "wb", mtime=0) as gzip_file:
                try:
                    pd_version = int(pd.__version__.split(".")[0])
                except ValueError:
                    pd_version = 0

                if pd_version >= 2:
                    artifact_object.to_csv(gzip_file, **kwargs)
                else:
                    # old (pandas<2) versions of pandas cannot handle direct gzip stream, so we manually encode it
                    artifact_object.to_csv(io.TextIOWrapper(gzip_file), **kwargs)
        else:
            artifact_object.to_csv(local_filename, compression=self._compression)

    def _push_temp_file(self, prefix: Optional[str] = None, suffix: Optional[str] = None) -> str:
        """
        Same prefix/suffix as mkstemp uses
        :param prefix: Same prefix/suffix as mkstemp uses
        :param suffix: Same prefix/suffix as mkstemp uses
        :return: consistent temp file inside a single folder that later we rename to a temp file
        """
        # we want to make sure our temp naming convention is consistent
        # this is important for hashing zip files and gz files, because the name of the internal
        # file becomes part of the content and then hash changes

        # temp filename is based on the assumption

        # put a consistent the file into a temp folder because the filename is part of
        # the compressed artifact and we want consistency. After that we rename compressed file to temp file and
        # delete temp folder
        temp_folder = mkdtemp(prefix="artifacts_")
        local_filename = Path(temp_folder) / (str(prefix).rstrip(".") + "." + str(suffix).lstrip("."))
        local_filename = local_filename.as_posix()
        self._temp_files_lookup[local_filename] = (
            temp_folder,
            deepcopy(prefix),
            deepcopy(suffix),
        )
        return local_filename

    def _pop_temp_file(self, local_filename: Optional[str] = None) -> str:
        """
        Now we need to move the consistent file from the temp folder to the main temp folder,
        give it a new temp name, and remove the temp folder

        :param local_filename: local file name inside a temp folder, assumed to be a single file in the temp folder
        :return: new temp file inside the main temp folder
        """
        # convert to posix if Path
        if isinstance(local_filename, Path):
            local_filename = local_filename.as_posix()

        # if this is not our temp file, just do nothing
        if local_filename not in self._temp_files_lookup:
            return local_filename

        # move file out of temp folder
        try:
            temp_folder, prefix, suffix = self._temp_files_lookup.pop(local_filename)
            fd, temp_filename = mkstemp(prefix=prefix, suffix=suffix)
            os.close(fd)
            for i in range(self._max_tmp_file_replace_attemps):
                try:
                    os.replace(local_filename, temp_filename)
                    break
                except PermissionError:
                    LoggerRoot.get_base_logger().warning(
                        f"Failed to replace {local_filename} with {temp_filename}. "
                        f"Attemps left: {self._max_tmp_file_replace_attemps - i}"
                    )
            else:
                # final attempt, and if it fails, throw an exception.
                # exception could be thrown on some Windows systems
                os.replace(local_filename, temp_filename)
            local_filename = temp_filename
            os.rmdir(temp_folder)
        except Exception as ex:
            raise ValueError(f"Failed storing temp artifact into {local_filename}: error: {ex}")

        return temp_filename

    def _delete_temp_file(self, local_filename: str) -> None:
        # cleanup and raise exception
        local_filename = self._pop_temp_file(local_filename)
        os.unlink(local_filename)
