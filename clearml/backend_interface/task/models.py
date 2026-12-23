import re
import typing
from typing import Any
from collections import OrderedDict
from collections.abc import KeysView
from copy import deepcopy
from pathlib import Path

try:
    from collections import UserList
except ImportError:
    UserList = list

try:
    from collections import UserDict
except ImportError:
    UserDict = dict

from clearml.backend_api import Session
from clearml.backend_api.services import models

if typing.TYPE_CHECKING:
    from clearml import Task


class ModelsList(UserList):
    def __init__(self, models_dict: Any) -> None:
        # noqa: F821
        self._models = models_dict
        super(ModelsList, self).__init__(models_dict.values())

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, str):
            return self._models[item]
        return super(ModelsList, self).__getitem__(item)

    def get(self, key: Any, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self) -> KeysView:
        return self._models.keys()


class TaskModels(UserDict):
    _input_models_re = re.compile(pattern=r"((Using model id: )(\w+)?)", flags=re.IGNORECASE)

    @property
    def input(self) -> ModelsList:
        return self._input

    @property
    def output(self) -> ModelsList:
        return self._output

    def __init__(self, task: "Task") -> None:
        # noqa: F821
        self._input = self._get_input_models(task)
        self._output = self._get_output_models(task)

        super(TaskModels, self).__init__({"input": self._input, "output": self._output})

    def _get_input_models(self, task: "Task") -> ModelsList:
        # noqa: F821

        if Session.check_min_api_version("2.13"):
            parsed_ids = list(task.input_models_id.values())
        else:
            # since we'll fall back to the new task.models.input if no parsed IDs are found, only
            #  extend this with the input model in case we're using 2.13 and have any parsed IDs or if we're using
            #  a lower API version.
            parsed_ids = [i[-1] for i in self._input_models_re.findall(task.comment)]
            # get the last one on the Task
            parsed_ids.extend(list(task.input_models_id.values()))

        from clearml.model import Model

        def get_model(id_: str) -> Model:
            m = Model(model_id=id_)
            # noinspection PyBroadException
            try:
                # make sure the model is is valid
                # noinspection PyProtectedMember
                m._get_model_data()
                return m
            except Exception:
                pass

        # noinspection PyProtectedMember
        if Session.check_min_api_version("2.13") and task._get_task_property(
            "models.input", raise_on_error=False, log_on_error=False
        ):
            input_models = OrderedDict((x.name, get_model(x.model)) for x in task.data.models.input)
        else:
            # remove duplicates and preserve order
            input_models = OrderedDict(
                (f"Input Model #{i}", a_model)
                for i, a_model in enumerate(filter(None, map(get_model, OrderedDict.fromkeys(parsed_ids))))
            )

        return ModelsList(input_models)

    @staticmethod
    def _get_output_models(task: "Task") -> ModelsList:
        # noqa: F821

        # noinspection PyProtectedMember
        if task._offline_mode:
            return TaskModels._get_offline_output_models(task)

        res = task.send(models.GetAllRequest(task=[task.id], order_by=["created"], only_fields=["id"]))
        ids = [m.id for m in res.response.models or []] + list(task.output_models_id.values())
        # remove duplicates and preserve order
        ids = list(OrderedDict.fromkeys(ids))

        id_to_name = {x.model: x.name for x in task.data.models.output} if Session.check_min_api_version("2.13") else {}

        def resolve_name(index: int, model_id: str) -> str:
            return id_to_name.get(model_id, f"Output Model #{index}")

        from clearml.model import Model

        output_models = OrderedDict((resolve_name(i, m_id), Model(model_id=m_id)) for i, m_id in enumerate(ids))

        return ModelsList(output_models)

    @staticmethod
    def _get_offline_output_models(task: "Task") -> ModelsList:
        # noqa: F821

        from clearml.model import Model

        # one entry per weights update, a task loaded with Task.get_task only has them in its stored data
        # noinspection PyProtectedMember
        entries = list(task._offline_output_models or getattr(task.data, "offline_output_models", None) or [])
        latest = OrderedDict()
        for entry in entries:
            latest[entry["id"]] = entry
            latest.move_to_end(entry["id"])

        # a model is named after its latest weights file, the last model to use a name keeps it
        name_to_id = {}
        for model_id, entry in latest.items():
            weights = entry["weights"]
            filename = weights["target_filename"] or weights["weights_filename"] or weights["register_uri"]
            name_to_id[Path(filename).stem] = model_id
        id_to_name = {model_id: name for name, model_id in name_to_id.items()}

        output_models = OrderedDict()
        for i, model_id in enumerate(OrderedDict.fromkeys(entry["id"] for entry in entries)):
            name = id_to_name.get(model_id, f"Output Model #{i}")
            while name_to_id.get(name, model_id) != model_id:
                name += "_"
            # copy, so that changing the returned model does not change the stored session
            init, weights = deepcopy(latest[model_id]["init"]), latest[model_id]["weights"]
            output_models[name] = Model(model_id=model_id)
            # noinspection PyProtectedMember
            output_models[name]._get_base_model().update(
                design=init["config_text"],
                labels=init["label_enumeration"],
                name=init["name"],
                comment=init["comment"],
                tags=init["tags"],
                framework=init["framework"],
                uri=weights["weights_filename"] or weights["register_uri"],
                task_id=task.id,
            )

        return ModelsList(output_models)
