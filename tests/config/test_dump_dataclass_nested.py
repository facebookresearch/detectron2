from dataclasses import dataclass
from dataclasses import field

from detectron2.config.instantiate import dump_dataclass
from detectron2.config.instantiate import instantiate


@dataclass
class Inner:
    value: int = 1


@dataclass
class Outer:
    values: dict = field(default_factory=dict)


def test_dump_dataclass_recurses_into_mapping_values():
    dumped = dump_dataclass(Outer(values={"first": Inner(value=7)}))
    assert dumped["values"]["first"]["_target_"].endswith("Inner")
    assert instantiate(dumped["values"]["first"]).value == 7
