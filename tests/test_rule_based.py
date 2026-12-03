from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from src.core.constants import (
    ERROR_CARDINALITY_UNIQUENESS_CONFLICT,
    ERROR_COMPOSITE_FK_INCOMPLETE,
    ERROR_FK_TARGET_NOT_KEY,
    ERROR_FK_WRONG_ENTITY,
    ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR,
    ERROR_MISSING_REQUIRED_RELATIONSHIP,
    ERROR_PARTICIPATION_OPTIONALITY_CONFLICT,
    ERROR_TYPES,
    METHOD_RULE_BASED,
)
from src.core.io import (
    load_json,
    load_jsonl,
    prediction_to_dict,
    prepare_case_for_method,
    save_jsonl,
    validate_prediction_dict,
)
from src.core.models import Prediction
from src.core.validator_interface import BaseValidator
from src.methods.rule_based.validator import (
    CaseIndex,
    RuleBasedValidator,
    RuleConfig,
    cardinality_bounds,
    load_config,
    main,
    rule_cardinality_uniqueness_conflict,
    rule_composite_fk_incomplete,
    rule_fk_target_not_key,
    rule_fk_wrong_entity,
    rule_identifying_relationship_key_error,
    rule_missing_required_relationship,
    rule_participation_optionality_conflict,
)


ROOT = Path(__file__).resolve().parents[1]

VALID_EXAMPLE_PATH = ROOT / "data" / "toy" / "valid_example.json"
INVALID_EXAMPLE_PATH = ROOT / "data" / "toy" / "invalid_example.json"


# Inline case builders (generic names; no benchmark content)

def attribute(
    name: str,
    *,
    pk: bool = False,
    fk: tuple[str, str] | None = None,
    nullable: bool = False,
    unique: bool = False,
    type_: str = "INTEGER",
) -> dict:
    result = {
        "name": name,
        "type": type_,
        "primary_key": pk,
        "foreign_key": fk is not None,
        "nullable": nullable,
        "unique": unique,
    }

    if fk is not None:
        result["references"] = {"entity": fk[0], "attribute": fk[1]}

    return result


def entity(name: str, *attributes: dict) -> dict:
    return {"name": name, "attributes": list(attributes)}


def relationship(
    name: str,
    parent: str,
    child: str,
    parent_cardinality: str = "1",
    child_cardinality: str = "0..*",
    identifying: bool = False,
) -> dict:
    return {
        "name": name,
        "parent": parent,
        "child": child,
        "parent_cardinality": parent_cardinality,
        "child_cardinality": child_cardinality,
        "identifying": identifying,
    }


def requirement(
    requirement_id: str,
    source: str,
    target: str,
    source_min: int = 1,
    source_max: int | str = 1,
    target_min: int = 0,
    target_max: int | str = "*",
) -> dict:
    return {
        "requirement_id": requirement_id,
        "text": f"A {source} is linked to a {target}.",
        "type": "relationship_cardinality",
        "source": source,
        "target": target,
        "source_min": source_min,
        "source_max": source_max,
        "target_min": target_min,
        "target_max": target_max,
    }


def make_case(
    entities: list[dict],
    relationships: list[dict],
    requirements: list[dict],
) -> dict:
    """A prediction-safe case (no ground truth)."""
    return {
        "case_id": "UNIT_CASE",
        "domain": "unit",
        "description": "",
        "entities": entities,
        "relationships": relationships,
        "requirements": requirements,
        "metadata": {
            "source": "manual",
            "difficulty": "easy",
            "version": 1,
        },
    }


def one_to_many_case() -> dict:
    """OWNER 1 --- 0..* ITEM, mandatory, non-identifying."""
    return make_case(
        [
            entity(
                "OWNER",
                attribute("owner_id", pk=True, unique=True),
                attribute("label", type_="VARCHAR"),
            ),
            entity(
                "ITEM",
                attribute("item_id", pk=True, unique=True),
                attribute("owner_id", fk=("OWNER", "owner_id")),
            ),
        ],
        [relationship("owns", "OWNER", "ITEM")],
        [requirement("R1", "ITEM", "OWNER")],
    )


def one_to_one_case() -> dict:
    """OWNER 1 --- 0..1 ITEM with a unique foreign key."""
    case = one_to_many_case()
    case["relationships"][0]["child_cardinality"] = "0..1"
    case["entities"][1]["attributes"][1]["unique"] = True
    case["requirements"][0]["target_max"] = 1
    return case


def two_parent_case() -> dict:
    """ITEM has two mandatory parents, OWNER and PLACE."""
    return make_case(
        [
            entity("OWNER", attribute("owner_id", pk=True, unique=True)),
            entity("PLACE", attribute("place_id", pk=True, unique=True)),
            entity(
                "ITEM",
                attribute("item_id", pk=True, unique=True),
                attribute("owner_id", fk=("OWNER", "owner_id")),
                attribute("place_id", fk=("PLACE", "place_id")),
            ),
        ],
        [
            relationship("owns", "OWNER", "ITEM"),
            relationship("holds", "PLACE", "ITEM"),
        ],
        [
            requirement("R1", "ITEM", "OWNER"),
            requirement("R2", "ITEM", "PLACE"),
        ],
    )


def composite_case(identifying: bool = False) -> dict:
    """OWNER has a two-part key that is propagated into ITEM."""
    return make_case(
        [
            entity(
                "OWNER",
                attribute("owner_code", pk=True),
                attribute("owner_version", pk=True),
                attribute("label", type_="VARCHAR"),
            ),
            entity(
                "ITEM",
                attribute("item_id", pk=True, unique=not identifying),
                attribute(
                    "owner_code",
                    pk=identifying,
                    fk=("OWNER", "owner_code"),
                ),
                attribute(
                    "owner_version",
                    pk=identifying,
                    fk=("OWNER", "owner_version"),
                ),
            ),
        ],
        [relationship("owns", "OWNER", "ITEM", identifying=identifying)],
        [requirement("R1", "ITEM", "OWNER")],
    )


def associative_case() -> dict:
    """LINK resolves OWNER/PLACE with two identifying relationships."""
    return make_case(
        [
            entity("OWNER", attribute("owner_id", pk=True, unique=True)),
            entity("PLACE", attribute("place_id", pk=True, unique=True)),
            entity(
                "LINK",
                attribute("owner_id", pk=True, fk=("OWNER", "owner_id")),
                attribute("place_id", pk=True, fk=("PLACE", "place_id")),
            ),
        ],
        [
            relationship("owner_link", "OWNER", "LINK", identifying=True),
            relationship("place_link", "PLACE", "LINK", identifying=True),
        ],
        [
            requirement("R1", "LINK", "OWNER"),
            requirement("R2", "LINK", "PLACE"),
        ],
    )


def get_attribute(case: dict, entity_name: str, name: str) -> dict:
    for item in case["entities"]:
        if item["name"] == entity_name:
            for column in item["attributes"]:
                if column["name"] == name:
                    return column

    raise KeyError((entity_name, name))


def drop_foreign_key(case: dict, entity_name: str, name: str) -> None:
    column = get_attribute(case, entity_name, name)
    column["foreign_key"] = False
    column.pop("references", None)


def index_of(case: dict, **overrides) -> CaseIndex:
    return CaseIndex(case, RuleConfig(**overrides))


def labels(prediction: Prediction) -> list[str]:
    return [error.error_type for error in prediction.errors]


def locations(findings) -> list[tuple]:
    return [
        (item.entity, item.attribute, item.relationship)
        for item in findings
    ]


VALID_BUILDERS = [
    one_to_many_case,
    one_to_one_case,
    two_parent_case,
    composite_case,
    lambda: composite_case(identifying=True),
    associative_case,
]


# Interface

def test_validator_follows_shared_interface():
    validator = RuleBasedValidator()

    assert isinstance(validator, BaseValidator)
    assert validator.method_name == METHOD_RULE_BASED


@pytest.mark.parametrize("builder", VALID_BUILDERS)
def test_valid_designs_produce_no_errors(builder):
    prediction = RuleBasedValidator().validate(builder())

    assert prediction.predicted_valid is True
    assert prediction.errors == []


def test_toy_valid_example_is_valid():
    case = prepare_case_for_method(load_json(VALID_EXAMPLE_PATH))

    prediction = RuleBasedValidator().validate(case)

    assert prediction.predicted_valid is True
    assert prediction.case_id == case["case_id"]
    assert prediction.method == METHOD_RULE_BASED
    assert prediction.runtime_ms >= 0


def test_toy_invalid_example_is_detected_and_located():
    case = prepare_case_for_method(load_json(INVALID_EXAMPLE_PATH))

    prediction = RuleBasedValidator().validate(case)

    assert prediction.predicted_valid is False
    assert labels(prediction) == [ERROR_FK_TARGET_NOT_KEY]

    error = prediction.errors[0]

    assert error.entity == "tweets"
    assert error.attribute == "business_id"
    assert error.relationship == "fk_001_tweets_to_business_rating"


def test_ground_truth_is_rejected():
    case = load_json(VALID_EXAMPLE_PATH)

    with pytest.raises(ValueError):
        RuleBasedValidator().validate(case)


def test_validator_ignores_case_id_domain_description_metadata():
    case = one_to_many_case()
    get_attribute(case, "ITEM", "owner_id")["nullable"] = True

    baseline = RuleBasedValidator().validate(case)

    disguised = copy.deepcopy(case)
    disguised["case_id"] = "VALID_0001"
    disguised["domain"] = "something_else"
    disguised["description"] = "A perfectly valid design."
    disguised["metadata"]["error_count"] = 0
    disguised["metadata"]["mutation"] = ERROR_FK_WRONG_ENTITY

    prediction = RuleBasedValidator().validate(disguised)

    assert labels(prediction) == labels(baseline)
    assert labels(prediction) == [
        ERROR_PARTICIPATION_OPTIONALITY_CONFLICT
    ]


def test_input_case_is_not_modified():
    case = two_parent_case()
    get_attribute(case, "ITEM", "owner_id")["references"] = {
        "entity": "PLACE",
        "attribute": "place_id",
    }
    snapshot = copy.deepcopy(case)

    RuleBasedValidator().validate(case)

    assert case == snapshot


def test_predictions_are_deterministic():
    case = two_parent_case()
    get_attribute(case, "ITEM", "owner_id")["nullable"] = True
    get_attribute(case, "ITEM", "place_id")["nullable"] = True

    first = RuleBasedValidator().validate(copy.deepcopy(case))
    second = RuleBasedValidator().validate(copy.deepcopy(case))

    assert [
        (e.error_type, e.entity, e.attribute, e.relationship)
        for e in first.errors
    ] == [
        (e.error_type, e.entity, e.attribute, e.relationship)
        for e in second.errors
    ]


# Schema conformance

@pytest.mark.parametrize(
    "mutate",
    [
        lambda case: None,
        lambda case: get_attribute(case, "ITEM", "owner_id").update(
            nullable=True
        ),
        lambda case: drop_foreign_key(case, "ITEM", "owner_id"),
    ],
)
def test_predictions_conform_to_schema(mutate):
    case = one_to_many_case()
    mutate(case)

    prediction = RuleBasedValidator().validate(case)
    record = prediction_to_dict(prediction)

    validate_prediction_dict(record)

    for error in record["errors"]:
        assert error["error_type"] in ERROR_TYPES
        assert error["message"]
        assert 0.0 <= error["details"]["confidence"] <= 1.0
        assert error["details"]["rule"]

    json.dumps(record)


# FK_TARGET_NOT_KEY

def test_fk_target_not_key_positive():
    case = one_to_many_case()
    get_attribute(case, "ITEM", "owner_id")["references"][
        "attribute"
    ] = "label"

    findings = rule_fk_target_not_key(index_of(case))

    assert locations(findings) == [("ITEM", "owner_id", "owns")]
    assert labels(RuleBasedValidator().validate(case)) == [
        ERROR_FK_TARGET_NOT_KEY
    ]


def test_fk_target_not_key_missing_target_attribute():
    case = one_to_many_case()
    get_attribute(case, "ITEM", "owner_id")["references"][
        "attribute"
    ] = "no_such_column"

    findings = rule_fk_target_not_key(index_of(case))

    assert locations(findings) == [("ITEM", "owner_id", "owns")]


def test_fk_target_not_key_negative():
    assert rule_fk_target_not_key(index_of(one_to_many_case())) == []
    assert rule_fk_target_not_key(index_of(composite_case())) == []


def test_fk_target_unique_attribute_is_configurable():
    case = one_to_many_case()
    get_attribute(case, "OWNER", "label")["unique"] = True
    get_attribute(case, "ITEM", "owner_id")["references"][
        "attribute"
    ] = "label"

    assert rule_fk_target_not_key(index_of(case)) == []
    assert (
        len(
            rule_fk_target_not_key(
                index_of(case, treat_unique_as_key=False)
            )
        )
        == 1
    )


def test_fk_target_not_key_on_composite_parent_is_single_label():
    case = composite_case()
    get_attribute(case, "ITEM", "owner_version")["references"][
        "attribute"
    ] = "label"

    validator = RuleBasedValidator()
    raw, _ = validator.analyze(case)

    assert {item.error_type for item in raw} == {
        ERROR_FK_TARGET_NOT_KEY,
        ERROR_COMPOSITE_FK_INCOMPLETE,
    }
    assert labels(validator.validate(case)) == [ERROR_FK_TARGET_NOT_KEY]


# FK_WRONG_ENTITY

def test_fk_wrong_entity_reference_to_other_parent():
    case = two_parent_case()
    get_attribute(case, "ITEM", "owner_id")["references"] = {
        "entity": "PLACE",
        "attribute": "place_id",
    }

    findings = rule_fk_wrong_entity(index_of(case))

    assert locations(findings) == [("ITEM", "owner_id", "owns")]
    assert labels(RuleBasedValidator().validate(case)) == [
        ERROR_FK_WRONG_ENTITY
    ]


def test_fk_wrong_entity_self_reference():
    case = one_to_many_case()
    get_attribute(case, "ITEM", "owner_id")["references"] = {
        "entity": "ITEM",
        "attribute": "item_id",
    }

    prediction = RuleBasedValidator().validate(case)

    assert labels(prediction) == [ERROR_FK_WRONG_ENTITY]
    assert prediction.errors[0].attribute == "owner_id"
    assert prediction.errors[0].relationship == "owns"
    assert prediction.errors[0].details["confidence"] == 1.0


def test_fk_wrong_entity_unrelated_entity():
    case = one_to_many_case()
    case["entities"].append(
        entity("OTHER", attribute("other_id", pk=True, unique=True))
    )
    get_attribute(case, "ITEM", "owner_id")["references"] = {
        "entity": "OTHER",
        "attribute": "other_id",
    }

    prediction = RuleBasedValidator().validate(case)

    assert labels(prediction) == [ERROR_FK_WRONG_ENTITY]
    assert prediction.errors[0].details["expected_parent"] == "OWNER"


def test_fk_wrong_entity_negative():
    for builder in VALID_BUILDERS:
        assert rule_fk_wrong_entity(index_of(builder())) == []


def test_declared_recursive_relationship_is_not_wrong_entity():
    case = make_case(
        [
            entity(
                "NODE",
                attribute("node_id", pk=True, unique=True),
                attribute(
                    "upper_id",
                    fk=("NODE", "node_id"),
                    nullable=True,
                ),
            )
        ],
        [relationship("nests", "NODE", "NODE", "0..1", "0..*")],
        [requirement("R1", "NODE", "NODE", source_min=0)],
    )

    assert RuleBasedValidator().validate(case).predicted_valid is True


def test_fk_wrong_entity_cascades_are_suppressed():
    case = two_parent_case()
    case["relationships"][1]["identifying"] = True
    get_attribute(case, "ITEM", "place_id")["primary_key"] = True
    get_attribute(case, "ITEM", "item_id")["primary_key"] = False

    column = get_attribute(case, "ITEM", "owner_id")
    column["nullable"] = True
    column["references"] = {"entity": "PLACE", "attribute": "place_id"}
    case["relationships"][0]["parent_cardinality"] = "0..1"
    case["requirements"][0]["source_min"] = 0

    suppressed = RuleBasedValidator().validate(case)
    unsuppressed = RuleBasedValidator(
        RuleConfig(suppress_cascades=False)
    ).validate(case)

    assert labels(suppressed) == [ERROR_FK_WRONG_ENTITY]
    assert set(labels(unsuppressed)) == {
        ERROR_FK_WRONG_ENTITY,
        ERROR_PARTICIPATION_OPTIONALITY_CONFLICT,
        ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR,
        ERROR_MISSING_REQUIRED_RELATIONSHIP,
    }


# COMPOSITE_FK_INCOMPLETE

@pytest.mark.parametrize("identifying", [False, True])
def test_composite_fk_incomplete_positive(identifying):
    case = composite_case(identifying=identifying)
    drop_foreign_key(case, "ITEM", "owner_version")

    findings = rule_composite_fk_incomplete(index_of(case))

    assert locations(findings) == [("ITEM", "owner_version", "owns")]
    assert labels(RuleBasedValidator().validate(case)) == [
        ERROR_COMPOSITE_FK_INCOMPLETE
    ]


def test_composite_fk_incomplete_column_removed_entirely():
    case = composite_case()
    case["entities"][1]["attributes"] = [
        column
        for column in case["entities"][1]["attributes"]
        if column["name"] != "owner_code"
    ]

    findings = rule_composite_fk_incomplete(index_of(case))

    assert locations(findings) == [("ITEM", "owner_code", "owns")]
    assert findings[0].details["attribute_is_child_column"] is False


def test_composite_fk_incomplete_negative():
    assert rule_composite_fk_incomplete(index_of(composite_case())) == []
    assert (
        rule_composite_fk_incomplete(index_of(one_to_many_case())) == []
    )


def test_incorrectly_mapped_composite_component_is_composite_error():
    case = composite_case()
    case["entities"].append(
        entity("OTHER", attribute("other_id", pk=True, unique=True))
    )
    get_attribute(case, "ITEM", "owner_version")["references"] = {
        "entity": "OTHER",
        "attribute": "other_id",
    }

    assert labels(RuleBasedValidator().validate(case)) == [
        ERROR_COMPOSITE_FK_INCOMPLETE
    ]


# CARDINALITY_UNIQUENESS_CONFLICT

def test_cardinality_uniqueness_conflict_positive():
    case = one_to_one_case()
    get_attribute(case, "ITEM", "owner_id")["unique"] = False

    findings = rule_cardinality_uniqueness_conflict(index_of(case))

    assert locations(findings) == [("ITEM", "owner_id", "owns")]
    assert labels(RuleBasedValidator().validate(case)) == [
        ERROR_CARDINALITY_UNIQUENESS_CONFLICT
    ]


def test_cardinality_uniqueness_conflict_negative():
    for builder in VALID_BUILDERS:
        assert (
            rule_cardinality_uniqueness_conflict(index_of(builder()))
            == []
        )


def test_single_column_key_foreign_key_needs_unique_mark():
    case = one_to_one_case()
    child = case["entities"][1]
    child["attributes"] = [
        attribute("owner_id", pk=True, fk=("OWNER", "owner_id"))
    ]

    # Default: a lone key column that is not marked unique has lost its
    # uniqueness representation.
    findings = rule_cardinality_uniqueness_conflict(index_of(case))

    assert locations(findings) == [("ITEM", "owner_id", "owns")]

    # Switch: a single-column primary key is unique by definition.
    assert (
        rule_cardinality_uniqueness_conflict(
            index_of(case, single_column_pk_implies_unique=True)
        )
        == []
    )

    # Marked unique: no conflict under either setting.
    child["attributes"][0]["unique"] = True

    assert rule_cardinality_uniqueness_conflict(index_of(case)) == []


def test_composite_key_foreign_key_counts_as_unique():
    case = composite_case(identifying=True)
    case["relationships"][0]["child_cardinality"] = "0..1"
    case["requirements"][0]["target_max"] = 1
    case["entities"][1]["attributes"] = [
        attribute("owner_code", pk=True, fk=("OWNER", "owner_code")),
        attribute(
            "owner_version", pk=True, fk=("OWNER", "owner_version")
        ),
    ]

    assert rule_cardinality_uniqueness_conflict(index_of(case)) == []
    assert RuleBasedValidator().validate(case).predicted_valid is True


def test_cardinality_from_requirement_only():
    case = one_to_many_case()
    case["requirements"][0]["target_max"] = 1

    assert (
        len(rule_cardinality_uniqueness_conflict(index_of(case))) == 1
    )
    assert (
        rule_cardinality_uniqueness_conflict(
            index_of(case, use_requirements=False)
        )
        == []
    )


def test_reverse_cardinality_check_is_off_by_default():
    case = one_to_many_case()
    get_attribute(case, "ITEM", "owner_id")["unique"] = True

    assert rule_cardinality_uniqueness_conflict(index_of(case)) == []

    findings = rule_cardinality_uniqueness_conflict(
        index_of(case, check_reverse_cardinality=True)
    )

    assert [item.rule for item in findings] == [
        "cardinality_uniqueness_conflict.reverse"
    ]


# PARTICIPATION_OPTIONALITY_CONFLICT

def test_participation_optionality_conflict_positive():
    case = one_to_many_case()
    get_attribute(case, "ITEM", "owner_id")["nullable"] = True

    findings = rule_participation_optionality_conflict(index_of(case))

    assert locations(findings) == [("ITEM", "owner_id", "owns")]
    assert labels(RuleBasedValidator().validate(case)) == [
        ERROR_PARTICIPATION_OPTIONALITY_CONFLICT
    ]


def test_participation_optionality_conflict_negative():
    case = one_to_many_case()
    case["relationships"][0]["parent_cardinality"] = "0..1"
    case["requirements"][0]["source_min"] = 0
    get_attribute(case, "ITEM", "owner_id")["nullable"] = True

    assert rule_participation_optionality_conflict(index_of(case)) == []
    assert RuleBasedValidator().validate(case).predicted_valid is True


def test_participation_from_requirement_only():
    case = one_to_many_case()
    case["relationships"][0]["parent_cardinality"] = "0..1"
    get_attribute(case, "ITEM", "owner_id")["nullable"] = True

    assert (
        len(rule_participation_optionality_conflict(index_of(case)))
        == 1
    )
    assert (
        rule_participation_optionality_conflict(
            index_of(case, use_requirements=False)
        )
        == []
    )


def test_reverse_optionality_check_is_off_by_default():
    case = one_to_many_case()
    case["relationships"][0]["parent_cardinality"] = "0..1"
    case["requirements"][0]["source_min"] = 0

    assert rule_participation_optionality_conflict(index_of(case)) == []
    assert (
        len(
            rule_participation_optionality_conflict(
                index_of(case, check_reverse_optionality=True)
            )
        )
        == 1
    )


# IDENTIFYING_RELATIONSHIP_KEY_ERROR

def test_identifying_relationship_key_error_positive():
    case = associative_case()
    get_attribute(case, "LINK", "owner_id")["primary_key"] = False

    findings = rule_identifying_relationship_key_error(index_of(case))

    assert locations(findings) == [("LINK", "owner_id", "owner_link")]
    assert labels(RuleBasedValidator().validate(case)) == [
        ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR
    ]


def test_identifying_relationship_key_error_composite_parent():
    case = composite_case(identifying=True)
    get_attribute(case, "ITEM", "owner_code")["primary_key"] = False

    prediction = RuleBasedValidator().validate(case)

    assert labels(prediction) == [
        ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR
    ]
    assert prediction.errors[0].attribute == "owner_code"


def test_identifying_relationship_key_error_negative():
    for builder in VALID_BUILDERS:
        assert (
            rule_identifying_relationship_key_error(index_of(builder()))
            == []
        )


def test_reverse_identifying_check_is_off_by_default():
    case = associative_case()
    case["relationships"][0]["identifying"] = False

    assert rule_identifying_relationship_key_error(index_of(case)) == []
    assert (
        len(
            rule_identifying_relationship_key_error(
                index_of(case, check_reverse_identifying=True)
            )
        )
        == 1
    )


def test_identifying_error_does_not_trigger_reverse_cardinality():
    case = associative_case()
    get_attribute(case, "LINK", "owner_id")["primary_key"] = False

    config = RuleConfig(
        check_reverse_cardinality=True,
        single_column_pk_implies_unique=True,
    )
    validator = RuleBasedValidator(config)
    raw, _ = validator.analyze(case)

    assert ERROR_CARDINALITY_UNIQUENESS_CONFLICT in {
        item.error_type for item in raw
    }
    assert labels(validator.validate(case)) == [
        ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR
    ]


# MISSING_REQUIRED_RELATIONSHIP

def remove_relationship(case: dict, name: str) -> None:
    case["relationships"] = [
        item for item in case["relationships"] if item["name"] != name
    ]


def test_missing_required_relationship_positive():
    case = two_parent_case()
    remove_relationship(case, "owns")
    drop_foreign_key(case, "ITEM", "owner_id")

    findings = rule_missing_required_relationship(index_of(case))

    assert locations(findings) == [("ITEM", "owner_id", None)]
    assert findings[0].confidence == 1.0
    assert labels(RuleBasedValidator().validate(case)) == [
        ERROR_MISSING_REQUIRED_RELATIONSHIP
    ]


def test_missing_required_relationship_negative():
    for builder in VALID_BUILDERS:
        assert (
            rule_missing_required_relationship(index_of(builder())) == []
        )


def test_missing_relationship_name_synthesis_is_optional():
    case = one_to_many_case()
    remove_relationship(case, "owns")
    drop_foreign_key(case, "ITEM", "owner_id")

    default = rule_missing_required_relationship(index_of(case))
    synthesized = rule_missing_required_relationship(
        index_of(case, synthesize_missing_relationship_name=True)
    )

    assert default[0].relationship is None
    assert synthesized[0].relationship == "owner_item"


def test_missing_relationship_needs_requirements():
    case = one_to_many_case()
    remove_relationship(case, "owns")
    drop_foreign_key(case, "ITEM", "owner_id")

    config = RuleConfig(
        use_requirements=False,
        use_requirement_text=False,
    )

    assert RuleBasedValidator(config).validate(case).predicted_valid


def test_missing_relationship_from_requirement_text():
    case = one_to_many_case()
    remove_relationship(case, "owns")
    drop_foreign_key(case, "ITEM", "owner_id")
    case["requirements"] = [
        {
            "requirement_id": "R1",
            "text": "Each item has to be assigned to one owner.",
        }
    ]

    prediction = RuleBasedValidator().validate(case)

    assert labels(prediction) == [ERROR_MISSING_REQUIRED_RELATIONSHIP]
    assert prediction.errors[0].entity == "ITEM"
    assert prediction.errors[0].details["derived_from_text"] is True
    assert prediction.errors[0].details["confidence"] == 0.4

    strict = RuleConfig(min_confidence=0.5)

    assert RuleBasedValidator(strict).validate(case).predicted_valid


def test_declared_relationship_without_foreign_key():
    case = one_to_many_case()
    drop_foreign_key(case, "ITEM", "owner_id")

    prediction = RuleBasedValidator().validate(case)

    assert labels(prediction) == [ERROR_MISSING_REQUIRED_RELATIONSHIP]
    assert prediction.errors[0].relationship == "owns"
    assert prediction.errors[0].details["confidence"] == 0.7

    config = RuleConfig(report_unsupported_relationship=False)

    assert RuleBasedValidator(config).validate(case).predicted_valid


# Multiple errors and configuration

def test_multiple_independent_errors_are_all_reported():
    case = two_parent_case()
    get_attribute(case, "ITEM", "owner_id")["nullable"] = True
    remove_relationship(case, "holds")
    drop_foreign_key(case, "ITEM", "place_id")

    prediction = RuleBasedValidator().validate(case)

    assert set(labels(prediction)) == {
        ERROR_PARTICIPATION_OPTIONALITY_CONFLICT,
        ERROR_MISSING_REQUIRED_RELATIONSHIP,
    }


def test_two_errors_of_same_type_are_both_located():
    case = two_parent_case()
    get_attribute(case, "ITEM", "owner_id")["nullable"] = True
    get_attribute(case, "ITEM", "place_id")["nullable"] = True

    prediction = RuleBasedValidator().validate(case)

    assert [
        (error.attribute, error.relationship)
        for error in prediction.errors
    ] == [("owner_id", "owns"), ("place_id", "holds")]


@pytest.mark.parametrize("label", sorted(ERROR_TYPES))
def test_each_rule_can_be_disabled(label):
    mutations = {
        ERROR_FK_TARGET_NOT_KEY: (
            one_to_many_case,
            lambda case: get_attribute(case, "ITEM", "owner_id")[
                "references"
            ].update(attribute="label"),
        ),
        ERROR_FK_WRONG_ENTITY: (
            two_parent_case,
            lambda case: get_attribute(case, "ITEM", "owner_id").update(
                references={"entity": "PLACE", "attribute": "place_id"}
            ),
        ),
        ERROR_COMPOSITE_FK_INCOMPLETE: (
            composite_case,
            lambda case: drop_foreign_key(case, "ITEM", "owner_code"),
        ),
        ERROR_CARDINALITY_UNIQUENESS_CONFLICT: (
            one_to_one_case,
            lambda case: get_attribute(case, "ITEM", "owner_id").update(
                unique=False
            ),
        ),
        ERROR_PARTICIPATION_OPTIONALITY_CONFLICT: (
            one_to_many_case,
            lambda case: get_attribute(case, "ITEM", "owner_id").update(
                nullable=True
            ),
        ),
        ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR: (
            associative_case,
            lambda case: get_attribute(case, "LINK", "owner_id").update(
                primary_key=False
            ),
        ),
        ERROR_MISSING_REQUIRED_RELATIONSHIP: (
            one_to_many_case,
            lambda case: (
                remove_relationship(case, "owns"),
                drop_foreign_key(case, "ITEM", "owner_id"),
            ),
        ),
    }

    builder, mutate = mutations[label]
    case = builder()
    mutate(case)

    assert labels(RuleBasedValidator().validate(case)) == [label]

    disabled = RuleBasedValidator(RuleConfig().without_rules(label))

    assert label not in labels(disabled.validate(case))


def test_config_rejects_unknown_keys_and_labels():
    with pytest.raises(ValueError):
        RuleConfig.from_dict({"no_such_option": True})

    with pytest.raises(ValueError):
        RuleConfig.from_dict({"enabled_rules": ["NOT_A_LABEL"]})

    with pytest.raises(ValueError):
        RuleConfig().without_rules("NOT_A_LABEL")


def test_load_config_from_inline_json_and_file(tmp_path):
    inline = load_config(
        '{"suppress_cascades": false}',
        [ERROR_FK_WRONG_ENTITY],
    )

    assert inline.suppress_cascades is False
    assert ERROR_FK_WRONG_ENTITY not in inline.enabled_rules

    path = tmp_path / "config.json"
    path.write_text('{"min_confidence": 0.5}', encoding="utf-8")

    assert load_config(str(path)).min_confidence == 0.5


@pytest.mark.parametrize(
    "value, expected",
    [
        ("1", (1, 1)),
        ("0..1", (0, 1)),
        ("0..*", (0, float("inf"))),
        ("1..*", (1, float("inf"))),
        ("bogus", None),
        (None, None),
    ],
)
def test_cardinality_bounds(value, expected):
    assert cardinality_bounds(value) == expected


def test_malformed_references_do_not_crash():
    case = one_to_many_case()
    case["relationships"].append(
        relationship("ghost", "MISSING_ENTITY", "ITEM")
    )
    get_attribute(case, "ITEM", "owner_id")["references"] = {
        "entity": "NOWHERE",
        "attribute": "nothing",
    }

    prediction = RuleBasedValidator().validate(case)

    assert prediction.predicted_valid is False
    assert ERROR_FK_WRONG_ENTITY in labels(prediction)


# Command-line interface

def test_command_line_writes_one_valid_prediction_per_case(tmp_path):
    input_path = tmp_path / "cases.jsonl"
    output_path = tmp_path / "out" / "predictions.jsonl"

    save_jsonl(
        [
            load_json(VALID_EXAMPLE_PATH),
            load_json(INVALID_EXAMPLE_PATH),
        ],
        input_path,
    )

    exit_code = main(
        ["--input", str(input_path), "--output", str(output_path)]
    )

    assert exit_code == 0

    records = load_jsonl(output_path)

    assert [record["case_id"] for record in records] == [
        "TOY_VALID_001",
        "TOY_INVALID_001",
    ]
    assert [record["predicted_valid"] for record in records] == [
        True,
        False,
    ]

    for record in records:
        validate_prediction_dict(record)
        assert record["method"] == METHOD_RULE_BASED


@pytest.mark.parametrize(
    "example_path, expected_valid",
    [
        (VALID_EXAMPLE_PATH, True),
        (INVALID_EXAMPLE_PATH, False),
    ],
)
def test_command_line_accepts_single_case_json_file(
    tmp_path,
    example_path,
    expected_valid,
):
    output_path = tmp_path / "predictions.jsonl"

    exit_code = main(
        ["--input", str(example_path), "--output", str(output_path)]
    )

    assert exit_code == 0

    records = load_jsonl(output_path)

    assert len(records) == 1
    assert records[0]["predicted_valid"] is expected_valid
    assert "ground_truth" not in records[0]

    validate_prediction_dict(records[0])


def test_command_line_disable_rule(tmp_path):
    input_path = tmp_path / "cases.jsonl"
    output_path = tmp_path / "predictions.jsonl"

    save_jsonl([load_json(INVALID_EXAMPLE_PATH)], input_path)

    main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--disable-rule",
            ERROR_FK_TARGET_NOT_KEY,
        ]
    )

    assert load_jsonl(output_path)[0]["predicted_valid"] is True


# Adjustments for real-world schemas

def mutual_reference_case() -> dict:
    """OWNER and ITEM each hold a mandatory foreign key to the other."""
    return make_case(
        [
            entity(
                "OWNER",
                attribute("owner_id", pk=True, unique=True),
                attribute("main_item_id", fk=("ITEM", "item_id")),
            ),
            entity(
                "ITEM",
                attribute("item_id", pk=True, unique=True),
                attribute("owner_id", fk=("OWNER", "owner_id")),
            ),
        ],
        [
            relationship("owns", "OWNER", "ITEM"),
            relationship("main_item", "ITEM", "OWNER"),
        ],
        [
            requirement("R1", "ITEM", "OWNER"),
            requirement("R2", "OWNER", "ITEM"),
        ],
    )


def test_mutual_references_are_not_cardinality_conflicts():
    case = mutual_reference_case()

    assert rule_cardinality_uniqueness_conflict(index_of(case)) == []
    assert RuleBasedValidator().validate(case).predicted_valid is True


def test_parent_side_requirement_still_bounds_single_relationship():
    case = one_to_many_case()
    case["requirements"] = [
        requirement(
            "R1",
            "OWNER",
            "ITEM",
            source_min=0,
            source_max=1,
            target_min=1,
            target_max=1,
        )
    ]

    assert labels(RuleBasedValidator().validate(case)) == [
        ERROR_CARDINALITY_UNIQUENESS_CONFLICT
    ]


def test_foreign_key_to_unique_component_of_composite_key_is_complete():
    case = composite_case()
    get_attribute(case, "OWNER", "owner_code")["unique"] = True
    drop_foreign_key(case, "ITEM", "owner_version")

    assert rule_composite_fk_incomplete(index_of(case)) == []
    assert RuleBasedValidator().validate(case).predicted_valid is True

    # Without the candidate-key reading the missing part is reported.
    assert rule_composite_fk_incomplete(
        index_of(case, treat_unique_as_key=False)
    )


def test_incomplete_composite_key_suppresses_cardinality_conflict():
    case = composite_case(identifying=True)
    case["relationships"][0]["child_cardinality"] = "0..1"
    case["requirements"][0]["target_max"] = 1
    case["entities"][1]["attributes"] = [
        attribute("owner_code", pk=True, fk=("OWNER", "owner_code")),
        attribute("owner_version", pk=True),
    ]

    validator = RuleBasedValidator()
    raw, _ = validator.analyze(case)

    assert ERROR_CARDINALITY_UNIQUENESS_CONFLICT in {
        item.error_type for item in raw
    }
    assert labels(validator.validate(case)) == [
        ERROR_COMPOSITE_FK_INCOMPLETE
    ]


def grandchild_case() -> dict:
    """OWNER -> ITEM (identifying) -> PART referencing ITEM's full key."""
    return make_case(
        [
            entity("OWNER", attribute("owner_id", pk=True, unique=True)),
            entity(
                "ITEM",
                attribute("owner_id", pk=True, fk=("OWNER", "owner_id")),
                attribute("item_no", pk=True),
            ),
            entity(
                "PART",
                attribute("part_id", pk=True, unique=True),
                attribute("owner_id", fk=("ITEM", "owner_id")),
                attribute("item_no", fk=("ITEM", "item_no")),
            ),
        ],
        [
            relationship("owns", "OWNER", "ITEM", identifying=True),
            relationship("contains", "ITEM", "PART"),
        ],
        [
            requirement("R1", "ITEM", "OWNER"),
            requirement("R2", "PART", "ITEM"),
        ],
    )


def test_identifying_error_suppresses_target_not_key_in_grandchild():
    case = grandchild_case()

    assert RuleBasedValidator().validate(case).predicted_valid is True

    get_attribute(case, "ITEM", "owner_id")["primary_key"] = False

    validator = RuleBasedValidator()
    raw, _ = validator.analyze(case)

    assert ERROR_FK_TARGET_NOT_KEY in {item.error_type for item in raw}
    assert labels(validator.validate(case)) == [
        ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR
    ]


def test_cardinality_conflict_suppresses_target_not_key_on_same_column():
    case = make_case(
        [
            entity("OWNER", attribute("owner_id", pk=True, unique=True)),
            entity(
                "ITEM",
                attribute("item_id", pk=True, unique=True),
                attribute("owner_id", fk=("OWNER", "owner_id")),
            ),
            entity(
                "PART",
                attribute("part_id", pk=True, unique=True),
                attribute("owner_id", fk=("ITEM", "owner_id")),
            ),
        ],
        [
            relationship("owns", "OWNER", "ITEM", child_cardinality="0..1"),
            relationship("contains", "ITEM", "PART"),
        ],
        [
            requirement("R1", "ITEM", "OWNER", target_max=1),
            requirement("R2", "PART", "ITEM"),
        ],
    )

    validator = RuleBasedValidator()
    raw, _ = validator.analyze(case)

    assert ERROR_FK_TARGET_NOT_KEY in {item.error_type for item in raw}
    assert labels(validator.validate(case)) == [
        ERROR_CARDINALITY_UNIQUENESS_CONFLICT
    ]


def test_target_not_key_is_kept_without_a_weakened_column():
    case = one_to_many_case()
    get_attribute(case, "ITEM", "owner_id")["references"]["attribute"] = (
        "label"
    )

    assert labels(RuleBasedValidator().validate(case)) == [
        ERROR_FK_TARGET_NOT_KEY
    ]

