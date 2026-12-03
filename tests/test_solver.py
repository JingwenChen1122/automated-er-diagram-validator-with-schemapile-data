from __future__ import annotations

import copy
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
    METHOD_CONSTRAINT_SOLVER,
)
from src.core.io import (
    load_json,
    load_jsonl,
    load_predictions,
    prediction_to_dict,
    prepare_case_for_method,
    save_jsonl,
    validate_prediction_dict,
)
from src.core.models import Prediction
from src.core.validator_interface import BaseValidator
from src.methods.constraint_solver.validator import (
    ConstraintSolverValidator,
    main,
)


ROOT = Path(__file__).resolve().parents[1]

VALID_EXAMPLE_PATH = (
    ROOT / "data" / "toy" / "valid_example.json"
)

INVALID_EXAMPLE_PATH = (
    ROOT / "data" / "toy" / "invalid_example.json"
)


# Case builders

def attribute(
    name: str,
    primary_key: bool = False,
    nullable: bool = False,
    unique: bool = False,
    references: tuple[str, str] | None = None,
) -> dict:
    data = {
        "name": name,
        "type": "INTEGER",
        "primary_key": primary_key,
        "foreign_key": references is not None,
        "nullable": nullable,
        "unique": unique,
    }

    if references is not None:
        data["references"] = {
            "entity": references[0],
            "attribute": references[1],
        }

    return data


def entity(name: str, *attributes: dict) -> dict:
    return {
        "name": name,
        "attributes": list(attributes),
    }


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
    target_max: int | str = "*",
) -> dict:
    return {
        "requirement_id": requirement_id,
        "text": f"{source} is related to {target}.",
        "type": "relationship_cardinality",
        "source": source,
        "target": target,
        "source_min": source_min,
        "source_max": 1,
        "target_min": 0,
        "target_max": target_max,
    }


def make_case(
    entities: list[dict],
    relationships: list[dict],
    requirements: list[dict],
) -> dict:
    return {
        "case_id": "SOLVER_TEST",
        "domain": "test",
        "entities": entities,
        "relationships": relationships,
        "requirements": requirements,
        "metadata": {
            "source": "manual",
            "difficulty": "easy",
            "version": 1,
        },
    }


def department_employee_case() -> dict:
    """Valid mandatory one-to-many design."""
    return make_case(
        entities=[
            entity(
                "DEPARTMENT",
                attribute(
                    "department_id",
                    primary_key=True,
                    unique=True,
                ),
                attribute("department_name"),
            ),
            entity(
                "EMPLOYEE",
                attribute(
                    "employee_id",
                    primary_key=True,
                    unique=True,
                ),
                attribute(
                    "department_id",
                    references=(
                        "DEPARTMENT",
                        "department_id",
                    ),
                ),
            ),
        ],
        relationships=[
            relationship(
                "department_employee",
                "DEPARTMENT",
                "EMPLOYEE",
            ),
        ],
        requirements=[
            requirement("R1", "EMPLOYEE", "DEPARTMENT"),
        ],
    )


def building_room_case() -> dict:
    """Valid identifying design with a composite parent key."""
    return make_case(
        entities=[
            entity(
                "BUILDING",
                attribute("campus_code", primary_key=True),
                attribute("building_no", primary_key=True),
            ),
            entity(
                "ROOM",
                attribute(
                    "campus_code",
                    primary_key=True,
                    references=("BUILDING", "campus_code"),
                ),
                attribute(
                    "building_no",
                    primary_key=True,
                    references=("BUILDING", "building_no"),
                ),
                attribute("room_no", primary_key=True),
            ),
        ],
        relationships=[
            relationship(
                "building_room",
                "BUILDING",
                "ROOM",
                identifying=True,
            ),
        ],
        requirements=[
            requirement("R1", "ROOM", "BUILDING"),
        ],
    )


def find_attribute(
    case: dict,
    entity_name: str,
    attribute_name: str,
) -> dict:
    for candidate in case["entities"]:
        if candidate["name"] != entity_name:
            continue

        for item in candidate["attributes"]:
            if item["name"] == attribute_name:
                return item

    raise KeyError(f"{entity_name}.{attribute_name}")


def drop_reference(item: dict) -> None:
    item["foreign_key"] = False
    item.pop("references", None)


def located_errors(prediction: Prediction) -> list[tuple]:
    return [
        (
            error.error_type,
            error.entity,
            error.attribute,
            error.relationship,
        )
        for error in prediction.errors
    ]


@pytest.fixture
def validator() -> ConstraintSolverValidator:
    return ConstraintSolverValidator()


# Interface

def test_validator_uses_shared_interface(validator):
    assert isinstance(validator, BaseValidator)
    assert validator.method_name == METHOD_CONSTRAINT_SOLVER


def test_prediction_follows_shared_schema(validator):
    case = department_employee_case()
    find_attribute(
        case,
        "EMPLOYEE",
        "department_id",
    )["nullable"] = True

    prediction = validator.validate(case)

    assert prediction.case_id == "SOLVER_TEST"
    assert prediction.method == METHOD_CONSTRAINT_SOLVER
    assert prediction.runtime_ms >= 0

    validate_prediction_dict(prediction_to_dict(prediction))

    for error in prediction.errors:
        assert error.error_type in ERROR_TYPES
        assert error.message


def test_ground_truth_is_rejected(validator):
    case = department_employee_case()
    case["ground_truth"] = {"valid": True, "errors": []}

    with pytest.raises(ValueError):
        validator.validate(case)


def test_metadata_does_not_influence_prediction(validator):
    case = department_employee_case()
    case["metadata"]["error_count"] = 1
    case["metadata"]["mutation"] = ERROR_FK_TARGET_NOT_KEY

    assert validator.validate(case).predicted_valid is True


def test_input_case_is_not_modified(validator):
    case = department_employee_case()
    original = copy.deepcopy(case)

    validator.validate(case)

    assert case == original


# Valid designs

def test_valid_one_to_many(validator):
    prediction = validator.validate(
        department_employee_case()
    )

    assert prediction.predicted_valid is True
    assert prediction.errors == []


def test_valid_composite_identifying(validator):
    prediction = validator.validate(building_room_case())

    assert prediction.predicted_valid is True


def test_valid_optional_relationship_allows_null(validator):
    case = department_employee_case()
    case["relationships"][0]["parent_cardinality"] = "0..1"
    case["requirements"][0]["source_min"] = 0
    find_attribute(
        case,
        "EMPLOYEE",
        "department_id",
    )["nullable"] = True

    assert validator.validate(case).predicted_valid is True


def test_valid_one_to_one_with_unique_foreign_key(validator):
    case = department_employee_case()
    case["relationships"][0]["child_cardinality"] = "0..1"
    case["requirements"][0]["target_max"] = 1
    find_attribute(
        case,
        "EMPLOYEE",
        "department_id",
    )["unique"] = True

    assert validator.validate(case).predicted_valid is True


def test_valid_reference_to_unique_candidate_key(validator):
    case = department_employee_case()
    find_attribute(
        case,
        "DEPARTMENT",
        "department_name",
    )["unique"] = True
    find_attribute(
        case,
        "EMPLOYEE",
        "department_id",
    )["references"]["attribute"] = "department_name"

    assert validator.validate(case).predicted_valid is True


def test_valid_associative_entity(validator):
    case = make_case(
        entities=[
            entity(
                "STUDENT",
                attribute("student_id", primary_key=True),
            ),
            entity(
                "COURSE",
                attribute("course_id", primary_key=True),
            ),
            entity(
                "ENROLLMENT",
                attribute(
                    "student_id",
                    primary_key=True,
                    references=("STUDENT", "student_id"),
                ),
                attribute(
                    "course_id",
                    primary_key=True,
                    references=("COURSE", "course_id"),
                ),
            ),
        ],
        relationships=[
            relationship(
                "student_enrollment",
                "STUDENT",
                "ENROLLMENT",
                identifying=True,
            ),
            relationship(
                "course_enrollment",
                "COURSE",
                "ENROLLMENT",
                identifying=True,
            ),
        ],
        requirements=[
            requirement("R1", "ENROLLMENT", "STUDENT"),
            requirement("R2", "ENROLLMENT", "COURSE"),
        ],
    )

    assert validator.validate(case).predicted_valid is True


# The seven taxonomy errors

def test_fk_target_not_key(validator):
    case = department_employee_case()
    find_attribute(
        case,
        "EMPLOYEE",
        "department_id",
    )["references"]["attribute"] = "department_name"

    prediction = validator.validate(case)

    assert located_errors(prediction) == [
        (
            ERROR_FK_TARGET_NOT_KEY,
            "EMPLOYEE",
            "department_id",
            "department_employee",
        )
    ]


def test_fk_wrong_entity(validator):
    case = department_employee_case()
    find_attribute(
        case,
        "EMPLOYEE",
        "department_id",
    )["references"] = {
        "entity": "EMPLOYEE",
        "attribute": "employee_id",
    }

    prediction = validator.validate(case)

    assert located_errors(prediction) == [
        (
            ERROR_FK_WRONG_ENTITY,
            "EMPLOYEE",
            "department_id",
            "department_employee",
        )
    ]


def test_fk_wrong_entity_duplicating_another_reference(
    validator,
):
    """
    The misdirected key points at a parent that is already
    referenced correctly by another foreign key.
    """
    case = make_case(
        entities=[
            entity(
                "PATIENT",
                attribute("patient_id", primary_key=True),
            ),
            entity(
                "DOCTOR",
                attribute("doctor_id", primary_key=True),
            ),
            entity(
                "VISIT",
                attribute("visit_id", primary_key=True),
                attribute(
                    "patient_id",
                    references=("PATIENT", "patient_id"),
                ),
                attribute(
                    "doctor_id",
                    references=("PATIENT", "patient_id"),
                ),
            ),
        ],
        relationships=[
            relationship(
                "patient_visit",
                "PATIENT",
                "VISIT",
            ),
            relationship(
                "doctor_visit",
                "DOCTOR",
                "VISIT",
            ),
        ],
        requirements=[
            requirement("R1", "VISIT", "PATIENT"),
            requirement("R2", "VISIT", "DOCTOR"),
        ],
    )

    prediction = validator.validate(case)

    assert located_errors(prediction) == [
        (
            ERROR_FK_WRONG_ENTITY,
            "VISIT",
            "doctor_id",
            "doctor_visit",
        )
    ]


def test_composite_fk_incomplete(validator):
    case = building_room_case()
    case["relationships"][0]["identifying"] = False
    drop_reference(
        find_attribute(case, "ROOM", "building_no")
    )

    prediction = validator.validate(case)

    assert located_errors(prediction) == [
        (
            ERROR_COMPOSITE_FK_INCOMPLETE,
            "ROOM",
            "building_no",
            "building_room",
        )
    ]


def test_composite_fk_incomplete_in_identifying_relationship(
    validator,
):
    """The missing component must not also be reported as E06."""
    case = building_room_case()
    drop_reference(
        find_attribute(case, "ROOM", "building_no")
    )

    prediction = validator.validate(case)

    assert located_errors(prediction) == [
        (
            ERROR_COMPOSITE_FK_INCOMPLETE,
            "ROOM",
            "building_no",
            "building_room",
        )
    ]


def test_cardinality_uniqueness_conflict(validator):
    case = department_employee_case()
    case["relationships"][0]["child_cardinality"] = "0..1"
    case["requirements"][0]["target_max"] = 1

    prediction = validator.validate(case)

    assert located_errors(prediction) == [
        (
            ERROR_CARDINALITY_UNIQUENESS_CONFLICT,
            "EMPLOYEE",
            "department_id",
            "department_employee",
        )
    ]


def test_cardinality_conflict_from_requirement_only(validator):
    """The requirement alone limits the parent to one child."""
    case = department_employee_case()
    case["requirements"][0]["target_max"] = 1

    prediction = validator.validate(case)

    assert [
        error.error_type for error in prediction.errors
    ] == [ERROR_CARDINALITY_UNIQUENESS_CONFLICT]


def test_participation_optionality_conflict(validator):
    case = department_employee_case()
    find_attribute(
        case,
        "EMPLOYEE",
        "department_id",
    )["nullable"] = True

    prediction = validator.validate(case)

    assert located_errors(prediction) == [
        (
            ERROR_PARTICIPATION_OPTIONALITY_CONFLICT,
            "EMPLOYEE",
            "department_id",
            "department_employee",
        )
    ]


def test_identifying_relationship_key_error(validator):
    case = building_room_case()
    find_attribute(
        case,
        "ROOM",
        "campus_code",
    )["primary_key"] = False

    prediction = validator.validate(case)

    assert located_errors(prediction) == [
        (
            ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR,
            "ROOM",
            "campus_code",
            "building_room",
        )
    ]


def test_missing_required_relationship(validator):
    case = department_employee_case()
    case["relationships"] = []
    drop_reference(
        find_attribute(case, "EMPLOYEE", "department_id")
    )

    prediction = validator.validate(case)

    assert len(prediction.errors) == 1

    error = prediction.errors[0]

    assert (
        error.error_type
        == ERROR_MISSING_REQUIRED_RELATIONSHIP
    )
    assert error.entity == "EMPLOYEE"
    assert error.attribute == "department_id"
    assert error.details["required_parent"] == "DEPARTMENT"


def test_declared_relationship_without_foreign_key(validator):
    case = department_employee_case()
    drop_reference(
        find_attribute(case, "EMPLOYEE", "department_id")
    )

    prediction = validator.validate(case)

    assert located_errors(prediction) == [
        (
            ERROR_MISSING_REQUIRED_RELATIONSHIP,
            "EMPLOYEE",
            "department_id",
            "department_employee",
        )
    ]


def test_multiple_errors_are_all_reported(validator):
    case = department_employee_case()
    case["relationships"][0]["child_cardinality"] = "0..1"
    find_attribute(
        case,
        "EMPLOYEE",
        "department_id",
    )["nullable"] = True

    prediction = validator.validate(case)

    assert {
        error.error_type for error in prediction.errors
    } == {
        ERROR_CARDINALITY_UNIQUENESS_CONFLICT,
        ERROR_PARTICIPATION_OPTIONALITY_CONFLICT,
    }


# Shared examples and command-line interface

def test_toy_valid_example(validator):
    case = prepare_case_for_method(
        load_json(VALID_EXAMPLE_PATH)
    )

    assert validator.validate(case).predicted_valid is True


def test_toy_invalid_example(validator):
    record = load_json(INVALID_EXAMPLE_PATH)
    prediction = validator.validate(
        prepare_case_for_method(record)
    )

    assert prediction.predicted_valid is False
    assert [
        error.error_type for error in prediction.errors
    ] == [
        error["error_type"]
        for error in record["ground_truth"]["errors"]
    ]


def test_batch_validation_preserves_case_ids(validator):
    first = department_employee_case()
    second = building_room_case()
    second["case_id"] = "SOLVER_TEST_2"

    predictions = validator.validate_batch([first, second])

    assert [
        prediction.case_id for prediction in predictions
    ] == ["SOLVER_TEST", "SOLVER_TEST_2"]


def test_command_line_writes_predictions(tmp_path):
    input_path = tmp_path / "cases.jsonl"
    output_path = tmp_path / "out" / "predictions.jsonl"

    records = [
        load_json(VALID_EXAMPLE_PATH),
        load_json(INVALID_EXAMPLE_PATH),
    ]
    save_jsonl(records, input_path)

    main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )

    predictions = load_predictions(output_path)

    assert [
        prediction.case_id for prediction in predictions
    ] == [record["case_id"] for record in records]
    assert [
        prediction.predicted_valid
        for prediction in predictions
    ] == [True, False]

    for record in load_jsonl(output_path):
        assert record["method"] == METHOD_CONSTRAINT_SOLVER


def test_command_line_accepts_single_case_json(tmp_path):
    output_path = tmp_path / "toy_invalid.jsonl"

    main(
        [
            "--input",
            str(INVALID_EXAMPLE_PATH),
            "--output",
            str(output_path),
        ]
    )

    records = load_jsonl(output_path)
    expected = load_json(INVALID_EXAMPLE_PATH)

    assert len(records) == 1
    assert records[0]["case_id"] == expected["case_id"]
    assert records[0]["predicted_valid"] is False
    assert [
        error["error_type"] for error in records[0]["errors"]
    ] == [
        error["error_type"]
        for error in expected["ground_truth"]["errors"]
    ]
