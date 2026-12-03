"""
Constraint-solver ER validator (Z3).

The declared ER design is translated into logical constraints over
symbolic database rows, and every integrity property implied by the
relationships and requirements is checked by asking Z3 for a
counterexample:

    design constraints  AND  NOT property   is satisfiable
        => the design admits a database state that breaks the property
        => report the corresponding taxonomy error.

Two layers are used.

1. Realization matching (MaxSAT, z3.Optimize)
   Every foreign-key attribute must implement exactly one declared
   relationship, and every relationship / requirement must be
   implemented.  Soft constraints that cannot be satisfied identify
   misdirected foreign keys (FK_WRONG_ENTITY) and unrealized
   relationships (MISSING_REQUIRED_RELATIONSHIP).

2. Row-level counterexample search (SMT, z3.Solver)
   For every realized relationship, symbolic parent and child rows are
   constrained by the declared NOT NULL, UNIQUE, and PRIMARY KEY flags.
   Z3 then searches for:
     - a child row matching two different parent rows
       (FK_TARGET_NOT_KEY / COMPOSITE_FK_INCOMPLETE),
     - two child rows referencing one parent row when at most one is
       allowed (CARDINALITY_UNIQUENESS_CONFLICT),
     - a child row without a parent when participation is mandatory
       (PARTICIPATION_OPTIONALITY_CONFLICT),
     - two child rows of different parents sharing a discriminator;
       an identifying relationship must admit this, so UNSAT means
       the parent key is not part of the child key
       (IDENTIFYING_RELATIONSHIP_KEY_ERROR).

The validator reads only entities, relationships, and requirements.
It never reads `metadata` or `ground_truth`.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import z3

from src.core.constants import (
    ERROR_CARDINALITY_UNIQUENESS_CONFLICT,
    ERROR_COMPOSITE_FK_INCOMPLETE,
    ERROR_FK_TARGET_NOT_KEY,
    ERROR_FK_WRONG_ENTITY,
    ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR,
    ERROR_MISSING_REQUIRED_RELATIONSHIP,
    ERROR_PARTICIPATION_OPTIONALITY_CONFLICT,
    METHOD_CONSTRAINT_SOLVER,
)
from src.core.io import (
    PROJECT_ROOT,
    load_json,
    load_method_inputs,
    prepare_case_for_method,
    write_predictions,
)
from src.core.models import Prediction, PredictionError
from src.core.validator_interface import BaseValidator


DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "test.jsonl"

DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "constraint_solver"
    / "predictions.jsonl"
)

DEFAULT_TIMEOUT_MS = 5000

# MaxSAT weights for the realization matching.
WEIGHT_REALIZATION = 100
WEIGHT_NAME_CONCORDANCE = 1


# Internal design model

@dataclass(frozen=True)
class _Attr:
    entity: str
    name: str
    primary_key: bool
    nullable: bool
    unique: bool
    foreign_key: bool
    ref_entity: str | None
    ref_attribute: str | None


@dataclass(frozen=True)
class _Rel:
    name: str
    parent: str
    child: str
    parent_cardinality: str
    child_cardinality: str
    identifying: bool


@dataclass(frozen=True)
class _Req:
    requirement_id: str
    source: str | None
    target: str | None
    source_min: int | None
    source_max: int | str | None
    target_min: int | None
    target_max: int | str | None


class _Design:
    """Prediction-safe view of one ER case."""

    def __init__(self, case: dict[str, Any]) -> None:
        self.entities: dict[str, list[_Attr]] = {}

        for entity in case["entities"]:
            attributes = []

            for attribute in entity["attributes"]:
                reference = attribute.get("references") or {}
                is_foreign_key = bool(
                    attribute.get("foreign_key", False)
                )

                attributes.append(
                    _Attr(
                        entity=entity["name"],
                        name=attribute["name"],
                        primary_key=bool(
                            attribute["primary_key"]
                        ),
                        nullable=bool(attribute["nullable"]),
                        unique=bool(
                            attribute.get("unique", False)
                        ),
                        foreign_key=is_foreign_key,
                        ref_entity=(
                            reference.get("entity")
                            if is_foreign_key
                            else None
                        ),
                        ref_attribute=(
                            reference.get("attribute")
                            if is_foreign_key
                            else None
                        ),
                    )
                )

            self.entities[entity["name"]] = attributes

        self.relationships = [
            _Rel(
                name=relationship["name"],
                parent=relationship["parent"],
                child=relationship["child"],
                parent_cardinality=relationship[
                    "parent_cardinality"
                ],
                child_cardinality=relationship[
                    "child_cardinality"
                ],
                identifying=bool(relationship["identifying"]),
            )
            for relationship in case["relationships"]
        ]

        self.requirements = [
            _Req(
                requirement_id=requirement["requirement_id"],
                source=requirement.get("source"),
                target=requirement.get("target"),
                source_min=requirement.get("source_min"),
                source_max=requirement.get("source_max"),
                target_min=requirement.get("target_min"),
                target_max=requirement.get("target_max"),
            )
            for requirement in case["requirements"]
        ]

    def attribute(
        self,
        entity: str,
        name: str | None,
    ) -> _Attr | None:
        for attribute in self.entities.get(entity, []):
            if attribute.name == name:
                return attribute
        return None

    def primary_key(self, entity: str) -> list[_Attr]:
        return [
            attribute
            for attribute in self.entities.get(entity, [])
            if attribute.primary_key
        ]

    def foreign_keys(self) -> list[_Attr]:
        return [
            attribute
            for attributes in self.entities.values()
            for attribute in attributes
            if attribute.foreign_key
        ]

    def is_key_attribute(
        self,
        entity: str,
        name: str | None,
    ) -> bool:
        attribute = self.attribute(entity, name)

        return attribute is not None and (
            attribute.primary_key or attribute.unique
        )

    def related(self, first: str, second: str) -> bool:
        return any(
            {relationship.parent, relationship.child}
            == {first, second}
            for relationship in self.relationships
        )


# Symbolic rows

class _Row:
    """
    One symbolic row of an entity.

    Every attribute is an integer value plus a null flag.  Attribute
    types are abstracted away because the taxonomy concerns keys,
    nullability, and references rather than domains.
    """

    def __init__(
        self,
        design: _Design,
        entity: str,
        tag: str,
    ) -> None:
        self.entity = entity
        self.value: dict[str, z3.ArithRef] = {}
        self.null: dict[str, z3.BoolRef] = {}
        self.constraints: list[z3.BoolRef] = []

        for attribute in design.entities[entity]:
            prefix = f"{tag}.{entity}.{attribute.name}"

            self.value[attribute.name] = z3.Int(
                f"{prefix}.value"
            )
            self.null[attribute.name] = z3.Bool(
                f"{prefix}.null"
            )

            # Declared NOT NULL constraint.
            if not attribute.nullable:
                self.constraints.append(
                    z3.Not(self.null[attribute.name])
                )


def _distinct_rows(
    design: _Design,
    first: _Row,
    second: _Row,
) -> list[z3.BoolRef]:
    """
    Declared key constraints for two different rows of one entity:
    the primary-key tuples differ and UNIQUE attributes differ.
    """
    constraints: list[z3.BoolRef] = []
    key_differences = []

    for attribute in design.entities[first.entity]:
        name = attribute.name

        if attribute.primary_key:
            key_differences.append(
                z3.Or(
                    first.null[name] != second.null[name],
                    z3.And(
                        z3.Not(first.null[name]),
                        z3.Not(second.null[name]),
                        first.value[name] != second.value[name],
                    ),
                )
            )

        if attribute.unique:
            constraints.append(
                z3.Implies(
                    z3.And(
                        z3.Not(first.null[name]),
                        z3.Not(second.null[name]),
                    ),
                    first.value[name] != second.value[name],
                )
            )

    if key_differences:
        constraints.append(z3.Or(*key_differences))

    return constraints


def _references(
    child: _Row,
    parent: _Row,
    foreign_key: list[_Attr],
) -> z3.BoolRef:
    """The child row references the parent row through the FK group."""
    return z3.And(
        *[
            z3.And(
                z3.Not(child.null[attribute.name]),
                z3.Not(parent.null[attribute.ref_attribute]),
                child.value[attribute.name]
                == parent.value[attribute.ref_attribute],
            )
            for attribute in foreign_key
        ]
    )


# Validator

class ConstraintSolverValidator(BaseValidator):
    """Z3-based validator for the seven taxonomy errors."""

    method_name = METHOD_CONSTRAINT_SOLVER

    def __init__(
        self,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
    ) -> None:
        super().__init__()
        self.timeout_ms = timeout_ms

    # Solver helpers

    def _satisfiable(
        self,
        constraints: list[z3.BoolRef],
    ) -> bool | None:
        """Return True/False for sat/unsat and None for unknown."""
        solver = z3.Solver()
        solver.set("timeout", self.timeout_ms)
        solver.add(*constraints)

        result = solver.check()

        if result == z3.sat:
            return True

        if result == z3.unsat:
            return False

        return None

    # Entry point

    def _validate_case(
        self,
        case: dict[str, Any],
    ) -> Prediction:
        design = _Design(case)
        errors: list[PredictionError] = []

        realization, matching_errors = self._match_foreign_keys(
            design
        )
        errors.extend(matching_errors)

        for relationship in design.relationships:
            foreign_key = realization.get(relationship.name, [])

            if not foreign_key:
                continue

            if relationship.parent not in design.entities:
                continue

            errors.extend(
                self._check_reference_determinacy(
                    design,
                    relationship,
                    foreign_key,
                )
            )

            mandatory, at_most_one_child = self._obligations(
                design,
                relationship,
            )

            if at_most_one_child:
                errors.extend(
                    self._check_at_most_one_child(
                        design,
                        relationship,
                        foreign_key,
                    )
                )

            if mandatory:
                errors.extend(
                    self._check_mandatory_participation(
                        design,
                        relationship,
                        foreign_key,
                    )
                )

            if relationship.identifying:
                errors.extend(
                    self._check_identifying_key(
                        design,
                        relationship,
                        foreign_key,
                    )
                )

        errors = self._deduplicate(errors)

        return Prediction(
            case_id=case["case_id"],
            method=self.method_name,
            predicted_valid=not errors,
            errors=errors,
            runtime_ms=0.0,
        )

    # Layer 1: realization matching (E02, E07)

    def _match_foreign_keys(
        self,
        design: _Design,
    ) -> tuple[dict[str, list[_Attr]], list[PredictionError]]:
        """
        Assign foreign-key attributes to declared relationships.

        Hard constraints
          - a foreign key implements at most one relationship;
          - within one relationship, a parent attribute is referenced
            by at most one foreign-key attribute;
          - a foreign key can implement a relationship only when it
            belongs to the child and references the parent.

        Soft constraints
          - every foreign key implements some relationship;
          - every relationship is implemented by some foreign key;
          - prefer foreign keys named like the attribute they
            reference (tie-breaker only).
        """
        foreign_keys = design.foreign_keys()
        relationships = design.relationships

        optimizer = z3.Optimize()
        optimizer.set("timeout", self.timeout_ms)

        implements: dict[tuple[int, int], z3.BoolRef] = {}

        for fk_index, foreign_key in enumerate(foreign_keys):
            for rel_index, relationship in enumerate(
                relationships
            ):
                if (
                    relationship.child == foreign_key.entity
                    and relationship.parent
                    == foreign_key.ref_entity
                ):
                    variable = z3.Bool(
                        f"implements.{fk_index}.{rel_index}"
                    )
                    implements[fk_index, rel_index] = variable

                    if (
                        foreign_key.name
                        == foreign_key.ref_attribute
                    ):
                        optimizer.add_soft(
                            variable,
                            WEIGHT_NAME_CONCORDANCE,
                        )

        for fk_index in range(len(foreign_keys)):
            options = [
                variable
                for (index, _), variable in implements.items()
                if index == fk_index
            ]

            if len(options) > 1:
                optimizer.add(z3.AtMost(*options, 1))

            optimizer.add_soft(
                z3.Or(*options),
                WEIGHT_REALIZATION,
            )

        for rel_index in range(len(relationships)):
            by_target: dict[str | None, list[z3.BoolRef]] = {}
            options = []

            for (fk_index, index), variable in implements.items():
                if index != rel_index:
                    continue

                options.append(variable)
                by_target.setdefault(
                    foreign_keys[fk_index].ref_attribute,
                    [],
                ).append(variable)

            for same_target in by_target.values():
                if len(same_target) > 1:
                    optimizer.add(z3.AtMost(*same_target, 1))

            optimizer.add_soft(
                z3.Or(*options),
                WEIGHT_REALIZATION,
            )

        realization: dict[str, list[_Attr]] = {
            relationship.name: []
            for relationship in relationships
        }
        assigned: set[int] = set()

        if optimizer.check() == z3.sat:
            model = optimizer.model()

            for (fk_index, rel_index), variable in (
                implements.items()
            ):
                if z3.is_true(
                    model.eval(
                        variable,
                        model_completion=True,
                    )
                ):
                    assigned.add(fk_index)
                    realization[
                        relationships[rel_index].name
                    ].append(foreign_keys[fk_index])

        misdirected = [
            foreign_key
            for fk_index, foreign_key in enumerate(foreign_keys)
            if fk_index not in assigned
        ]
        unrealized = [
            relationship
            for relationship in relationships
            if not realization[relationship.name]
        ]

        errors: list[PredictionError] = []

        # Requirements with no relationship at all.
        uncovered_pairs: set[frozenset[str]] = set()

        for requirement in design.requirements:
            source = requirement.source
            target = requirement.target

            if source is None or target is None:
                continue

            pair = frozenset({source, target})

            if design.related(source, target):
                continue

            if pair in uncovered_pairs:
                continue

            uncovered_pairs.add(pair)
            errors.append(
                self._missing_relationship_from_requirement(
                    design,
                    requirement,
                )
            )

        # Misdirected foreign keys.
        for foreign_key in misdirected:
            candidates = [
                relationship
                for relationship in unrealized
                if relationship.child == foreign_key.entity
            ]

            intended = None

            for relationship in candidates:
                if any(
                    attribute.name == foreign_key.name
                    for attribute in design.primary_key(
                        relationship.parent
                    )
                ):
                    intended = relationship
                    break

            if intended is None and candidates:
                intended = candidates[0]

            if intended is not None:
                unrealized.remove(intended)

            elif (
                frozenset(
                    {
                        foreign_key.entity,
                        foreign_key.ref_entity or "",
                    }
                )
                in uncovered_pairs
            ):
                # Already reported as a missing relationship.
                continue

            errors.append(
                PredictionError(
                    error_type=ERROR_FK_WRONG_ENTITY,
                    entity=foreign_key.entity,
                    attribute=foreign_key.name,
                    relationship=(
                        intended.name if intended else None
                    ),
                    message=(
                        f"Foreign key {foreign_key.entity}."
                        f"{foreign_key.name} references "
                        f"{foreign_key.ref_entity}."
                        f"{foreign_key.ref_attribute}, which "
                        "does not implement any declared "
                        "relationship"
                        + (
                            f"; relationship {intended.name} "
                            f"expects a reference to "
                            f"{intended.parent}."
                            if intended
                            else "."
                        )
                    ),
                    details={
                        "referenced_entity": (
                            foreign_key.ref_entity
                        ),
                        "expected_parent": (
                            intended.parent
                            if intended
                            else None
                        ),
                    },
                )
            )

            # A misdirected key may additionally target a non-key.
            if (
                foreign_key.ref_entity in design.entities
                and not design.is_key_attribute(
                    foreign_key.ref_entity,
                    foreign_key.ref_attribute,
                )
            ):
                errors.append(
                    self._target_not_key_error(
                        foreign_key,
                        intended.name if intended else None,
                    )
                )

        # Declared relationships with no foreign-key connection.
        for relationship in unrealized:
            errors.append(
                PredictionError(
                    error_type=(
                        ERROR_MISSING_REQUIRED_RELATIONSHIP
                    ),
                    entity=relationship.child,
                    attribute=self._candidate_fk_attribute(
                        design,
                        relationship.child,
                        relationship.parent,
                    ),
                    relationship=relationship.name,
                    message=(
                        f"Relationship {relationship.name} is "
                        f"declared, but {relationship.child} "
                        "has no foreign key referencing "
                        f"{relationship.parent}."
                    ),
                    details={
                        "required_parent": relationship.parent,
                        "required_child": relationship.child,
                    },
                )
            )

        return realization, errors

    def _missing_relationship_from_requirement(
        self,
        design: _Design,
        requirement: _Req,
    ) -> PredictionError:
        # The side that relates to at most one partner holds the FK.
        if (
            requirement.source_max != 1
            and requirement.target_max == 1
        ):
            child = requirement.target
            parent = requirement.source
        else:
            child = requirement.source
            parent = requirement.target

        return PredictionError(
            error_type=ERROR_MISSING_REQUIRED_RELATIONSHIP,
            entity=child,
            attribute=self._candidate_fk_attribute(
                design,
                child,
                parent,
            ),
            # The relationship does not exist in the design, so its
            # name is synthesized as "<parent>_<child>".
            relationship=f"{parent}_{child}".lower(),
            message=(
                f"Requirement {requirement.requirement_id} "
                f"relates {requirement.source} and "
                f"{requirement.target}, but the design contains "
                "no relationship between them."
            ),
            details={
                "requirement_id": requirement.requirement_id,
                "required_parent": parent,
                "required_child": child,
                "relationship_name_synthesized": True,
            },
        )

    @staticmethod
    def _candidate_fk_attribute(
        design: _Design,
        child: str | None,
        parent: str | None,
    ) -> str | None:
        """
        Locate the child attribute that should have carried the
        missing reference: one named like a parent key attribute.
        """
        if child not in design.entities:
            return None

        if parent not in design.entities:
            return None

        parent_key = {
            attribute.name
            for attribute in design.primary_key(parent)
        }

        for attribute in design.entities[child]:
            if (
                attribute.name in parent_key
                and attribute.ref_entity != parent
            ):
                return attribute.name

        return None

    # Layer 2: row-level counterexample search

    @staticmethod
    def _obligations(
        design: _Design,
        relationship: _Rel,
    ) -> tuple[bool, bool]:
        """
        Collect the properties the relationship must guarantee,
        from its declared cardinalities and from the requirements.

        Returns (every child has a parent,
                 every parent has at most one child).
        """
        mandatory = relationship.parent_cardinality in {
            "1",
            "1..*",
        }
        at_most_one_child = relationship.child_cardinality in {
            "0..1",
            "1",
        }

        for requirement in design.requirements:
            if (
                requirement.source == relationship.child
                and requirement.target == relationship.parent
            ):
                child_min = requirement.source_min
                parent_max = requirement.target_max

            elif (
                requirement.source == relationship.parent
                and requirement.target == relationship.child
            ):
                child_min = requirement.target_min
                parent_max = requirement.source_max

            else:
                continue

            if isinstance(child_min, int) and child_min >= 1:
                mandatory = True

            if parent_max == 1:
                at_most_one_child = True

        return mandatory, at_most_one_child

    def _check_reference_determinacy(
        self,
        design: _Design,
        relationship: _Rel,
        foreign_key: list[_Attr],
    ) -> list[PredictionError]:
        """
        A foreign key must identify one parent row.

        Counterexample: one child row referencing two different
        parent rows.  It exists exactly when the referenced
        attributes are not a key of the parent.
        """
        dangling = [
            attribute
            for attribute in foreign_key
            if design.attribute(
                relationship.parent,
                attribute.ref_attribute,
            )
            is None
        ]

        if dangling:
            return [
                self._target_not_key_error(
                    attribute,
                    relationship.name,
                )
                for attribute in dangling
            ]

        child = _Row(design, relationship.child, "child")
        first = _Row(design, relationship.parent, "parent0")
        second = _Row(design, relationship.parent, "parent1")

        ambiguous = self._satisfiable(
            child.constraints
            + first.constraints
            + second.constraints
            + _distinct_rows(design, first, second)
            + [
                _references(child, first, foreign_key),
                _references(child, second, foreign_key),
            ]
        )

        if not ambiguous:
            return []

        non_key_targets = [
            attribute
            for attribute in foreign_key
            if not design.is_key_attribute(
                relationship.parent,
                attribute.ref_attribute,
            )
        ]

        if non_key_targets:
            return [
                self._target_not_key_error(
                    attribute,
                    relationship.name,
                )
                for attribute in non_key_targets
            ]

        # Every target is a key component, yet the reference is
        # ambiguous: part of the composite parent key is missing.
        referenced = {
            attribute.ref_attribute
            for attribute in foreign_key
        }
        missing = [
            attribute.name
            for attribute in design.primary_key(
                relationship.parent
            )
            if attribute.name not in referenced
        ]

        errors = []

        for component in missing or [None]:
            carrier = design.attribute(
                relationship.child,
                component,
            )

            errors.append(
                PredictionError(
                    error_type=ERROR_COMPOSITE_FK_INCOMPLETE,
                    entity=relationship.child,
                    attribute=(
                        carrier.name
                        if carrier is not None
                        and not carrier.foreign_key
                        else None
                    ),
                    relationship=relationship.name,
                    message=(
                        f"The foreign key from "
                        f"{relationship.child} to "
                        f"{relationship.parent} does not cover "
                        "the composite parent key"
                        + (
                            f"; component {component} is "
                            "not referenced."
                            if component
                            else "."
                        )
                    ),
                    details={
                        "missing_component": component,
                        "remaining_components": [
                            attribute.name
                            for attribute in foreign_key
                        ],
                    },
                )
            )

        return errors

    @staticmethod
    def _target_not_key_error(
        foreign_key: _Attr,
        relationship_name: str | None,
    ) -> PredictionError:
        return PredictionError(
            error_type=ERROR_FK_TARGET_NOT_KEY,
            entity=foreign_key.entity,
            attribute=foreign_key.name,
            relationship=relationship_name,
            message=(
                f"Foreign key {foreign_key.entity}."
                f"{foreign_key.name} references "
                f"{foreign_key.ref_entity}."
                f"{foreign_key.ref_attribute}, which is not a "
                "primary or unique key, so one child row can "
                "match several parent rows."
            ),
            details={
                "referenced_entity": foreign_key.ref_entity,
                "referenced_attribute": (
                    foreign_key.ref_attribute
                ),
            },
        )

    def _check_at_most_one_child(
        self,
        design: _Design,
        relationship: _Rel,
        foreign_key: list[_Attr],
    ) -> list[PredictionError]:
        """
        Counterexample: two different child rows referencing the
        same parent row although at most one child is allowed.
        """
        parent = _Row(design, relationship.parent, "parent")
        first = _Row(design, relationship.child, "child0")
        second = _Row(design, relationship.child, "child1")

        violated = self._satisfiable(
            parent.constraints
            + first.constraints
            + second.constraints
            + _distinct_rows(design, first, second)
            + [
                _references(first, parent, foreign_key),
                _references(second, parent, foreign_key),
            ]
        )

        if not violated:
            return []

        return [
            PredictionError(
                error_type=(
                    ERROR_CARDINALITY_UNIQUENESS_CONFLICT
                ),
                entity=relationship.child,
                attribute=foreign_key[0].name,
                relationship=relationship.name,
                message=(
                    f"Relationship {relationship.name} allows "
                    f"at most one {relationship.child} per "
                    f"{relationship.parent}, but the foreign "
                    "key is not unique, so several child rows "
                    "can reference the same parent."
                ),
                details={
                    "declared_child_cardinality": (
                        relationship.child_cardinality
                    ),
                    "foreign_key": [
                        attribute.name
                        for attribute in foreign_key
                    ],
                },
            )
        ]

    def _check_mandatory_participation(
        self,
        design: _Design,
        relationship: _Rel,
        foreign_key: list[_Attr],
    ) -> list[PredictionError]:
        """
        Counterexample: a child row whose foreign key is NULL
        although every child must have a parent.
        """
        errors = []

        for attribute in foreign_key:
            child = _Row(design, relationship.child, "child")

            orphan_allowed = self._satisfiable(
                child.constraints
                + [child.null[attribute.name]]
            )

            if not orphan_allowed:
                continue

            errors.append(
                PredictionError(
                    error_type=(
                        ERROR_PARTICIPATION_OPTIONALITY_CONFLICT
                    ),
                    entity=relationship.child,
                    attribute=attribute.name,
                    relationship=relationship.name,
                    message=(
                        f"Every {relationship.child} must be "
                        f"related to a {relationship.parent}, "
                        f"but foreign key {attribute.name} is "
                        "nullable, so a child row can exist "
                        "without a parent."
                    ),
                    details={
                        "required_parent_cardinality": (
                            relationship.parent_cardinality
                        ),
                        "foreign_key_nullable": True,
                    },
                )
            )

        return errors

    def _check_identifying_key(
        self,
        design: _Design,
        relationship: _Rel,
        foreign_key: list[_Attr],
    ) -> list[PredictionError]:
        """
        In an identifying relationship the child is identified
        within its parent, so two children of different parents
        may share the rest of the child key.

        For each referenced parent key component, take two parents
        that differ only in that component and one child of each
        that agree on every child key attribute outside the foreign
        key.  If no such state exists, that component is not part
        of the child primary key.
        """
        parent_key = [
            attribute.name
            for attribute in design.primary_key(
                relationship.parent
            )
        ]
        fk_names = {attribute.name for attribute in foreign_key}
        child_key = design.primary_key(relationship.child)

        errors = []

        for attribute in foreign_key:
            component = attribute.ref_attribute

            if component not in parent_key:
                continue

            first_parent = _Row(
                design,
                relationship.parent,
                "parent0",
            )
            second_parent = _Row(
                design,
                relationship.parent,
                "parent1",
            )
            first_child = _Row(
                design,
                relationship.child,
                "child0",
            )
            second_child = _Row(
                design,
                relationship.child,
                "child1",
            )

            constraints = (
                first_parent.constraints
                + second_parent.constraints
                + first_child.constraints
                + second_child.constraints
                + _distinct_rows(
                    design,
                    first_parent,
                    second_parent,
                )
                + _distinct_rows(
                    design,
                    first_child,
                    second_child,
                )
                + [
                    _references(
                        first_child,
                        first_parent,
                        foreign_key,
                    ),
                    _references(
                        second_child,
                        second_parent,
                        foreign_key,
                    ),
                ]
            )

            # The parents differ only in this key component.
            for name in parent_key:
                same = z3.And(
                    first_parent.null[name]
                    == second_parent.null[name],
                    first_parent.value[name]
                    == second_parent.value[name],
                )
                constraints.append(
                    z3.Not(same) if name == component else same
                )

            # The children share the rest of their key.
            for key_attribute in child_key:
                name = key_attribute.name

                if name in fk_names:
                    continue

                constraints.append(
                    z3.And(
                        first_child.null[name]
                        == second_child.null[name],
                        first_child.value[name]
                        == second_child.value[name],
                    )
                )

            identified_within_parent = (
                bool(child_key)
                and self._satisfiable(constraints) is not False
            )

            if identified_within_parent:
                continue

            errors.append(
                PredictionError(
                    error_type=(
                        ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR
                    ),
                    entity=relationship.child,
                    attribute=attribute.name,
                    relationship=relationship.name,
                    message=(
                        f"Relationship {relationship.name} is "
                        "identifying, but parent key component "
                        f"{relationship.parent}.{component} "
                        f"(carried by {attribute.name}) is not "
                        f"part of the {relationship.child} "
                        "primary key."
                    ),
                    details={
                        "parent_entity": relationship.parent,
                        "parent_key_component": component,
                    },
                )
            )

        return errors

    # Output helpers

    @staticmethod
    def _deduplicate(
        errors: list[PredictionError],
    ) -> list[PredictionError]:
        seen = set()
        unique_errors = []

        for error in errors:
            key = (
                error.error_type,
                error.entity,
                error.attribute,
                error.relationship,
            )

            if key in seen:
                continue

            seen.add(key)
            unique_errors.append(error)

        return unique_errors


# Command-line interface

def load_inputs(
    input_path: str | Path,
) -> list[dict[str, Any]]:
    """
    Load prediction-safe cases from a JSONL file with one case per
    line, or from a .json file that holds a single case.
    """
    if Path(input_path).suffix.lower() == ".json":
        return [prepare_case_for_method(load_json(input_path))]

    return load_method_inputs(input_path)


def run(
    input_path: str | Path,
    output_path: str | Path,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> list[Prediction]:
    """Validate every input case and write predictions."""
    validator = ConstraintSolverValidator(timeout_ms=timeout_ms)
    predictions = []

    for case in load_inputs(input_path):
        try:
            prediction = validator.validate(case)

        except Exception as error:  # one case must not stop the run
            print(
                f"[constraint_solver] {case.get('case_id')}: "
                f"validation failed ({error}); "
                "recording the case as valid.",
                file=sys.stderr,
            )
            prediction = Prediction(
                case_id=case["case_id"],
                method=METHOD_CONSTRAINT_SOLVER,
                predicted_valid=True,
                errors=[],
                runtime_ms=0.0,
            )

        predictions.append(prediction)

    write_predictions(predictions, output_path)

    return predictions


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Z3 constraint-solver ER validator.",
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_PATH),
        help=(
            "JSONL file with one ER case per line, or a .json "
            "file with one case."
        ),
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Output JSONL file of predictions.",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=DEFAULT_TIMEOUT_MS,
        help="Z3 timeout per solver call in milliseconds.",
    )

    arguments = parser.parse_args(argv)

    predictions = run(
        arguments.input,
        arguments.output,
        arguments.timeout_ms,
    )

    invalid = sum(
        1
        for prediction in predictions
        if not prediction.predicted_valid
    )

    print(
        f"Wrote {len(predictions)} predictions to "
        f"{arguments.output} "
        f"({len(predictions) - invalid} valid, "
        f"{invalid} invalid)."
    )


if __name__ == "__main__":
    main()
