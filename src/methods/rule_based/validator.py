"""
Deterministic rule-based validator for Crow's-Foot ER designs.

The validator reads only the structural part of a prediction-safe case:

    entities, relationships, requirements

It never reads ``case_id``, ``domain``, ``description`` or ``metadata``,
and it never receives ``ground_truth`` (BaseValidator rejects such input).

Pipeline
--------
1. ``CaseIndex`` builds lookups for entities, keys, foreign-key columns
   and the foreign keys "bound" to each relationship.
2. Each of the seven taxonomy labels has one rule function that returns
   raw ``Finding`` objects. Rule functions are independent of each other.
3. ``resolve_findings`` removes cascade findings, so that one design
   defect is reported under one label (switchable for ablation).
4. Findings are de-duplicated, filtered by confidence, sorted and
   converted to the shared ``PredictionError`` model.

Command line
------------
    python -m src.methods.rule_based.validator \
        --input data/dev.jsonl \
        --output outputs/rule_based/predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Callable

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
    load_method_inputs,
    prepare_case_for_method,
    write_predictions,
)
from src.core.models import Prediction, PredictionError
from src.core.validator_interface import BaseValidator


# Confidence tiers

CONFIDENCE_STRUCTURAL = 1.0  # direct structural violation
CONFIDENCE_HEURISTIC = 0.7   # heuristic pairing or name-based choice
CONFIDENCE_WEAK = 0.4        # text-derived or weakly supported finding

MANY = float("inf")


# Configuration

@dataclass(frozen=True)
class RuleConfig:
    """
    Switches for ablation studies. Defaults are the production setting.
    """

    # Labels whose rule is executed.
    enabled_rules: frozenset[str] = frozenset(ERROR_TYPES)

    # Use the structured requirement fields (source/target/min/max).
    use_requirements: bool = True

    # Fall back to entity names found in requirement text when a
    # requirement has no structured source/target.
    use_requirement_text: bool = True

    # A non-primary attribute marked unique is an acceptable FK target.
    treat_unique_as_key: bool = True

    # A single-column primary key counts as unique even when the column
    # is not marked unique. Off by default: the benchmark marks every
    # single-column key as unique, so a lone key column without the mark
    # is a column whose uniqueness has been removed.
    single_column_pk_implies_unique: bool = False

    # Remove findings that are consequences of another finding.
    suppress_cascades: bool = True

    # Use column names to break ties (which duplicate FK is the stray
    # one, which stray FK belongs to which relationship).
    name_tiebreak: bool = True

    # A declared relationship without any supporting foreign key (and
    # without a stray foreign key that explains it) is reported as
    # MISSING_REQUIRED_RELATIONSHIP.
    report_unsupported_relationship: bool = True

    # Report "<parent>_<child>" as the name of a relationship that is
    # absent from the design. Off: the relationship is reported as null.
    synthesize_missing_relationship_name: bool = False

    # Reverse checks (not part of the default rule set).
    check_reverse_cardinality: bool = False   # "many" but FK is unique
    check_reverse_optionality: bool = False   # optional but FK NOT NULL
    check_reverse_identifying: bool = False   # non-identifying, FK in PK

    # Findings below this confidence are not reported.
    min_confidence: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuleConfig":
        known = {item.name for item in fields(cls)}
        unknown = set(data) - known

        if unknown:
            raise ValueError(
                "Unknown configuration keys: "
                + ", ".join(sorted(unknown))
            )

        values = dict(data)

        if "enabled_rules" in values:
            rules = frozenset(values["enabled_rules"])
            invalid = rules - ERROR_TYPES

            if invalid:
                raise ValueError(
                    "Unknown rule labels: "
                    + ", ".join(sorted(invalid))
                )

            values["enabled_rules"] = rules

        return cls(**values)

    def without_rules(self, *labels: str) -> "RuleConfig":
        invalid = set(labels) - ERROR_TYPES

        if invalid:
            raise ValueError(
                "Unknown rule labels: " + ", ".join(sorted(invalid))
            )

        return replace(
            self,
            enabled_rules=self.enabled_rules - set(labels),
        )


# Internal data structures

@dataclass(frozen=True)
class FkColumn:
    """One attribute that is declared as a foreign key."""

    entity: str
    name: str
    position: int
    type: str | None
    primary_key: bool
    nullable: bool
    unique: bool
    ref_entity: str | None
    ref_attribute: str | None

    @property
    def key(self) -> tuple[str, str]:
        return (self.entity, self.name)


@dataclass
class Finding:
    """One raw rule result before conversion to PredictionError."""

    error_type: str
    rule: str
    message: str
    confidence: float

    entity: str | None = None
    attribute: str | None = None
    relationship: str | None = None

    details: dict[str, Any] = field(default_factory=dict)

    def location(self) -> tuple[str, str, str, str]:
        return (
            self.error_type,
            self.entity or "",
            self.attribute or "",
            self.relationship or "",
        )


def cardinality_bounds(value: Any) -> tuple[float, float] | None:
    """
    Parse a cardinality string such as "0..1", "1", "0..*", "1..*".

    Returns (minimum, maximum) with MANY for "*", or None if the value
    cannot be interpreted.
    """
    if not isinstance(value, str):
        return None

    def parse(token: str) -> float | None:
        token = token.strip()

        if token in {"*", "n", "N", "m", "M"}:
            return MANY

        if token.isdigit():
            return float(token)

        return None

    parts = value.split("..")

    if len(parts) == 1:
        single = parse(parts[0])

        if single is None:
            return None

        return (0.0, MANY) if single == MANY else (single, single)

    if len(parts) == 2:
        low, high = parse(parts[0]), parse(parts[1])

        if low is None or high is None:
            return None

        return (low, high)

    return None


def _bound_value(value: Any) -> float | None:
    """Convert a requirement min/max field to a number."""
    if isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        if value.strip() == "*":
            return MANY

        if value.strip().isdigit():
            return float(value.strip())

    return None


class CaseIndex:
    """
    Lookups over one ER case. Purely structural; holds no rule logic.
    """

    def __init__(
        self,
        case: dict[str, Any],
        config: RuleConfig,
    ) -> None:
        self.config = config

        self.attributes: dict[str, dict[str, dict[str, Any]]] = {}
        self.primary_keys: dict[str, list[str]] = {}
        self.fk_columns: list[FkColumn] = []

        for entity in case.get("entities") or []:
            name = entity.get("name")

            if not isinstance(name, str):
                continue

            columns: dict[str, dict[str, Any]] = {}

            for position, attribute in enumerate(
                entity.get("attributes") or []
            ):
                attribute_name = attribute.get("name")

                if not isinstance(attribute_name, str):
                    continue

                columns[attribute_name] = attribute

                reference = attribute.get("references")

                if attribute.get("foreign_key") and isinstance(
                    reference, dict
                ):
                    self.fk_columns.append(
                        FkColumn(
                            entity=name,
                            name=attribute_name,
                            position=position,
                            type=attribute.get("type"),
                            primary_key=bool(
                                attribute.get("primary_key")
                            ),
                            nullable=bool(attribute.get("nullable")),
                            unique=bool(attribute.get("unique")),
                            ref_entity=reference.get("entity"),
                            ref_attribute=reference.get("attribute"),
                        )
                    )

            self.attributes[name] = columns
            self.primary_keys[name] = [
                column_name
                for column_name, column in columns.items()
                if column.get("primary_key")
            ]

        # Relationships whose two ends both exist in the design.
        self.relationships: list[dict[str, Any]] = [
            relationship
            for relationship in case.get("relationships") or []
            if relationship.get("parent") in self.attributes
            and relationship.get("child") in self.attributes
        ]

        self.requirements: list[dict[str, Any]] = list(
            case.get("requirements") or []
        )

        self.stray_orphans, self.stray_duplicates = (
            self._find_stray_foreign_keys()
        )

    # Basic lookups

    def relationships_between(
        self,
        parent: str | None,
        child: str | None,
    ) -> list[dict[str, Any]]:
        return [
            relationship
            for relationship in self.relationships
            if relationship["parent"] == parent
            and relationship["child"] == child
        ]

    def bound_columns(
        self,
        relationship: dict[str, Any],
    ) -> list[FkColumn]:
        """Foreign-key columns of the child that reference the parent."""
        return [
            column
            for column in self.fk_columns
            if column.entity == relationship["child"]
            and column.ref_entity == relationship["parent"]
        ]

    def is_key_attribute(self, entity: str, attribute: str) -> bool:
        column = self.attributes.get(entity, {}).get(attribute)

        if column is None:
            return False

        if column.get("primary_key"):
            return True

        return bool(
            self.config.treat_unique_as_key and column.get("unique")
        )

    def is_stray(self, column: FkColumn) -> bool:
        return (
            column in self.stray_orphans
            or column in self.stray_duplicates
        )

    def matching_plain_columns(
        self,
        child: str,
        parent: str,
        parent_attributes: list[str],
    ) -> list[str]:
        """
        Columns of ``child`` that are not foreign keys and carry the
        same name (and type) as one of ``parent_attributes``. These are
        the likely remains of a foreign key that lost its declaration.
        """
        result = []

        for name in parent_attributes:
            column = self.attributes.get(child, {}).get(name)
            origin = self.attributes.get(parent, {}).get(name)

            if column is None or origin is None:
                continue

            if column.get("foreign_key"):
                continue

            if column.get("type") != origin.get("type"):
                continue

            result.append(name)

        return result

    # Stray foreign keys

    def _find_stray_foreign_keys(
        self,
    ) -> tuple[list[FkColumn], list[FkColumn]]:
        """
        A foreign key is *stray* when no declared relationship explains
        it:

        orphan     its referenced entity is not a declared parent of
                   the owning entity (or does not exist);
        duplicate  more child columns reference the same parent
                   attribute than there are relationships between the
                   two entities.
        """
        orphans: list[FkColumn] = []
        groups: dict[
            tuple[str, str | None, str | None], list[FkColumn]
        ] = {}

        for column in self.fk_columns:
            if not self.relationships_between(
                column.ref_entity,
                column.entity,
            ):
                orphans.append(column)
                continue

            groups.setdefault(
                (column.entity, column.ref_entity, column.ref_attribute),
                [],
            ).append(column)

        duplicates: list[FkColumn] = []

        for (child, parent, _), columns in groups.items():
            allowed = len(self.relationships_between(parent, child))

            if len(columns) <= allowed:
                continue

            def rank(column: FkColumn) -> tuple[int, int]:
                same_name = (
                    self.config.name_tiebreak
                    and column.name == column.ref_attribute
                )
                return (0 if same_name else 1, column.position)

            ordered = sorted(columns, key=rank)
            duplicates.extend(ordered[allowed:])

        return orphans, duplicates

    # Requirements

    def requirement_pairs(
        self,
    ) -> list[tuple[dict[str, Any], str, str, bool]]:
        """
        (requirement, source, target, from_text) for every requirement
        that names two entities.
        """
        pairs = []

        for requirement in self.requirements:
            source = requirement.get("source")
            target = requirement.get("target")

            if (
                self.config.use_requirements
                and isinstance(source, str)
                and isinstance(target, str)
            ):
                pairs.append((requirement, source, target, False))
                continue

            if not self.config.use_requirement_text:
                continue

            mentioned = self._entities_in_text(
                requirement.get("text")
            )

            if len(mentioned) >= 2:
                pairs.append(
                    (requirement, mentioned[0], mentioned[1], True)
                )

        return pairs

    def _entities_in_text(self, text: Any) -> list[str]:
        """
        Entity names of *this case* that occur in the text, in order of
        first mention. No sentence templates are assumed.
        """
        if not isinstance(text, str):
            return []

        normalized = re.sub(r"[_\s]+", " ", text).lower()
        hits: list[tuple[int, int, str]] = []

        for name in self.attributes:
            pattern = re.sub(r"[_\s]+", " ", name).lower()

            if not pattern:
                continue

            match = re.search(
                r"(?<![a-z0-9])"
                + re.escape(pattern)
                + r"(?:s|es)?(?![a-z0-9])",
                normalized,
            )

            if match:
                hits.append((match.start(), -len(pattern), name))

        return [name for _, _, name in sorted(hits)]

    def required_bounds(
        self,
        parent: str,
        child: str,
    ) -> dict[str, float]:
        """
        Bounds demanded by structured requirements for a parent/child
        pair. Keys (present only when stated):

        parent_min / parent_max   parents per child
        child_min  / child_max    children per parent
        """
        result: dict[str, float] = {}

        if not self.config.use_requirements:
            return result

        def tighten(key: str, value: float | None, lower: bool) -> None:
            if value is None:
                return

            if key not in result:
                result[key] = value
            elif lower:
                result[key] = max(result[key], value)
            else:
                result[key] = min(result[key], value)

        for requirement in self.requirements:
            source = requirement.get("source")
            target = requirement.get("target")

            source_min = _bound_value(requirement.get("source_min"))
            source_max = _bound_value(requirement.get("source_max"))
            target_min = _bound_value(requirement.get("target_min"))
            target_max = _bound_value(requirement.get("target_max"))

            if source == child and target == parent:
                tighten("parent_min", source_min, True)
                tighten("parent_max", source_max, False)
                tighten("child_min", target_min, True)
                tighten("child_max", target_max, False)

            elif (
                source == parent
                and target == child
                and parent != child
                and not self.relationships_between(child, parent)
            ):
                # A requirement written from the parent's side. When the
                # two entities reference each other, a requirement with
                # this orientation describes the opposite relationship
                # and must not be read as a bound on this one.
                tighten("child_min", source_min, True)
                tighten("child_max", source_max, False)
                tighten("parent_min", target_min, True)
                tighten("parent_max", target_max, False)

        return result


# Rules. Each returns raw findings and does not look at other rules.

def rule_fk_target_not_key(index: CaseIndex) -> list[Finding]:
    """
    FK_TARGET_NOT_KEY

    A foreign key references an attribute of an existing entity that is
    neither part of that entity's primary key nor (optionally) unique,
    or that does not exist in the entity.
    """
    findings = []

    for column in index.fk_columns:
        if column.ref_entity not in index.attributes:
            continue  # wrong/unknown entity is not this rule's concern

        target_exists = (
            column.ref_attribute
            in index.attributes[column.ref_entity]
        )

        if target_exists and index.is_key_attribute(
            column.ref_entity,
            column.ref_attribute,
        ):
            continue

        relationships = index.relationships_between(
            column.ref_entity,
            column.entity,
        )

        reason = (
            "is not a primary-key or unique attribute"
            if target_exists
            else "does not exist"
        )

        findings.append(
            Finding(
                error_type=ERROR_FK_TARGET_NOT_KEY,
                rule="fk_target_not_key",
                confidence=CONFIDENCE_STRUCTURAL,
                entity=column.entity,
                attribute=column.name,
                relationship=(
                    relationships[0]["name"]
                    if relationships
                    else None
                ),
                message=(
                    f"Foreign key {column.entity}.{column.name} "
                    f"references {column.ref_entity}."
                    f"{column.ref_attribute}, which {reason}."
                ),
                details={
                    "referenced_entity": column.ref_entity,
                    "referenced_attribute": column.ref_attribute,
                    "candidate_key": index.primary_keys.get(
                        column.ref_entity, []
                    ),
                },
            )
        )

    return findings


def rule_fk_wrong_entity(index: CaseIndex) -> list[Finding]:
    """
    FK_WRONG_ENTITY

    A stray foreign key (see CaseIndex._find_stray_foreign_keys) is
    paired with a relationship into the same child that has no
    supporting foreign key: the key was meant for that relationship's
    parent but points elsewhere. Stray keys without such a relationship
    are still reported, with lower confidence and no relationship.
    """
    findings = []
    config = index.config

    strays_by_child: dict[str, list[FkColumn]] = {}

    for column in index.stray_orphans + index.stray_duplicates:
        strays_by_child.setdefault(column.entity, []).append(column)

    for child, strays in strays_by_child.items():
        strays = sorted(strays, key=lambda column: column.position)

        unsupported = [
            relationship
            for relationship in index.relationships
            if relationship["child"] == child
            and not index.bound_columns(relationship)
        ]

        unambiguous = len(strays) == 1 and len(unsupported) == 1
        remaining = list(strays)

        for relationship in unsupported:
            if not remaining:
                break

            parent = relationship["parent"]
            parent_key = index.primary_keys.get(parent, [])

            def score(column: FkColumn) -> tuple[int, int, int]:
                name_match = (
                    config.name_tiebreak
                    and column.name in parent_key
                )
                type_match = any(
                    index.attributes[parent][key].get("type")
                    == column.type
                    for key in parent_key
                )
                return (
                    0 if name_match else 1,
                    0 if type_match else 1,
                    column.position,
                )

            chosen = min(remaining, key=score)
            remaining.remove(chosen)

            is_orphan = chosen in index.stray_orphans

            findings.append(
                Finding(
                    error_type=ERROR_FK_WRONG_ENTITY,
                    rule="fk_wrong_entity.paired",
                    confidence=(
                        CONFIDENCE_STRUCTURAL
                        if unambiguous and is_orphan
                        else CONFIDENCE_HEURISTIC
                    ),
                    entity=child,
                    attribute=chosen.name,
                    relationship=relationship["name"],
                    message=(
                        f"Foreign key {child}.{chosen.name} references "
                        f"{chosen.ref_entity}.{chosen.ref_attribute}, "
                        f"but relationship {relationship['name']} "
                        f"requires a reference to {parent} and has no "
                        f"supporting foreign key."
                    ),
                    details={
                        "referenced_entity": chosen.ref_entity,
                        "referenced_attribute": chosen.ref_attribute,
                        "expected_parent": parent,
                        "stray_kind": (
                            "orphan" if is_orphan else "duplicate"
                        ),
                    },
                )
            )

        for column in remaining:
            is_orphan = column in index.stray_orphans

            findings.append(
                Finding(
                    error_type=ERROR_FK_WRONG_ENTITY,
                    rule="fk_wrong_entity.unpaired",
                    confidence=(
                        CONFIDENCE_HEURISTIC
                        if is_orphan
                        else CONFIDENCE_WEAK
                    ),
                    entity=child,
                    attribute=column.name,
                    relationship=None,
                    message=(
                        f"Foreign key {child}.{column.name} references "
                        f"{column.ref_entity}.{column.ref_attribute}, "
                        f"but no declared relationship accounts for "
                        f"this reference."
                    ),
                    details={
                        "referenced_entity": column.ref_entity,
                        "referenced_attribute": column.ref_attribute,
                        "stray_kind": (
                            "orphan" if is_orphan else "duplicate"
                        ),
                    },
                )
            )

    return findings


def rule_composite_fk_incomplete(index: CaseIndex) -> list[Finding]:
    """
    COMPOSITE_FK_INCOMPLETE

    The parent of a relationship has a composite primary key, the child
    has at least one foreign key to that parent, but the foreign keys do
    not cover every component of the parent key. One finding is
    reported per uncovered component.
    """
    findings = []

    for relationship in index.relationships:
        parent = relationship["parent"]
        child = relationship["child"]
        parent_key = index.primary_keys.get(parent, [])

        if len(parent_key) < 2:
            continue

        bound = index.bound_columns(relationship)

        if not bound:
            continue

        covered = {column.ref_attribute for column in bound}

        if index.config.treat_unique_as_key and any(
            index.attributes[parent].get(name, {}).get("unique")
            for name in covered
        ):
            # The foreign key targets a single-attribute candidate key
            # of the parent, which identifies the parent row on its own.
            continue

        missing = [
            component
            for component in parent_key
            if component not in covered
        ]

        for component in missing:
            leftovers = index.matching_plain_columns(
                child,
                parent,
                [component],
            )

            findings.append(
                Finding(
                    error_type=ERROR_COMPOSITE_FK_INCOMPLETE,
                    rule="composite_fk_incomplete",
                    confidence=CONFIDENCE_STRUCTURAL,
                    entity=child,
                    attribute=leftovers[0] if leftovers else component,
                    relationship=relationship["name"],
                    message=(
                        f"{parent} has composite key "
                        f"({', '.join(parent_key)}), but the foreign "
                        f"key in {child} does not reference "
                        f"{parent}.{component}."
                    ),
                    details={
                        "parent_entity": parent,
                        "parent_key": parent_key,
                        "missing_component": component,
                        "covered_components": sorted(
                            item
                            for item in covered
                            if item in parent_key
                        ),
                        "attribute_is_child_column": bool(leftovers),
                    },
                )
            )

    return findings


def rule_cardinality_uniqueness_conflict(
    index: CaseIndex,
) -> list[Finding]:
    """
    CARDINALITY_UNIQUENESS_CONFLICT

    A parent may have at most one child (declared child cardinality, or
    a structured requirement), but the child's foreign key is not
    unique: no bound column is unique and the bound columns do not
    contain the child's whole composite primary key. A single-column
    primary key counts only when it is marked unique (switch:
    single_column_pk_implies_unique).

    Reverse check (off by default): the child side is "many", yet the
    foreign key is unique.
    """
    findings = []
    config = index.config

    for relationship in index.relationships:
        bound = index.bound_columns(relationship)

        if not bound:
            continue

        parent = relationship["parent"]
        child = relationship["child"]

        declared = cardinality_bounds(
            relationship.get("child_cardinality")
        )
        required = index.required_bounds(parent, child)

        maxima = [
            value
            for value in (
                declared[1] if declared else None,
                required.get("child_max"),
            )
            if value is not None
        ]

        if not maxima:
            continue

        child_key = set(index.primary_keys.get(child, []))
        bound_names = {column.name for column in bound}

        key_size_needed = (
            1 if config.single_column_pk_implies_unique else 2
        )

        fk_unique = any(column.unique for column in bound) or (
            len(child_key) >= key_size_needed
            and child_key <= bound_names
        )

        if min(maxima) <= 1 and not fk_unique:
            findings.append(
                Finding(
                    error_type=ERROR_CARDINALITY_UNIQUENESS_CONFLICT,
                    rule="cardinality_uniqueness_conflict",
                    confidence=CONFIDENCE_STRUCTURAL,
                    entity=child,
                    attribute=bound[0].name,
                    relationship=relationship["name"],
                    message=(
                        f"Each {parent} may have at most one {child} "
                        f"in relationship {relationship['name']}, but "
                        f"foreign key "
                        f"({', '.join(sorted(bound_names))}) in "
                        f"{child} is not unique."
                    ),
                    details={
                        "declared_child_cardinality": relationship.get(
                            "child_cardinality"
                        ),
                        "foreign_key_columns": sorted(bound_names),
                        "foreign_key_unique": False,
                    },
                )
            )

        elif (
            config.check_reverse_cardinality
            and min(maxima) > 1
            and fk_unique
        ):
            findings.append(
                Finding(
                    error_type=ERROR_CARDINALITY_UNIQUENESS_CONFLICT,
                    rule="cardinality_uniqueness_conflict.reverse",
                    confidence=CONFIDENCE_HEURISTIC,
                    entity=child,
                    attribute=bound[0].name,
                    relationship=relationship["name"],
                    message=(
                        f"Each {parent} may have many {child} in "
                        f"relationship {relationship['name']}, but "
                        f"foreign key "
                        f"({', '.join(sorted(bound_names))}) in "
                        f"{child} is unique."
                    ),
                    details={
                        "declared_child_cardinality": relationship.get(
                            "child_cardinality"
                        ),
                        "foreign_key_columns": sorted(bound_names),
                        "foreign_key_unique": True,
                    },
                )
            )

    return findings


def rule_participation_optionality_conflict(
    index: CaseIndex,
) -> list[Finding]:
    """
    PARTICIPATION_OPTIONALITY_CONFLICT

    Every child must have a parent (declared parent cardinality, or a
    structured requirement), but a bound foreign-key column is nullable.

    Reverse check (off by default): participation is optional, yet no
    bound column is nullable.
    """
    findings = []
    config = index.config

    for relationship in index.relationships:
        bound = index.bound_columns(relationship)

        if not bound:
            continue

        parent = relationship["parent"]
        child = relationship["child"]

        declared = cardinality_bounds(
            relationship.get("parent_cardinality")
        )
        required = index.required_bounds(parent, child)

        minima = [
            value
            for value in (
                declared[0] if declared else None,
                required.get("parent_min"),
            )
            if value is not None
        ]

        if not minima:
            continue

        mandatory = max(minima) >= 1

        if mandatory:
            for column in bound:
                if not column.nullable:
                    continue

                findings.append(
                    Finding(
                        error_type=(
                            ERROR_PARTICIPATION_OPTIONALITY_CONFLICT
                        ),
                        rule="participation_optionality_conflict",
                        confidence=CONFIDENCE_STRUCTURAL,
                        entity=child,
                        attribute=column.name,
                        relationship=relationship["name"],
                        message=(
                            f"Every {child} must be related to a "
                            f"{parent} in relationship "
                            f"{relationship['name']}, but foreign key "
                            f"{child}.{column.name} is nullable."
                        ),
                        details={
                            "declared_parent_cardinality": (
                                relationship.get("parent_cardinality")
                            ),
                            "foreign_key_nullable": True,
                        },
                    )
                )

        elif config.check_reverse_optionality and not any(
            column.nullable for column in bound
        ):
            findings.append(
                Finding(
                    error_type=ERROR_PARTICIPATION_OPTIONALITY_CONFLICT,
                    rule="participation_optionality_conflict.reverse",
                    confidence=CONFIDENCE_HEURISTIC,
                    entity=child,
                    attribute=bound[0].name,
                    relationship=relationship["name"],
                    message=(
                        f"A {child} may exist without a {parent} in "
                        f"relationship {relationship['name']}, but its "
                        f"foreign key does not allow NULL."
                    ),
                    details={
                        "declared_parent_cardinality": relationship.get(
                            "parent_cardinality"
                        ),
                        "foreign_key_nullable": False,
                    },
                )
            )

    return findings


def rule_identifying_relationship_key_error(
    index: CaseIndex,
) -> list[Finding]:
    """
    IDENTIFYING_RELATIONSHIP_KEY_ERROR

    A relationship is declared identifying, but a foreign-key column
    that carries the parent identifier is not part of the child's
    primary key. Missing key components are left to
    COMPOSITE_FK_INCOMPLETE.

    Reverse check (off by default): the relationship is declared
    non-identifying, yet all its foreign-key columns are in the child's
    primary key.
    """
    findings = []
    config = index.config

    for relationship in index.relationships:
        bound = index.bound_columns(relationship)

        if not bound:
            continue

        parent = relationship["parent"]
        child = relationship["child"]

        if relationship.get("identifying"):
            for column in bound:
                if column.primary_key:
                    continue

                findings.append(
                    Finding(
                        error_type=(
                            ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR
                        ),
                        rule="identifying_relationship_key_error",
                        confidence=CONFIDENCE_STRUCTURAL,
                        entity=child,
                        attribute=column.name,
                        relationship=relationship["name"],
                        message=(
                            f"Relationship {relationship['name']} is "
                            f"identifying, but {child}.{column.name} "
                            f"(the identifier of {parent}) is not part "
                            f"of the primary key of {child}."
                        ),
                        details={
                            "parent_entity": parent,
                            "child_primary_key": index.primary_keys.get(
                                child, []
                            ),
                        },
                    )
                )

        elif config.check_reverse_identifying and all(
            column.primary_key for column in bound
        ):
            findings.append(
                Finding(
                    error_type=ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR,
                    rule="identifying_relationship_key_error.reverse",
                    confidence=CONFIDENCE_HEURISTIC,
                    entity=child,
                    attribute=bound[0].name,
                    relationship=relationship["name"],
                    message=(
                        f"Relationship {relationship['name']} is "
                        f"declared non-identifying, but the identifier "
                        f"of {parent} is part of the primary key of "
                        f"{child}."
                    ),
                    details={
                        "parent_entity": parent,
                        "child_primary_key": index.primary_keys.get(
                            child, []
                        ),
                    },
                )
            )

    return findings


def rule_missing_required_relationship(
    index: CaseIndex,
) -> list[Finding]:
    """
    MISSING_REQUIRED_RELATIONSHIP

    (a) A requirement relates two entities, but the design has neither
        a relationship nor a foreign key between them, in either
        direction.
    (b) A relationship is declared, but the child has no foreign key to
        the parent (switch: report_unsupported_relationship).
    """
    findings = []
    config = index.config
    reported: set[frozenset[str]] = set()

    for requirement, source, target, from_text in (
        index.requirement_pairs()
    ):
        pair = frozenset((source, target))

        if pair in reported:
            continue

        both_exist = (
            source in index.attributes and target in index.attributes
        )

        connected = both_exist and (
            index.relationships_between(target, source)
            or index.relationships_between(source, target)
            or any(
                {column.entity, column.ref_entity} == set(pair)
                or (
                    source == target
                    and column.entity == source
                    and column.ref_entity == source
                )
                for column in index.fk_columns
            )
        )

        if connected:
            continue

        reported.add(pair)

        leftovers = (
            index.matching_plain_columns(
                source,
                target,
                index.primary_keys.get(target, []),
            )
            if both_exist
            else []
        )

        if from_text:
            confidence = CONFIDENCE_WEAK
        elif both_exist:
            confidence = CONFIDENCE_STRUCTURAL
        else:
            confidence = CONFIDENCE_HEURISTIC

        findings.append(
            Finding(
                error_type=ERROR_MISSING_REQUIRED_RELATIONSHIP,
                rule="missing_required_relationship.requirement",
                confidence=confidence,
                entity=source if source in index.attributes else None,
                attribute=leftovers[0] if leftovers else None,
                relationship=(
                    f"{target}_{source}".lower()
                    if config.synthesize_missing_relationship_name
                    else None
                ),
                message=(
                    f"Requirement "
                    f"{requirement.get('requirement_id', '?')} relates "
                    f"{source} to {target}, but the design contains no "
                    f"relationship or foreign key between them."
                ),
                details={
                    "requirement_id": requirement.get("requirement_id"),
                    "required_child": source,
                    "required_parent": target,
                    "candidate_foreign_key_columns": leftovers,
                    "derived_from_text": from_text,
                },
            )
        )

    if config.report_unsupported_relationship:
        for relationship in index.relationships:
            if index.bound_columns(relationship):
                continue

            parent = relationship["parent"]
            child = relationship["child"]

            leftovers = index.matching_plain_columns(
                child,
                parent,
                index.primary_keys.get(parent, []),
            )

            findings.append(
                Finding(
                    error_type=ERROR_MISSING_REQUIRED_RELATIONSHIP,
                    rule="missing_required_relationship.no_foreign_key",
                    confidence=CONFIDENCE_HEURISTIC,
                    entity=child,
                    attribute=leftovers[0] if leftovers else None,
                    relationship=relationship["name"],
                    message=(
                        f"Relationship {relationship['name']} is "
                        f"declared, but {child} has no foreign key "
                        f"referencing {parent}."
                    ),
                    details={
                        "required_child": child,
                        "required_parent": parent,
                        "candidate_foreign_key_columns": leftovers,
                    },
                )
            )

    return findings


RULES: dict[str, Callable[[CaseIndex], list[Finding]]] = {
    ERROR_FK_TARGET_NOT_KEY: rule_fk_target_not_key,
    ERROR_FK_WRONG_ENTITY: rule_fk_wrong_entity,
    ERROR_COMPOSITE_FK_INCOMPLETE: rule_composite_fk_incomplete,
    ERROR_CARDINALITY_UNIQUENESS_CONFLICT: (
        rule_cardinality_uniqueness_conflict
    ),
    ERROR_PARTICIPATION_OPTIONALITY_CONFLICT: (
        rule_participation_optionality_conflict
    ),
    ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR: (
        rule_identifying_relationship_key_error
    ),
    ERROR_MISSING_REQUIRED_RELATIONSHIP: (
        rule_missing_required_relationship
    ),
}

# Fixed execution/report order.
RULE_ORDER: tuple[str, ...] = tuple(RULES)


# Cascade suppression

def resolve_findings(
    index: CaseIndex,
    findings: list[Finding],
) -> list[Finding]:
    """
    Remove findings that are consequences of another reported finding.

    S1  A composite key component is "missing" only because its foreign
        key points at a non-key attribute: keep FK_TARGET_NOT_KEY, drop
        COMPOSITE_FK_INCOMPLETE for that relationship.
    S2  A stray foreign key in a child whose composite foreign key is
        incomplete is the incorrectly mapped component: keep
        COMPOSITE_FK_INCOMPLETE, drop the unpaired FK_WRONG_ENTITY.
    S3  A stray foreign key reported as FK_WRONG_ENTITY is not also
        judged for uniqueness, nullability or key membership against
        the relationship it accidentally points into.
    S4  A relationship without a foreign key that is explained by a
        paired FK_WRONG_ENTITY is not also reported as missing.
    S5  A reverse-cardinality finding in a child that has an
        identifying-key error is an artifact of the shrunken key.
    S6  A foreign key whose composite reference is incomplete cannot
        cover the child's key: keep COMPOSITE_FK_INCOMPLETE, drop
        CARDINALITY_UNIQUENESS_CONFLICT for that relationship.
    S7  A column that lost its key membership (identifying-key error)
        or its uniqueness (cardinality conflict) is no longer a valid
        target for foreign keys in other entities: keep the finding on
        the column itself, drop FK_TARGET_NOT_KEY for references to it.
    """
    if not index.config.suppress_cascades:
        return list(findings)

    def of_type(label: str) -> list[Finding]:
        return [item for item in findings if item.error_type == label]

    target_not_key = {
        (item.entity, item.relationship)
        for item in of_type(ERROR_FK_TARGET_NOT_KEY)
    }

    incomplete_children = {
        item.entity
        for item in of_type(ERROR_COMPOSITE_FK_INCOMPLETE)
        if (item.entity, item.relationship) not in target_not_key
    }

    kept_wrong_entity = [
        item
        for item in of_type(ERROR_FK_WRONG_ENTITY)
        if not (
            item.rule == "fk_wrong_entity.unpaired"
            and item.entity in incomplete_children
        )
    ]

    stray_columns = {
        (item.entity, item.attribute) for item in kept_wrong_entity
    }

    explained_relationships = {
        (item.entity, item.relationship)
        for item in kept_wrong_entity
        if item.relationship is not None
    }

    identifying_children = {
        item.entity
        for item in of_type(ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR)
        if not item.rule.endswith(".reverse")
        and (item.entity, item.attribute) not in stray_columns
    }

    dependent_types = {
        ERROR_CARDINALITY_UNIQUENESS_CONFLICT,
        ERROR_PARTICIPATION_OPTIONALITY_CONFLICT,
        ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR,
    }

    incomplete_relationships = {
        (item.entity, item.relationship)
        for item in of_type(ERROR_COMPOSITE_FK_INCOMPLETE)
        if (item.entity, item.relationship) not in target_not_key
    }

    weakened_columns = {
        (item.entity, item.attribute)
        for item in (
            of_type(ERROR_IDENTIFYING_RELATIONSHIP_KEY_ERROR)
            + of_type(ERROR_CARDINALITY_UNIQUENESS_CONFLICT)
        )
        if not item.rule.endswith(".reverse")
        and (item.entity, item.attribute) not in stray_columns
    }

    resolved = []

    for item in findings:
        location = (item.entity, item.relationship)

        if (
            item.rule == "cardinality_uniqueness_conflict"
            and location in incomplete_relationships
        ):
            continue  # S6

        if (
            item.error_type == ERROR_FK_TARGET_NOT_KEY
            and (
                item.details.get("referenced_entity"),
                item.details.get("referenced_attribute"),
            )
            in weakened_columns
        ):
            continue  # S7

        if (
            item.error_type == ERROR_COMPOSITE_FK_INCOMPLETE
            and location in target_not_key
        ):
            continue  # S1

        if (
            item.error_type == ERROR_FK_WRONG_ENTITY
            and item not in kept_wrong_entity
        ):
            continue  # S2

        if (
            item.error_type in dependent_types
            and (item.entity, item.attribute) in stray_columns
        ):
            continue  # S3

        if (
            item.rule == "missing_required_relationship.no_foreign_key"
            and location in explained_relationships
        ):
            continue  # S4

        if item.rule == "cardinality_uniqueness_conflict.reverse" and (
            item.entity in identifying_children
            or any(
                (item.entity, name) in stray_columns
                for name in item.details.get("foreign_key_columns", [])
            )
        ):
            continue  # S5 (and S3 for a stray column inside the key)

        resolved.append(item)

    return resolved


def _deduplicate(findings: list[Finding]) -> list[Finding]:
    """Keep the most confident finding per (label, location)."""
    best: dict[tuple[str, str, str, str], Finding] = {}

    for item in findings:
        current = best.get(item.location())

        if current is None or item.confidence > current.confidence:
            best[item.location()] = item

    order = {label: position for position, label in enumerate(RULE_ORDER)}

    return sorted(
        best.values(),
        key=lambda item: (order[item.error_type],) + item.location()[1:],
    )


# Validator

class RuleBasedValidator(BaseValidator):
    """Deterministic rule-based ER validator."""

    method_name = METHOD_RULE_BASED

    def __init__(self, config: RuleConfig | None = None) -> None:
        super().__init__()
        self.config = config or RuleConfig()

    def analyze(
        self,
        case: dict[str, Any],
    ) -> tuple[list[Finding], list[Finding]]:
        """
        Return (raw findings, final findings) for one case.

        Raw findings are everything the enabled rules produced; final
        findings are what is reported after cascade suppression,
        de-duplication and the confidence threshold.
        """
        index = CaseIndex(case, self.config)

        raw: list[Finding] = []

        for label in RULE_ORDER:
            if label in self.config.enabled_rules:
                raw.extend(RULES[label](index))

        final = [
            item
            for item in _deduplicate(resolve_findings(index, raw))
            if item.confidence >= self.config.min_confidence
        ]

        return raw, final

    def _validate_case(self, case: dict[str, Any]) -> Prediction:
        _, findings = self.analyze(case)

        errors = [
            PredictionError(
                error_type=item.error_type,
                message=item.message,
                entity=item.entity,
                attribute=item.attribute,
                relationship=item.relationship,
                details={
                    "rule": item.rule,
                    "confidence": item.confidence,
                    **item.details,
                },
            )
            for item in findings
        ]

        return Prediction(
            case_id=case["case_id"],
            method=self.method_name,
            predicted_valid=not errors,
            errors=errors,
            runtime_ms=0.0,
        )


# Alias matching the generic name used in docs/method_interface.md.
Validator = RuleBasedValidator


# Command-line interface

def load_config(
    source: str | None,
    disabled_rules: list[str] | None = None,
) -> RuleConfig:
    """
    Build a RuleConfig from a JSON file path or an inline JSON object.
    """
    config = RuleConfig()

    if source:
        path = Path(source)

        text = (
            path.read_text(encoding="utf-8")
            if path.is_file()
            else source
        )

        data = json.loads(text)

        if not isinstance(data, dict):
            raise ValueError("Configuration must be a JSON object.")

        config = RuleConfig.from_dict(data)

    if disabled_rules:
        config = config.without_rules(*disabled_rules)

    return config


def load_cases(input_path: str | Path) -> list[dict[str, Any]]:
    """
    Load method inputs without ground truth from a JSONL dataset or
    from a .json file that holds one case.
    """
    if Path(input_path).suffix.lower() == ".json":
        return [prepare_case_for_method(load_json(input_path))]

    return load_method_inputs(input_path)


def run(
    input_path: str | Path,
    output_path: str | Path,
    config: RuleConfig | None = None,
) -> tuple[int, int]:
    """
    Validate every case of an input file and write predictions.

    The input is a JSONL file with one case per line, or a .json file
    holding a single case (the format of data/toy/).

    A case that raises is reported on stderr and written as a "valid"
    prediction so the output still holds one line per case. Returns
    (number of cases, number of failed cases).
    """
    validator = RuleBasedValidator(config)
    cases = load_cases(input_path)

    predictions = []
    failures = 0

    for case in cases:
        try:
            predictions.append(validator.validate(case))
        except Exception as error:  # one bad case must not stop the run
            failures += 1

            print(
                f"[rule_based] case {case.get('case_id')!r} failed: "
                f"{type(error).__name__}: {error}",
                file=sys.stderr,
            )

            predictions.append(
                Prediction(
                    case_id=str(case.get("case_id")),
                    method=METHOD_RULE_BASED,
                    predicted_valid=True,
                    errors=[],
                    runtime_ms=0.0,
                )
            )

    write_predictions(predictions, output_path)

    return len(cases), failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rule-based ER design validator.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="JSONL file with one ER case per line, or a .json file with one case.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="JSONL file for predictions.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="JSON file or inline JSON object with RuleConfig fields.",
    )
    parser.add_argument(
        "--disable-rule",
        action="append",
        default=[],
        choices=sorted(ERROR_TYPES),
        help="Disable one rule (repeatable).",
    )

    arguments = parser.parse_args(argv)

    config = load_config(arguments.config, arguments.disable_rule)

    total, failures = run(
        arguments.input,
        arguments.output,
        config,
    )

    print(
        f"[rule_based] wrote {total} predictions to "
        f"{arguments.output} ({failures} failed cases)"
    )

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
