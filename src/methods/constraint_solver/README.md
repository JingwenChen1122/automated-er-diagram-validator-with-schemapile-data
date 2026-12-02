# Constraint-Solver Validator (Z3)

Method name: `constraint_solver`

## Description

The declared ER design is translated into logical constraints, and Z3
is asked whether the design admits a database state that breaks an
integrity property required by the relationships and requirements.

```text
design constraints AND NOT property  is satisfiable
    => a counterexample state exists
    => the design does not guarantee the property
    => report the corresponding taxonomy error
```

The validator reads only `entities`, `relationships`, and
`requirements`. It never reads `metadata` or `ground_truth`.

## Algorithm

### Layer 1 — Realization matching (MaxSAT, `z3.Optimize`)

A Boolean variable `implements[f, r]` exists for every foreign-key
attribute `f` and relationship `r` where `f` belongs to the child of
`r` and references the parent of `r`.

Hard constraints:

- a foreign key implements at most one relationship;
- within one relationship, each parent attribute is referenced by at
  most one foreign-key attribute.

Soft constraints:

- every foreign key implements some relationship (weight 100);
- every relationship is implemented by some foreign key (weight 100);
- prefer a foreign key named like the attribute it references
  (weight 1, tie-breaker only).

Reading the optimal model:

| Unsatisfied soft constraint | Error |
|---|---|
| Foreign key implements no relationship | `FK_WRONG_ENTITY` |
| Relationship has no foreign key, and no misdirected key explains it | `MISSING_REQUIRED_RELATIONSHIP` |

A requirement whose two entities have no relationship at all is also
reported as `MISSING_REQUIRED_RELATIONSHIP`.

### Layer 2 — Row-level counterexample search (SMT, `z3.Solver`)

Each attribute of a symbolic row is an integer value plus a null flag.
The declared flags become constraints:

- `nullable = false` → the null flag is false;
- `primary_key` → two different rows differ on the key tuple;
- `unique` → two different rows differ on that attribute.

For every relationship implemented by a foreign-key group `G`:

| Query sent to Z3 | Result | Error |
|---|---|---|
| One child row references two different parent rows through `G` | SAT, some target is not a key | `FK_TARGET_NOT_KEY` |
| Same query | SAT, all targets are key components | `COMPOSITE_FK_INCOMPLETE` |
| Two different child rows reference the same parent row (only when at most one child is allowed) | SAT | `CARDINALITY_UNIQUENESS_CONFLICT` |
| A child row has a NULL foreign-key attribute (only when participation is mandatory) | SAT | `PARTICIPATION_OPTIONALITY_CONFLICT` |
| Two parents differ in one key component; their children share the rest of the child key (only for identifying relationships) | UNSAT | `IDENTIFYING_RELATIONSHIP_KEY_ERROR` |

"At most one child" holds when `child_cardinality` is `0..1` or `1`,
or a requirement gives the parent side a maximum of 1. "Mandatory"
holds when `parent_cardinality` is `1` or `1..*`, or a requirement
gives the child side a minimum of at least 1.

## Dependencies

`z3-solver` (already listed in `requirements.txt`).

## Command

```bash
python -m src.methods.constraint_solver.validator \
    --input data/test.jsonl \
    --output outputs/constraint_solver/predictions.jsonl
```

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `--input` | `data/test.jsonl` | JSONL file of ER cases |
| `--output` | `outputs/constraint_solver/predictions.jsonl` | Prediction file |
| `--timeout-ms` | `5000` | Z3 timeout per solver call |

The method is deterministic and uses no random seed.

## Output

```text
outputs/constraint_solver/predictions.jsonl
```

## Assumptions

- Requirements are used through their machine-readable fields
  (`source`, `target`, minimum and maximum values). The natural-language
  `text` is not parsed.
- Foreign keys are declared per attribute, so the attributes of one
  child that reference the same parent are grouped into one composite
  foreign key.
- The `nullable` flag is taken literally, including on primary-key
  attributes.
- Attribute types are abstracted to integers.
- When a required relationship is absent, its name does not exist in
  the input. The reported name is synthesized as `<parent>_<child>` in
  lower case and marked with `relationship_name_synthesized` in
  `details`.

## Known Limitations

- Only under-constrained designs are reported. A design that is
  stricter than required, such as a NOT NULL foreign key on an optional
  relationship, is not reported.
- Minimum child counts (`1..*` on the child side) cannot be enforced by
  keys and are not checked.
- Many-to-many requirements without an associative entity are outside
  the taxonomy and are not checked.
- With several relationships between the same two entities and
  composite keys, foreign-key attributes are assigned to relationships
  by name concordance only.
- If Z3 returns `unknown` (timeout), the property is treated as
  satisfied.
