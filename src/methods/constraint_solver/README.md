# Constraint-Solver Validator (Z3)

A validator for ER designs built on the Z3 solver. It translates one design
into logical constraints and asks Z3 whether the design allows a database
state that breaks a property the relationships and requirements demand. If
such a state exists, the design does not guarantee the property and the
matching error is reported. It uses no training and no network access.

Method name: `constraint_solver`

| File | Purpose |
|---|---|
| `src/methods/constraint_solver/validator.py` | The validator and its command line |
| `src/methods/constraint_solver/analyze_predictions.py` | Scores the predictions and groups mistakes by cause |
| `tests/test_solver.py` | Unit tests |
| `outputs/constraint_solver/predictions.jsonl` | Predictions on `data/test.jsonl` |
| `outputs/constraint_solver/predictions_dev.jsonl` | Predictions on `data/dev.jsonl` |
| `outputs/constraint_solver/predictions_train.jsonl` | Predictions on `data/train.jsonl` |

## Setup

Run every command from the repository root. Tested with Python 3.11.

```bash
python -m pip install -r requirements.txt
```

The only method-specific dependency is `z3-solver`, which is already listed
in `requirements.txt`.

## Run on the toy data

```bash
python -m src.methods.constraint_solver.validator --input data/toy/valid_example.json --output toy_valid.jsonl
python -m src.methods.constraint_solver.validator --input data/toy/invalid_example.json --output toy_invalid.jsonl
```

Each command prints one line such as
`Wrote 1 predictions to toy_invalid.jsonl (0 valid, 1 invalid).`

Expected content of `toy_valid.jsonl`:

```json
{"case_id": "TOY_VALID_001", "method": "constraint_solver", "predicted_valid": true, "errors": [], "runtime_ms": 15.66}
```

Expected content of `toy_invalid.jsonl` (wrapped here for reading; the file has one line):

```json
{"case_id": "TOY_INVALID_001", "method": "constraint_solver", "predicted_valid": false,
 "errors": [{"error_type": "FK_TARGET_NOT_KEY",
             "message": "Foreign key tweets.business_id references business_rating.name, which is not a primary or unique key, so one child row can match several parent rows.",
             "entity": "tweets", "attribute": "business_id",
             "relationship": "fk_001_tweets_to_business_rating",
             "details": {"referenced_entity": "business_rating",
                         "referenced_attribute": "name"}}],
 "runtime_ms": 12.45}
```

`runtime_ms` varies from run to run.

## Run on a benchmark split

```bash
python -m src.methods.constraint_solver.validator --input data/test.jsonl --output outputs/constraint_solver/predictions.jsonl
```

The test split (210 cases) takes under 10 seconds.

## Input

`--input` takes either of these:

- a `.jsonl` file with one ER case per line (`data/train.jsonl`, `data/dev.jsonl`, `data/test.jsonl`);
- a `.json` file that holds a single ER case (`data/toy/*.json`).

A case follows `schemas/er_case.schema.json`. The validator reads only three
parts of it:

| Part | What is used |
|---|---|
| `entities` | For every attribute: `primary_key`, `unique`, `nullable`, `foreign_key` and `references` |
| `relationships` | `parent`, `child`, `parent_cardinality`, `child_cardinality`, `identifying` |
| `requirements` | The structured fields `source`, `target`, `source_min`, `source_max`, `target_min`, `target_max` |

Ground truth is removed from every case before validation. The case ID,
description, metadata and the requirement `text` are never used to decide the
answer.

## Output

`--output` is a JSONL file with one prediction per input case, in input order.
Each line follows `schemas/prediction.schema.json`:

| Field | Meaning |
|---|---|
| `case_id` | Copied from the input case |
| `method` | Always `constraint_solver` |
| `predicted_valid` | `true` when no error was found |
| `errors` | One entry per error found; empty for a valid design |
| `errors[].error_type` | One of the seven labels listed under "What the method checks" |
| `errors[].entity`, `attribute`, `relationship` | Where the error is |
| `errors[].message` | One-sentence explanation |
| `errors[].details` | Supporting facts, such as the referenced attribute or the missing key component |
| `runtime_ms` | Time spent on the case |

If a case raises an exception, it is reported on stderr and written as valid,
so the output always has one line per case.

## Parameters

| Option | Default | Meaning |
|---|---|---|
| `--input PATH` | `data/test.jsonl` | Input file, see Input |
| `--output PATH` | `outputs/constraint_solver/predictions.jsonl` | Predictions file; parent folders are created |
| `--timeout-ms N` | `5000` | Z3 timeout for each solver call, in milliseconds |

The method is deterministic and uses no random seed.

## What the method checks

The validator runs six checks in two steps. Together they cover the seven
error labels.

| Step | Check | Error reported |
|---|---|---|
| 1. Matching | Is there a foreign key that implements no declared relationship? | `FK_WRONG_ENTITY` |
| 1. Matching | Is there a relationship with no foreign key, or a requirement between two entities that have no relationship? | `MISSING_REQUIRED_RELATIONSHIP` |
| 2. Counterexample search | Reference determinacy: can one child row reference two different parent rows? | `FK_TARGET_NOT_KEY`, `COMPOSITE_FK_INCOMPLETE` |
| 2. Counterexample search | At most one child: can two different child rows reference the same parent row? | `CARDINALITY_UNIQUENESS_CONFLICT` |
| 2. Counterexample search | Mandatory participation: can a child row have a NULL foreign key? | `PARTICIPATION_OPTIONALITY_CONFLICT` |
| 2. Counterexample search | Identifying relationship: is the parent key part of the child primary key? | `IDENTIFYING_RELATIONSHIP_KEY_ERROR` |

### Step 1: matching foreign keys to relationships (MaxSAT, `z3.Optimize`)

A Boolean variable `implements[f, r]` exists for every foreign-key attribute
`f` and relationship `r` where `f` belongs to the child of `r` and references
the parent of `r`.

- Hard constraints: a foreign key implements at most one relationship, and
  within one relationship each parent attribute is referenced by at most one
  foreign-key attribute.
- Soft constraints: every foreign key implements some relationship (weight
  100), every relationship is implemented by some foreign key (weight 100),
  and a foreign key named like the attribute it references is preferred
  (weight 1, tie-breaker only).

A foreign key left unmatched is reported as `FK_WRONG_ENTITY`. A relationship
left without a foreign key, and not explained by a misdirected key, is
reported as `MISSING_REQUIRED_RELATIONSHIP`. A requirement whose two entities
have no relationship at all is also `MISSING_REQUIRED_RELATIONSHIP`.

### Step 2: row-level counterexample search (SMT, `z3.Solver`)

Each attribute of a hypothetical row is an unknown integer plus an unknown
null flag. The declared flags become constraints on those unknowns:

- `nullable = false`: the null flag is false;
- `primary_key`: two different rows differ on the key tuple;
- `unique`: two different rows differ on that attribute.

For each matched relationship, the validator adds the violating situation as
one more constraint and asks Z3 whether everything can hold at once.

| Check | Situation given to Z3 | Result that means an error |
|---|---|---|
| Reference determinacy | One child row references two different parent rows | Satisfiable |
| At most one child | Two different child rows reference the same parent row | Satisfiable |
| Mandatory participation | A child row has a NULL foreign-key attribute | Satisfiable |
| Identifying relationship | Two parents differ in one key component and their children share the rest of the child key | Unsatisfiable |

When reference determinacy fails, the error is `FK_TARGET_NOT_KEY` if some
referenced attribute is not a key, and `COMPOSITE_FK_INCOMPLETE` if every
referenced attribute is a key component but part of the parent key is not
covered.

Three of the checks run only when they apply:

| Check | When it runs |
|---|---|
| Reference determinacy | Every matched relationship |
| At most one child | `child_cardinality` is `0..1` or `1`, or a requirement gives the parent side a maximum of 1 |
| Mandatory participation | `parent_cardinality` is `1` or `1..*`, or a requirement gives the child side a minimum of at least 1 |
| Identifying relationship | The relationship is marked `identifying` |

## Results

The validator was written before the SchemaPile benchmark existed and was not
adjusted for it, so all three splits are unseen data for this method.

Reproduce every number in this section with:

```bash
python -m src.methods.constraint_solver.analyze_predictions
```

This is a method-local script, not the shared evaluation code in
`src/evaluation/`, so final metrics may differ slightly.

### Overall

| Split | Cases | Valid/invalid correct | Exact error-type set | Type and location correct | False positives on valid | False negatives on invalid | Mean runtime |
|---|---|---|---|---|---|---|---|
| train | 980 | 943 (96.2%) | 922 (94.1%) | 839 (85.6%) | 6 | 31 | 20 ms |
| dev | 210 | 200 (95.2%) | 192 (91.4%) | 175 (83.3%) | 1 | 9 | 22 ms |
| test | 210 | 203 (96.7%) | 199 (94.8%) | 180 (85.7%) | 0 | 7 | 24 ms |
| All | 1400 | 1346 (96.1%) | 1313 (93.8%) | 1194 (85.3%) | 7 | 47 | |

- Valid/invalid correct: `predicted_valid` equals the ground-truth `valid`.
- Exact error-type set: the set of predicted error types equals the ground-truth set.
- Type and location correct: every error also matches on entity, attribute and relationship name.

The slowest case took about 160 ms. No solver call timed out.

### Per error type

All splits combined, 100 invalid cases per type, counted per case.

| Error type | Detected | Extra | Missed | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| `FK_TARGET_NOT_KEY` | 100 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| `FK_WRONG_ENTITY` | 100 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| `PARTICIPATION_OPTIONALITY_CONFLICT` | 100 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| `MISSING_REQUIRED_RELATIONSHIP` | 100 | 1 | 0 | 0.990 | 1.000 | 0.995 |
| `COMPOSITE_FK_INCOMPLETE` | 98 | 0 | 2 | 1.000 | 0.980 | 0.990 |
| `IDENTIFYING_RELATIONSHIP_KEY_ERROR` | 97 | 4 | 3 | 0.960 | 0.970 | 0.965 |
| `CARDINALITY_UNIQUENESS_CONFLICT` | 58 | 35 | 42 | 0.624 | 0.580 | 0.601 |

## Analysis of the results

Six of the seven error types have an F1 of 0.965 or higher. Almost all lost
points are in `CARDINALITY_UNIQUENESS_CONFLICT`.

### The 87 wrong error-type sets

| Cause | Cases | Nature |
|---|---|---|
| Missed cardinality conflict: the foreign key is the child's only primary-key attribute | 42 | Benchmark convention |
| Missed incomplete composite key: the remaining component is unique on its own in the parent | 2 | Benchmark convention |
| Extra cardinality conflict next to a correct `COMPOSITE_FK_INCOMPLETE` on the same relationship | 26 | Reporting convention |
| Extra cardinality conflict when two entities reference each other | 9 | Validator bug |
| Extra identifying-key error | 4 | Validator logic gap |
| Missed identifying-key error | 3 | Validator logic gap |
| Extra missing relationship on a pair of entities with more than one relationship | 1 | Matching, cause not confirmed |

Seventeen cases (about 1.2% of 1400) are attributable to the validator
itself. The other 70 come from how the benchmark labels errors and from how
many errors are reported for one defect.

**Primary key implies uniqueness (42 cases).** The benchmark creates a
cardinality conflict by setting `unique = false` on the foreign key of a
one-to-one relationship. In these 42 cases that foreign key is also the
child's only primary-key attribute. The solver constrains primary keys to be
distinct across rows, so two child rows still cannot reference the same
parent, no counterexample exists, and the case is predicted valid. The
benchmark reads uniqueness from the `unique` mark alone. The other 58
cardinality cases, where the foreign key is not the primary key, are all
detected. Example: `INVALID_E04_TEST_0014`, where `TicTacToeStatistics.id` is
both the primary key and the foreign key to `Statistics.id`.

**Remaining component still identifies the parent (2 cases).** After one
component of a composite foreign key is removed, the remaining attribute
references a parent attribute that is unique on its own, so the reference
still selects one parent row. Example: `INVALID_E03_TEST_0002`.

**Cascading report (26 cases).** When a component is removed from the
composite foreign key of a one-to-one relationship, the remaining attributes
are no longer unique. The solver reports `COMPOSITE_FK_INCOMPLETE` and also
finds a counterexample for the cardinality property on the same relationship.
Ground truth lists only the root cause. Example: `INVALID_E03_TRAIN_0041`.

**Requirement applied in both directions (9 cases).** `_obligations` accepts
a requirement whose `source` and `target` match the relationship in either
order. When A references B and B references A, the requirement "each B row
references exactly one A row" is also read as "each B has at most one A
child", which produces a cardinality conflict on a relationship declared
`0..*`. All four cardinality false positives on valid cases come from here.
Example: `VALID_SP_A745A900C96E`.

**Identifying check, extra reports (4 cases).** The identifying check reports
an error when its query is unsatisfiable. If another component of the child
key, or of the parent key, is unique on its own, the query is unsatisfiable
for that reason and the error is reported although the foreign key is in the
child primary key. Example: `VALID_SP_3B3A6007A302`, where `documents_files`
has the key (`document_id`, `file_id`) and `file_id` is unique on its own.

**Identifying check, missed reports (3 cases).** The check only considers
foreign-key attributes that reference a primary-key component of the parent.
When the foreign key references a unique non-primary attribute, or the parent
has no primary key, nothing is checked. This cause is inferred from the
failing cases and the code, not traced step by step. Example:
`INVALID_E06_TRAIN_0057`.

### The 119 location mismatches

These cases have the correct error types, but the entity, attribute or
relationship name differs from ground truth.

| Error type | Cases | Cause |
|---|---|---|
| `MISSING_REQUIRED_RELATIONSHIP` | 100 | The removed relationship name is not in the input, so the validator synthesizes `<parent>_<child>`. In 68 of these the foreign-key attribute was removed as well |
| `COMPOSITE_FK_INCOMPLETE` | 14 | Ground truth names the removed child attribute; the validator looks for it by name and leaves it empty when the names differ |
| `FK_WRONG_ENTITY` | 4 | The child has two foreign keys to the same parent and the validator blames the wrong one |
| `CARDINALITY_UNIQUENESS_CONFLICT` | 1 | The both-directions requirement bug adds a second error |

An exact match on `relationship` is not achievable for
`MISSING_REQUIRED_RELATIONSHIP`, because the name of a removed relationship
does not appear anywhere in the input.

### Comparison on the test split

Computed with the same counting rules from the prediction files currently in
`outputs/`.

| Method | Valid/invalid correct | Exact error-type set | Type and location correct |
|---|---|---|---|
| `rule_based` | 209 (99.5%) | 209 (99.5%) | 190 (90.5%) |
| `constraint_solver` | 203 (96.7%) | 199 (94.8%) | 180 (85.7%) |
| `llm_based` | 134 (63.8%) | 69 (32.9%) | 52 (24.8%) |

## Use from Python

```python
from src.core.io import load_method_inputs
from src.methods.constraint_solver.validator import ConstraintSolverValidator

validator = ConstraintSolverValidator(timeout_ms=5000)

for case in load_method_inputs("data/dev.jsonl"):
    prediction = validator.validate(case)
    print(prediction.case_id, prediction.predicted_valid)
```

## Tests

```bash
pytest tests/test_solver.py -v
```

## Limits

- Requirements are used through their structured fields only. The
  natural-language `text` is not parsed, so a requirement given only as text
  is invisible to this method.
- Only under-constrained designs are reported. A design that is stricter than
  required, such as a NOT NULL foreign key on an optional relationship, is not
  reported.
- Minimum child counts (`1..*` on the child side) cannot be enforced by keys
  and are not checked.
- With several relationships between the same two entities, foreign-key
  attributes are assigned to relationships by name concordance only.
- Attribute types are abstracted to integers.
- If Z3 returns `unknown` (timeout), the property is treated as satisfied.
- The known defects listed under "Analysis of the results" (requirement
  applied in both directions, and the two gaps in the identifying check) are
  not fixed in this version.
