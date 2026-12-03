# Rule-Based Validator

A deterministic validator for ER designs. It reads the structure of one design
(entities, keys, foreign keys, relationships and requirements) and reports
which of the seven benchmark error classes it finds. It uses no training, no
solver and no network access.

Method name: `rule_based`

| File | Purpose |
|---|---|
| `src/methods/rule_based/validator.py` | The validator and its command line |
| `tests/test_rule_based.py` | Unit tests |
| `outputs/rule_based/predictions.jsonl` | Predictions written by the command line |

## Setup

Run every command from the repository root. Tested with Python 3.12.

```bash
python -m pip install -r requirements.txt
```

## Run on the toy data

```bash
python -m src.methods.rule_based.validator --input data/toy/valid_example.json --output toy_valid.jsonl
python -m src.methods.rule_based.validator --input data/toy/invalid_example.json --output toy_invalid.jsonl
```

Each command prints one line such as
`[rule_based] wrote 1 predictions to toy_invalid.jsonl (0 failed cases)`.

Expected content of `toy_valid.jsonl`:

```json
{"case_id": "TOY_VALID_001", "method": "rule_based", "predicted_valid": true, "errors": [], "runtime_ms": 0.18}
```

Expected content of `toy_invalid.jsonl` (wrapped here for reading; the file has one line):

```json
{"case_id": "TOY_INVALID_001", "method": "rule_based", "predicted_valid": false,
 "errors": [{"error_type": "FK_TARGET_NOT_KEY",
             "message": "Foreign key tweets.business_id references business_rating.name, which is not a primary-key or unique attribute.",
             "entity": "tweets", "attribute": "business_id",
             "relationship": "fk_001_tweets_to_business_rating",
             "details": {"rule": "fk_target_not_key", "confidence": 1.0,
                         "referenced_entity": "business_rating",
                         "referenced_attribute": "name",
                         "candidate_key": ["business_id"]}}],
 "runtime_ms": 0.17}
```

`runtime_ms` varies from run to run.

## Run on a benchmark split

```bash
python -m src.methods.rule_based.validator --input data/dev.jsonl --output outputs/rule_based/predictions.jsonl
```

## Input

`--input` takes either of these:

- a `.jsonl` file with one ER case per line (`data/train.jsonl`, `data/dev.jsonl`, `data/test.jsonl`);
- a `.json` file that holds a single ER case (`data/toy/*.json`).

A case follows `schemas/er_case.schema.json`. The validator reads only
`entities`, `relationships` and `requirements`. Ground truth is removed from
every case before validation, and the case ID, description and metadata are
never used to decide the answer.

## Output

`--output` is a JSONL file with one prediction per input case, in input order.
Each line follows `schemas/prediction.schema.json`:

| Field | Meaning |
|---|---|
| `case_id` | Copied from the input case |
| `method` | Always `rule_based` |
| `predicted_valid` | `true` when no error was found |
| `errors` | One entry per error found; empty for a valid design |
| `errors[].error_type` | One of the seven labels below |
| `errors[].entity`, `attribute`, `relationship` | Where the error is |
| `errors[].message` | One-sentence explanation |
| `errors[].details` | The rule that fired, its confidence and supporting facts |
| `runtime_ms` | Time spent on the case |

The exit code is `0` when every case was processed and `1` when a case raised
an exception. Such a case is reported on stderr and written as valid, so the
output always has one line per case.

## Parameters

| Option | Meaning |
|---|---|
| `--input PATH` | Required. Input file, see Input |
| `--output PATH` | Required. Predictions file; parent folders are created |
| `--disable-rule LABEL` | Turn one rule off. Repeat the option to turn off several |
| `--config JSON` | Rule settings, as an inline JSON object or the path of a JSON file |

Settings accepted by `--config`:

| Setting | Default | Meaning |
|---|---|---|
| `use_requirements` | `true` | Use the structured fields of each requirement |
| `use_requirement_text` | `true` | Fall back to entity names in the requirement text when the structured fields are missing |
| `treat_unique_as_key` | `true` | A non-key column marked unique is an acceptable foreign-key target |
| `single_column_pk_implies_unique` | `false` | Treat a single-column primary key as unique even without the unique mark |
| `suppress_cascades` | `true` | Report only the root cause when one defect triggers several rules |
| `name_tiebreak` | `true` | Use column names to break ties between candidate foreign keys |
| `report_unsupported_relationship` | `true` | Report a declared relationship that no foreign key supports |
| `synthesize_missing_relationship_name` | `false` | Name an absent relationship `<parent>_<child>` instead of leaving it empty |
| `check_reverse_cardinality` | `false` | Also report a "many" relationship whose foreign key is unique |
| `check_reverse_optionality` | `false` | Also report an optional relationship whose foreign key is not nullable |
| `check_reverse_identifying` | `false` | Also report a non-identifying relationship whose foreign key is in the child key |
| `min_confidence` | `0.0` | Drop findings below this confidence |

Examples:

```bash
# Turn two rules off
python -m src.methods.rule_based.validator --input data/dev.jsonl --output ablation.jsonl \
    --disable-rule FK_WRONG_ENTITY --disable-rule COMPOSITE_FK_INCOMPLETE

# Report every rule that fires, without cascade suppression
python -m src.methods.rule_based.validator --input data/dev.jsonl --output no_suppression.jsonl \
    --config '{"suppress_cascades": false}'
```

## Rules

| Label | Fires when |
|---|---|
| `FK_TARGET_NOT_KEY` | A foreign key points at a column that is not a key or unique |
| `FK_WRONG_ENTITY` | A foreign key points at a table that no relationship explains |
| `COMPOSITE_FK_INCOMPLETE` | The foreign key covers only part of a composite parent key |
| `CARDINALITY_UNIQUENESS_CONFLICT` | At most one child is allowed, but the foreign key is not unique |
| `PARTICIPATION_OPTIONALITY_CONFLICT` | A parent is required, but the foreign key can be null |
| `IDENTIFYING_RELATIONSHIP_KEY_ERROR` | The relationship is identifying, but the foreign key is not in the child key |
| `MISSING_REQUIRED_RELATIONSHIP` | A required or declared relationship has no foreign key behind it |

## Use from Python

```python
from src.core.io import load_method_inputs
from src.methods.rule_based.validator import RuleBasedValidator, RuleConfig

validator = RuleBasedValidator(RuleConfig(suppress_cascades=False))

for case in load_method_inputs("data/dev.jsonl"):
    prediction = validator.validate(case)
    print(prediction.case_id, prediction.predicted_valid)
```

## Tests

```bash
pytest tests/test_rule_based.py -v
```

## Limits

- Uniqueness is read from the `unique` mark. The benchmark marks every
  single-column primary key as unique, so a lone key column without the mark is
  treated as not unique. Set `single_column_pk_implies_unique` to `true` for
  data that does not follow this convention.
- An incomplete composite foreign key cannot be detected when the parent key is
  a single column and the original foreign key referenced two separately unique
  non-key columns: the remaining reference is structurally legal.
- The rules were developed on the train and dev splits only.
