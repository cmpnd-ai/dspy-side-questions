# Changelog

## Unreleased

- Added optional grouped splits, blended selection, verification of the final question list, selection diagnostics and stability reporting. Defaults are unchanged.
- `SideQuestions` now accepts `cross_validation_folds` (default 5). The old `n_folds` keyword still works with a deprecation warning. Existing checkpoints remain compatible.

## 0.2.2

### Added

- `SideQuestionsObserver` and `SideQuestions(..., observers=...)` for observing compile splits, decision-model probes, check-pass selection and internal phases (`"metric"`, `"reflection"`, `"capture"`, `"replay"`).
- `SideQuestions.reflection_lm` keeps the passed reflection LM on the optimizer instance.
- `Prober.request_key` and `Prober.example_id_of` expose the keys `Prober` uses to cache answers.

## 0.2.1

### Fixed

- `SideQuestionsPredict` works with DSPy 3.5.1, which changed the `Predict` methods it overrides. Under 3.5.1, version 0.2.0 raises a `TypeError` when a compiled program is called. DSPy 3.5.0 still works.

## 0.2.0

`SideQuestionsPredict` is now a subclass of `dspy.Predict`. DSPy tools that look for a `Predict`, such as `set_lm`, `named_predictors` and other optimizers, now find it.

### Changed

- `program.fields` is now `Predict.fields`: a dict of decision parameters per output field. In 0.1 it was a list of field names. The names are now at `program.field_names`.
- The `instruction_proposer` argument of `SideQuestions` is now `questions_proposer`. The old name still works and warns.
- `compile` raises a `ValueError` when the student already has side questions. Compile the original student instead.
- Each output's own `Predict.fields` settings on the student carry through to the compiled program.
- Metric scores are kept per example, so two examples with the same inputs and different labels are scored apart.
- A failed request no longer discards the answers that arrived before it.
- A compiled program warns when its instructions, questions or demos change after its combiners were fitted. Programs saved by earlier versions do not carry this check.
- The package requires `dspy>=3.5.0,<3.6` and `gepa>=0.1.4,<0.2`. It no longer uses scipy directly.

### Deprecated

- `program.ask` returns the program itself and warns. Use `program.lm`, `program.demos` and `program.fields` directly.

### Upgrading

Programs saved with 0.1 load without changes.

```python
# 0.1
program.ask.lm = lm
names = program.fields

# 0.2
program.lm = lm
names = program.field_names
```
