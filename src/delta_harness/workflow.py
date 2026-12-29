"""Workflow mode runtime status, strict JSON validation and runner (FR-22).

The OS sandbox and network allowlist prerequisite for Zero-HITL workflow
execution is deferred in this phase, so :func:`workflow_runtime_status` fails
closed (``available=False``).  Tests and future integration can inject a
:class:`WorkflowRuntimeStatus` explicitly to exercise validation and retry
semantics without pretending isolation exists.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.ledger import db

__all__ = [
    "WorkflowDefinition",
    "WorkflowError",
    "WorkflowExecutionError",
    "WorkflowRunResult",
    "WorkflowRunner",
    "WorkflowRuntimeStatus",
    "WorkflowStep",
    "WorkflowUnavailableError",
    "WorkflowValidationError",
    "parse_strict_json",
    "parse_workflow_definition",
    "strict_validate_json",
    "strict_validate_or_raise",
    "validate_json_output",
    "workflow_runtime_ready",
    "workflow_runtime_status",
    "workflow_unavailable_message",
]


class WorkflowError(Exception):
    """Base class for workflow failures."""


class WorkflowUnavailableError(WorkflowError):
    """Raised when workflow mode/runtime prerequisites are unavailable."""


class WorkflowValidationError(WorkflowError):
    """Raised when strict JSON parsing or schema validation fails."""


class WorkflowExecutionError(WorkflowError):
    """Raised when a workflow step executor raises."""


@dataclass(frozen=True)
class WorkflowRuntimeStatus:
    available: bool
    reason: str
    sandbox: str
    network_allowlist: str


def workflow_runtime_status() -> WorkflowRuntimeStatus:
    """Return the current workflow runtime readiness (fail-closed)."""
    return WorkflowRuntimeStatus(
        available=False,
        reason=(
            "sandbox OS dan allowlist jaringan ditunda/belum tersedia "
            "(Zero-HITL belum aman)"
        ),
        sandbox="unavailable",
        network_allowlist="unavailable",
    )


def _status_ready(status: WorkflowRuntimeStatus | Any) -> bool:
    try:
        if not bool(getattr(status, "available", False)):
            return False
    except Exception:
        return False
    false_like = {"", "unavailable", "nonaktif", "disabled", "false", "none"}
    sandbox = str(getattr(status, "sandbox", "") or "").strip().lower()
    network = (
        str(getattr(status, "network_allowlist", "") or "").strip().lower()
    )
    return sandbox not in false_like and network not in false_like


def workflow_runtime_ready(
    status: WorkflowRuntimeStatus | Any | None = None,
) -> bool:
    """Return True only when the runtime reports sandbox+allowlist ready."""
    current = status if status is not None else workflow_runtime_status()
    return _status_ready(current)


def workflow_unavailable_message(
    status: WorkflowRuntimeStatus | None = None,
) -> str:
    current = status if status is not None else workflow_runtime_status()
    detail = str(getattr(current, "reason", "") or "").strip()
    lowered = detail.lower()
    if "sandbox" not in lowered or "allowlist" not in lowered:
        prefix = "sandbox OS dan allowlist jaringan belum tersedia"
        detail = f"{prefix} ({detail})" if detail else prefix
    return f"Mode workflow nonaktif: {detail}"


# --- Strict JSON parser ------------------------------------------------------


class _StrictJSONError(ValueError):
    pass


def _reject_constant(token: str) -> Any:
    raise _StrictJSONError(f"konstanta JSON non-finite tidak diizinkan: {token}")


def _object_pairs_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _StrictJSONError(f"duplicate key: {key!r}")
        result[key] = value
    return result


def _check_finite_values(value: Any, path: str = "$") -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _StrictJSONError(f"{path}: non-finite number")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _check_finite_values(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_finite_values(item, f"{path}[{index}]")


def parse_strict_json(text: str | bytes | bytearray) -> Any:
    """Parse strict JSON: no NaN/Infinity, duplicate keys, or prose fences."""
    if isinstance(text, (bytes, bytearray)):
        try:
            source = bytes(text).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WorkflowValidationError(
                f"JSON tidak valid: {exc}"
            ) from exc
    elif isinstance(text, str):
        source = text
    else:
        raise WorkflowValidationError(
            f"JSON harus berupa teks, bukan {type(text).__name__}"
        )
    if not source.strip():
        raise WorkflowValidationError("JSON kosong")
    try:
        parsed = json.loads(
            source,
            object_pairs_hook=_object_pairs_no_duplicates,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, _StrictJSONError, ValueError) as exc:
        raise WorkflowValidationError(f"JSON tidak valid: {exc}") from exc
    try:
        _check_finite_values(parsed)
    except _StrictJSONError as exc:
        raise WorkflowValidationError(str(exc)) from exc
    return parsed


# --- Strict JSON Schema validator -------------------------------------------

_JSON_TYPES = {
    "object",
    "array",
    "string",
    "integer",
    "number",
    "boolean",
    "null",
}


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return _is_finite_number(value)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, Mapping)
    return False


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isfinite(left) and math.isfinite(right) and left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left) != set(right):
            return False
        return all(_json_equal(left[key], right[key]) for key in left)
    if type(left) is not type(right):
        return False
    return left == right


def _child_path(path: str, key: Any) -> str:
    text = str(key)
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", text):
        return f"{path}.{text}"
    escaped = text.replace("'", "\\'")
    return f"{path}['{escaped}']"


def _validate_value(
    value: Any, schema: Mapping[str, Any], path: str, errors: list[str]
) -> None:
    if not isinstance(schema, Mapping):
        errors.append(f"{path}: schema harus berupa object")
        return

    expected_type = schema.get("type")
    if expected_type is not None:
        expected_types = (
            list(expected_type)
            if isinstance(expected_type, (list, tuple))
            else [expected_type]
        )
        valid_names = [
            str(name) for name in expected_types if str(name) in _JSON_TYPES
        ]
        if not valid_names:
            errors.append(f"{path}: tipe schema tidak dikenal: {expected_type!r}")
            return
        if not any(_matches_type(value, name) for name in valid_names):
            if isinstance(value, float) and not math.isfinite(value):
                errors.append(f"{path}: expected {'|'.join(valid_names)}, got non-finite number")
            else:
                errors.append(
                    f"{path}: expected {'|'.join(valid_names)}, "
                    f"got {_type_name(value)}"
                )
            return

    if isinstance(value, float) and not math.isfinite(value):
        errors.append(f"{path}: number non-finite tidak diizinkan")
        return

    if "enum" in schema and isinstance(schema.get("enum"), (list, tuple)):
        if not any(_json_equal(value, item) for item in schema["enum"]):
            errors.append(f"{path}: nilai tidak ada di enum")
    if "const" in schema and not _json_equal(value, schema.get("const")):
        errors.append(f"{path}: nilai tidak sama dengan const")

    if isinstance(value, str):
        if isinstance(schema.get("minLength"), int) and len(value) < int(
            schema["minLength"]
        ):
            errors.append(
                f"{path}: string lebih pendek dari minLength "
                f"{schema['minLength']}"
            )
        if isinstance(schema.get("maxLength"), int) and len(value) > int(
            schema["maxLength"]
        ):
            errors.append(
                f"{path}: string lebih panjang dari maxLength "
                f"{schema['maxLength']}"
            )
        pattern = schema.get("pattern")
        if isinstance(pattern, str):
            try:
                matched = re.search(pattern, value) is not None
            except re.error as exc:
                errors.append(f"{path}: pattern schema tidak valid: {exc}")
            else:
                if not matched:
                    errors.append(
                        f"{path}: string tidak cocok dengan pattern {pattern!r}"
                    )

    if _is_finite_number(value):
        if "minimum" in schema and _is_finite_number(schema["minimum"]):
            if value < schema["minimum"]:
                errors.append(f"{path}: nilai di bawah minimum {schema['minimum']}")
        if "maximum" in schema and _is_finite_number(schema["maximum"]):
            if value > schema["maximum"]:
                errors.append(f"{path}: nilai di atas maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema:
            bound = schema["exclusiveMinimum"]
            if isinstance(bound, bool) and "minimum" in schema:
                bound = schema["minimum"]
            if _is_finite_number(bound) and value <= bound:
                errors.append(
                    f"{path}: nilai harus > exclusiveMinimum {bound}"
                )
        if "exclusiveMaximum" in schema:
            bound = schema["exclusiveMaximum"]
            if isinstance(bound, bool) and "maximum" in schema:
                bound = schema["maximum"]
            if _is_finite_number(bound) and value >= bound:
                errors.append(
                    f"{path}: nilai harus < exclusiveMaximum {bound}"
                )
        multiple = schema.get("multipleOf")
        if _is_finite_number(multiple) and multiple != 0:
            quotient = value / multiple
            if not math.isclose(quotient, round(quotient), rel_tol=1e-9, abs_tol=1e-9):
                errors.append(f"{path}: nilai bukan kelipatan {multiple}")

    if isinstance(value, list):
        min_items = schema.get("minItems")
        if isinstance(min_items, int) and len(value) < min_items:
            errors.append(f"{path}: array kurang dari minItems {min_items}")
        max_items = schema.get("maxItems")
        if isinstance(max_items, int) and len(value) > max_items:
            errors.append(f"{path}: array melebihi maxItems {max_items}")
        items = schema.get("items")
        if isinstance(items, Mapping):
            for index, item in enumerate(value):
                _validate_value(item, items, f"{path}[{index}]", errors)
        elif isinstance(items, (list, tuple)):
            for index, subschema in enumerate(items):
                if index < len(value):
                    _validate_value(
                        value[index], subschema, f"{path}[{index}]", errors
                    )
            if len(value) > len(items):
                extra_allowed = schema.get("additionalItems", True)
                if extra_allowed is False:
                    errors.append(f"{path}: item tambahan tidak diizinkan")
                elif isinstance(extra_allowed, Mapping):
                    for index in range(len(items), len(value)):
                        _validate_value(
                            value[index],
                            extra_allowed,
                            f"{path}[{index}]",
                            errors,
                        )
        if schema.get("uniqueItems") is True:
            for left in range(len(value)):
                duplicate = any(
                    _json_equal(value[left], value[right])
                    for right in range(left + 1, len(value))
                )
                if duplicate:
                    errors.append(
                        f"{path}: uniqueItems dilanggar pada index {left}"
                    )
                    break

    if isinstance(value, Mapping):
        required = schema.get("required")
        if isinstance(required, (list, tuple)):
            for key in required:
                if key not in value:
                    errors.append(
                        f"{_child_path(path, key)}: properti wajib hilang"
                    )
        properties = schema.get("properties")
        prop_map = properties if isinstance(properties, Mapping) else {}
        pattern_props = schema.get("patternProperties")
        pattern_map = (
            pattern_props if isinstance(pattern_props, Mapping) else {}
        )
        additional = schema.get("additionalProperties", False)
        for key, item in value.items():
            child = _child_path(path, key)
            matched_schema: Mapping[str, Any] | None = None
            if key in prop_map and isinstance(prop_map[key], Mapping):
                matched_schema = prop_map[key]
            matched_pattern = False
            for pattern, subschema in pattern_map.items():
                try:
                    if re.search(str(pattern), str(key)):
                        matched_pattern = True
                        if isinstance(subschema, Mapping):
                            _validate_value(item, subschema, child, errors)
                except re.error as exc:
                    errors.append(f"{path}: patternProperties tidak valid: {exc}")
            if matched_schema is not None:
                _validate_value(item, matched_schema, child, errors)
            elif matched_pattern:
                continue
            elif additional is False:
                errors.append(f"{child}: properti tambahan tidak diizinkan")
            elif isinstance(additional, Mapping):
                _validate_value(item, additional, child, errors)
        min_props = schema.get("minProperties")
        if isinstance(min_props, int) and len(value) < min_props:
            errors.append(f"{path}: object kurang dari minProperties {min_props}")
        max_props = schema.get("maxProperties")
        if isinstance(max_props, int) and len(value) > max_props:
            errors.append(f"{path}: object melebihi maxProperties {max_props}")

    # Combinators evaluated independently against the same value.
    all_of = schema.get("allOf")
    if isinstance(all_of, (list, tuple)):
        for subschema in all_of:
            if isinstance(subschema, Mapping):
                _validate_value(value, subschema, path, errors)
    any_of = schema.get("anyOf")
    if isinstance(any_of, (list, tuple)) and any_of:
        branch_ok = False
        for subschema in any_of:
            branch_errors: list[str] = []
            if isinstance(subschema, Mapping):
                _validate_value(value, subschema, path, branch_errors)
            if not branch_errors:
                branch_ok = True
                break
        if not branch_ok:
            errors.append(f"{path}: tidak memenuhi anyOf")
    one_of = schema.get("oneOf")
    if isinstance(one_of, (list, tuple)) and one_of:
        matches = 0
        for subschema in one_of:
            branch_errors = []
            if isinstance(subschema, Mapping):
                _validate_value(value, subschema, path, branch_errors)
            if not branch_errors:
                matches += 1
        if matches != 1:
            errors.append(f"{path}: harus memenuhi tepat satu oneOf")
    not_schema = schema.get("not")
    if isinstance(not_schema, Mapping):
        branch_errors = []
        _validate_value(value, not_schema, path, branch_errors)
        if not branch_errors:
            errors.append(f"{path}: melanggar not")


def strict_validate_json(
    value: Any, schema: Mapping[str, Any]
) -> list[str]:
    """Validate a JSON-compatible value with strict object semantics.

    Objects reject additional properties unless ``additionalProperties`` is
    explicitly ``true`` or a schema.  Booleans are never accepted as numbers,
    and non-finite floats are always rejected.
    """
    errors: list[str] = []
    if not isinstance(schema, Mapping):
        return ["$: schema harus berupa object"]
    try:
        _check_finite_values(value)
    except _StrictJSONError as exc:
        errors.append(str(exc))
    _validate_value(value, schema, "$", errors)
    return errors


def strict_validate_or_raise(
    value: Any, schema: Mapping[str, Any]
) -> Any:
    errors = strict_validate_json(value, schema)
    if errors:
        raise WorkflowValidationError("\n".join(errors))
    return value


def validate_json_output(value: Any, schema: Mapping[str, Any]) -> Any:
    if isinstance(value, (str, bytes, bytearray)):
        value = parse_strict_json(value)
    return strict_validate_or_raise(value, schema)


# --- Workflow definition -----------------------------------------------------


@dataclass(frozen=True)
class WorkflowStep:
    step_id: str
    output_schema: Mapping[str, Any]
    tool: str = "transform_json"
    max_attempts: int = 1

    @property
    def id(self) -> str:
        return self.step_id


@dataclass(frozen=True)
class WorkflowDefinition:
    name: str
    steps: tuple[WorkflowStep, ...]


def parse_workflow_definition(data: Any) -> WorkflowDefinition:
    if isinstance(data, (str, bytes, bytearray)):
        data = parse_strict_json(data)
    if not isinstance(data, Mapping):
        raise WorkflowError("definisi workflow harus berupa object JSON")
    name_raw = data.get("name")
    if not isinstance(name_raw, str) or not name_raw.strip():
        raise WorkflowError("definisi workflow membutuhkan 'name' yang tidak kosong")
    name = name_raw.strip()
    steps_raw = data.get("steps")
    if not isinstance(steps_raw, (list, tuple)) or not steps_raw:
        raise WorkflowError("definisi workflow membutuhkan 'steps' yang tidak kosong")
    steps: list[WorkflowStep] = []
    seen_ids: set[str] = set()
    for index, raw_step in enumerate(steps_raw):
        if not isinstance(raw_step, Mapping):
            raise WorkflowError(f"step ke-{index + 1} harus berupa object")
        raw_id = raw_step.get("id", raw_step.get("step_id"))
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise WorkflowError(f"step ke-{index + 1} membutuhkan 'id'")
        step_id = raw_id.strip()
        if step_id in seen_ids:
            raise WorkflowError(f"step id duplikat: {step_id!r}")
        seen_ids.add(step_id)
        output_schema = raw_step.get("output_schema")
        if not isinstance(output_schema, Mapping):
            raise WorkflowError(
                f"step {step_id!r} membutuhkan 'output_schema' berupa object"
            )
        raw_tool = raw_step.get("tool", "transform_json")
        if not isinstance(raw_tool, str) or not raw_tool.strip():
            raise WorkflowError(
                f"step {step_id!r} memiliki 'tool' yang tidak valid"
            )
        raw_attempts = raw_step.get("max_attempts", 1)
        if (
            isinstance(raw_attempts, bool)
            or not isinstance(raw_attempts, int)
            or raw_attempts < 1
        ):
            raise WorkflowError(
                f"step {step_id!r} 'max_attempts' harus integer >= 1"
            )
        steps.append(
            WorkflowStep(
                step_id=step_id,
                output_schema=dict(output_schema),
                tool=raw_tool.strip(),
                max_attempts=int(raw_attempts),
            )
        )
    return WorkflowDefinition(name=name, steps=tuple(steps))


# --- Workflow runner ---------------------------------------------------------


@dataclass(frozen=True)
class WorkflowRunResult:
    workflow_name: str
    status: str
    outputs: dict[str, Any]


def _scrub_json_value(vault: LocalTokenVault, value: Any) -> Any:
    if isinstance(value, str):
        return vault.scrub(value).text
    if isinstance(value, list):
        return [_scrub_json_value(vault, item) for item in value]
    if isinstance(value, Mapping):
        return {
            str(key): _scrub_json_value(vault, item)
            for key, item in value.items()
        }
    return value


class WorkflowRunner:
    """Run a parsed workflow definition with strict JSON validation.

    The runner fails closed unless the injected/default runtime status reports
    the sandbox and network allowlist as available.  The executor callback is
    called as ``executor(step, attempt, context)``.
    """

    def __init__(
        self,
        *,
        conn: Any,
        session_id: str,
        definition: WorkflowDefinition | Mapping[str, Any] | str,
        vault: LocalTokenVault,
        executor: Callable[[WorkflowStep, int, dict[str, Any]], Any],
        runtime_status: WorkflowRuntimeStatus | None = None,
    ) -> None:
        self.conn = conn
        self.session_id = str(session_id)
        self.definition = (
            definition
            if isinstance(definition, WorkflowDefinition)
            else parse_workflow_definition(definition)
        )
        self.vault = vault
        self.executor = executor
        self.runtime_status = runtime_status

    def run(self) -> WorkflowRunResult:
        status = (
            self.runtime_status
            if self.runtime_status is not None
            else workflow_runtime_status()
        )
        if not _status_ready(status):
            raise WorkflowUnavailableError(workflow_unavailable_message(status))
        outputs: dict[str, Any] = {}
        for step in self.definition.steps:
            outputs[step.step_id] = self._run_step(step, outputs)
        return WorkflowRunResult(
            workflow_name=self.definition.name,
            status="passed",
            outputs=outputs,
        )

    def _scrub(self, text: str) -> ScrubbedText:
        return self.vault.scrub(str(text))

    def _run_step(
        self, step: WorkflowStep, outputs: Mapping[str, Any]
    ) -> Any:
        last_errors = ""
        for attempt in range(1, step.max_attempts + 1):
            step_run_id = db.insert_workflow_step(
                self.conn,
                session_id=self.session_id,
                workflow_name=self.definition.name,
                step_id=step.step_id,
                attempt=attempt,
                status="running",
            )
            self.conn.commit()
            context = {
                "session_id": self.session_id,
                "workflow_name": self.definition.name,
                "step_id": step.step_id,
                "attempt": attempt,
                "outputs": dict(outputs),
                "previous_outputs": dict(outputs),
            }
            try:
                raw_output = self.executor(step, attempt, context)
            except Exception as exc:
                message = self._scrub(
                    f"{type(exc).__name__}: {exc}"
                )
                db.update_workflow_step(
                    self.conn,
                    step_run_id,
                    status="aborted",
                    validation_errors=message,
                )
                self.conn.commit()
                raise WorkflowExecutionError(
                    f"step {step.step_id!r} gagal: {type(exc).__name__}: {exc}"
                ) from exc

            try:
                if isinstance(raw_output, (str, bytes, bytearray)):
                    parsed = parse_strict_json(raw_output)
                else:
                    try:
                        serialized = json.dumps(
                            raw_output,
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                    except (TypeError, ValueError) as exc:
                        raise WorkflowValidationError(
                            f"output bukan JSON valid: {exc}"
                        ) from exc
                    parsed = parse_strict_json(serialized)
                errors = strict_validate_json(parsed, step.output_schema)
                if errors:
                    raise WorkflowValidationError("\n".join(errors))
                scrubbed = _scrub_json_value(self.vault, parsed)
                output_text = json.dumps(
                    scrubbed,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                )
                scrubbed_json = self.vault.scrub(output_text)
                db.update_workflow_step(
                    self.conn,
                    step_run_id,
                    status="passed",
                    output_json=scrubbed_json,
                )
                self.conn.commit()
                return scrubbed
            except WorkflowValidationError as exc:
                last_errors = str(exc)
                db.update_workflow_step(
                    self.conn,
                    step_run_id,
                    status="schema_failed",
                    validation_errors=self._scrub(last_errors),
                )
                self.conn.commit()
                if attempt >= step.max_attempts:
                    raise WorkflowValidationError(
                        f"output step {step.step_id!r} tidak valid setelah "
                        f"{attempt} percobaan: {last_errors}"
                    ) from exc
        raise WorkflowValidationError(
            f"output step {step.step_id!r} tidak valid: {last_errors}"
        )
