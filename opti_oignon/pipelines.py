#!/usr/bin/env python3
"""
PIPELINES - OPTI-OIGNON v1.5.7
==============================

Customisable execution pipelines built on the pipeline types of
the agentic executor. Lets users create sequences of steps
(THINK -> CODE_VERIFY -> SELF_CORRECT, etc.) and save them
as YAML.

Each step references an AgenticExecutor pipeline type
(direct, tools, think, code_verify, web_search, reasoning,
consensus, self_correct) with optional parameters and a
model override.

Author: Leon
"""

import copy
import logging
import re
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def _resolve_emergency_stop():
    """Lazily resolve the emergency-stop module.

    Monkeypatchable proof seam, mirroring the emergency-stop pattern. Module-absent
    returns None and the pipeline runs unguarded: an availability control,
    not a security boundary (the documented posture).
    """
    try:
        from opti_oignon import emergency_stop
        return emergency_stop
    except Exception:
        return None


def _resolve_resource_governor():
    """Lazily resolve the resource governor.

    Same posture as the estop seam above: sys.modules is consulted first
    (so a test-seeded or standalone-loaded module is reused as-is),
    module-absent or unavailable returns None and the pipeline runs
    unguarded -- an availability control, fail-open by construction.
    """
    try:
        import sys as _sys

        mod = _sys.modules.get("opti_oignon.resource_governor")
        if mod is None:
            from opti_oignon import resource_governor as mod  # type: ignore
        if mod is None or not getattr(mod, "FEATURE_AVAILABLE", False):
            return None
        return mod
    except Exception:
        return None


# The step types whose turn runs an engine of its own, never the chat executor: on the journal path they keep the
# runner's admission, the only one they hold.
_OWN_ENGINE_STEPS = ("reasoning", "consensus")


def _journal_lays(executor, conversation_id) -> bool:
    """Whether the onion's journal lays the run's turns, as the agentic executor reads its switch for a turn
    (``journal_lays``); off when it cannot say. Never raises."""
    reader = getattr(executor, "journal_lays", None)
    if not callable(reader) or not conversation_id:
        return False
    try:
        return bool(reader(conversation_id))
    except Exception as exc:
        logger.debug("PipelineRunner: the onion's switch unread, read off: %s", exc)
        return False


def _give_back(governor, decision) -> None:
    """Give back an admission the runner will not stream with, as the chat executor gives back one of its own: the
    ticket held and released at once, so the governor counts the call ended and its admitted-only grace closes,
    then the load it admitted ended. Never raises."""
    try:
        with governor.ticket_scope(decision):
            pass
    except Exception as exc:
        logger.debug("PipelineRunner: admission give-back failed open: %s", exc)
    try:
        governor.get_resource_governor().end_pending_load(getattr(decision, "ticket_id", ""))
    except Exception as exc:
        logger.debug("PipelineRunner: pending load end failed open: %s", exc)


def _begin_cached_turn(run) -> None:
    """Mark the turn ``run`` in both caches before any of its calls draws on a store
    (``cached_answers.mark_cached_turn``): each later call of the turn begins from its marks, so an answer one of
    them puts is judged by the turn's beginning. Nothing without a run, nor in a tree without the caches' forgetting."""
    if run is None:
        return
    try:
        from .cached_answers import mark_cached_turn
    except ImportError:
        return
    mark_cached_turn(run)


# Repertoire de config des pipelines
_CONFIG_DIR = Path(__file__).parent / "config" / "pipelines"
# Repertoire de data pour les pipelines custom
_DATA_DIR = Path(__file__).parent / "data"

# Types de step disponibles (correspondent aux pipelines de l'agentic executor)
VALID_STEP_TYPES = [
    "direct",
    "tools",
    "think",
    "think_tools",
    "web_search",
    "code_verify",
    "reasoning",
    "consensus",
    "self_correct",
]

# The longest instructions a step carries, in characters.
INSTRUCTIONS_LIMIT = 8000

# What each type of step does, in one line.
STEP_TYPE_DESCRIPTIONS = {
    "direct": "Answers directly, with no special treatment",
    "tools": "Answers with the tools at hand",
    "think": "Thinks at length before it answers",
    "think_tools": "Thinks, and uses the tools at hand",
    "web_search": "Looks pages up and answers from them",
    "code_verify": "Writes code, then checks it",
    "reasoning": "Reasons in a set form, and compares its ways to the answer",
    "consensus": "Asks several models, then merges their answers",
    "self_correct": "Reads its own answer again and corrects it",
}


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class ExecutionStep:
    """
    A step in an execution pipeline.

    Attributes:
        step_type: The agentic pipeline that runs the step (direct, tools, think...)
        label: The name the step is shown by
        model_override: The model of this step alone (None: the run's)
        parameters: What the step type alone takes
        condition: When the step runs, if not always ("if_code_detected")
        pass_previous_output: Whether the prompt holds what the step before wrote
        instructions: What the step is told to do, in the words its prompt carries; its label alone when empty
    """
    step_type: str
    label: str = ""
    model_override: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    condition: str | None = None
    pass_previous_output: bool = True
    instructions: str = ""

    def __post_init__(self):
        # Default label = capitalized type
        if not self.label:
            self.label = self.step_type.replace("_", " ").title()

    def validate(self) -> list[str]:
        """Validate the step. Return list of errors (empty if OK)."""
        errors = []
        if self.step_type not in VALID_STEP_TYPES:
            errors.append(
                f"Type '{self.step_type}' invalide. "
                f"Valides: {', '.join(VALID_STEP_TYPES)}"
            )
        if not self.label.strip():
            errors.append("Label requis")
        if len(self.instructions) > INSTRUCTIONS_LIMIT:
            errors.append(f"instructions over {INSTRUCTIONS_LIMIT} characters")
        return errors

    def to_dict(self) -> dict[str, Any]:
        """Serialise en dictionnaire pour YAML."""
        d: dict[str, Any] = {
            "step_type": self.step_type,
            "label": self.label,
        }
        if self.model_override:
            d["model_override"] = self.model_override
        if self.parameters:
            d["parameters"] = self.parameters
        if self.condition:
            d["condition"] = self.condition
        if not self.pass_previous_output:
            d["pass_previous_output"] = False
        if self.instructions.strip():
            d["instructions"] = self.instructions
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExecutionStep":
        """Create from a dictionary."""
        return cls(
            step_type=data.get("step_type", "direct"),
            label=data.get("label", ""),
            model_override=data.get("model_override"),
            parameters=data.get("parameters", {}),
            condition=data.get("condition"),
            pass_previous_output=data.get("pass_previous_output", True),
            instructions=str(data.get("instructions") or ""),
        )


@dataclass
class ExecutionPipeline:
    """
    Pipeline d'execution compose de plusieurs etapes.

    Attributes:
        id: Identifiant unique
        name: Display name
        description: Pipeline description
        steps: Liste ordonnee des etapes
        created_at: Date de creation ISO
        updated_at: Date de derniere modification ISO
        is_builtin: True = lecture seule (defini dans config/pipelines/)
    """
    id: str
    name: str
    description: str = ""
    steps: list[ExecutionStep] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    is_builtin: bool = False

    def __post_init__(self):
        # Convert les dicts en ExecutionStep si required
        if self.steps and isinstance(self.steps[0], dict):
            self.steps = [ExecutionStep.from_dict(s) for s in self.steps]
        # Default dates
        now = datetime.now().isoformat()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now

    def validate(self) -> list[str]:
        """Validate the complete pipeline. Return list of errors."""
        errors = []
        if not self.id:
            errors.append("ID requis")
        elif not re.match(r"^[a-zA-Z][a-zA-Z0-9_-]*$", self.id):
            errors.append(
                "ID invalide: lettres, chiffres, _ et - uniquement, "
                "doit commencer par une lettre"
            )
        if not self.name.strip():
            errors.append("Nom requis")
        if not self.steps:
            errors.append("Au moins une etape requise")
        for i, step in enumerate(self.steps):
            step_errors = step.validate()
            for e in step_errors:
                errors.append(f"Etape {i + 1}: {e}")
        return errors

    @property
    def step_count(self) -> int:
        """Nombre d'etapes."""
        return len(self.steps)

    @property
    def step_types_summary(self) -> str:
        """Resume des types d'etapes (ex: 'think -> code_verify')."""
        return " -> ".join(s.step_type for s in self.steps)

    def to_dict(self) -> dict[str, Any]:
        """Serialise en dictionnaire pour YAML."""
        return {
            "name": self.name,
            "description": self.description,
            "steps": [s.to_dict() for s in self.steps],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "is_builtin": self.is_builtin,
        }

    @classmethod
    def from_dict(
        cls, pipeline_id: str, data: dict[str, Any], is_builtin: bool = False
    ) -> "ExecutionPipeline":
        """Create from a dictionary."""
        steps_data = data.get("steps", [])
        steps = [ExecutionStep.from_dict(s) for s in steps_data]
        return cls(
            id=pipeline_id,
            name=data.get("name", pipeline_id),
            description=data.get("description", ""),
            steps=steps,
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            is_builtin=is_builtin,
        )


# =============================================================================
# PIPELINE STORE
# =============================================================================

class PipelineStore:
    """
    Manager de stockage des pipelines d'execution.

    Load builtin pipelines from config/pipelines/*.yaml
    et les pipelines custom depuis data/execution_pipelines.yaml.
    """

    def __init__(
        self,
        config_dir: Path | None = None,
        data_dir: Path | None = None,
    ):
        """Initialize the store."""
        self._config_dir = config_dir or _CONFIG_DIR
        self._data_dir = data_dir or _DATA_DIR
        self._custom_file = self._data_dir / "execution_pipelines.yaml"
        self._pipelines: dict[str, ExecutionPipeline] = {}
        self._load_all()

    def _load_all(self) -> None:
        """Load all pipelines (builtin + custom)."""
        self._pipelines = {}
        self._load_builtin()
        self._load_custom()
        logger.info(
            f"PipelineStore: {len(self._pipelines)} execution pipelines loaded "
            f"({sum(1 for p in self._pipelines.values() if p.is_builtin)} builtin, "
            f"{sum(1 for p in self._pipelines.values() if not p.is_builtin)} custom)"
        )

    def _load_builtin(self) -> None:
        """Load builtin pipelines from config/pipelines/."""
        if not self._config_dir.exists():
            logger.debug(f"Repertoire config pipelines absent: {self._config_dir}")
            return
        for yaml_file in sorted(self._config_dir.glob("*.yaml")):
            try:
                with open(yaml_file, encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                # Each fichier peut contenir un ou plusieurs pipelines
                # Format: {pipeline_id: {name, description, steps, ...}}
                if "id" in data:
                    # Format simple: un seul pipeline par fichier
                    pid = data["id"]
                    self._pipelines[pid] = ExecutionPipeline.from_dict(
                        pid, data, is_builtin=True
                    )
                else:
                    # Format multi: {id1: {}, id2: {}}
                    for pid, pdata in data.items():
                        if isinstance(pdata, dict):
                            self._pipelines[pid] = ExecutionPipeline.from_dict(
                                pid, pdata, is_builtin=True
                            )
            except Exception as e:
                logger.error(f"Erreur loading {yaml_file}: {e}")

    def _load_custom(self) -> None:
        """Charge les pipelines custom depuis data/execution_pipelines.yaml."""
        if not self._custom_file.exists():
            return
        try:
            with open(self._custom_file, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            for pid, pdata in data.items():
                if isinstance(pdata, dict):
                    # Les custom ne peuvent pas ecraser les builtin
                    if pid not in self._pipelines:
                        self._pipelines[pid] = ExecutionPipeline.from_dict(
                            pid, pdata, is_builtin=False
                        )
                    else:
                        logger.warning(
                            f"Pipeline custom '{pid}' ignore: "
                            f"ID already utilise par un builtin"
                        )
        except Exception as e:
            logger.error(f"Erreur loading custom pipelines: {e}")

    def _save_custom(self) -> None:
        """Save custom pipelines as YAML."""
        self._data_dir.mkdir(parents=True, exist_ok=True)
        custom = {
            pid: p.to_dict()
            for pid, p in self._pipelines.items()
            if not p.is_builtin
        }
        try:
            with open(self._custom_file, "w", encoding="utf-8") as f:
                yaml.dump(
                    custom, f,
                    default_flow_style=False,
                    allow_unicode=True,
                    sort_keys=False,
                )
        except Exception as e:
            logger.error(f"Custom pipeline save error: {e}")

    # -- CRUD --

    def list_all(self) -> list[ExecutionPipeline]:
        """Liste tous les pipelines."""
        return list(self._pipelines.values())

    def list_builtin(self) -> list[ExecutionPipeline]:
        """Liste les pipelines builtin."""
        return [p for p in self._pipelines.values() if p.is_builtin]

    def list_custom(self) -> list[ExecutionPipeline]:
        """Liste les pipelines custom."""
        return [p for p in self._pipelines.values() if not p.is_builtin]

    def get(self, pipeline_id: str) -> ExecutionPipeline | None:
        """Retrieve a pipeline by ID."""
        return self._pipelines.get(pipeline_id)

    def create(self, pipeline: ExecutionPipeline) -> bool:
        """Create a new custom pipeline."""
        if pipeline.id in self._pipelines:
            logger.error(f"Pipeline '{pipeline.id}' existe already")
            return False
        errors = pipeline.validate()
        if errors:
            logger.error(f"Pipeline invalide: {errors}")
            return False
        pipeline.is_builtin = False
        now = datetime.now().isoformat()
        pipeline.created_at = now
        pipeline.updated_at = now
        self._pipelines[pipeline.id] = pipeline
        self._save_custom()
        return True

    def update(self, pipeline_id: str, pipeline: ExecutionPipeline) -> bool:
        """Update an existing custom pipeline."""
        existing = self._pipelines.get(pipeline_id)
        if not existing:
            logger.error(f"Pipeline '{pipeline_id}' non trouve")
            return False
        if existing.is_builtin:
            logger.error("Cannot modify a builtin pipeline")
            return False
        errors = pipeline.validate()
        if errors:
            logger.error(f"Pipeline invalide: {errors}")
            return False
        pipeline.is_builtin = False
        pipeline.created_at = existing.created_at
        pipeline.updated_at = datetime.now().isoformat()
        self._pipelines[pipeline_id] = pipeline
        self._save_custom()
        return True

    def delete(self, pipeline_id: str) -> bool:
        """Delete a custom pipeline."""
        existing = self._pipelines.get(pipeline_id)
        if not existing:
            return False
        if existing.is_builtin:
            logger.error("Cannot delete a builtin pipeline")
            return False
        del self._pipelines[pipeline_id]
        self._save_custom()
        return True

    def duplicate(
        self, source_id: str, new_id: str
    ) -> ExecutionPipeline | None:
        """Duplicate a pipeline (builtin or custom) as custom."""
        source = self._pipelines.get(source_id)
        if not source:
            return None
        if new_id in self._pipelines:
            logger.error(f"Pipeline '{new_id}' existe already")
            return None
        # Copie profonde
        new_steps = [
            ExecutionStep.from_dict(s.to_dict()) for s in source.steps
        ]
        now = datetime.now().isoformat()
        new_pipeline = ExecutionPipeline(
            id=new_id,
            name=f"{source.name} (copy)",
            description=source.description,
            steps=new_steps,
            created_at=now,
            updated_at=now,
            is_builtin=False,
        )
        self._pipelines[new_id] = new_pipeline
        self._save_custom()
        return new_pipeline

    def get_step_types(self) -> list[dict[str, str]]:
        """Return available step types with descriptions."""
        return [
            {"type": st, "description": STEP_TYPE_DESCRIPTIONS.get(st, "")}
            for st in VALID_STEP_TYPES
        ]


# =============================================================================
# PIPELINE RUNNER
# =============================================================================

class PipelineRunner:
    """
    Execute an execution pipeline by chaining steps
    via the AgenticExecutor.

    Each step is executed sequentially. The result of each
    step is injected into the next step's prompt if
    pass_previous_output is True.

    Optionally uses SmartRouter for automatic per-step
    model selection when no explicit model_override is set.
    """

    def __init__(self, agentic_executor=None, smart_router=None):
        """Initialize the runner.

        Args:
            agentic_executor: AgenticExecutor instance (None = lazy import)
            smart_router: SmartRouter instance for auto model selection (None = singleton)
        """
        self._executor = agentic_executor
        self._smart_router = smart_router

    def _get_executor(self):
        """Retrieve the agentic executor (lazy import)."""
        if self._executor is not None:
            return self._executor
        try:
            from .agentic_executor import agentic_executor
            return agentic_executor
        except ImportError:
            return None

    def _get_smart_router(self):
        """Retrieve the smart router."""
        if self._smart_router is not None:
            return self._smart_router
        try:
            from .smart_router import smart_router
            return smart_router
        except ImportError:
            return None

    def execute(
        self,
        pipeline: ExecutionPipeline,
        message: str,
        routing: Any,
        conversation_id: str | None = None,
        run: Any = None,
        **hooks: Any,
    ) -> Generator:
        """Run the pipeline and give its one answer; the arguments are ``_run_steps``'s.

        The conversation gets one exchange, the message and the answer: the
        steps' own rows are held (``pipeline_record``). A run that can show a
        draft (``run.draft``) shows each step's words there while they are
        written, and the reply is the answer alone, whole, at the end. Without
        one the steps' words are yielded as they come.
        """
        # The caches mark the turn now, before its first step draws on any store: every step's answer is judged by the
        # turn's beginning, its prompt carrying the steps before it.
        _begin_cached_turn(run)
        trail: list[dict] = []
        steps = self._run_steps(pipeline, message, routing, conversation_id=conversation_id, run=run, trail=trail,
                                **hooks)
        rows = self._hold_rows(run) if conversation_id else None
        draft = getattr(run, "draft", None)
        try:
            if not callable(draft):
                yield from steps
            else:
                yield from self._drafted(steps, draft, trail)
            if run is None or run.stop.is_set():
                return
            record = {"id": pipeline.id, "name": pipeline.name, "steps": [dict(step) for step in trail]}
            if isinstance(getattr(run, "results", None), dict):
                run.results["pipeline_run"] = record
            if rows is not None:
                self._save_exchange(run, conversation_id, message, trail, record)
        finally:
            steps.close()
            if rows is not None:
                run.rows = None

    @staticmethod
    def _hold_rows(run: Any) -> Any:
        """The run's rows, held from here; None when the run cannot carry them, and each step then saves its own."""
        if run is None:
            return None
        try:
            from .pipeline_record import HeldRows

            run.rows = HeldRows()
        except (ImportError, AttributeError) as exc:
            logger.debug("PipelineRunner: the steps save their own rows: %s", exc)
            return None
        return run.rows

    @staticmethod
    def _drafted(steps: Generator, draft: Callable[[str, bool], None], trail: list[dict]) -> Generator:
        """The steps' words as drafts, their tuples as they come, then the answer; what went wrong when there is none."""
        said, first = "", True
        for chunk in steps:
            if isinstance(chunk, str):
                if chunk:
                    draft(chunk, first)
                    said = chunk if first else said + chunk
                    first = False
                continue
            if isinstance(chunk, tuple) and len(chunk) == 3:
                first = True
            yield chunk
        answers = [step["output"] for step in trail if step["state"] == "done" and step["output"].strip()]
        if answers:
            yield answers[-1]
        elif said.strip():
            yield said

    @staticmethod
    def _save_exchange(run: Any, conversation_id: str, message: str, trail: list[dict], record: dict) -> None:
        """Save the run's one exchange. A save that fails is a warning in the log, never a broken reply."""
        try:
            from . import pipeline_record
            from .conversation import conversation_manager

            if conversation_manager is not None:
                pipeline_record.save(run, conversation_manager, conversation_id, message, trail, record)
        except Exception as exc:
            logger.warning("PipelineRunner: the run's exchange was not saved: %s", exc, exc_info=True)

    def _run_steps(
        self,
        pipeline: ExecutionPipeline,
        message: str,
        routing: Any,
        conversation_id: str | None = None,
        on_status: Callable[[str], None] | None = None,
        on_step_start: Callable[[int, ExecutionStep], None] | None = None,
        on_step_end: Callable[[int, ExecutionStep, str], None] | None = None,
        on_tool_call: Callable | None = None,
        on_reasoning_step: Callable | None = None,
        on_consensus_model: Callable | None = None,
        on_correction_step: Callable | None = None,
        approval_fn: Callable | None = None,
        run: Any = None,
        trail: list[dict] | None = None,
        keep_model: bool = False,
    ) -> Generator:
        """Run the pipeline step by step.

        Yields streaming chunks. Steps are chained: the result of
        each step is passed to the next one.

        Also yields special tuples:
        - ("pipeline_step_start", int, ExecutionStep) at step start
        - ("pipeline_step_end", int, str) at step end with the result

        Args:
            pipeline: Pipeline to run
            message: Original user message
            routing: RoutingResult from the router
            conversation_id: Conversation ID
            on_status: Status callback
            on_step_start: Step-start callback (index, step)
            on_step_end: Step-end callback (index, step, result)
            on_tool_call: Callback for tool calls
            on_reasoning_step: Callback for reasoning steps
            on_consensus_model: Callback for consensus answers
            on_correction_step: Callback for corrections
            approval_fn: Per-request tool-approval gate forwarded to the
                executor at every step
            run: The turn this run belongs to. Its stop is checked before
                every step, and the run is handed to each step's call, so a
                stop reaches the stage in progress. Without a run each step
                is called exactly as before.
            trail: Filled with every step as it ended: its index, label,
                type, state, model, reason, duration and output
            keep_model: The user chose the model themselves: every step
                without a model of its own runs on it

        Yields:
            Streaming chunks (str or tuples)
        """
        executor = self._get_executor()
        if executor is None:
            yield "[ERR] AgenticExecutor not available"
            return

        if not pipeline.steps:
            yield "[ERR] Pipeline has no steps"
            return

        # Step frames go to the turn's recorder when it brings one. What a
        # step's call reports (the pipeline that ran, an admission refused
        # inside it, a fixed server error) is read from the turn's results,
        # never from the reply text.
        # Without a recorder nothing is imported and nothing is emitted.
        recorder = getattr(run, "steps", None)
        results = getattr(run, "results", None)
        if not isinstance(results, dict):
            results = None
        total = len(pipeline.steps)
        step_run = None
        if recorder is not None:
            from . import pipeline_step

            step_run = pipeline_step.emit(
                recorder, "start_run", "exec_pipeline", pipeline.name,
                total=total, pipeline_id=pipeline.id,
            )
        if step_run is None:
            recorder = None

        trail = trail if trail is not None else []
        begun: dict[int, tuple[str | None, float]] = {}

        def emit(event, *args, **kwargs):
            if event == "running":
                begun[args[0]] = (begun.get(args[0], (None,))[0], time.monotonic())
            elif event == "end":
                index, state = args
                model, since = (*begun.get(index, ()), None, None)[:2]
                trail.append({
                    "index": index, "label": pipeline.steps[index].label,
                    "step_type": pipeline.steps[index].step_type, "state": state, "model": model,
                    "reason": kwargs.get("reason"),
                    "duration_ms": None if since is None else int((time.monotonic() - since) * 1000),
                    "output": step_output if state in ("done", "failed", "cancelled") and since is not None else "",
                })
            if recorder is not None:
                pipeline_step.emit(recorder, event, step_run, *args, **kwargs)

        def not_run_from(first, reason):
            for index in range(first, total):
                emit("end", index, "not_run", reason=reason)

        for index, planned in enumerate(pipeline.steps):
            emit("pending", index, planned.label, step_type=planned.step_type)

        # Contexte passe entre les etapes
        current_input = message
        accumulated_output = ""
        step_output = ""

        for step_idx, step in enumerate(pipeline.steps):
            # Inter-step emergency-stop check. A stop
            # engaged mid-pipeline must end the whole run honestly, not let
            # the runner chain into the next step after the inner cancel.
            _estop = _resolve_emergency_stop()
            if _estop is not None and _estop.is_stopped():
                logger.warning(
                    "PipelineRunner: emergency stop engaged, aborting at "
                    f"step {step_idx + 1}/{len(pipeline.steps)}"
                )
                not_run_from(step_idx, "Stop all engaged")
                yield "\n[ERR] Pipeline aborted: emergency stop engaged"
                return

            # The turn was stopped: no further step starts. The caller
            # reports the stop.
            if run is not None and run.stop.is_set():
                return

            # Evaluer la condition de l'etape
            if step.condition and not self._evaluate_condition(
                step.condition, current_input, accumulated_output
            ):
                logger.info(
                    f"PipelineRunner: etape {step_idx + 1} ignoree "
                    f"(condition '{step.condition}' non remplie)"
                )
                emit("end", step_idx, "skipped")
                continue

            # Signaler le debut de l'etape
            yield ("pipeline_step_start", step_idx, step)
            if on_step_start:
                on_step_start(step_idx, step)
            if on_status:
                on_status(
                    f"Step {step_idx + 1}/{len(pipeline.steps)}: "
                    f"{step.label}"
                )

            # Construire le prompt pour this etape
            if step.instructions.strip():
                parts = self._instructed(
                    step, message, accumulated_output if step.pass_previous_output else "",
                    last=step_idx == total - 1 and total > 1,
                )
            elif step_idx > 0 and step.pass_previous_output and accumulated_output:
                parts = [
                    ("Based on the following previous analysis:\n\n---\n", None), (accumulated_output, "step"),
                    ("\n---\n\nOriginal question: ", None), (message, "user"),
                    (f"\n\nNow continue with: {step.label}", None),
                ]
            elif step_idx > 0 and not step.pass_previous_output:
                # pass_previous_output=False means the step
                # runs on the original message. current_input carries the
                # previous step output here and would silently drop the
                # original question.
                parts = [(message, "user")]
            else:
                parts = [(current_input, "user" if current_input == message else "step")]
            step_prompt = "".join(text for text, _who in parts)

            # Executer l'etape via l'agentic executor
            step_output = ""
            step_failed = False
            started = False
            try:
                # Configurer les overrides pour this etape
                think_override = None
                web_search_override = None
                consensus_override = None
                self_correct_override = None

                if step.step_type in ("think", "think_tools"):
                    think_override = True
                elif step.step_type == "web_search":
                    web_search_override = True
                elif step.step_type == "consensus":
                    consensus_override = True
                elif step.step_type == "self_correct":
                    self_correct_override = True

                # Model override
                step_routing = routing
                if step.model_override:
                    # Use explicit model override from step config
                    step_routing = self._override_model(
                        routing, step.model_override
                    )
                elif not keep_model:
                    # Try smart routing for automatic model selection
                    sr = self._get_smart_router()
                    if sr and sr.enabled:
                        step_routing = sr.override_routing(
                            routing, step.step_type
                        )

                # Parametres specifiques
                consensus_models = step.parameters.get("models")
                consensus_strategy = step.parameters.get("strategy")

                # Per-step resource admission, beside the
                # estop check above and never replacing it. The
                # step's resolved model is admitted with pipeline
                # semantics (floor 4096, downsize-then-refuse); a refusal
                # aborts the WHOLE run honestly with the established
                # prefix. requested_ctx stays None here: the inner
                # executor admission measures the real prompt.
                _governor = _resolve_resource_governor()
                if _governor is not None:
                    _gov_decision = None
                    try:
                        _gov_decision = _governor.get_resource_governor().admit(
                            step_routing.model, None, caller="pipeline"
                        )
                    except Exception as exc:
                        logger.debug(
                            "PipelineRunner: admission failed open: %s", exc
                        )
                    if _gov_decision is not None and not _gov_decision.admitted:
                        logger.warning(
                            "PipelineRunner: resource admission refused for "
                            f"{step_routing.model} at step "
                            f"{step_idx + 1}/{len(pipeline.steps)}: "
                            f"{_gov_decision.reason}"
                        )
                        not_run_from(
                            step_idx, f"Resources refused for {step_routing.model}"
                        )
                        yield (
                            "\n[ERR] Pipeline aborted: resource admission "
                            f"refused for {step_routing.model} "
                            f"({_gov_decision.reason})"
                        )
                        return
                    # On the journal path a step the chat executor answers is
                    # admitted again by each of its calls, at the rung its
                    # window needs: this admission was the step's gate, and is
                    # given back before the step runs, so the step holds one
                    # admission, not two. A reasoning or consensus step runs
                    # an engine of its own and keeps this one, its only one.
                    if (_gov_decision is not None and step.step_type not in _OWN_ENGINE_STEPS
                            and _journal_lays(executor, conversation_id)):
                        _give_back(_governor, _gov_decision)

                # The step runs only once admitted; what its call reports
                # is its own, so the previous step's reports are cleared.
                if results is not None:
                    for key in ("pipeline", "admission_refused", "step_error", "stream_failed",
                                "offline_queued", "web_sources"):
                        results.pop(key, None)
                started = True
                begun[step_idx] = (getattr(step_routing, "model", None), 0.0)
                if getattr(run, "rows", None) is not None:
                    run.rows.begin(step_idx)
                emit("running", step_idx)

                for chunk in executor.execute(
                    message=step_prompt,
                    routing=step_routing,
                    conversation_id=conversation_id,
                    think=think_override,
                    web_search=web_search_override,
                    consensus=consensus_override,
                    consensus_models=consensus_models,
                    consensus_strategy=consensus_strategy,
                    self_correct=self_correct_override,
                    on_status=on_status,
                    on_tool_call=on_tool_call,
                    on_reasoning_step=on_reasoning_step,
                    on_consensus_model=on_consensus_model,
                    on_correction_step=on_correction_step,
                    # The per-request approval gate holds at every step
                    approval_fn=approval_fn,
                    **({"run": self._run_of(run, parts, executor, conversation_id)} if run is not None else {}),
                ):
                    # Collecter la sortie texte
                    if isinstance(chunk, str):
                        step_output += chunk
                    yield chunk

            except Exception as e:
                error_msg = f"\n[ERR] Step {step_idx + 1} failed: {e}"
                logger.error(
                    f"PipelineRunner: erreur etape {step_idx + 1}: {e}"
                )
                yield error_msg
                step_output = error_msg
                step_failed = True
                if not started:
                    emit("running", step_idx)
                emit("end", step_idx, "failed", reason=str(e))

            # The run's reply keeps the pages of its last search, whatever
            # step comes after: each saved answer names its own only.
            if results is not None and results.get("web_sources"):
                results["run_web_sources"] = results["web_sources"]

            # How the step ended, when it did not raise. A stop is never a
            # failure; a refusal inside the step ends the run, and its text
            # never reaches a later step.
            refused = None
            if not step_failed:
                _estop = _resolve_emergency_stop()
                if _estop is not None and _estop.is_stopped():
                    emit("end", step_idx, "cancelled", reason="Stop all engaged")
                elif run is not None and run.stop.is_set():
                    emit("end", step_idx, "cancelled")
                elif results is not None and results.get("step_error"):
                    step_failed = True
                    emit("end", step_idx, "failed", reason=str(results["step_error"]))
                elif results is not None and results.get("admission_refused"):
                    refused = str(results["admission_refused"])
                    step_failed = True
                    emit("end", step_idx, "cancelled", reason=refused)
                elif results is not None and results.get("stream_failed"):
                    # A step whose answer's stream failed gave no answer: it
                    # ends failed, in fixed words, and its text never reaches
                    # a later step.
                    step_failed = True
                    emit("end", step_idx, "failed", reason="The step's answer failed before it was whole")
                elif results is not None and results.get("offline_queued"):
                    # The engine was not there: the notice is no answer.
                    step_failed = True
                    emit("end", step_idx, "failed", reason="Ollama could not be reached")
                else:
                    emit("end", step_idx, "done",
                         ran_as=results.get("pipeline") if results is not None else None)

            # Signaler la fin de l'etape
            yield ("pipeline_step_end", step_idx, step_output)
            if on_step_end:
                on_step_end(step_idx, step, step_output)

            if refused is not None:
                logger.warning(
                    "PipelineRunner: admission refused inside step "
                    f"{step_idx + 1}/{len(pipeline.steps)}; the run ends"
                )
                not_run_from(step_idx + 1, refused)
                return

            # Mettre a jour le contexte
            # A failed step must not poison the chain context;
            # the next step keeps the last good context instead of receiving
            # the error text as "previous analysis".
            if not step_failed:
                accumulated_output = step_output
                current_input = step_output

    @staticmethod
    def _run_of(run: Any, parts: list[tuple[str, str | None]], executor: Any, conversation_id: str | None) -> Any:
        """The run a step's call gets: the turn's own, or, where the onion lays the window, one that says which words
        of the step's prompt are the user's and which the step before wrote. The window then holds that work as a
        document, with a document's room, and not under the cap of the words a user types."""
        if not any(who == "step" for _text, who in parts) or not _journal_lays(executor, conversation_id):
            return run
        try:
            from .executor import step_turn

            turn = step_turn(getattr(run, "user_turn", None), parts)
            if turn is None:
                return run
            own = copy.copy(run)
            own.user_turn = turn
        except (ImportError, AttributeError, TypeError) as exc:
            logger.debug("PipelineRunner: the step's prompt says nothing of its parts: %s", exc)
            return run
        return own

    @staticmethod
    def _instructed(step: ExecutionStep, message: str, before: str, last: bool) -> list[tuple[str, str | None]]:
        """The prompt of a step that carries instructions, in parts: the request, what the step before gave, then the
        task; each part with who wrote it (``step_turn``)."""
        parts = [("The user's request:\n\n", None), (message, "user")]
        if before.strip():
            parts += [("\n\nWhat the step before gave:\n\n---\n", None), (before, "step"), ("\n---", None)]
        parts.append((f"\n\nYour task now ({step.label}):\n\n{step.instructions.strip()}", None))
        if last:
            parts.append(("\n\nThe user reads this answer alone, not the steps before it: give it whole.", None))
        return parts

    def _evaluate_condition(
        self, condition: str, current_input: str, prev_output: str
    ) -> bool:
        """Evalue une condition simple.

        Conditions supportees:
        - "if_code_detected": si du code est detecte dans l'input
        - "if_long_input": si l'input depasse 500 caracteres
        - "always": toujours True
        """
        condition = condition.strip().lower()
        if condition == "always" or not condition:
            return True
        if condition == "if_code_detected":
            # Heuristique simple: detecter des patterns de code
            code_patterns = [
                "```", "def ", "class ", "import ", "function ",
                "const ", "let ", "var ", "if (", "for (",
            ]
            text = current_input + prev_output
            return any(p in text for p in code_patterns)
        if condition == "if_long_input":
            return len(current_input) > 500
        # Unrecognized condition => True (execute by default)
        logger.warning(f"Condition non reconnue: {condition}")
        return True

    def _override_model(self, routing: Any, model: str) -> Any:
        """Create a copy of routing with a different model."""
        try:
            new_routing = copy.copy(routing)
            new_routing.model = model
            return new_routing
        except Exception:
            return routing


# =============================================================================
# SINGLETON
# =============================================================================

_pipeline_store: PipelineStore | None = None
_pipeline_runner: PipelineRunner | None = None


def get_pipeline_store() -> PipelineStore:
    """Return the PipelineStore singleton."""
    global _pipeline_store
    if _pipeline_store is None:
        _pipeline_store = PipelineStore()
    return _pipeline_store


def get_pipeline_runner() -> PipelineRunner:
    """Return the PipelineRunner singleton."""
    global _pipeline_runner
    if _pipeline_runner is None:
        _pipeline_runner = PipelineRunner()
    return _pipeline_runner
