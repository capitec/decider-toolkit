# API reference

The public API, generated from the docstrings and grouped by what you use each name for.

## Build steps

::: decikit.step

::: decikit.frame_step

::: decikit.flow

::: decikit.dag

::: decikit.branch

::: decikit.loop

::: decikit.each

::: decikit.optimise

::: decikit.EachMode

::: decikit.allow_fallback

::: decikit.helper

::: decikit.param

::: decikit.param_table

::: decikit.missing_as

::: decikit.ParamTable

::: decikit.load_flow

## Configurable steps

::: decikit.TreeConfig

::: decikit.DecisionTableConfig

::: decikit.ScorecardConfig

## Run

::: decikit.Engine

::: decikit.Executable

::: decikit.describe

## Extend

::: decikit.Step

::: decikit.ConfigurableStep

::: decikit.Value

::: decikit.ParamRef

::: decikit.StepRef

## Errors

::: decikit.DecikitError

::: decikit.FallbackWarning

::: decikit.HiddenStateWarning

::: decikit.ShadowedTableWarning

::: decikit.StrictCompileError

## Value types

::: decikit.types.Text

::: decikit.types.decimal.Currency

::: decikit.types.decimal.Decimal

::: decikit.types.Percent

::: decikit.types.Duration

::: decikit.types.Struct

::: decikit.types.Columnar

::: decikit.types.FieldMetadata

## Serving

::: decikit._tooling.serving.RequestHandler

## Config store

::: decikit.pipeline.config.ConfigStore

::: decikit.pipeline.config.JsonFileStore

::: decikit.pipeline.config.Version

::: decikit.pipeline.config.VersionPart

::: decikit.pipeline.config.VersionedConfig

## Debug

::: decikit.pipeline._engine.debug.Session

::: decikit.pipeline._engine.debug.RunSummary

::: decikit.pipeline._engine.debug.Event

::: decikit.pipeline._engine.debug.Paused

::: decikit.pipeline._engine.debug.NodeStarted

::: decikit.pipeline._engine.debug.NodeFinished

::: decikit.pipeline._engine.debug.NodeVisited

::: decikit.pipeline._engine.debug.Overridden

::: decikit.pipeline._engine.debug.Edited

::: decikit.pipeline._engine.debug.ParamsValidated

::: decikit.pipeline._engine.debug.RunStarted

::: decikit.pipeline._engine.debug.RunFinished

::: decikit.pipeline._engine.debug.ReloadFailed

::: decikit.pipeline._engine.debug.WarningEvent

::: decikit.pipeline._engine.debug.ErrorEvent

## Trace

::: decikit.pipeline._engine.trace.TraceSink

::: decikit.pipeline._engine.trace.TraceEvent

::: decikit.pipeline._engine.trace.Kind

::: decikit.pipeline._engine.trace.Adapter

::: decikit.pipeline._engine.trace.PassThroughAdapter

::: decikit.pipeline._engine.trace.TraceLossError

## Lab: data

::: decikit.lab._load.read

::: decikit.lab._formats.scan

::: decikit.lab._load.LoadedData

::: decikit.lab._input.InputFingerprint

::: decikit.lab._load.LoadError

## Lab: checks

::: decikit.lab.checks.run

::: decikit.lab.checks.standard

::: decikit.lab.checks.catalogue

::: decikit.lab.checks.check

::: decikit.lab.checks.Check

::: decikit.lab.checks.CheckContext

::: decikit.lab.checks.Finding

::: decikit.lab.checks.Severity

::: decikit.lab.checks.Report

::: decikit.lab.checks.SkippedCheck

::: decikit.lab.checks.Suppression

## Lab: diff and proof

::: decikit.lab.diff.structure

::: decikit.lab.diff.outputs

::: decikit.lab.diff.revisions

::: decikit.lab.diff.prove

::: decikit.lab.diff.Revisions

::: decikit.lab.diff.StructureDiff

::: decikit.lab.diff.OutputDiff

::: decikit.lab.diff.Proof

::: decikit.lab.diff.SmtEvidence

::: decikit.lab.diff.StepChange

::: decikit.lab.diff.StepMove

::: decikit.lab.diff.EdgeChange

::: decikit.lab.diff.ParamChange

::: decikit.lab.diff.ColumnDiff

## Lab: testing

::: decikit.lab.testing.assert_equivalent

::: decikit.lab.testing.corpus

::: decikit.lab.testing.no_recompile

## Lab: experiments

::: decikit.lab.experiments.Experiment

::: decikit.lab.experiments.ExperimentDef

::: decikit.lab.experiments.ExperimentResult

::: decikit.lab.experiments.Scenario

::: decikit.lab.experiments.ScenarioResult

::: decikit.lab.experiments.RunStatus

::: decikit.lab.experiments.run

::: decikit.lab.experiments.start

::: decikit.lab.experiments.validate

## Lab: references

::: decikit.lab.resolve_step

::: decikit.lab.source_location

::: decikit.lab.FlowDescription

::: decikit.lab.FlowRef

::: decikit.lab.StepRef

::: decikit.lab.EdgeRef

::: decikit.lab.ValueSlotRef

::: decikit.lab.RecordRef

## Trees and expressions

::: decikit.analytics.trees.TreeConfig

::: decikit.analytics.trees.expr_condition

::: decikit.analytics.trees.Route

::: decikit.analytics.trees.Visit

## Flow files

::: decikit.pipeline.steps.flowfile.load_flow

::: decikit.pipeline.steps.flowfile.read_flow

::: decikit.pipeline.steps.flowfile.components
