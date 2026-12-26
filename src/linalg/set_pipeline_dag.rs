// Copyright (c) 2026 the Sarita project authors
//
// set_pipeline_dag.rs — Generic Directed Acyclic Graph (DAG) evaluator for Set-Theoretic pipelines.

use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use serde::{Deserialize, Serialize};

use super::set_algebra::{SetOperation, SetTheory};

/// A stage (node) in a Set-Theoretic pipeline graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetPipelineStage<ID: Eq + Hash, Element: Eq + Hash> {
    /// Unique stage identifier.
    pub id: ID,
    /// The set of elements matching this stage's own criterion when evaluated over the full universe.
    pub standalone_matches: HashSet<Element>,
    /// Whether this stage is active in the pipeline.
    pub is_enabled: bool,
    /// Deterministic ordering index used for tie-breaking when combining root or sink branches.
    pub order_index: i32,
}

impl<ID: Eq + Hash, Element: Eq + Hash> SetPipelineStage<ID, Element> {
    /// Creates a new `SetPipelineStage`.
    #[must_use]
    pub fn new(id: ID, matches: HashSet<Element>, enabled: bool, order: i32) -> Self {
        Self {
            id,
            standalone_matches: matches,
            is_enabled: enabled,
            order_index: order,
        }
    }
}

/// A directed set-operation edge (`source_id ──[operation]──► target_id`) in a Set-Theoretic pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SetPipelineEdge<ID: Eq + Hash> {
    /// Source stage identifier.
    pub source_id: ID,
    /// Target stage (or sink) identifier.
    pub target_id: ID,
    /// Set operation applied along this edge.
    pub operation: SetOperation,
}

impl<ID: Eq + Hash> SetPipelineEdge<ID> {
    /// Creates a new `SetPipelineEdge`.
    #[must_use]
    pub fn new(source_id: ID, target_id: ID, operation: SetOperation) -> Self {
        Self {
            source_id,
            target_id,
            operation,
        }
    }
}

/// Per-stage cardinality and set-flow telemetry produced by `SetPipelineDAGEngine`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetStageTelemetry<Element: Eq + Hash> {
    /// True if at least one active upstream stage feeds into this stage.
    pub is_connected_upstream: bool,
    /// Combined upstream set entering this stage (empty if `!is_connected_upstream`).
    pub input_set: HashSet<Element>,
    /// Standalone set of elements matching this stage's own predicate over the full universe.
    pub standalone_match_set: HashSet<Element>,
    /// Final output set leaving this stage after applying incoming set operation(s).
    pub output_set: HashSet<Element>,
    /// The primary set operation applied at this stage's input port (`None` if root stage).
    pub primary_incoming_operation: Option<SetOperation>,
}

impl<Element: Eq + Hash> SetStageTelemetry<Element> {
    /// Number of elements entering this stage.
    #[must_use]
    pub fn input_count(&self) -> usize {
        self.input_set.len()
    }
    /// Number of standalone matches for this stage.
    #[must_use]
    pub fn match_count(&self) -> usize {
        self.standalone_match_set.len()
    }
    /// Number of elements leaving this stage.
    #[must_use]
    pub fn output_count(&self) -> usize {
        self.output_set.len()
    }
    /// Signed cardinality delta (`output_count - input_count`).
    #[must_use]
    pub fn delta_from_input(&self) -> isize {
        (self.output_count() as isize) - (self.input_count() as isize)
    }
}

/// Complete evaluation result of a `SetPipelineDAG`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetPipelineEvaluation<ID: Eq + Hash, Element: Eq + Hash> {
    /// Telemetry keyed by stage ID.
    pub stage_telemetry: HashMap<ID, SetStageTelemetry<Element>>,
    /// Final consolidated set at the pipeline sink.
    pub consolidated_output: HashSet<Element>,
    /// Topologically sorted active stage IDs.
    pub topological_order: Vec<ID>,
    /// True if a cycle was detected and automatically broken during evaluation.
    pub had_cycle: bool,
}

/// Evaluates directed acyclic graphs (DAGs) of set operations (`INTERSECT`, `SUBTRACT`, `UNION`, `SYM_DIFF`).
#[derive(Debug, Clone, Copy)]
pub struct SetPipelineDAGEngine;

impl SetPipelineDAGEngine {
    /// Evaluates a pipeline of stages and directed set-operation edges.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn evaluate<ID, Element>(
        stages: &[SetPipelineStage<ID, Element>],
        edges: &[SetPipelineEdge<ID>],
        sink_id: Option<&ID>,
        universe: &HashSet<Element>,
        default_leaf_merge_operation: SetOperation,
    ) -> SetPipelineEvaluation<ID, Element>
    where
        ID: Eq + Hash + Clone,
        Element: Eq + Hash + Clone,
    {
        let mut active_stages: Vec<&SetPipelineStage<ID, Element>> =
            stages.iter().filter(|s| s.is_enabled).collect();
        active_stages.sort_by_key(|s| s.order_index);
        if active_stages.is_empty() {
            return SetPipelineEvaluation {
                stage_telemetry: HashMap::new(),
                consolidated_output: HashSet::new(),
                topological_order: Vec::new(),
                had_cycle: false,
            };
        }

        let stage_by_id: HashMap<ID, &SetPipelineStage<ID, Element>> =
            active_stages.iter().map(|&s| (s.id.clone(), s)).collect();
        let valid_ids: HashSet<ID> = stage_by_id.keys().cloned().collect();

        let stage_edges: Vec<&SetPipelineEdge<ID>> = edges
            .iter()
            .filter(|e| {
                e.source_id != e.target_id
                    && valid_ids.contains(&e.source_id)
                    && valid_ids.contains(&e.target_id)
            })
            .collect();
        let sink_edges: Vec<&SetPipelineEdge<ID>> = edges
            .iter()
            .filter(|e| sink_id == Some(&e.target_id) && valid_ids.contains(&e.source_id))
            .collect();

        let mut in_degree: HashMap<ID, isize> = active_stages
            .iter()
            .map(|s| (s.id.clone(), 0isize))
            .collect();
        let mut outgoing: HashMap<ID, Vec<&SetPipelineEdge<ID>>> = HashMap::new();
        let mut incoming: HashMap<ID, Vec<&SetPipelineEdge<ID>>> = HashMap::new();
        for &edge in &stage_edges {
            let (s, t) = (edge.source_id.clone(), edge.target_id.clone());
            *in_degree.entry(t.clone()).or_insert(0) += 1;
            outgoing.entry(s).or_default().push(edge);
            incoming.entry(t).or_default().push(edge);
        }

        let mut topo_order: Vec<ID> = Vec::with_capacity(active_stages.len());
        let mut visited: HashSet<ID> = HashSet::with_capacity(active_stages.len());
        let mut had_cycle = false;

        while topo_order.len() < active_stages.len() {
            let ready = active_stages.iter().find(|s| {
                !visited.contains(&s.id) && in_degree.get(&s.id).copied().unwrap_or(0) <= 0
            });
            let next_stage = if let Some(&s) = ready {
                s
            } else {
                had_cycle = true;
                let Some(&s) = active_stages.iter().find(|s| !visited.contains(&s.id)) else {
                    break;
                };
                s
            };
            visited.insert(next_stage.id.clone());
            topo_order.push(next_stage.id.clone());
            if let Some(out_edges) = outgoing.get(&next_stage.id) {
                for edge in out_edges {
                    if let Some(deg) = in_degree.get_mut(&edge.target_id) {
                        *deg -= 1;
                    }
                }
            }
        }

        let mut telemetry: HashMap<ID, SetStageTelemetry<Element>> = HashMap::new();
        let empty_set: HashSet<Element> = HashSet::new();
        for stage_id in &topo_order {
            let Some(&stage) = stage_by_id.get(stage_id) else {
                continue;
            };
            let inc_edges: Vec<&SetPipelineEdge<ID>> = incoming
                .get(stage_id)
                .map(|list| {
                    list.iter()
                        .copied()
                        .filter(|e| telemetry.contains_key(&e.source_id))
                        .collect()
                })
                .unwrap_or_default();

            let tel = if inc_edges.is_empty() {
                SetStageTelemetry {
                    is_connected_upstream: false,
                    input_set: HashSet::new(),
                    standalone_match_set: stage.standalone_matches.clone(),
                    output_set: stage.standalone_matches.clone(),
                    primary_incoming_operation: None,
                }
            } else {
                let (mut combined_input, mut current_output) = (HashSet::new(), HashSet::new());
                for (idx, edge) in inc_edges.iter().enumerate() {
                    let src_out = telemetry
                        .get(&edge.source_id)
                        .map_or(&empty_set, |t| &t.output_set);
                    let branch =
                        SetTheory::apply(edge.operation, src_out, &stage.standalone_matches);
                    if idx == 0 {
                        combined_input.clone_from(src_out);
                        current_output = branch;
                    } else {
                        combined_input.extend(src_out.iter().cloned());
                        current_output =
                            SetTheory::apply(SetOperation::Intersect, &current_output, &branch);
                    }
                }
                SetStageTelemetry {
                    is_connected_upstream: true,
                    input_set: combined_input,
                    standalone_match_set: stage.standalone_matches.clone(),
                    output_set: current_output,
                    primary_incoming_operation: inc_edges.first().map(|e| e.operation),
                }
            };
            telemetry.insert(stage_id.clone(), tel);
        }

        let stages_with_outgoing: HashSet<ID> =
            stage_edges.iter().map(|e| e.source_id.clone()).collect();
        let stages_wired_to_sink: HashSet<ID> =
            sink_edges.iter().map(|e| e.source_id.clone()).collect();
        let (mut consolidated, mut seeded) = (HashSet::new(), false);

        for edge in &sink_edges {
            if let Some(src_tel) = telemetry.get(&edge.source_id) {
                consolidated = if seeded {
                    SetTheory::apply(edge.operation, &consolidated, &src_tel.output_set)
                } else {
                    seeded = true;
                    if edge.operation == SetOperation::Subtract && !universe.is_empty() {
                        SetTheory::apply(SetOperation::Subtract, universe, &src_tel.output_set)
                    } else {
                        src_tel.output_set.clone()
                    }
                };
            }
        }
        for stage in &active_stages {
            if stages_with_outgoing.contains(&stage.id) || stages_wired_to_sink.contains(&stage.id)
            {
                continue;
            }
            if let Some(leaf_tel) = telemetry.get(&stage.id) {
                let op = default_leaf_merge_operation;
                consolidated = if seeded {
                    SetTheory::apply(op, &consolidated, &leaf_tel.output_set)
                } else {
                    seeded = true;
                    leaf_tel.output_set.clone()
                };
            }
        }

        SetPipelineEvaluation {
            stage_telemetry: telemetry,
            consolidated_output: consolidated,
            topological_order: topo_order,
            had_cycle,
        }
    }
}
