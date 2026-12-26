// Copyright (c) 2026 the Sarita project authors
//! Integration tests for set-theoretic algebra, similarity coefficients, and pipeline DAG evaluation.

use std::collections::HashSet;

use sarita_math::{
    SetOperation, SetPipelineDAGEngine, SetPipelineEdge, SetPipelineStage, SetTheory,
};

fn make_set<'a>(items: &[&'a str]) -> HashSet<&'a str> {
    items.iter().copied().collect()
}

#[test]
fn test_binary_set_operations() {
    let a = make_set(&["AAPL", "MSFT", "NVDA", "TSM"]);
    let b = make_set(&["NVDA", "TSM", "AMD", "AVGO"]);

    assert_eq!(
        SetTheory::apply(SetOperation::Intersect, &a, &b),
        make_set(&["NVDA", "TSM"])
    );
    assert_eq!(
        SetTheory::apply(SetOperation::Subtract, &a, &b),
        make_set(&["AAPL", "MSFT"])
    );
    assert_eq!(
        SetTheory::apply(SetOperation::Subtract, &b, &a),
        make_set(&["AMD", "AVGO"])
    );
    assert_eq!(
        SetTheory::apply(SetOperation::Union, &a, &b),
        make_set(&["AAPL", "MSFT", "NVDA", "TSM", "AMD", "AVGO"])
    );
    assert_eq!(
        SetTheory::apply(SetOperation::SymmetricDifference, &a, &b),
        make_set(&["AAPL", "MSFT", "AMD", "AVGO"])
    );
}

#[test]
fn test_ordered_and_similarity_metrics() {
    let a = ["AAPL", "MSFT", "NVDA"];
    let b = ["NVDA", "AMD", "AAPL"];

    assert_eq!(
        SetTheory::apply_ordered(SetOperation::Intersect, &a, &b),
        vec!["AAPL", "NVDA"]
    );
    assert_eq!(
        SetTheory::apply_ordered(SetOperation::Subtract, &a, &b),
        vec!["MSFT"]
    );
    assert_eq!(
        SetTheory::apply_ordered(SetOperation::Union, &a, &b),
        vec!["AAPL", "MSFT", "NVDA", "AMD"]
    );
    assert_eq!(
        SetTheory::apply_ordered(SetOperation::SymmetricDifference, &a, &b),
        vec!["MSFT", "AMD"]
    );

    let set_a = make_set(&a);
    let set_b = make_set(&b);
    assert!((SetTheory::jaccard_similarity(&set_a, &set_b) - 0.5).abs() < 1e-9);
    assert!((SetTheory::overlap_coefficient(&set_a, &set_b) - (2.0 / 3.0)).abs() < 1e-9);
    assert!((SetTheory::dice_coefficient(&set_a, &set_b) - (4.0 / 6.0)).abs() < 1e-9);

    let mask_a = [true, true, false, false];
    let mask_b = [true, false, true, false];
    assert_eq!(
        SetTheory::apply_mask(SetOperation::SymmetricDifference, &mask_a, &mask_b),
        vec![false, true, true, false]
    );
}

#[test]
fn test_set_pipeline_dag_evaluation() {
    let stages = vec![
        SetPipelineStage::new("roic", make_set(&["AAPL", "MSFT", "NVDA", "META"]), true, 0),
        SetPipelineStage::new("breakout", make_set(&["NVDA", "META", "AMD"]), true, 1),
        SetPipelineStage::new("highDebt", make_set(&["META", "BA"]), true, 2),
    ];

    let edges = vec![
        SetPipelineEdge::new("roic", "breakout", SetOperation::Intersect),
        SetPipelineEdge::new("breakout", "highDebt", SetOperation::Subtract),
        SetPipelineEdge::new("highDebt", "SINK", SetOperation::Intersect),
    ];

    let evaluation = SetPipelineDAGEngine::evaluate(
        &stages,
        &edges,
        Some(&"SINK"),
        &HashSet::new(),
        SetOperation::Intersect,
    );

    assert!(!evaluation.had_cycle);
    let roic_tel = &evaluation.stage_telemetry["roic"];
    assert!(!roic_tel.is_connected_upstream);
    assert_eq!(roic_tel.output_count(), 4);

    let breakout_tel = &evaluation.stage_telemetry["breakout"];
    assert!(breakout_tel.is_connected_upstream);
    assert_eq!(breakout_tel.input_count(), 4);
    assert_eq!(breakout_tel.match_count(), 3);
    assert_eq!(breakout_tel.output_set, make_set(&["NVDA", "META"]));

    let debt_tel = &evaluation.stage_telemetry["highDebt"];
    assert_eq!(debt_tel.input_count(), 2);
    assert_eq!(debt_tel.output_set, make_set(&["NVDA"]));
    assert_eq!(evaluation.consolidated_output, make_set(&["NVDA"]));
}
