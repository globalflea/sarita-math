// Copyright (c) 2026 the Sarita project authors
//
// set_algebra.rs
// sarita_math::linalg
//
// Canonical Set-Theoretic operations (Intersection, Set Difference / Subtract,
// Union, Symmetric Difference, Relative Complement), similarity coefficients
// (Jaccard, Overlap, Sørensen-Dice), and vectorized Boolean mask algebra.

use std::collections::HashSet;
use std::hash::Hash;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Canonical binary set operations for set algebra and directed dataflow pipelines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SetOperation {
    /// Set Intersection ($A \cap B$): elements belonging to both $A$ and $B$.
    Intersect,
    /// Set Difference / Relative Complement ($A \setminus B$): elements in $A$ that are not in $B$.
    Subtract,
    /// Set Union ($A \cup B$): elements belonging to $A$ or $B$ (or both).
    Union,
    /// Symmetric Difference ($A \triangle B$): elements belonging to either $A$ or $B$, but not their intersection.
    SymmetricDifference,
}

impl SetOperation {
    /// Returns all canonical set operations in declaration order.
    #[must_use]
    pub const fn all() -> [Self; 4] {
        [
            Self::Intersect,
            Self::Subtract,
            Self::Union,
            Self::SymmetricDifference,
        ]
    }

    /// Canonical wire string representation (`"INTERSECT"`, `"SUBTRACT"`, `"UNION"`, `"SYM_DIFF"`).
    #[must_use]
    pub const fn raw_value(self) -> &'static str {
        match self {
            Self::Intersect => "INTERSECT",
            Self::Subtract => "SUBTRACT",
            Self::Union => "UNION",
            Self::SymmetricDifference => "SYM_DIFF",
        }
    }

    /// Standard mathematical set symbol ($\cap, \setminus, \cup, \triangle$).
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Intersect => "∩",
            Self::Subtract => "∖",
            Self::Union => "∪",
            Self::SymmetricDifference => "△",
        }
    }

    /// Concise badge label for graph edges and UI pills.
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::Intersect => "∩ INTERSECT",
            Self::Subtract => "∖ SUBTRACT",
            Self::Union => "∪ UNION",
            Self::SymmetricDifference => "△ SYM DIFF",
        }
    }

    /// Canonical function identifier used in scripts.
    #[must_use]
    pub const fn math_lab_function_name(self) -> &'static str {
        match self {
            Self::Intersect => "Intersect",
            Self::Subtract => "SubtractSet",
            Self::Union => "Union",
            Self::SymmetricDifference => "SymmetricDifference",
        }
    }

    /// Formal set-theoretic description.
    #[must_use]
    pub const fn mathematical_description(self) -> &'static str {
        match self {
            Self::Intersect => "Intersection (A ∩ B): Keep elements in both A and B",
            Self::Subtract => "Set Difference (A ∖ B): Subtract elements matching B from A",
            Self::Union => "Union (A ∪ B): Combine elements from A and B",
            Self::SymmetricDifference => {
                "Symmetric Difference (A △ B): Elements in A or B, excluding A ∩ B"
            }
        }
    }

    /// Whether the operation is commutative ($A \text{ op } B = B \text{ op } A$).
    #[must_use]
    pub const fn is_commutative(self) -> bool {
        match self {
            Self::Intersect | Self::Union | Self::SymmetricDifference => true,
            Self::Subtract => false,
        }
    }

    /// Parses a string token (including mathematical symbols and SQL/Boolean aliases) into a `SetOperation`.
    #[must_use]
    pub fn from_token(token: &str) -> Self {
        match token.trim().to_uppercase().as_str() {
            "SUBTRACT" | "DIFFERENCE" | "EXCEPT" | "COMPLEMENT" | "AND NOT" | "∖" | "-" => {
                Self::Subtract
            }
            "UNION" | "OR" | "∪" => Self::Union,
            "SYM_DIFF" | "SYMMETRIC_DIFFERENCE" | "XOR" | "△" | "⊕" => {
                Self::SymmetricDifference
            }
            _ => Self::Intersect,
        }
    }
}

impl Serialize for SetOperation {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.raw_value())
    }
}

impl<'de> Deserialize<'de> for SetOperation {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Ok(Self::from_token(&raw))
    }
}

/// Pure generic Set-Theoretic algebra, similarity metrics, and boolean mask evaluators.
#[derive(Debug, Clone, Copy)]
pub struct SetTheory;

impl SetTheory {
    /// Evaluates a binary `SetOperation` on two `HashSet<T>` operands.
    #[must_use]
    pub fn apply<T: Eq + Hash + Clone>(
        operation: SetOperation,
        lhs: &HashSet<T>,
        rhs: &HashSet<T>,
    ) -> HashSet<T> {
        match operation {
            SetOperation::Intersect => lhs.intersection(rhs).cloned().collect(),
            SetOperation::Subtract => lhs.difference(rhs).cloned().collect(),
            SetOperation::Union => lhs.union(rhs).cloned().collect(),
            SetOperation::SymmetricDifference => lhs.symmetric_difference(rhs).cloned().collect(),
        }
    }

    /// Evaluates a binary `SetOperation` on two ordered sequences while preserving first-seen element order in $O(|A| + |B|)$.
    #[must_use]
    pub fn apply_ordered<T: Eq + Hash + Clone>(
        operation: SetOperation,
        lhs: &[T],
        rhs: &[T],
    ) -> Vec<T> {
        let lhs_set: HashSet<&T> = lhs.iter().collect();
        let rhs_set: HashSet<&T> = rhs.iter().collect();
        let mut seen: HashSet<T> = HashSet::new();
        let mut output: Vec<T> = Vec::new();

        match operation {
            SetOperation::Intersect => {
                for item in lhs {
                    if rhs_set.contains(item) && seen.insert(item.clone()) {
                        output.push(item.clone());
                    }
                }
            }
            SetOperation::Subtract => {
                for item in lhs {
                    if !rhs_set.contains(item) && seen.insert(item.clone()) {
                        output.push(item.clone());
                    }
                }
            }
            SetOperation::Union => {
                for item in lhs.iter().chain(rhs.iter()) {
                    if seen.insert(item.clone()) {
                        output.push(item.clone());
                    }
                }
            }
            SetOperation::SymmetricDifference => {
                for item in lhs {
                    if !rhs_set.contains(item) && seen.insert(item.clone()) {
                        output.push(item.clone());
                    }
                }
                for item in rhs {
                    if !lhs_set.contains(item) && seen.insert(item.clone()) {
                        output.push(item.clone());
                    }
                }
            }
        }
        output
    }

    /// Computes the relative complement of $A$ with respect to universe $U$ ($U \setminus A$).
    #[must_use]
    pub fn complement<T: Eq + Hash + Clone>(set: &HashSet<T>, universe: &HashSet<T>) -> HashSet<T> {
        universe.difference(set).cloned().collect()
    }

    /// Computes the Jaccard Similarity Index $J(A, B) = \frac{|A \cap B|}{|A \cup B|} \in [0, 1]$.
    /// Returns `1.0` when both sets are empty.
    #[must_use]
    pub fn jaccard_similarity<T: Eq + Hash>(a: &HashSet<T>, b: &HashSet<T>) -> f64 {
        if a.is_empty() && b.is_empty() {
            return 1.0;
        }
        let intersection_count = a.intersection(b).count();
        let union_count = a.len() + b.len() - intersection_count;
        if union_count == 0 {
            return 0.0;
        }
        (intersection_count as f64) / (union_count as f64)
    }

    /// Computes the Szymkiewicz–Simpson Overlap Coefficient $\frac{|A \cap B|}{\min(|A|, |B|)} \in [0, 1]$.
    #[must_use]
    pub fn overlap_coefficient<T: Eq + Hash>(a: &HashSet<T>, b: &HashSet<T>) -> f64 {
        let min_count = a.len().min(b.len());
        if min_count == 0 {
            return if a.is_empty() && b.is_empty() {
                1.0
            } else {
                0.0
            };
        }
        (a.intersection(b).count() as f64) / (min_count as f64)
    }

    /// Computes the Sørensen–Dice Coefficient $\frac{2|A \cap B|}{|A| + |B|} \in [0, 1]$.
    #[must_use]
    pub fn dice_coefficient<T: Eq + Hash>(a: &HashSet<T>, b: &HashSet<T>) -> f64 {
        let total = a.len() + b.len();
        if total == 0 {
            return 1.0;
        }
        ((2 * a.intersection(b).count()) as f64) / (total as f64)
    }

    /// Applies a `SetOperation` element-wise across two boolean indicator masks.
    #[must_use]
    pub fn apply_mask(operation: SetOperation, lhs: &[bool], rhs: &[bool]) -> Vec<bool> {
        let count = lhs.len().min(rhs.len());
        (0..count)
            .map(|i| {
                let a = lhs[i];
                let b = rhs[i];
                match operation {
                    SetOperation::Intersect => a && b,
                    SetOperation::Subtract => a && !b,
                    SetOperation::Union => a || b,
                    SetOperation::SymmetricDifference => a != b,
                }
            })
            .collect()
    }
}
