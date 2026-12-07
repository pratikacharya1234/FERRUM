//! CUDA C Code Generation from Fusion Graphs.
//!
//! Generates optimized CUDA C code for fused element-wise operations.
//! The generated code uses:
//! - `const float* __restrict__` for inputs (helps compiler optimize)
//! - Register variables for intermediates (no memory writes between ops)
//! - Flattened 1D indexing for arbitrary shapes
//! - `blockDim.x = 256`, grid = `(n + 255) / 256`

use crate::fusion::ir::{FusionGraph, FusionOp};

/// Code generator for fusion graphs.
pub struct CodeGen;

impl CodeGen {
    /// Generate CUDA C code for a fusion graph.
    ///
    /// # Arguments
    /// * `graph` - The fusion graph to compile
    /// * `kernel_name` - Name for the generated kernel function
    ///
    /// # Returns
    /// Tuple of (CUDA C source code, kernel function name)
    pub fn generate(graph: &FusionGraph, kernel_name: &str) -> (String, String) {
        let mut source = String::with_capacity(4096);

        // Kernel signature
        source.push_str(&format!(
            "extern \"C\" __global__ void {}(\n",
            kernel_name
        ));

        // Parameters. Pointers are `in_ptr_{i}` / `out_ptr_{i}`; the values
        // loaded from them are `x_{i}` and intermediates `t_{node}`. The
        // name spaces must stay disjoint: a local named like a parameter
        // (`float input_0 = input_0[idx];`) is a redeclaration NVRTC rejects.
        for i in 0..graph.inputs.len() {
            source.push_str(&format!("    const float* __restrict__ in_ptr_{},\n", i));
        }
        for i in 0..graph.outputs.len() {
            source.push_str(&format!("    float* __restrict__ out_ptr_{},\n", i));
        }

        // Total elements parameter
        source.push_str("    int n\n");
        source.push_str(") {\n");

        // Thread index computation
        source.push_str("    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n");
        source.push_str("    if (idx >= n) return;\n\n");

        // Load inputs from memory (indexed by idx)
        let mut var_names = std::collections::HashMap::new();
        for (i, &input_idx) in graph.inputs.iter().enumerate() {
            let var = format!("x_{}", i);
            source.push_str(&format!("    float {} = in_ptr_{}[idx];\n", var, i));
            var_names.insert(input_idx, var);
        }

        // Generate intermediate computations
        for (node_idx, node) in graph.nodes.iter().enumerate() {
            if graph.inputs.contains(&node_idx) {
                continue;
            }

            let output_var = format!("t_{}", node_idx);

            match &node.op {
                op if op.is_binary() => {
                    // Binary operation
                    let input_a = &var_names[&node.inputs[0]];
                    let input_b = &var_names[&node.inputs[1]];
                    let expr = op.cuda_expr(input_a, input_b);
                    source.push_str(&format!("    float {} = {};\n", output_var, expr));
                }
                op if !op.is_reduction() => {
                    // Unary operation
                    let input = &var_names[&node.inputs[0]];
                    let expr = op.cuda_expr(input, "");
                    source.push_str(&format!("    float {} = {};\n", output_var, expr));
                }
                op => {
                    // The partitioner never puts a reduction in a fused
                    // region; emitting a stand-in value here would compile
                    // and silently compute the wrong thing.
                    panic!("CodeGen::generate: reduction {:?} cannot be fused", op);
                }
            }

            var_names.insert(node_idx, output_var);
        }

        // Write outputs
        source.push('\n');
        for (i, &output_idx) in graph.outputs.iter().enumerate() {
            let var = &var_names[&output_idx];
            source.push_str(&format!("    out_ptr_{}[idx] = {};\n", i, var));
        }

        source.push_str("}\n");

        (source, kernel_name.to_string())
    }

    /// Generate a launch configuration for a fusion kernel.
    pub fn launch_config(n: usize) -> (u32, u32) {
        let block_size = 256u32;
        let grid_size = ((n as u32) + block_size - 1) / block_size;
        (grid_size, block_size)
    }

    /// Generate a simple binary operation kernel (for testing).
    pub fn generate_binary_op(
        op: &FusionOp,
        kernel_name: &str,
    ) -> (String, String) {
        let source = format!(
            r#"extern "C" __global__ void {kernel_name}(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n
) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float va = a[idx];
    float vb = b[idx];
    out[idx] = {};
}}"#,
            op.cuda_expr("va", "vb")
        );
        (source, kernel_name.to_string())
    }

    /// Generate a simple unary operation kernel (for testing).
    pub fn generate_unary_op(
        op: &FusionOp,
        kernel_name: &str,
    ) -> (String, String) {
        let source = format!(
            r#"extern "C" __global__ void {kernel_name}(
    const float* __restrict__ input,
    float* __restrict__ output,
    int n
) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = input[idx];
    output[idx] = {};
}}"#,
            op.cuda_expr("x", "")
        );
        (source, kernel_name.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fusion::ir::FusionGraph;

    #[test]
    fn test_generate_simple_fusion() {
        let mut graph = FusionGraph::new();
        let input0 = graph.add_input(vec![100]);
        let input1 = graph.add_input(vec![100]);
        let add = graph.add_op(FusionOp::Add, vec![input0, input1], vec![100]);
        let relu = graph.add_op(FusionOp::Relu, vec![add], vec![100]);
        graph.mark_output(relu);

        let (source, name) = CodeGen::generate(&graph, "fused_add_relu");
        assert_eq!(name, "fused_add_relu");
        assert!(source.contains("extern \"C\" __global__ void"));
        assert!(source.contains("in_ptr_0[idx]"));
        assert!(source.contains("in_ptr_1[idx]"));
        assert!(source.contains("out_ptr_0[idx]"));
    }

    #[test]
    fn test_generate_binary_op() {
        let (source, _) = CodeGen::generate_binary_op(&FusionOp::Add, "test_add");
        assert!(source.contains("(va + vb)"));
        assert!(source.contains("blockIdx.x"));
    }

    #[test]
    fn test_generate_unary_op() {
        let (source, _) = CodeGen::generate_unary_op(&FusionOp::Relu, "test_relu");
        assert!(source.contains("fmaxf(x, 0.0f)"));
    }

    #[test]
    fn test_launch_config() {
        let (grid, block) = CodeGen::launch_config(1000);
        assert_eq!(block, 256);
        assert_eq!(grid, 4); // ceil(1000/256) = 4
    }

    #[test]
    fn test_generate_complex_fusion() {
        // a + b -> mul c -> relu -> output
        let mut graph = FusionGraph::new();
        let a = graph.add_input(vec![100]);
        let b = graph.add_input(vec![100]);
        let c = graph.add_input(vec![100]);
        let add = graph.add_op(FusionOp::Add, vec![a, b], vec![100]);
        let mul = graph.add_op(FusionOp::Mul, vec![add, c], vec![100]);
        let relu = graph.add_op(FusionOp::Relu, vec![mul], vec![100]);
        graph.mark_output(relu);

        let (source, _) = CodeGen::generate(&graph, "fused_complex");
        // Should have 3 inputs and 1 output
        assert!(source.contains("const float* __restrict__ in_ptr_0"));
        assert!(source.contains("const float* __restrict__ in_ptr_1"));
        assert!(source.contains("const float* __restrict__ in_ptr_2"));
        assert!(source.contains("float* __restrict__ out_ptr_0"));
        assert_no_duplicate_identifiers(&source);
    }

    /// Every name the kernel declares: the parameters of the signature and
    /// the `float NAME =` locals of the body. Kernels this generator writes
    /// declare nothing else.
    fn declared_identifiers(source: &str) -> Vec<String> {
        let open = source.find('(').expect("kernel signature");
        let close = source.find(") {").expect("kernel body");
        let mut names: Vec<String> = source[open + 1..close]
            .split(',')
            .map(|p| p.split_whitespace().last().expect("parameter name").to_string())
            .collect();
        for line in source[close..].lines() {
            let line = line.trim_start();
            for ty in ["float ", "int "] {
                if let Some(rest) = line.strip_prefix(ty) {
                    if let Some((name, _)) = rest.split_once(" =") {
                        names.push(name.trim().to_string());
                    }
                }
            }
        }
        names
    }

    fn assert_no_duplicate_identifiers(source: &str) {
        let names = declared_identifiers(source);
        let mut seen = std::collections::HashSet::new();
        for name in &names {
            assert!(seen.insert(name), "`{name}` declared twice in:\n{source}");
        }
    }

    #[test]
    fn test_declared_identifiers_catches_the_t4_shadowing() {
        // The source NVRTC rejected on the T4 at f39a901.
        let bad = "extern \"C\" __global__ void k(\n    const float* __restrict__ input_0,\n    \
                   float* __restrict__ output_0,\n    int n\n) {\n    int idx = 0;\n    \
                   float input_0 = input_0[idx];\n}\n";
        let names = declared_identifiers(bad);
        assert_eq!(names, ["input_0", "output_0", "n", "idx", "input_0"]);
        assert!(std::panic::catch_unwind(|| assert_no_duplicate_identifiers(bad)).is_err());
    }

    #[test]
    fn test_generated_sources_have_no_duplicate_identifiers() {
        use FusionOp::*;
        // The chain the failing GPU test compiles, plus unary-only, binary-
        // only, a single input, and a graph with two outputs.
        let chains: Vec<(usize, Vec<FusionOp>)> = vec![
            (4, vec![Add, Mul, Relu, Add]),
            (1, vec![Gelu, Silu, Tanh]),
            (3, vec![Sub, Div]),
            (1, vec![]),
        ];
        for (inputs, ops) in chains {
            let graph =
                crate::fusion::build_chain_graph(&vec![vec![64]; inputs], &ops, vec![64]).unwrap();
            let (source, _) = CodeGen::generate(&graph, "fused_kernel");
            assert_no_duplicate_identifiers(&source);
            assert!(!source.contains(",\n) {"), "trailing comma:\n{source}");
        }
        let mut graph = FusionGraph::new();
        let a = graph.add_input(vec![8]);
        let b = graph.add_input(vec![8]);
        let s = graph.add_op(Add, vec![a, b], vec![8]);
        let r = graph.add_op(Relu, vec![s], vec![8]);
        graph.mark_output(s);
        graph.mark_output(r);
        let (source, _) = CodeGen::generate(&graph, "two_outputs");
        assert_no_duplicate_identifiers(&source);
        assert!(source.contains("out_ptr_1[idx]"));
    }
}
