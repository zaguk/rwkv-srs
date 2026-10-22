//! Narrow-domain exponential for V5o's long-lived processing state.
//!
//! This changes neither the decay equation nor its inputs. V1/binary model and the
//! observational fused predictor retain their independently qualified shaders.

use anyhow::{ensure, Result};

pub(super) const DECAY_EXP: &str = r#"
// The decay exponent is in [-exp(-0.5), 0]. Degree-10 Taylor truncation
// is below 1.1e-10 over that domain; explicit FMA keeps the final near-one
// result from depending on the adapter's general-purpose exp approximation.
fn v5o_decay_exp(x: f32) -> f32 {
    var p = 1.0 / 3628800.0;
    p = fma(x, p, 1.0 / 362880.0);
    p = fma(x, p, 1.0 / 40320.0);
    p = fma(x, p, 1.0 / 5040.0);
    p = fma(x, p, 1.0 / 720.0);
    p = fma(x, p, 1.0 / 120.0);
    p = fma(x, p, 1.0 / 24.0);
    p = fma(x, p, 1.0 / 6.0);
    p = fma(x, p, 0.5);
    p = fma(x, p, 1.0);
    return fma(x, p, 1.0);
}
"#;

pub(super) enum DecaySite {
    Scan,
    Module,
}

pub(super) fn shader_source(source: String, site: DecaySite) -> Result<String> {
    let expression = "exp(-exp(-0.5 - softplus))";
    let target = match site {
        DecaySite::Scan => expression,
        // The fused observational predictor has its own assignment with
        // `index`, not `lane`. Do not rewrite that independent path.
        DecaySite::Module => "tmp1[D_OFFSET + lane] = exp(-exp(-0.5 - softplus));",
    };
    ensure!(
        source.matches(target).count() == 1,
        "V5o decay template changed"
    );
    let replacement = target.replace(expression, "v5o_decay_exp(-exp(-0.5 - softplus))");
    // Append after enable directives, which must precede all declarations.
    Ok(format!(
        "{}\n{DECAY_EXP}",
        source.replace(target, &replacement)
    ))
}
