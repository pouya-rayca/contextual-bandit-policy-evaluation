//! Independent numerical check over the tabular projection exported by Python.
use std::io::{self, BufRead};

const WIDTH: usize = 3;
fn parse(line: &str) -> Result<Vec<f64>, String> {
    let values = line
        .split('\t')
        .map(|s| s.parse::<f64>().map_err(|_| format!("invalid number: {s}")))
        .collect::<Result<Vec<_>, _>>()?;
    if values.len() != WIDTH || !values.iter().all(|v| v.is_finite()) {
        return Err(format!("expected {WIDTH} finite numbers per row"));
    }
    Ok(values)
}

fn calculate(rows: &[Vec<f64>]) -> Result<Vec<(&'static str, f64)>, String> {
    if rows.is_empty() {
        return Err("no decisions".into());
    }
    let (mut reward, mut mass, mut square) = (0., 0., 0.);
    for x in rows {
        if x[0] <= 0. || x[0] > 1. || !(0.0..=1.0).contains(&x[1]) {
            return Err("invalid propensity".into());
        }
        let ratio = x[1] / x[0];
        mass += ratio;
        square += ratio * ratio;
        reward += ratio * x[2];
    }
    let ess = if square == 0. {
        0.
    } else {
        mass * mass / square
    };
    Ok(vec![
        ("ips", reward / rows.len() as f64),
        ("effective_size", ess),
    ])
}

fn main() -> Result<(), String> {
    let mut rows = Vec::new();
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        rows.push(parse(&line).map_err(|e| format!("line {}: {e}", i + 1))?);
    }
    let metrics = calculate(&rows)?;
    for (key, value) in metrics {
        if !value.is_finite() {
            return Err(format!("non-finite output for {key}"));
        }
        println!("{key}\t{value:.17e}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_width() {
        assert!(parse("").is_err());
        assert!(parse(&vec!["0"; WIDTH + 1].join("\t")).is_err())
    }
    #[test]
    fn rejects_nonfinite() {
        assert!(parse(&vec!["NaN"; WIDTH].join("\t")).is_err())
    }
    #[test]
    fn analytic_case() {
        assert_eq!(calculate(&[vec![0.5, 1., 3.]]).unwrap()[0].1, 6.);
    }
}
