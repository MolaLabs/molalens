//! Weight summaries and aligned checkpoint differences.
pub use mola_core::Moments;

#[derive(Default)]
pub struct Scan {
    pub stats: Moments,
    pairs: u64,
    dot: f64,
    xx: f64,
    yy: f64,
    delta: f64,
    max_delta: f64,
}

impl Scan {
    pub fn pair(&mut self, x: &[f64], y: &[f64]) -> Result<(), &'static str> {
        if x.len() != y.len() {
            return Err("Tensor lengths differ");
        }
        for (&u, &v) in x.iter().zip(y) {
            if !u.is_finite() || !v.is_finite() {
                continue;
            }
            self.dot += u * v;
            self.xx += u * u;
            self.yy += v * v;
            self.delta += (u - v) * (u - v);
            self.max_delta = self.max_delta.max((u - v).abs());
            self.pairs += 1;
        }
        Ok(())
    }

    pub fn difference(&self) -> (u64, Option<f64>, Option<f64>, Option<f64>) {
        let denom = self.xx.sqrt() * self.yy.sqrt();
        let valid = self.pairs > 0;
        (
            self.pairs,
            (denom > 0.).then(|| (self.dot / denom).clamp(-1., 1.)),
            valid.then(|| self.delta.sqrt()),
            valid.then_some(self.max_delta),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn alignment() {
        let mut scan = Scan::default();
        assert!(scan.pair(&[1., 2.], &[1.]).is_err());
        scan.pair(&[3., f64::NAN, 0.], &[0., 2., 4.]).unwrap();
        assert_eq!(scan.difference(), (2, Some(0.), Some(5.), Some(4.)));
    }
}
