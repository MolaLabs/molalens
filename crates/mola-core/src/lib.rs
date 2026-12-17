//! Mergeable, finite-only statistics for contiguous CPU buffers.
//! ```
//! let mut stats = mola_core::Moments::default();
//! stats.ingest(&[1_f32, 2., 3.]);
//! assert_eq!(stats.result().0, 3);
//! ```
#[derive(Default, Clone, Copy)]
pub struct Moments {
    n: u64,
    mean: f64,
    m2: f64,
    zeros: u64,
    nan: u64,
    inf: u64,
    lo: f64,
    hi: f64,
}

impl Moments {
    fn push(&mut self, x: f64) {
        if !x.is_finite() {
            if x.is_nan() {
                self.nan += 1;
            } else {
                self.inf += 1;
            }
            return;
        }
        if self.n == 0 {
            self.lo = x;
            self.hi = x;
        }
        self.n += 1;
        self.zeros += u64::from(x == 0.);
        self.lo = self.lo.min(x);
        self.hi = self.hi.max(x);
        let diff = x - self.mean;
        self.mean += diff / self.n as f64;
        self.m2 += diff * (x - self.mean);
    }

    pub fn merge(&mut self, b: Self) {
        self.zeros += b.zeros;
        self.nan += b.nan;
        self.inf += b.inf;
        if b.n == 0 {
            return;
        }
        if self.n == 0 {
            *self = Self {
                zeros: self.zeros,
                nan: self.nan,
                inf: self.inf,
                ..b
            };
            return;
        }
        let n = self.n + b.n;
        let delta = b.mean - self.mean;
        self.mean += delta * b.n as f64 / n as f64;
        self.m2 += b.m2 + delta * delta * (self.n as f64 / n as f64) * b.n as f64;
        self.lo = self.lo.min(b.lo);
        self.hi = self.hi.max(b.hi);
        self.n = n;
    }

    /// Update the accumulators without retaining the input.
    pub fn ingest<T: Copy + Into<f64>>(&mut self, data: &[T]) {
        // Independent accumulators avoid a serial dependence across the batch.
        let mut lanes = [Moments::default(); 8];
        for (i, &v) in data.iter().enumerate() {
            lanes[i % 8].push(v.into());
        }
        for lane in lanes {
            self.merge(lane);
        }
    }

    /// Finite, zero, NaN and infinity counts, then mean, population SD, min, max and L2.
    pub fn result(&self) -> (u64, u64, u64, u64, Option<[f64; 5]>) {
        let s = *self;
        let values = (s.n > 0).then(|| {
            [
                s.mean,
                (s.m2.max(0.) / s.n as f64).sqrt(),
                s.lo,
                s.hi,
                (s.m2 + s.mean * s.mean * s.n as f64).sqrt(),
            ]
        });
        (s.n, s.zeros, s.nan, s.inf, values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merge_missing_partition() {
        let mut a = Moments::default();
        let mut b = Moments::default();
        a.ingest(&[f64::NAN, f64::INFINITY]);
        b.ingest(&[0., 2., 4.]);
        a.merge(b);
        let (finite, zeros, nan, inf, stats) = a.result();
        assert_eq!((finite, zeros, nan, inf), (3, 1, 1, 1));
        assert_eq!(
            stats.unwrap(),
            [2., (8_f64 / 3.).sqrt(), 0., 4., 20_f64.sqrt()]
        );
    }
}
