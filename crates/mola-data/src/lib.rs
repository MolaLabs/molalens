//! One-pass column profiler with an evenly sampled set of finite values.
//! ```
//! let mut col = mola_data::Column::new(1024, 42);
//! col.ingest(&[1.,2.,f64::NAN]);
//! assert_eq!(col.sample(), &[1.,2.]);
//! ```
pub mod vision;
use mola_core::Moments;

pub struct Column {
    moments: Moments,
    reservoir: Vec<f64>,
    capacity: usize,
    seen: u64,
    next: u64,
    state: u64,
    weight: f64,
}

impl Column {
    pub fn new(capacity: usize, seed: u64) -> Self {
        Self {
            moments: Moments::default(),
            reservoir: Vec::new(),
            capacity,
            seen: 0,
            next: 0,
            state: seed,
            weight: 1.0,
        }
    }

    fn uniform(&mut self) -> f64 {
        // SplitMix64, mapped to the open interval (0, 1).
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((z ^ (z >> 31)) >> 12) as f64 + 0.5) / 4503599627370496.
    }

    fn select(&mut self, value: f64) {
        if self.reservoir.len() < self.capacity {
            self.reservoir.push(value);
        } else {
            let slot = (self.uniform() * self.capacity as f64) as usize;
            self.reservoir[slot] = value;
        }
        self.next += 1;
        if self.reservoir.len() == self.capacity {
            // Algorithm L skips unselected positions between replacements.
            self.weight *= (self.uniform().ln() / self.capacity as f64).exp();
            let skip = (self.uniform().ln() / (-self.weight).ln_1p()).floor() as u64;
            self.next = self.next.saturating_add(skip);
        }
    }

    pub fn ingest<T: Copy + Into<f64>>(&mut self, values: &[T]) {
        self.moments.ingest(values);
        if self.capacity == 0 {
            return;
        }
        let end = self.moments.result().0;
        if end - self.seen == values.len() as u64 {
            while self.next < end {
                self.select(values[(self.next - self.seen) as usize].into());
            }
        } else if self.next < end {
            for &value in values {
                let v = value.into();
                if v.is_finite() {
                    if self.seen == self.next {
                        self.select(v);
                    }
                    self.seen += 1;
                }
            }
        }
        self.seen = end;
    }
    pub fn sample(&self) -> &[f64] {
        &self.reservoir
    }
    pub fn moments(&self) -> &Moments {
        &self.moments
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stable_across_batches() {
        let v: Vec<_> = (0..100_000)
            .map(|i| if i % 17 == 0 { f64::NAN } else { i as f64 })
            .collect();
        let mut a = Column::new(256, 123);
        let mut b = Column::new(256, 123);
        a.ingest(&v);
        for chunk in v.chunks(211) {
            b.ingest(chunk);
        }
        assert_eq!(a.sample(), b.sample());
        assert_eq!(a.sample().len(), 256);
        assert!(a.sample().iter().all(|v| v.is_finite()));
        assert!(a.sample().iter().any(|&v| v > 95000.));
    }
}
