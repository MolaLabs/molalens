//! Exact reductions over decoded RGB pixels and semantic class IDs.

#[derive(Default, Debug)]
pub struct Channels {
    pub sum: [u64; 3],
    pub brightness: [u64; 32],
    pub squares: [u64; 3],
}

pub fn rgb(bytes: &[u8]) -> Result<Channels, &'static str> {
    if !bytes.len().is_multiple_of(3) {
        return Err("Expected RGB triples");
    }
    let mut out = Channels::default();
    for p in bytes.as_chunks::<3>().0 {
        let luma = 77 * p[0] as usize + 150 * p[1] as usize + 29 * p[2] as usize;
        out.brightness[luma >> 11] += 1;
        for (i, &v) in p.iter().enumerate() {
            let v = u64::from(v);
            out.sum[i] += v;
            out.squares[i] += v * v;
        }
    }
    Ok(out)
}

fn classes<T: Copy + Into<usize>>(pixels: &[T], size: usize) -> Vec<(usize, u64)> {
    let mut counts = vec![0u64; size];
    for &v in pixels {
        counts[v.into()] += 1;
    }
    counts
        .into_iter()
        .enumerate()
        .filter(|(_, count)| *count > 0)
        .collect()
}

pub fn labels8(ids: &[u8]) -> Vec<(usize, u64)> {
    classes(ids, 256)
}
pub fn labels16(ids: &[u16]) -> Vec<(usize, u64)> {
    classes(ids, 65536)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_channels_and_labels() {
        let c = rgb(&[0, 50, 100, 100, 150, 200]).unwrap();
        assert_eq!(c.brightness.iter().sum::<u64>(), 2);
        assert_eq!(c.sum, [100, 200, 300]);
        assert_eq!(c.squares, [10000, 25000, 50000]);
        assert!(rgb(&[5, 9]).is_err());
        assert_eq!(
            labels16(&[0u16, 501, 0, 65535]),
            vec![(0, 2), (501, 1), (65535, 1)]
        );
    }
}
