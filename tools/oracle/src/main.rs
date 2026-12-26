//! Test oracle backed by the official Pearl code.
//!
//!   pearl-oracle gen <m> <n> <k> <rank> <rows> <cols> <seed> <cert_version>
//!       Computes, with the official functions, every step of
//!       pearlhash on deterministic matrices, and writes
//!       `key=value` lines to standard output. `rows` and `cols` are
//!       comma-separated lists of indices (periodic patterns).
//!
//!   pearl-oracle verify <header_hex(76 bytes)> <cert_version> <nbits_override|-> <base64_file>
//!       Passes a plain proof to the official `verify_plain_proof`.
//!
//! The matrices come from a splitmix64 generator that the C++ reproduces:
//! value = (splitmix64() % 129) - 64, A then B^T, row by row.

use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use pearl_blake3::{MerkleTree, blake3_digest, pad_to_chunk_boundary};
use zk_pow::api::proof::{IncompleteBlockHeader, MMAType, MiningConfiguration, PeriodicPattern, SeedDerivation};
use zk_pow::api::proof_utils::compute_jackpot_hash;
use zk_pow::api::sanity_checks::extract_difficulty_bound;
use zk_pow::api::verify::verify_plain_proof;
use zk_pow::circuit::pearl_noise::compute_noise_for_indices;
use zk_pow::ffi::plain_proof::{CertificateVersion, MatrixMerkleProof, PlainProof};

struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn signal(&mut self) -> i8 {
        ((self.next() % 129) as i64 - 64) as i8
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
fn unhex(s: &str) -> Result<Vec<u8>> {
    if s.len() % 2 != 0 {
        bail!("odd-length hex");
    }
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).context("invalid hex"))
        .collect()
}
fn parse_list(s: &str) -> Result<Vec<u32>> {
    s.split(',').map(|x| x.parse::<u32>().context("invalid index")).collect()
}
fn flatten(m: &[Vec<i8>]) -> Vec<u8> {
    m.iter().flatten().map(|&x| x as u8).collect()
}
fn derivation(cert_version: u32) -> Result<SeedDerivation> {
    Ok(CertificateVersion::try_from(cert_version)?.seed_derivation())
}

fn matrix_proof(matrix: &[Vec<i8>], key: &[u8; 32], rows: &[usize], cols: usize) -> MatrixMerkleProof {
    let padded = pad_to_chunk_boundary(&flatten(matrix));
    let tree = MerkleTree::new(&padded, *key);
    let leaves = MerkleTree::compute_leaf_indices_from_rows(rows, (matrix.len(), cols));
    MatrixMerkleProof {
        proof: tree.get_multileaf_proof(&leaves),
        row_indices: rows.to_vec(),
    }
}

fn generate(args: &[String]) -> Result<()> {
    let m: usize = args[0].parse()?;
    let n: usize = args[1].parse()?;
    let k: usize = args[2].parse()?;
    let rank: usize = args[3].parse()?;
    let rows = parse_list(&args[4])?;
    let cols = parse_list(&args[5])?;
    let seed: u64 = args[6].parse()?;
    let cert_version: u32 = args[7].parse()?;
    let seed_derivation = derivation(cert_version)?;

    let header = IncompleteBlockHeader {
        version: 0x2000_0000,
        prev_block: std::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(seed as u8)),
        merkle_root: std::array::from_fn(|i| (i as u8).wrapping_mul(13).wrapping_add(1)),
        timestamp: 0x6740_0000,
        nbits: 0x207f_ffff,
    };
    let config = MiningConfiguration {
        common_dim: k as u32,
        rank: rank as u16,
        mma_type: MMAType::Int7xInt7ToInt32,
        rows_pattern: PeriodicPattern::from_list(&rows)?,
        cols_pattern: PeriodicPattern::from_list(&cols)?,
        moe: None,
    };

    let mut rng = SplitMix(seed);
    let a: Vec<Vec<i8>> = (0..m).map(|_| (0..k).map(|_| rng.signal()).collect()).collect();
    let bt: Vec<Vec<i8>> = (0..n).map(|_| (0..k).map(|_| rng.signal()).collect()).collect();

    // Same steps as `try_mine_one` (zk-pow/src/ffi/mine.rs).
    let mut key_data = Vec::new();
    key_data.extend_from_slice(&header.to_bytes());
    key_data.extend_from_slice(&config.to_bytes());
    let job_key = blake3_digest(&key_data, None);

    let raw_a = blake3_digest(&pad_to_chunk_boundary(&flatten(&a)), Some(job_key));
    let raw_b = blake3_digest(&pad_to_chunk_boundary(&flatten(&bt)), Some(job_key));
    let (bound_a, bound_b) = seed_derivation.bind_roots(&raw_a, &raw_b, m as u32, n as u32);
    let b_seed = blake3_digest(&[&job_key[..], &bound_b[..]].concat(), None);
    let a_seed = blake3_digest(&[&b_seed[..], &bound_a[..]].concat(), None);

    let all_rows: Vec<usize> = (0..m).collect();
    let all_cols: Vec<usize> = (0..n).collect();
    let noise = compute_noise_for_indices(k, rank, (b_seed, a_seed), &all_rows, &all_cols);

    println!("m={m}\nn={n}\nk={k}\nrank={rank}\ncert_version={cert_version}\nseed={seed}");
    println!("rows={}\ncols={}", args[4], args[5]);
    println!("header={}", hex(&header.to_bytes()));
    println!("config={}", hex(&config.to_bytes()));
    println!("job_key={}", hex(&job_key));
    println!("hash_a={}\nhash_b={}", hex(&raw_a), hex(&raw_b));
    println!("b_seed={}\na_seed={}", hex(&b_seed), hex(&a_seed));
    println!("noise_a_digest={}", hex(&blake3_digest(&flatten(&noise.a), None)));
    println!("noise_b_digest={}", hex(&blake3_digest(&flatten(&noise.b), None)));
    println!("noise_a_row0={}", hex(&flatten(&noise.a[..1])));

    let an: Vec<Vec<i32>> = (0..m).map(|i| (0..k).map(|l| a[i][l] as i32 + noise.a[i][l] as i32).collect()).collect();
    let bn: Vec<Vec<i32>> = (0..n).map(|j| (0..k).map(|l| bt[j][l] as i32 + noise.b[j][l] as i32).collect()).collect();

    // All tiles, in order (row offset, column offset).
    let row_offsets: Vec<u32> = (0..m as u32).filter(|&o| config.rows_pattern.offset_is_valid(o)).collect();
    let col_offsets: Vec<u32> = (0..n as u32).filter(|&o| config.cols_pattern.offset_is_valid(o)).collect();
    let rp = config.rows_pattern.to_list();
    let cp = config.cols_pattern.to_list();
    let bound = extract_difficulty_bound(header.nbits, &config);
    let mut all_words = Vec::new();
    let mut all_hashes = Vec::new();
    let mut best: Option<([u8; 32], u32, u32)> = None;
    for &ro in &row_offsets {
        for &co in &col_offsets {
            let mut tile = vec![0i32; rp.len() * cp.len()];
            let mut jackpot = [0u32; 16];
            for ll in (rank..=k).step_by(rank) {
                for (u, &r) in rp.iter().enumerate() {
                    for (v, &c) in cp.iter().enumerate() {
                        let (ar, bc) = (&an[(ro + r) as usize], &bn[(co + c) as usize]);
                        let mut s = tile[u * cp.len() + v];
                        for l in ll - rank..ll {
                            s += ar[l] * bc[l];
                        }
                        tile[u * cp.len() + v] = s;
                    }
                }
                let x = tile.iter().fold(0u32, |acc, &v| acc ^ v as u32);
                let tid = (ll / rank - 1) % 16;
                jackpot[tid] = jackpot[tid].rotate_left(13) ^ x;
            }
            let h = compute_jackpot_hash(&jackpot, a_seed);
            for w in jackpot {
                all_words.extend_from_slice(&w.to_le_bytes());
            }
            all_hashes.extend_from_slice(&h);
            // Smallest hash when read as a 256-bit little-endian value.
            let smaller = match &best {
                None => true,
                Some((bh, _, _)) => h.iter().rev().lt(bh.iter().rev()),
            };
            if smaller {
                best = Some((h, ro, co));
            }
            if ro == row_offsets[0] && co == col_offsets[0] {
                println!("tile0_words={}", hex(&all_words));
                println!("tile0_hash={}", hex(&h));
            }
        }
    }
    println!("tiles={}", row_offsets.len() * col_offsets.len());
    println!("words_digest={}", hex(&blake3_digest(&all_words, None)));
    println!("hashes_digest={}", hex(&blake3_digest(&all_hashes, None)));
    let mut bound_le = [0u8; 32];
    bound.to_little_endian(&mut bound_le);
    println!("bound_nbits_207fffff={}", hex(&bound_le));
    for nbits in [0x1d00ffffu32, 0x1b0404cb, 0x1e0fffff] {
        let mut le = [0u8; 32];
        extract_difficulty_bound(nbits, &config).to_little_endian(&mut le);
        println!("bound_{nbits:08x}={}", hex(&le));
    }

    // Plain proof for the best tile, verified by the official code.
    let (best_hash, ro, co) = best.unwrap();
    let a_rows: Vec<usize> = rp.iter().map(|&r| (ro + r) as usize).collect();
    let b_cols: Vec<usize> = cp.iter().map(|&c| (co + c) as usize).collect();
    let proof = PlainProof {
        m,
        n,
        k,
        noise_rank: rank,
        a: matrix_proof(&a, &job_key, &a_rows, k),
        bt: matrix_proof(&bt, &job_key, &b_cols, k),
        moe: None,
    };
    let bytes = bincode::serialize(&proof)?;
    println!("best_tile={ro},{co}\nbest_hash={}", hex(&best_hash));
    println!("proof_digest={}", hex(&blake3_digest(&bytes, None)));
    println!("proof_len={}", bytes.len());
    match verify_plain_proof(&header, &proof, None, seed_derivation) {
        Ok(()) => println!("official_verify=ok"),
        Err(e) => println!("official_verify=ERR {e:#}"),
    }
    println!("proof_b64={}", STANDARD.encode(&bytes));
    Ok(())
}

fn verify(args: &[String]) -> Result<()> {
    let hb = unhex(&args[0])?;
    let header = IncompleteBlockHeader::from_bytes(&hb)?;
    let seed_derivation = derivation(args[1].parse()?)?;
    let nbits_override = if args[2] == "-" {
        None
    } else {
        Some(u32::from_str_radix(args[2].trim_start_matches("0x"), 16)?)
    };
    let b64 = std::fs::read_to_string(&args[3])?;
    let bytes = STANDARD.decode(b64.trim())?;
    let proof = PlainProof::deserialize_compat(&bytes)?;
    match verify_plain_proof(&header, &proof, nbits_override, seed_derivation) {
        Ok(()) => println!("ok"),
        Err(e) => {
            println!("ERR {e:#}");
            std::process::exit(1);
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("gen") if args.len() == 9 => generate(&args[1..]),
        Some("verify") if args.len() == 5 => verify(&args[1..]),
        _ => bail!("usage: pearl-oracle gen <m> <n> <k> <rank> <rows> <cols> <seed> <cert> | verify <header_hex> <cert> <nbits|-> <file>"),
    }
}
