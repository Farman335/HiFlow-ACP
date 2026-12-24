"""Reproducible sequential biophysical filter audit on hiflow_generated_4500.csv (Table 7)."""
import math
import os
from collections import Counter
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(REPO_ROOT, "results", "generative", "hiflow_generated_4500.csv")
ORIG_TOP = os.path.join(REPO_ROOT, "results", "generative", "stage8_top_candidates.csv")
FASTA_OUT = os.path.join(REPO_ROOT, "results", "generative", "HiFlow_Filtered_Top9_Candidates.fasta")

EISENBERG = {
    'A': 0.62, 'R': -2.53, 'N': -0.78, 'D': -0.90, 'C': 0.29,
    'Q': -0.85, 'E': -0.74, 'G': 0.48, 'H': -0.40, 'I': 1.38,
    'L': 1.06, 'K': -1.50, 'M': 0.64, 'F': 1.19, 'P': 0.12,
    'S': -0.18, 'T': -0.05, 'W': 0.81, 'Y': 0.26, 'V': 1.08,
}
KD = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2,
}

def calc_muH(seq, angle_deg=100.0):
    rad = math.radians(angle_deg)
    sx = sum(EISENBERG.get(aa, 0.0) * math.cos(i * rad) for i, aa in enumerate(seq))
    sy = sum(EISENBERG.get(aa, 0.0) * math.sin(i * rad) for i, aa in enumerate(seq))
    return math.sqrt(sx * sx + sy * sy) / max(len(seq), 1)

def calc_charge(seq):
    return seq.count('K') + seq.count('R') - seq.count('D') - seq.count('E') + 0.1 * seq.count('H')

def calc_entropy(seq):
    cnt = Counter(seq)
    n = len(seq)
    return -sum((c / n) * math.log2(c / n) for c in cnt.values()) if n else 0.0

def max_run(seq):
    best = cur = 1
    for i in range(1, len(seq)):
        cur = cur + 1 if seq[i] == seq[i - 1] else 1
        best = max(best, cur)
    return best

def max_aa_frac(seq):
    return max(Counter(seq).values()) / max(len(seq), 1)

def is_signal_like(seq):
    head = seq[:min(12, len(seq))]
    kd_head = sum(KD.get(aa, 0.0) for aa in head) / max(len(head), 1)
    return seq.startswith('M') and kd_head > 1.0

def main():
    df = pd.read_csv(CSV_PATH)
    df['muH'] = df['Sequence'].apply(calc_muH)
    df['charge'] = df['Sequence'].apply(calc_charge)
    df['entropy'] = df['Sequence'].apply(calc_entropy)
    df['max_run'] = df['Sequence'].apply(max_run)
    df['max_frac'] = df['Sequence'].apply(max_aa_frac)
    df['sig_like'] = df['Sequence'].apply(is_signal_like)

    f1 = (df['length'] >= 8) & (df['length'] <= 30)
    f2 = df['max_run'] <= 3
    f3 = df['max_frac'] <= 0.40
    f4 = df['entropy'] >= 2.2
    f5 = df['muH'] >= 0.35
    f6 = ~df['sig_like']
    f7 = (df['p_acp'] >= 0.85) & (df['p_hemo'] <= 0.25)

    print(f"Total generated sequences: {len(df)}")
    for name, mask in [
        ("Length 8-30 aa", f1),
        ("+ max homopolymer run <= 3", f1 & f2),
        ("+ max single-AA fraction <= 0.40", f1 & f2 & f3),
        ("+ Shannon entropy >= 2.2 bits", f1 & f2 & f3 & f4),
        ("+ Eisenberg muH >= 0.35", f1 & f2 & f3 & f4 & f5),
        ("+ non-signal-peptide-like", f1 & f2 & f3 & f4 & f5 & f6),
        ("+ p_acp >= 0.85 & p_hemo <= 0.25", f1 & f2 & f3 & f4 & f5 & f6 & f7),
    ]:
        print(f"  {name:38s}: {int(mask.sum()):4d} / {len(df)} ({mask.mean() * 100:.1f}%)")

    plddt_map = {}
    if os.path.exists(ORIG_TOP):
        orig = pd.read_csv(ORIG_TOP)
        if 'Sequence' in orig.columns and 'esmfold_plddt' in orig.columns:
            plddt_map = dict(zip(orig['Sequence'], orig['esmfold_plddt']))

    clean = df[f1 & f2 & f3 & f4 & f5 & f6 & f7]
    print("\nSelected top-1 candidate per cancer class:")
    fasta_lines = []
    for cls in sorted(df['target_cancer'].unique()):
        sub = clean[clean['target_cancer'] == cls].sort_values('composite_reward', ascending=False)
        note = ""
        if len(sub) == 0:
            # Documented fallback for Prostate Adenocarcinoma (0/500 at H >= 2.2)
            sub = df[
                (df['target_cancer'] == cls) & f1 & f2 & (df['max_frac'] <= 0.45)
                & (df['entropy'] >= 1.9) & f5 & f6 & f7
            ].sort_values('composite_reward', ascending=False)
            note = " [fallback: H>=1.9, max_frac<=0.45]"
        r = sub.iloc[0]
        plddt = plddt_map.get(r['Sequence'])
        ps = f"{plddt:.2f}" if plddt is not None else "NR"
        print(f"  {cls:24s} | {r['Sequence']:30s} | L={int(r['length']):2d} | pACP={r['p_acp']:.3f} pTgt={r['p_target_c9']:.3f} pHem={r['p_hemo']:.3f} | uH={r['muH']:.3f} Q={r['charge']:+.1f} H={r['entropy']:.2f} | pLDDT={ps}{note}")
        tag = cls.split()[0]
        fasta_lines.append(f">{tag}_HiFlow_filtered | L={int(r['length'])} | pACP={r['p_acp']:.3f} | pTgt={r['p_target_c9']:.3f} | pHem={r['p_hemo']:.3f} | uH={r['muH']:.3f} | Q={r['charge']:+.1f} | H={r['entropy']:.2f}")
        fasta_lines.append(r['Sequence'])

    with open(FASTA_OUT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(fasta_lines) + '\n')
    print(f"\nExported FASTA: {FASTA_OUT}")

if __name__ == "__main__":
    main()
