"""
Sequence embeddings as gene features for the joint model (label-free).

For each gene: a protein embedding (ESM-2, mean over residues) and a promoter
embedding (500 bp upstream of the start codon, strand-aware; Nucleotide
Transformer, mean over tokens; 4-mer frequencies if that model cannot load).
Neither model has seen a regulatory network: they are trained on sequence
alone, so nothing from any gold standard enters.

Needs internet, torch, transformers and biopython:
    pip install transformers biopython

    python -m multigcn.features.sequence \\
        --gene-names ".../Network3/anonymization/net3_gene_ids.tsv" \\
        --out data/dream5_net3_seqfeat.npz

Defaults are E. coli K-12 MG1655 (UniProt proteome UP000000625, GenBank
NC_000913.3). Other organisms: --proteome and --genome-accession.

Output .npz: ids (G1...), names, protein (n x d1), promoter (n x d2), and
has_protein / has_promoter masks; rows without a match are zeros.
"""
from __future__ import annotations

import argparse
import io
import itertools
import sys
import urllib.request

import numpy as np

UNIPROT = ("https://rest.uniprot.org/uniprotkb/stream?format=fasta&"
           "query=%28proteome%3A{proteome}%29")
EFETCH = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
          "db=nuccore&id={acc}&rettype=gbwithparts&retmode=text")


CACHE = None        # set by main(): downloads are kept here and reused


def _get(url: str) -> str:
    import hashlib, os
    if CACHE:
        os.makedirs(CACHE, exist_ok=True)
        f = os.path.join(CACHE, hashlib.md5(url.encode()).hexdigest() + ".txt")
        if os.path.exists(f):
            return open(f).read()
    with urllib.request.urlopen(url, timeout=300) as r:
        text = r.read().decode()
    if CACHE:
        open(f, "w").write(text)
    return text


def read_gene_names(path):
    ids, names = [], []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        a, b = line.rstrip("\n").split("\t")[:2]
        ids.append(a); names.append(b)
    return ids, names


def protein_sequences(proteome: str) -> dict:
    """gene name (lower case) -> sequence, from UniProt FASTA 'GN=' fields."""
    seqs, name, buf = {}, None, []
    for line in _get(UNIPROT.format(proteome=proteome)).splitlines():
        if line.startswith(">"):
            if name and name not in seqs:
                seqs[name] = "".join(buf)
            gn = [t[3:] for t in line.split() if t.startswith("GN=")]
            name, buf = (gn[0].lower() if gn else None), []
        else:
            buf.append(line.strip())
    if name and name not in seqs:
        seqs[name] = "".join(buf)
    return seqs


def promoter_sequences(accession: str, upstream: int = 500) -> dict:
    """gene name and locus tag (lower case) -> upstream DNA, strand-aware."""
    from Bio import SeqIO
    rec = SeqIO.read(io.StringIO(_get(EFETCH.format(acc=accession))), "genbank")
    genome, L = rec.seq, len(rec.seq)
    out = {}
    for f in rec.features:
        if f.type != "gene":
            continue
        s, e, strand = int(f.location.start), int(f.location.end), f.location.strand
        if strand == 1:
            seq = genome[max(0, s - upstream):s]
        else:
            seq = genome[e:min(L, e + upstream)].reverse_complement()
        for key in f.qualifiers.get("gene", []) + f.qualifiers.get("locus_tag", []) + \
                f.qualifiers.get("gene_synonym", []):
            for k in key.replace(";", " ").split():
                out.setdefault(k.lower(), str(seq))
    return out


DEVICE = "cpu"      # set by --device; MPS (Apple GPU) crashes some torch builds


def _device():
    return DEVICE


def _esm_mean(model, alphabet, seqs, batch=8, layer=None, device="cpu"):
    """Mean ESM representation over residues (BOS/EOS/padding excluded)."""
    import torch
    layer = model.num_layers if layer is None else layer
    convert = alphabet.get_batch_converter()
    out = []
    for i in range(0, len(seqs), batch):
        chunk = [(str(k), s[:1022]) for k, s in enumerate(seqs[i:i + batch])]
        _, _, tokens = convert(chunk)
        with torch.no_grad():
            rep = model(tokens.to(device), repr_layers=[layer])["representations"][layer]
        for k, (_, s) in enumerate(chunk):
            out.append(rep[k, 1:len(s) + 1].mean(0).float().cpu().numpy())
        print(f"  proteins {min(i + batch, len(seqs))}/{len(seqs)}", end="\r", flush=True)
    print()
    return np.vstack(out)


def embed_proteins(seqs, model_name="facebook/esm2_t12_35M_UR50D", batch=8):
    """
    ESM-2 mean embedding. Uses Meta's fair-esm package when installed
    (pip install fair-esm): it does not import torchvision, which breaks
    transformers when torch and torchvision versions disagree.
    """
    try:
        import esm
        model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
        dev = _device()
        model = model.to(dev).eval()
        return _esm_mean(model, alphabet, seqs, batch, device=dev)
    except ImportError:
        pass
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = _device()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(dev).eval()
    out = []
    for i in range(0, len(seqs), batch):
        chunk = [s[:1022] for s in seqs[i:i + batch]]
        enc = tok(chunk, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1)
        out.append(((h * m).sum(1) / m.sum(1)).float().cpu().numpy())
        print(f"  proteins {min(i + batch, len(seqs))}/{len(seqs)}", end="\r", flush=True)
    print()
    return np.vstack(out)


def embed_dna(seqs, model_name="InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
              batch=16):
    """Nucleotide Transformer mean embedding; 4-mer frequencies as fallback."""
    try:
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        dev = _device()
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code=True).to(dev).eval()
        out = []
        for i in range(0, len(seqs), batch):
            enc = tok(seqs[i:i + batch], return_tensors="pt", padding=True).to(dev)
            with torch.no_grad():
                h = model(**enc, output_hidden_states=True).hidden_states[-1]
            m = enc["attention_mask"].unsqueeze(-1)
            out.append(((h * m).sum(1) / m.sum(1)).float().cpu().numpy())
            print(f"  promoters {min(i + batch, len(seqs))}/{len(seqs)}", end="\r", flush=True)
        print()
        return np.vstack(out), model_name
    except Exception as e:                      # model unavailable -> k-mers
        print(f"  DNA model unavailable ({type(e).__name__}: {e}); using 4-mer frequencies")
        kmers = ["".join(p) for p in itertools.product("ACGT", repeat=4)]
        idx = {k: i for i, k in enumerate(kmers)}
        X = np.zeros((len(seqs), len(kmers)), np.float32)
        for r, s in enumerate(seqs):
            s = s.upper()
            for j in range(len(s) - 3):
                k = idx.get(s[j:j + 4])
                if k is not None:
                    X[r, k] += 1
            X[r] /= max(X[r].sum(), 1)
        return X, "4-mer frequencies"


def load_features(path, genes, n_components: int = 32) -> np.ndarray:
    """
    Gene feature matrix (len(genes) x F) from a .npz written by main().

    Each block (protein, promoter) is standardised over the genes that have it,
    reduced to n_components by PCA, and zeroed for genes without it; one 0/1
    column per block marks which genes have it.
    """
    from sklearn.decomposition import PCA
    d = np.load(path, allow_pickle=False)
    pos = {g: i for i, g in enumerate(d["ids"].astype(str))}
    rows = np.array([pos.get(g, -1) for g in genes])
    blocks = []
    for name in ("protein", "promoter"):
        if name not in d:
            continue
        X, has = d[name].astype(np.float64), d[f"has_{name}"].astype(bool)
        out = np.zeros((len(genes), n_components + 1), np.float32)
        ok = (rows >= 0) & np.where(rows >= 0, has[np.clip(rows, 0, None)], False)
        if ok.sum() > n_components:
            Z = X[rows[ok]]
            Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
            Z = PCA(n_components, random_state=0).fit_transform(Z)
            out[ok, :n_components] = Z / (Z.std(0) + 1e-8)
        out[ok, n_components] = 1.0
        blocks.append(out)
    if not blocks:
        raise ValueError(f"{path}: no protein or promoter block")
    return np.hstack(blocks)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gene-names", required=True,
                    help="TSV: id <tab> gene name (DREAM5 anonymization file)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--proteome", default="UP000000625")
    ap.add_argument("--genome-accession", default="NC_000913.3")
    ap.add_argument("--upstream", type=int, default=500)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"],
                    help="cpu (default). mps = Apple GPU: faster, but crashes "
                         "some torch builds with a segmentation fault.")
    a = ap.parse_args(argv)
    global DEVICE, CACHE
    DEVICE = a.device
    CACHE = a.out + ".cache"
    import torch
    torch.set_num_threads(max(1, (__import__("os").cpu_count() or 2) - 1))

    ids, names = read_gene_names(a.gene_names)
    print(f"{len(ids)} genes; downloading proteome {a.proteome} ...", flush=True)
    prot = protein_sequences(a.proteome)
    print(f"  {len(prot)} proteins; downloading genome {a.genome_accession} ...", flush=True)
    prom = promoter_sequences(a.genome_accession, a.upstream)
    print(f"  {len(prom)} gene loci", flush=True)

    hp = np.array([n.lower() in prot for n in names])
    hd = np.array([n.lower() in prom for n in names])
    print(f"matched: protein {hp.sum()}/{len(ids)}, promoter {hd.sum()}/{len(ids)}", flush=True)

    import os
    ckpt = a.out + ".protein.npy"           # survives a crash in the DNA step
    if os.path.exists(ckpt):
        P = np.load(ckpt); print(f"  protein embeddings reused from {ckpt}")
    else:
        P = embed_proteins([prot[n.lower()] for n, h in zip(names, hp) if h])
        np.save(ckpt, P)
    D, dna_model = embed_dna([prom[n.lower()] for n, h in zip(names, hd) if h])
    protein = np.zeros((len(ids), P.shape[1]), np.float32); protein[hp] = P
    promoter = np.zeros((len(ids), D.shape[1]), np.float32); promoter[hd] = D
    np.savez_compressed(a.out, ids=np.array(ids), names=np.array(names),
                        protein=protein, promoter=promoter,
                        has_protein=hp, has_promoter=hd,
                        dna_model=np.array(dna_model))
    print(f"wrote {a.out}: protein {protein.shape}, promoter {promoter.shape} ({dna_model})")


if __name__ == "__main__":
    sys.exit(main())
