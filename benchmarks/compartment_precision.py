"""Reproducible 25/100 kb compartment validation; never edits source data.

prepare OUTPUT --source native.mcool::resolutions/1000 --fasta hg38.fa
worker URI TRACK_OR_NONE BACKEND OUTPUT_JSON
BACKEND is legacy (pre-upgrade local 0.8.0), dense, sparse or auto.
Run each worker in a fresh single-thread process to measure peak RSS.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import cooler
import numpy as np
import pandas as pd


def write_map(path, resolution, length, rows, cols, counts, balance, mode):
    n = length // resolution
    packed = np.bincount(rows * n + cols, weights=counts, minlength=n*n)
    indices = np.flatnonzero(packed)
    bins = pd.DataFrame({'chrom':'chr1','start':np.arange(n)*resolution,
                         'end':(np.arange(n)+1)*resolution})
    pixels = pd.DataFrame({'bin1_id':indices//n,'bin2_id':indices%n,
                           'count':packed[indices].astype(np.int64)})
    uri = f'{path}::resolutions/{resolution}'
    cooler.create_cooler(uri,bins,pixels,mode=mode,assembly='hg38' if balance else 'synthetic')
    clr = cooler.Cooler(uri)
    if balance:
        weights, stats = cooler.balance_cooler(clr,store=True,ignore_diags=2,
                                               min_nnz=10,mad_max=5,tol=1e-7,max_iters=500)
        if not np.all(stats['converged']): raise RuntimeError('Balancing did not converge')
        valid = int(np.isfinite(weights).sum())
    else:
        with clr.open('r+') as group:
            weights = group['bins'].create_dataset('weight',data=np.ones(n))
            weights.attrs['ignore_diags'] = 2
        valid = n
    return {'resolution':resolution,'n_bins':n,'n_valid_weights':valid,
            'nnz':len(pixels),'total_counts':int(pixels['count'].sum())}


def prepare(args):
    out = Path(args.output); out.mkdir(parents=True,exist_ok=True)
    src = cooler.Cooler(args.source)
    if src.binsize != 1000 or src.info.get('genome-assembly') != 'hg38':
        raise ValueError('This reference validation requires hg38 native 1 kb counts')
    length = 20_000_000
    lo, hi = src.extent(('chr1',0,length))
    parts = []
    with src.open('r') as group:
        first,last = group['indexes/bin1_offset'][[lo,hi]]
        for a in range(int(first),int(last),250000):
            b = min(a+250000,int(last))
            r,c,v = [group[f'pixels/{key}'][a:b] for key in ['bin1_id','bin2_id','count']]
            keep = c < hi
            parts.append((r[keep]-lo,c[keep]-lo,v[keep]))
    r,c,v = [np.concatenate([part[i] for part in parts]) for i in range(3)]
    metadata = {'source':args.source,'source_info':src.info,'region':['chr1',0,length],
                'native_counts_sha256':hashlib.sha256(np.stack([r,c,v]).tobytes()).hexdigest(),
                'real':[],'synthetic':[],'seed':481}
    for resolution in [25000,100000]:
        metadata['real'].append(write_map(out/'real.mcool',resolution,length,
            r//(resolution//1000),c//(resolution//1000),v,True,'w' if resolution==25000 else 'a'))
    import pysam
    with pysam.FastaFile(args.fasta) as ref:
        if ref.get_reference_length('chr1') != int(src.chromsizes['chr1']):
            raise ValueError('Reference length differs from source assembly')
        sequence = ref.fetch('chr1',0,length).upper()
    metadata['reference'] = {'path':args.fasta,'region_sha256':hashlib.sha256(sequence.encode()).hexdigest()}
    for resolution in [25000,100000]:
        clr=cooler.Cooler(f'{out}/real.mcool::resolutions/{resolution}')
        gc=[]
        for start in range(0,length,resolution):
            s=sequence[start:start+resolution]; valid=sum(s.count(base) for base in 'ACGT')
            gc.append((s.count('G')+s.count('C'))/valid if valid else np.nan)
        clr.bins()[:][['chrom','start','end']].assign(gc=gc).to_csv(out/f'real.{resolution}.track.tsv',sep='\t',index=False)

    # Planted compartment signal with short 75 kb islands inside broad domains.
    # Counts are sampled once, then exactly coarsened for the 100 kb comparison.
    n=8000; rng=np.random.default_rng(metadata['seed'])
    state=np.where((np.arange(n)//80)%2,1.,-1.)
    state[(np.arange(n)%80>=30)&(np.arange(n)%80<33)] *= -1
    parts=[]
    for lo in range(0,n,128):
        row=np.arange(lo,min(n,lo+128))[:,None]; col=np.arange(n)[None,:]
        mean=8/(1+abs(row-col))**.7*(1+.75*state[row]*state[col])
        counts=rng.poisson(mean)
        keep=(row<=col)&(counts>0)
        a,b=np.nonzero(keep); parts.append((a+lo,b,counts[a,b]))
    r,c,v=[np.concatenate([part[i] for part in parts]) for i in range(3)]
    for resolution in [25000,100000]:
        factor=resolution//25000
        metadata['synthetic'].append(write_map(out/'synthetic.mcool',resolution,n*25000,
            r//factor,c//factor,v,False,'w' if resolution==25000 else 'a'))
        track=cooler.Cooler(f'{out}/synthetic.mcool::resolutions/{resolution}').bins()[:][['chrom','start','end']]
        track.assign(gc=.5+.1*state.reshape(-1,factor).mean(axis=1)).to_csv(out/f'synthetic.{resolution}.track.tsv',sep='\t',index=False)
    np.save(out/'synthetic.truth.npy',state)
    (out/'inputs.json').write_text(json.dumps(metadata,indent=2,default=str)+'\n')


def worker(args):
    import cooltools
    from cooltools.api.eigdecomp import cis_eig
    from scipy import sparse
    # Exclude JIT compilation from elapsed measurements, as for repeated pipeline use.
    warm=np.random.default_rng(3).uniform(size=(96,96)); warm+=warm.T
    if args.backend=='legacy': cis_eig(warm)
    else: cis_eig(sparse.csr_matrix(warm) if args.backend=='sparse' else warm,backend=args.backend)
    clr=cooler.Cooler(args.uri)
    track=None if args.track=='NONE' else pd.read_csv(args.track,sep='\t')
    start=time.perf_counter()
    if args.backend=='legacy':
        values,vectors=cooltools.eigs_cis(clr,track)
        qc=None
    else:
        values,vectors,qc=cooltools.eigs_cis(clr,track,backend=args.backend,return_diagnostics=True)
    elapsed=time.perf_counter()-start
    output=Path(args.output)
    vectors.to_csv(output.with_suffix('.vectors.tsv'),sep='\t',index=False)
    values.to_csv(output.with_suffix('.values.tsv'),sep='\t',index=False)
    if qc is not None: qc.to_csv(output.with_suffix('.qc.tsv'),sep='\t',index=False)
    result={'backend':args.backend,'cooltools_version':cooltools.__version__,
            'cooltools_path':cooltools.__file__,'cooler_version':cooler.__version__,
            'uri':args.uri,'seconds':elapsed,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            'finite_e1':int(np.isfinite(vectors.E1).sum())}
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare'); p.add_argument('output'); p.add_argument('--source',required=True);p.add_argument('--fasta',required=True)
    p=sub.add_parser('worker');p.add_argument('uri');p.add_argument('track');p.add_argument('backend');p.add_argument('output')
    args=parser.parse_args()
    (prepare if args.command=='prepare' else worker)(args)
