"""Embed the verified frozen root/shoot tables directly in both public READMEs."""
from pathlib import Path
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
REPO = PACKAGE.parent
PUBLISHED = HERE/'published'
START = '<!-- ARABIDOPSIS_RESULTS_START -->'
END = '<!-- ARABIDOPSIS_RESULTS_END -->'
PREFIX = 'experiments/arabidopsis_nitrogen_2018/published/'

NOTE = (
    '**Agreement is not independent evidence.** ARACNE, C3NET, MRNET and MRNETB are related '
    'mutual-information methods. In this frozen run, ARACNE, MRNET and MRNETB use the same '
    '`minet` estimator (`spearman`, `disc="none"`) with different network-selection rules; '
    'C3NET uses its own mutual-information-based selection. Four agreeing methods therefore '
    'do not establish four independent confirmations. Repeated support from related methods '
    'can give a shared signal more influence in equal-weight ACAT; the support counts measure '
    'algorithm membership, not independent votes or biological confidence. The matching '
    '1–2 ranks for the leading root pair reflect equal scores for its two mirrored directions. '
    '[Estimator documentation](https://bioconductor.org/packages/release/bioc/manuals/minet/man/minet.pdf)'
)


def validate():
    import pandas as pd
    combined=json.loads((PUBLISHED/'combined_nitrogen_module_manifest.json').read_text())
    assert combined['nodes']==14 and combined['unique_directed_edges']==35
    for name,digest in combined['files'].items():
        assert hashlib.sha256((PUBLISHED/name).read_bytes()).hexdigest()==digest
    for tissue,digest in combined['source_hashes'].items():
        assert hashlib.sha256((PUBLISHED/tissue/'nitrogen_module_edges.csv').read_bytes()).hexdigest()==digest
    for tissue in ('roots','shoots'):
        summary=json.loads((PUBLISHED/tissue/'summary.json').read_text())
        for name,digest in summary['files'].items():
            assert hashlib.sha256((PUBLISHED/tissue/name).read_bytes()).hexdigest()==digest
        assert summary['top1000_acat_scores_reproduced']
        figure=json.loads((PUBLISHED/tissue/'top100_figure_manifest.json').read_text())
        assert figure['edges']==100 and figure['highlighted_edges']==10
        for name,digest in figure['files'].items():
            assert hashlib.sha256((PUBLISHED/tissue/name).read_bytes()).hexdigest()==digest
        assert figure['source_sha256']==summary['files']['top1000_annotated.csv']
        module=json.loads((PUBLISHED/tissue/'module_figure_manifest.json').read_text())
        assert module['source_sha256']==hashlib.sha256((PUBLISHED/tissue/'top100_edges.csv').read_bytes()).hexdigest()
        for name,digest in module['files'].items():
            assert hashlib.sha256((PUBLISHED/tissue/name).read_bytes()).hexdigest()==digest
        ranks=pd.read_csv(PUBLISHED/tissue/'top10_algorithm_ranks.csv')
        support=pd.read_csv(PUBLISHED/tissue/'top10_algorithm_support.csv')
        assert len(ranks)==210 and len(support)==10
        for row in support.itertuples():
            selected=ranks[(ranks.acat_rank==row.acat_rank)&ranks.supports_top10]
            assert len(selected)==row.support_count
            assert ';'.join(selected.algorithm)==row.supporting_algorithms
        protocol=json.loads((HERE/'artifacts'/tissue/'protocol.json').read_text())
        for method in ('ARACNE','MRNET','MRNETB'):
            assert protocol['methods'][method]['params']['estimator']=='spearman'
            assert protocol['methods'][method]['params']['disc']=='none'


def section(prefix):
    text=(PUBLISHED/'RESULTS.md').read_text()
    assert text.count('## Shoots\n') == 1
    text=text.replace('## Shoots\n', (PUBLISHED/'ROOT_MODULE.md').read_text()+'\n## Shoots\n', 1)
    assert text.count('## Interpretation limits\n') == 1
    text=text.replace('## Interpretation limits\n', (PUBLISHED/'SHOOT_MODULE.md').read_text()+'\n## Interpretation limits\n', 1)
    text += '\n'+NOTE+'\n\n'+(PUBLISHED/'CAVEATS.md').read_text()
    lines=text.splitlines()
    lines[0]='## Arabidopsis roots and shoots'
    for i,line in enumerate(lines[1:],1):
        if line.startswith('## '):
            lines[i]='#'+line
        elif line.startswith('### '):
            lines[i]='#'+line
    expanded=[]
    for line in lines:
        expanded.append(line)
        if line=='## Arabidopsis roots and shoots':
            base=prefix+PREFIX
            expanded += ['',
                f'![Combined root and shoot nitrogen-associated modules: shoots above, five shared genes centrally, roots below.]({base}combined_nitrogen_module.png)', '',
                '**Shared centre, different organ networks.** PGD3, PGD1, NIR1, RFNR2 and FD3 are shown once in the central green band beside the schematic plant’s shoot–root junction. Additional genes in the selected shoot module are above; those in the selected root module are below. Orange edges occur in the shoot ranking, blue in the root ranking, and green in both, within each frozen top 100. Double-headed arrows represent two reciprocal predictions with the same organ membership. All 15 root and 26 shoot predictions are retained (35 distinct directed edges, six shared). Gene placement is schematic and does not establish organ-exclusive expression, biochemical flow or direct regulation.', '',
                f'[PNG]({base}combined_nitrogen_module.png) · [Editable vector SVG]({base}combined_nitrogen_module.svg) · [PDF]({base}combined_nitrogen_module.pdf) · [Exact edges and organ ranks]({base}combined_nitrogen_module_edges.csv)', '']
        for tissue in ('roots','shoots'):
            if line=='### '+tissue.capitalize():
                figure=json.loads((PUBLISHED/tissue/'module_figure_manifest.json').read_text())
                expanded += ['',
                    f'[Module PNG]({tissue}/nitrogen_module_cytoscape.png) · [Editable module]({tissue}/nitrogen_module_cytoscape.cyjs) · [Full top-100 PNG]({tissue}/top100_cytoscape.png) · [Editable Cytoscape network]({tissue}/top100_cytoscape.cyjs) · [Top-100 edge list]({tissue}/top100_edges.csv)']
    lines=expanded
    text='\n'.join(lines)+'\n'
    text=re.sub(r'\]\(((?:roots|shoots)/[^)]+)\)',lambda m:f']({prefix}{PREFIX}{m[1]})',text)
    return START+'\n'+text+END+'\n\n'


def update(path,prefix,anchor):
    text=path.read_text()
    if START in text:
        first,rest=text.split(START,1);_,last=rest.split(END,1)
        text=first+section(prefix)+last.lstrip('\n')
    else:
        assert text.count(anchor)==1
        text=text.replace(anchor,section(prefix)+anchor,1)
    path.write_text(text)


def main():
    validate()
    update(REPO/'README.md','CORGI/','[Installation and usage]')
    update(PACKAGE/'README.md','','## Use the raw ACAT combination\n')
    print('Verified 420 exact ranks and 20 support counts; updated both READMEs.')


if __name__=='__main__':
    main()
