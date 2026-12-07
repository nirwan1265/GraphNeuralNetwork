"""Render post hoc root/shoot modules from frozen top-100 graphs via CyREST.

Every parent edge between the specified genes is retained. No inference, score
changes, gold-standard evaluation or threshold selection occurs here.
"""
import csv
import json
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
from render_cytoscape import request, sha, style, pack_components

HERE = Path(__file__).resolve().parent
OUT = HERE / 'published'
CORE = {'AT5G41670', 'AT1G64190', 'AT2G15620', 'AT1G30510', 'AT2G27510'}
MODULES = {
    'roots': CORE | {'AT3G60750', 'AT4G25835'},
    'shoots': CORE | {'AT5G40850', 'AT3G47520', 'AT1G24280', 'AT1G63940',
                      'AT2G33550', 'AT5G40470', 'AT3G02910'},
}
SYMBOLS = {'AT5G41670': 'PGD3', 'AT1G64190': 'PGD1', 'AT2G15620': 'NIR1',
           'AT1G30510': 'RFNR2', 'AT2G27510': 'FD3', 'AT3G60750': 'TKL1',
           'AT5G40850': 'UPM1', 'AT3G47520': 'MDH', 'AT1G24280': 'G6PD3',
           'AT1G63940': 'MDAR6', 'AT2G33550': 'ASR3'}
STYLE = 'CORGI nitrogen selected modules v1'


def main():
    version = request('GET', '/version').json()
    visual = style()
    visual['title'] = STYLE
    visual['mappings'] = [m for m in visual['mappings'] if m['visualProperty'] != 'NODE_LABEL']
    visual['mappings'].append(dict(mappingType='passthrough', mappingColumn='label',
        mappingColumnType='String', visualProperty='NODE_LABEL'))
    visual['mappings'].append(dict(mappingType='discrete', mappingColumn='group',
        mappingColumnType='String', visualProperty='NODE_FILL_COLOR',
        map=[dict(key='Shared core', value='#BDE5DC'),
             dict(key='Additional', value='#E3EDF5'),
             dict(key='TF', value='#DED0F0')]))
    if STYLE not in request('GET', '/styles').json():
        request('POST', '/styles', json=visual)
    else:
        existing=request('GET', '/styles/'+quote(STYLE)).json()
        def canonical(mappings):
            normalized=[]
            for mapping in mappings:
                mapping=dict(mapping)
                if 'map' in mapping:
                    mapping['map']=sorted(mapping['map'],key=lambda entry:entry['key'])
                normalized.append(mapping)
            return sorted(normalized,key=lambda mapping:mapping['visualProperty'])
        assert canonical(existing['mappings']) == canonical(visual['mappings'])
    request('PUT', '/styles/'+quote(STYLE)+'/dependencies',
        json=[dict(visualPropertyDependency='nodeSizeLocked', enabled=False)])
    (OUT/'nitrogen_module_style.json').write_text(json.dumps(visual, indent=2)+'\n')
    for tissue, genes in MODULES.items():
        folder = OUT/tissue
        source = folder/'top100_edges.csv'
        parent = pd.read_csv(source)
        parent_manifest=json.loads((folder/'top100_figure_manifest.json').read_text())
        assert sha(source)==parent_manifest['files'][source.name]
        selected = parent[parent.source.isin(genes) & parent.target.isin(genes)].copy()
        assert set(selected.source)|set(selected.target)==genes
        assert len(selected)=={'roots':15,'shoots':26}[tissue]
        edges_name='nitrogen_module_edges.csv'
        with (folder/edges_name).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=parent.columns.tolist())
            writer.writeheader();writer.writerows(selected.to_dict('records'))
        nodes=[]
        for gene in sorted(genes):
            symbol=SYMBOLS.get(gene,gene)
            group='TF' if gene=='AT2G33550' else 'Shared core' if gene in CORE else 'Additional'
            label=symbol+'\n'+gene if symbol!=gene else gene
            nodes.append(dict(data=dict(id=gene,name=gene,locus_id=gene,symbol=symbol,label=label,group=group,selected=False)))
        edges=[dict(data=dict(id=f'{tissue}_module_{row.rank}',source=row.source,target=row.target,
            rank=int(row.rank),acat_rank_score=float(row.acat_rank_score),highlight=row.highlight,
            interaction='predicted',selected=False)) for row in selected.itertuples()]
        network=dict(data=dict(name=f'CORGI {tissue} nitrogen module | selected within top 100',
            description='Post hoc illustrative module; all top-100 edges among specified genes retained. No causal validation.'),
            elements=dict(nodes=nodes,edges=edges))
        prior_path=folder/'module_figure_manifest.json'
        prior=json.loads(prior_path.read_text()) if prior_path.exists() else {}
        if prior.get('network_suid') in request('GET','/networks').json():
            suid=prior['network_suid']
        else:
            created=request('POST','/networks',params={'collection':'CORGI selected nitrogen modules'},json=network).json()
            suid=created['networkSUID']
        request('GET','/apply/styles/'+quote(STYLE)+'/'+str(suid))
        view=request('GET',f'/networks/{suid}/views').json()[0]
        pack_components(suid,view)
        request('PUT','/networks/views/currentNetworkView',json=dict(networkViewSUID=view))
        time.sleep(1)
        request('GET','/apply/fit/'+str(suid))
        time.sleep(1)
        viewport=request('GET',f'/networks/{suid}/views/{view}/network').json()
        scale=next(v['value'] for v in viewport if v['visualProperty']=='NETWORK_SCALE_FACTOR')
        request('PUT',f'/networks/{suid}/views/{view}/network',json=[dict(visualProperty='NETWORK_SCALE_FACTOR',value=scale*.70)])
        time.sleep(1)
        rendered=request('GET',f'/networks/{suid}/views/first').json()
        ids={n['data']['id']:n['data']['locus_id'] for n in rendered['elements']['nodes']}
        assert {(ids[e['data']['source']],ids[e['data']['target']],e['data']['rank']) for e in rendered['elements']['edges']} == set(zip(selected.source,selected.target,selected['rank']))
        cyjs='nitrogen_module_cytoscape.cyjs';png='nitrogen_module_cytoscape.png'
        (folder/cyjs).write_text(json.dumps(rendered,indent=2)+'\n')
        content=request('GET',f'/networks/{suid}/views/first.png',params={'w':1800}).content
        assert content.startswith(b'\x89PNG\r\n\x1a\n')
        (folder/png).write_bytes(content)
        manifest=dict(tissue=tissue,nodes=len(nodes),edges=len(edges),highlighted_edges=int((selected['rank']<=10).sum()),
            selected_genes=sorted(genes),shared_module_genes=sorted(CORE),source_file=source.name,source_sha256=sha(source),
            selection='Post hoc gene set recognized by the user; retain every frozen top-100 edge between selected genes',
            annotations='Display aliases verified from linked sources in ROOT_MODULE.md and SHOOT_MODULE.md; no scores changed',
            cytoscape=version,network_suid=suid,style=STYLE,script_sha256=sha(Path(__file__)),
            files={name:sha(folder/name) for name in [edges_name,cyjs,png]},no_inference=True,no_gold=True)
        (folder/'module_figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(tissue,len(nodes),'nodes',len(edges),'edges; exported',flush=True)


if __name__=='__main__':
    main()
