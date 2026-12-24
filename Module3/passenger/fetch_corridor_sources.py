"""Archive public source snapshots; report failures without inventing data."""
from datetime import datetime,timezone
from hashlib import sha256
import json
import urllib.request
from .corridor import SOURCES


def fetch(refresh=False):
    urls=json.loads((SOURCES/'urls.json').read_text())
    receipts=[]
    for name,url in urls.items():
        target=SOURCES/name
        row={'filename':name,'url':url,'checked_at':datetime.now(timezone.utc).isoformat()}
        try:
            if target.exists() and not refresh:
                row['status']='existing_archived_snapshot'
            else:
                request=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
                with urllib.request.urlopen(request,timeout=25) as response:
                    body=response.read()
                    if name.endswith('.json'): json.loads(body)
                    if name.endswith('.pdf') and not body.startswith(b'%PDF'):raise ValueError('Not a PDF')
                    target.write_bytes(body)
                    row['status']='downloaded';row['content_type']=response.headers.get('Content-Type')
            row['sha256']=sha256(target.read_bytes()).hexdigest()
            row['file_timestamp_utc']=datetime.fromtimestamp(target.stat().st_mtime,timezone.utc).isoformat()
        except Exception as exc:
            row.update(status='unavailable',error=f'{type(exc).__name__}: {exc}')
        receipts.append(row)
        print(name,row['status'],flush=True)
    (SOURCES/'manifest.json').write_text(json.dumps(receipts,indent=2),encoding='utf-8')
    return receipts


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--refresh',action='store_true')
    fetch(parser.parse_args().refresh)
