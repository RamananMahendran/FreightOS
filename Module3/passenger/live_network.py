"""Read-only Apache AGE export. Never substitutes a bundled network on failure."""
from datetime import datetime, timezone
import json
from pathlib import Path
import psycopg2
from psycopg2 import sql
from dotenv import load_dotenv

ROOT=Path(__file__).resolve().parents[2]


def export_live(output):
    load_dotenv(ROOT/'Module1'/'.env')
    import os
    conn=psycopg2.connect(host=os.getenv('DB_HOST','localhost'),port=os.getenv('DB_PORT','5432'),
        dbname=os.getenv('DB_NAME','postgres'),user=os.getenv('DB_USER','postgres'),
        password=os.getenv('DB_PASS','postgres'),connect_timeout=5)
    conn.set_session(readonly=True,autocommit=True)
    nodes=[];edges=[]
    try:
        with conn.cursor() as cur:
            cur.execute("SET statement_timeout = '30s'")
            cur.execute("SELECT name,kind FROM ag_catalog.ag_label WHERE graph=(SELECT graphid FROM ag_catalog.ag_graph WHERE name='freight_network')")
            labels=cur.fetchall()
            if not labels: raise ValueError('freight_network is absent or empty')
            for label,kind in labels:
                if label.startswith('_ag_label'): continue
                columns='id, start_id, end_id, ag_catalog.agtype_out(properties)' if kind=='e' else 'id, ag_catalog.agtype_out(properties)'
                cur.execute(sql.SQL('SELECT '+columns+' FROM {}.{}').format(sql.Identifier('freight_network'),sql.Identifier(label)))
                for row in cur.fetchall():
                    item={'graph_id':str(row[0]),'label':label,'properties':json.loads(row[-1])}
                    if kind=='e':
                        item.update(source=str(row[1]),target=str(row[2]));edges.append(item)
                    else: nodes.append(item)
    finally: conn.close()
    result={'source':'postgresql_apache_age','graph':'freight_network','retrieved_at':datetime.now(timezone.utc).isoformat(),
            'read_only':True,'fallback_used':False,'nodes':nodes,'edges':edges}
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',default=str(ROOT/'Module3/data/passenger/corridor/live_network.json'))
    result=export_live(parser.parse_args().output)
    print(json.dumps({'source':result['source'],'nodes':len(result['nodes']),'edges':len(result['edges']),'fallback_used':False}))
