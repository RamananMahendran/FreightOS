"""Reproduce the curated import from Southern Railway's July 2023 PDF.

Run with pdfplumber installed. Ambiguous merged cells are recorded, never guessed.
"""
import argparse
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data/passenger"
URL = "https://sr.indianrailways.gov.in/sr-view/HQ/Head%20Quarter/1689659415735-REVISED%20SUBURBAN%20TRAIN%20TABLE%20W.E.F%2014.07.2023.pdf"


def clock(text):
    match=re.fullmatch(r"(\d{1,2})[.:](\d{2})",text.strip())
    if not match or int(match[1])>23 or int(match[2])>59:
        raise ValueError(f"Invalid timetable clock: {text}")
    return int(match[1])*60+int(match[2])


def import_pdf(pdf_path, output):
    import pdfplumber
    services, skipped = {}, []
    with pdfplumber.open(pdf_path) as pdf:
        for page_index in [0,1,2,5,6,7]:
            table=pdf.pages[page_index].extract_tables()[0]
            header=table[1]
            starts=[i for i,c in enumerate(header) if c=="T.No"]
            for rowno,row in enumerate(table[2:],start=3):
                for start,end in zip(starts,starts[1:]+[len(header)]):
                    number=(row[start] or "").strip()
                    if not re.fullmatch(r"\d{5}F?",number):
                        if number: skipped.append({"page":page_index+1,"row":rowno,"value":number,"reason":"nonstandard service identity"})
                        continue
                    stops=[]
                    day=0
                    previous=-1
                    for j in range(start+1,end):
                        cell=(row[j] or "").strip()
                        if not cell: continue
                        code=header[j] or ""
                        annotation=re.fullmatch(r"([A-Z]+)\s*(?:ARRL|ARR|Depr\.|DEPR\.|DEP|ARRL)?\s*(\d{1,2}[.:]\d{2})",cell,re.I)
                        if annotation:
                            code,cell=annotation[1].upper(),annotation[2]
                        if not re.fullmatch(r"[A-Z]+",code) or not re.fullmatch(r"\d{1,2}[.:]\d{2}",cell):
                            skipped.append({"page":page_index+1,"train":number,"cell":cell,"reason":"ambiguous or non-time cell"})
                            continue
                        minutes=clock(cell)
                        if minutes+day*1440 < previous:
                            if previous % 1440 < 18*60 or minutes>6*60:
                                skipped.append({"page":page_index+1,"train":number,"cell":cell,"reason":"nonmonotone timings"})
                                continue
                            day+=1
                        previous=minutes+day*1440
                        stops.append({"code":code,"time_hrs":previous/60,"published_time":cell,"day_offset":day})
                    if len(stops)<2:
                        skipped.append({"train":number,"page":page_index+1,"reason":"fewer than two unambiguous timing points"})
                        continue
                    if number in services:
                        skipped.append({"train":number,"page":page_index+1,"reason":"cross-table duplicate; first published itinerary retained"})
                        continue
                    services[number]={"train_id":number,"service_type":"suburban","weekdays":[0,1,2,3,4],"source_page":page_index+1,"stops":stops}
    result={"schema_version":1,"source_url":URL,"effective_from":"2023-07-14","effective_until":None,
            "calendar_note":"Monday-Friday scenario only; weekend and exceptional cells excluded",
            "coverage":"incomplete","services":list(services.values()),"skipped_cells":skipped,
            "gaps":["Express and special services not exhaustively sourced","Source is historical, not a current operating timetable","MRTS pages excluded","Ambiguous PDF cells excluded and listed","Only major timing points are published"]}
    Path(output).write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pdf",default=str(DATA/"southern_railway_2023.pdf"))
    parser.add_argument("--output",default=str(DATA/"timetable.json"))
    args=parser.parse_args()
    result=import_pdf(args.pdf,args.output)
    print(f"Imported {len(result['services'])} services; {len(result['skipped_cells'])} exclusions recorded")
