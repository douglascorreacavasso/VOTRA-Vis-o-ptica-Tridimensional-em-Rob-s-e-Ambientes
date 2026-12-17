"""Create a consolidated illustrated Word report for a completed batch.
Preserve per-file outputs and distinguish missing transcripts.
"""
import argparse,json,os,re
from pathlib import Path
from docx import Document
from docx.shared import Pt,RGBColor,Cm
from .study_document import build_document,profile,shade
from .media_mining import write_json

def build_batch(root,batch,project="Vision"):
    root=Path(root).resolve()
    if batch.get("schema")!="vision-media-mining-v1":raise ValueError("Invalid batch manifest")
    items=batch["files"]
    if not items or len(items)>500:raise ValueError("Consolidation supports 1 to 500 items")
    reports=[];total_bytes=0;total_events=0
    for item in items:
        folder_name=item["folder"]
        if not re.fullmatch(r"\d{6}",folder_name):raise ValueError("Invalid item folder")
        folder=root/folder_name
        if folder.is_symlink():raise ValueError("Unsafe item folder")
        report=None
        path=folder/"dados.json"
        if path.is_file() and item["status"] in ("completed","partial"):
            if path.is_symlink() or path.stat().st_size>128*1024*1024:raise ValueError("Unsafe item report")
            report=json.loads(path.read_text(encoding="utf-8"))
            if report["source_sha256"]!=item.get("sha256") or report["source"]!=item["source"]:raise ValueError("Source mismatch")
            total_events+=len(report["events"])
            for event in report["events"]:
                for name in [event["annotated"] or event["frame"],*(r["file"] for r in event["extracted_regions"])]:
                    if Path(name).name!=name or not re.fullmatch(r"frame-\d{6}(?:-arrow|-region-\d{2})?\.(?:png|jpg)",name):raise ValueError("Unsafe figure name")
                    p=folder/name
                    if p.is_symlink() or not p.is_file():raise ValueError("Figure unavailable")
                    total_bytes+=p.stat().st_size
            if total_bytes>200*1024*1024 or total_events>2000:
                raise ValueError("Consolidation exceeds 200 MiB/2000 events; individual documents preserved")
        reports.append((item,folder,report))
    doc=Document()
    accent=profile(project)["doc"]
    sec=doc.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.top_margin=Cm(2.15);sec.bottom_margin=Cm(1.9);sec.left_margin=Cm(2);sec.right_margin=Cm(2)
    title=doc.add_heading("Caderno de aulas",0)
    title.runs[0].font.color.rgb=RGBColor.from_string(accent)
    doc.add_paragraph(project+" | Registro consolidado de mineração multimídia")
    doc.add_paragraph("Cada capítulo preserva a cronologia do arquivo individual. A transcrição é automática e requer revisão. Arquivos incompletos são identificados; nenhum texto OCR é apresentado como fala.")
    table=doc.add_table(rows=1,cols=3)
    for cell,label in zip(table.rows[0].cells,("ARQUIVO","PROCESSAMENTO","FALA")):
        shade(cell,accent);r=cell.paragraphs[0].add_run(label);r.bold=True;r.font.color.rgb=RGBColor(255,255,255);r.font.size=Pt(9)
    status={"completed":"Concluído","partial":"Parcial","failed":"Falhou","running":"Interrompido"}
    for item,folder,report in reports:
        cells=table.add_row().cells
        for c,v in zip(cells,(Path(item["source"]).name,status.get(item["status"],item["status"]),item.get("speech_status","indisponível"))):
            c.text=v
    for item,folder,report in reports:
        doc.add_page_break()
        if report is None:
            doc.add_heading(Path(item["source"]).name,1)
            doc.add_paragraph("SEM DOCUMENTO COMPLETO — "+status.get(item["status"],item["status"]))
            if item.get("error"):doc.add_paragraph(item["error"])
            continue
        build_document(folder,Path(item["source"]),report,project,filename=item.get("document","aula.docx"),append_to=doc)
    doc.core_properties.title="Caderno de aulas — "+project
    doc.core_properties.author=project
    partial=any(i["status"]!="completed" for i in items)
    name="caderno-parcial.docx" if partial else "caderno.docx"
    target=root/name;tmp=root/(".caderno-"+name)
    if target.exists():raise FileExistsError(target)
    try:
        doc.save(tmp);os.replace(tmp,target)
    finally:tmp.unlink(missing_ok=True)
    return dict(status="partial" if partial else "completed",document=name,items=len(items),events=total_events,source_documents_preserved=True,human_review_required=True)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("batch")
    p.add_argument("--project",choices=["OTA","OCROTA","VOTRA","Vision"],default=os.environ.get("VISION_PROJECT","Vision"))
    a=p.parse_args();root=Path(a.batch)
    data=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    result=build_batch(root,data,a.project);write_json(root/"caderno.json",result)
    print(json.dumps(result,ensure_ascii=False))
if __name__=="__main__":main()
