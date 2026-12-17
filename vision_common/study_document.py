"""Standard A4 illustrated study report; all illustrations derive from extracted assets."""
from pathlib import Path
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image
from .branding import profile

def stamp(t):
    ms=round(t*1000);h,r=divmod(ms,3600000);m,r=divmod(r,60000);s,ms=divmod(r,1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

def shade(cell,color):
    sh=OxmlElement("w:shd");sh.set(qn("w:fill"),color);cell._tc.get_or_add_tcPr().append(sh)

def field(p,name):
    f=OxmlElement("w:fldSimple");f.set(qn("w:instr"),name);p._p.append(f)

def figure(doc,path,caption,max_w=15.8,max_h=8.0):
    with Image.open(path) as im:w,h=im.size
    width=min(max_w,max_h*w/h)
    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next=True;p.paragraph_format.space_after=Pt(2)
    p.add_run().add_picture(str(path),width=Cm(width))
    p=doc.add_paragraph(caption,style="Caption");p.alignment=WD_ALIGN_PARAGRAPH.CENTER

def build_document(folder,source,report,project="Vision",filename="aula.docx",append_to=None):
    folder=Path(folder);source=Path(source);p=profile(project);accent=p["doc"]
    doc=Document() if append_to is None else append_to;sec=doc.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    if append_to is None or not doc.sections[0].header.paragraphs[0].text:
        sec.top_margin=Cm(2.15);sec.bottom_margin=Cm(1.9);sec.left_margin=Cm(2.0);sec.right_margin=Cm(2.0)
        sec.header_distance=Cm(.8);sec.footer_distance=Cm(.8)
        styles=doc.styles
        for name in ("Normal","Title","Subtitle","Heading 1","Heading 2","Caption"):
            s=styles[name];s.font.name="Calibri";s.font.color.rgb=RGBColor.from_string("213247")
        normal=styles["Normal"];normal.font.size=Pt(11);normal.paragraph_format.space_after=Pt(6);normal.paragraph_format.line_spacing=1.15
        for name,size in (("Title",27),("Heading 1",17),("Heading 2",13)):
            s=styles[name];s.font.size=Pt(size);s.font.bold=True;s.font.color.rgb=RGBColor.from_string(accent);s.paragraph_format.space_before=Pt(10);s.paragraph_format.space_after=Pt(5)
        cap=styles["Caption"];cap.font.size=Pt(9);cap.font.italic=True;cap.font.color.rgb=RGBColor.from_string("526477");cap.paragraph_format.space_after=Pt(9)
        header=sec.header.paragraphs[0];r=header.add_run(project+"  |  "+p["tag"]);r.bold=True;r.font.size=Pt(10);r.font.color.rgb=RGBColor.from_string(accent)
        footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
        r=footer.add_run("AULA ILUSTRADA  •  ");r.font.size=Pt(9);r.font.color.rgb=RGBColor.from_string("526477")
        field(footer,"PAGE")
        doc.core_properties.title=source.stem;doc.core_properties.subject="Transcrição ilustrada automática";doc.core_properties.author=project
    doc.add_heading(source.stem.replace("_"," "),0)
    sub=doc.add_paragraph("TRANSCRIÇÃO ILUSTRADA  /  EVIDÊNCIAS CRONOLÓGICAS");sub.runs[0].font.color.rgb=RGBColor.from_string(accent);sub.runs[0].bold=True
    speech=report["speech"];events=report.get("events",[])
    table=doc.add_table(rows=2,cols=3);table.autofit=False
    for i,w in enumerate((6.1,5.4,5.4)):table.columns[i].width=Cm(w)
    for i,(label,value) in enumerate((("ARQUIVO",source.suffix.upper().lstrip(".") or "MÍDIA"),("EVIDÊNCIAS",str(len(events))),("TRANSCRIÇÃO",{"ok":"Gerada","no_audio":"Sem áudio","not_applicable_photo":"Fotografia","visual_only":"Visual","failed":"Falhou","no_speech_detected":"Sem fala detectada"}.get(speech["status"],speech["status"])))):
        c=table.cell(0,i);shade(c,accent);r=c.paragraphs[0].add_run(label);r.bold=True;r.font.size=Pt(9);r.font.color.rgb=RGBColor(255,255,255)
        c=table.cell(1,i);shade(c,"EDF3F7");r=c.paragraphs[0].add_run(value);r.bold=True;r.font.size=Pt(11)
    doc.add_paragraph("Fonte: "+source.name,style="Caption")
    doc.add_paragraph("Gerado automaticamente. A fala e o OCR podem conter erros. Setas indicam mudanças de pixels, não cliques confirmados. Os tempos da fala são estimados; os das imagens vêm dos quadros do vídeo.",style="Caption")
    q=speech.get("quality")
    if speech.get("manual_review"):doc.add_paragraph(f"Revisão manual: {speech['manual_review']['changed_segments']} segmentos editados; fidelidade integral não verificada.",style="Caption")
    if q and not speech.get("manual_review"):doc.add_paragraph(f"Revisão: {q['low_probability_words']} de {q['word_count']} palavras abaixo da probabilidade 0,6 (não equivale a acurácia).",style="Caption")
    if speech.get("blocks"):
        doc.add_paragraph(f"Áudio: {len(speech['blocks'])} blocos processados; {len(speech.get('review_intervals',[]))} intervalos sinalizados. Modelo: {speech.get('model','')}.",style="Caption")
        for interval in speech.get("review_intervals",[]):
            p=doc.add_paragraph(f"Revisar áudio {stamp(interval['start_s'])} – {stamp(interval['end_s'])}: "+", ".join(interval["flags"]),style="Caption")
            p.runs[0].font.color.rgb=RGBColor.from_string("B42318")
    if filename=="aula-parcial.docx":
        warning=doc.add_paragraph("DOCUMENTO PARCIAL — TRANSCRIÇÃO AUSENTE OU COM TRECHOS PENDENTES. Não utilizar como transcrição integral.");warning.runs[0].bold=True;warning.runs[0].font.color.rgb=RGBColor.from_string("B42318")
    doc.add_heading("Registro cronológico",1)
    labels={"initial_frame":"Quadro inicial","stable_visual_change":"Mudança visual estabilizada","localized_visual_change":"Alteração localizada","transient_local_change":"Alteração visual transitória","periodic_snapshot":"Captura periódica","final_frame":"Quadro final","photo":"Fotografia"}
    from .visual_dedup import duplicate_details
    duplicate_frames=duplicate_details(folder,events);shown={}
    if duplicate_frames:doc.add_paragraph(f"Capturas idênticas ou conservadoramente semelhantes referenciadas sem repetir figuras: {len(duplicate_frames)}. Todos os arquivos e horários permanecem preservados.",style="Caption")
    n=0
    for row in report["timeline"]:
        if row["kind"]=="speech":
            para=doc.add_paragraph();r=para.add_run(stamp(row["start_s"])+" – "+stamp(row["end_s"])+"  |  FALA");r.bold=True;r.font.size=Pt(9);r.font.color.rgb=RGBColor.from_string(accent)
            para.paragraph_format.keep_with_next=True;para.paragraph_format.space_after=Pt(2)
            doc.add_paragraph(row["text"])
        else:
            e=row["event"];doc.add_heading(f"{stamp(e['time_s'])}  |  {labels.get(e['kind'],e['kind'])}",2)
            if e["frame"] in duplicate_frames and duplicate_frames[e["frame"]][0] in shown:
                target,kind=duplicate_frames[e["frame"]]
                label="idêntica" if kind=="exact" else "visualmente semelhante (limiar conservador)"
                doc.add_paragraph(f"Captura {label} à figura {shown[target]}; original preservado: {e['frame']}.",style="Caption")
                continue
            n+=1;shown[e["frame"]]=n
            img=e["annotated"] or e["frame"]
            figure(doc,folder/img,f"Figura {n} — {'Região alterada indicada por seta.' if e['annotated'] else 'Quadro extraído da mídia.'}")
            if e["ocr"]["text"]:
                para=doc.add_paragraph();r=para.add_run("Texto na tela (OCR): ");r.bold=True;para.add_run(e["ocr"]["text"])
            if e["annotated"]:doc.add_paragraph("Original preservado: "+e["frame"],style="Caption")
            for i,region in enumerate(e["extracted_regions"],1):
                figure(doc,folder/region["file"],f"Figura {n}.{i} — Recorte visual candidato; sem classificação semântica confirmada.",11.5,5.5)
                layout=region.get("layout",{});kind=layout.get("kind")
                if kind=="ruled_table_candidate":
                    doc.add_paragraph("Tabela candidata — OCR não verificado; células vazias podem conter texto não reconhecido.",style="Caption")
                    grid=doc.add_table(rows=len(layout["cells"]),cols=layout["columns"]);grid.style="Table Grid"
                    for ri,row in enumerate(layout["cells"]):
                        for ci,cell in enumerate(row):grid.cell(ri,ci).text=cell["text"]
                elif kind=="bar_chart_candidate":doc.add_paragraph(f"Gráfico de barras candidato: {len(layout['bars_px'])} formas detectadas. Sem escala ou valores confirmados.",style="Caption")
                elif kind=="diagram_candidate":doc.add_paragraph("Diagrama candidato — conexões e significado não verificados.",style="Caption")
    if append_to is None:doc.save(folder/filename)
    return doc
